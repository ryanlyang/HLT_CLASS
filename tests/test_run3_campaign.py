"""Six-class pilot contracts, real model smoke, restart and offline Slurm tests."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.run3_pilot import contracts as c, oscar, population, reporting


def test_recipe_and_schedule():
    pytest.importorskip("torch")
    from hlt_classification.run3_pilot import training
    r = c.recipe("pilot")
    assert sum(r["quotas"]["train"]) == 600_000 and sum(r["quotas"]["validation"]) == 100_000
    assert r["epochs"] == 15 and r["batch"] == 128
    assert c.VIEWS["M0HLT"] == c.VIEWS["DE000"] == "scouting"
    assert c.TEACHERS["DE050"] == ("OFFLINE", "CONCAT", "M0HLT")
    assert c.TEACHERS["DE000"] == ("OFFLINE", "CONCAT", "DE050")
    assert training.lr(r, 2*4688, 4688) == 3e-4
    assert training.lr(r, 15*4688, 4688) == pytest.approx(1.5e-5)
    with pytest.raises(PermissionError):
        population.load({}, {}, "DE000", "final_test")
    with pytest.raises(ValueError):
        c.recipe("test")


def test_metrics_and_recovery_use_same_checkpoint_and_inclusive_ties():
    y = np.repeat(np.arange(6), 10)
    z = np.zeros((len(y), 6))
    z[:3, 1] = 1.
    z[10:13, 1] = 2.
    z[13:17, 1] = 1.
    m = reporting.metrics(y, z)
    assert m["R50"]["X_bb"]["signal_passing"] == 7
    assert m["R50"]["X_bb"]["rejection"] == 10/3
    assert m["R30"]["X_bb"]["rejection"] is None
    assert m["R30"]["X_bb"]["status"] == "censored"
    assert reporting.recovery(1., 1., 1.) is None
    assert reporting.recovery(None, 1., 2.) is None
    assert reporting.recovery(0., 1., 2.) == -100.
    assert reporting.recovery(2.5, 1., 2.) == 150.
    assert reporting.selection(dict(epoch=1, validation=m)) > reporting.selection(dict(epoch=2, validation=m))
    with pytest.raises(ValueError):
        reporting.metrics(y, z * np.nan)


def test_contrastive_population_and_auxiliary_heads():
    torch = pytest.importorskip("torch")
    from hlt_classification.run3_pilot import objectives
    r = c.recipe("mini")
    labels = np.repeat(np.arange(6), r["quotas"]["train"])
    train = SimpleNamespace(labels=labels, role="train")
    ix = np.array([0, 12, 3471, 4820, 7734, len(labels)-1])
    offline = torch.randn(len(labels), 128)
    sampler = objectives.OfflineMatching(train, offline, r["contrastive"])
    draw = sampler.candidates(ix, np.random.default_rng(29)).numpy()
    assert draw.shape == (len(ix), 1025)
    np.testing.assert_array_equal(draw[:, 0], ix)
    assert (labels[draw[:, 1:257]] == labels[ix, None]).all()
    assert (labels[draw[:, -256:]] != labels[ix, None]).all()
    for row in draw:
        assert len(np.unique(row)) == 1025
        assert max(np.bincount(labels[row[257:769]])) == 86
    np.testing.assert_array_equal(draw, sampler.candidates(ix, np.random.default_rng(29)).numpy())
    train.role = "validation"
    with pytest.raises(ValueError):
        objectives.OfflineMatching(train, offline, r["contrastive"])
    # Changing a teacher's logits cannot put KD on the six deployed logits.
    y = torch.from_numpy(labels[ix])
    def scores(dim):
        return torch.randn(len(ix), dim, requires_grad=True)
    names = c.TEACHERS["DE000"]
    deployed, query = scores(6), scores(128)
    emb = {k: scores(128) for k in names}
    kd = {k: scores(6) for k in names}
    banks = {k: (offline, torch.randn(len(labels), 6)) for k in names}
    output = deployed, None, emb, kd, query
    total, terms = objectives.objective("DE000", output, y, banks, ix, r, 1.,
                                        matching=sampler, rng=np.random.default_rng(29))
    _, later = objectives.objective("DE000", output, y, banks, ix, r, 3.,
                                    matching=sampler, rng=np.random.default_rng(29))
    torch.testing.assert_close(later["contrastive"], terms["contrastive"] * 3)
    torch.testing.assert_close(terms["embedding_OFFLINE"],
        torch.nn.functional.smooth_l1_loss(emb["OFFLINE"], offline[ix]) * (10/3))
    ce_grad, = torch.autograd.grad(terms["ce"], deployed, retain_graph=True)
    total.backward()
    torch.testing.assert_close(deployed.grad, ce_grad)
    assert query.grad.abs().sum() > 0 and all(v.grad.abs().sum() > 0 for v in kd.values())
    with pytest.raises(ValueError):
        objectives.objective("DE000", output, y, banks, ix, r, 1.)


def test_bank_alignment_and_scale():
    pytest.importorskip("torch")
    from hlt_classification.run3_pilot import objectives
    train = SimpleNamespace(role="train", ids=np.arange(9), labels=np.arange(9)%6)
    z, mean, scale = objectives.standardize(np.ones((9, 128), np.float32))
    assert (z == 0).all() and (mean == 1).all() and (scale == .001).all()
    a = dict(identities=train.ids.copy(), labels=train.labels, targets=z,
             logits=np.zeros((9, 6), np.float32))
    objectives.teacher_bank(train, a, "cpu")
    a["identities"] = train.ids[::-1]
    with pytest.raises(ValueError, match="identity"):
        objectives.teacher_bank(train, a, "cpu")
    train.role = "validation"
    with pytest.raises(PermissionError):
        objectives.teacher_bank(train, a, "cpu")


def tiny_population(role, view):
    y = np.repeat(np.arange(6), 8 if role == "train" else 2)
    rng = np.random.default_rng(351)
    arrays = {}
    for i, (width, _) in enumerate(population.LAYOUTS[view]):
        arrays[f"features{i}"] = rng.normal(size=(len(y), width, 3)).astype(np.float32)
        p4 = rng.normal(size=(len(y), 4, 3)).astype(np.float32)
        p4[:, 3] = np.linalg.norm(p4[:, :3], axis=1) + .1
        arrays[f"vectors{i}"] = p4
        arrays[f"mask{i}"] = np.ones((len(y), 1, 3), bool)
    return population.Population(role, view, np.array([f"{role}-{i}" for i in range(len(y))]), y, arrays)


def test_five_real_fits_export_resume_and_tamper(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    from hlt_classification.run3_pilot import training
    recipe = c.recipe("mini")
    recipe.update(batch=8, epochs=2, quotas=dict(train=[8]*6, validation=[2]*6))
    recipe["contrastive"].update(broad=6, same=2, pool=15, hard=2, ranks=[2, 8])
    spec = c.record("SPEC", {}, root=str(tmp_path), recipe=recipe)
    cache = c.record("POPULATION", {"spec":spec["content_hash"]})
    device = torch.device("cpu")
    monkeypatch.setattr(population, "load", lambda s,p,k,r: tiny_population(r, c.VIEWS[k]))
    original = training._epoch
    def stop(*args):
        if args[-2] == 2:
            raise InterruptedError()
        return original(*args)
    monkeypatch.setattr(training, "_epoch", stop)
    with pytest.raises(InterruptedError):
        training.fit(spec, cache, "M0HLT", device, "1")
    monkeypatch.setattr(training, "_epoch", original)
    for name in c.STAGES:
        result = training.fit(spec, cache, name, device, "2")
        assert result["stage"] == name and result["epoch"] in (1,2)
        assert (result["bank"] is None) == (name == "DE000")
        payload = c.load_state(tmp_path/name, result["checkpoint"], "selected.pt")
        assert all("heads" not in key and "query" not in key for key in payload["state"])
    uninterrupted = c.record("SPEC", {}, root=str(tmp_path/"again"), recipe=recipe)
    again = c.record("POPULATION", {"spec": uninterrupted["content_hash"]})
    training.fit(uninterrupted, again, "M0HLT", device, "3")
    resumed = c.read(tmp_path/"M0HLT/epoch_02.json", "EPOCH")
    repeat = c.read(tmp_path/"again/M0HLT/epoch_02.json", "EPOCH")
    assert resumed["validation"] == repeat["validation"] and resumed["losses"] == repeat["losses"]
    summary = training.summarize(spec, cache)
    assert summary["validation_rows"] == 12 and len(summary["recovery_pct"]["R50"]) == 5
    assert training.fit(spec, cache, "DE000", device, "4")["job"] == "2"
    (tmp_path/"OFFLINE/train_targets.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        training.completed(spec, cache, "DE000")


@pytest.mark.parametrize("mode", ["pilot", "mini"])
@pytest.mark.parametrize("balanced", [False, True])
def test_plan_dependency_jobs_and_single_use(tmp_path, monkeypatch, mode, balanced):
    monkeypatch.setenv("USER", "rlyang")
    monkeypatch.setattr(oscar, "BASE", tmp_path)
    monkeypatch.setattr(oscar, "SCRATCH", tmp_path)
    monkeypatch.setattr(oscar.shutil, "disk_usage", lambda _: SimpleNamespace(free=1000*2**30))
    monkeypatch.setattr(oscar.transfer, "staged_manifest", lambda _: dict(content_hash="abc"))
    calls = []
    def command(args):
        if args[0] == "scontrol":
            return "ClusterName = slurmctld"
        calls.append(args)
        return "dry" if "--test-only" in args else str(100+len(calls))
    monkeypatch.setattr(oscar, "_run", command)
    root = tmp_path / "checkpoints"
    parents = {"bundle": "abc"}
    if mode == "pilot":
        parents["qualification"] = "mock"
    extra = {"sampling_profile":"equal_class"} if balanced else {}
    spec = c.record("BALANCED_SPEC" if balanced else "SPEC", parents,
                    root=str(root), cache=str(tmp_path/"scratch"),
                    source=dict(project="/project"), recipe=oscar._recipe(mode, balanced), bundle="/bundle",
                    dependencies=oscar.dependencies(mode), **extra)
    with pytest.raises(ValueError, match="GiB"):
        oscar.submit(spec, 0, 0, 1)
    oscar.submit(spec, 10, 100, 1)
    assert len(calls) == len(spec["dependencies"]) and all("--test-only" in cmd for cmd in calls)
    assert all(("--gres=gpu:l40s:1" in args) == (args[-2] != "prepare") for args in calls)
    with pytest.raises(PermissionError):
        oscar.submit(spec, 10, 100, 1, "0"*64)
    plan = c.read(root/"submit_1/plan.json", "PLAN")
    calls.clear()
    oscar.submit(spec, 10, 100, 1, plan["content_hash"])
    assert all("--test-only" not in cmd for cmd in calls)
    jobs = c.read(root/"submit_1/ledger.json", "LEDGER")["jobs"]
    for cmd in calls:
        name = cmd[-2]
        oscar._accepted(spec, name, 1, jobs[name])
        deps = spec["dependencies"][name]
        if deps:
            assert "--dependency=afterok:" + ":".join(jobs[k] for k in deps) in cmd
    with pytest.raises(ValueError, match="submitted"):
        oscar.submit(spec, 10, 100, 1, plan["content_hash"])
    invalid = c.read(root/"submit_1/prepare.request.json", "REQUEST")
    invalid["command"].append("--unexpected")
    from hlt_classification.data.cache_contracts import with_content_hash
    import json
    (root/"submit_1/prepare.request.json").write_text(json.dumps(with_content_hash(invalid)))
    with pytest.raises(ValueError, match="Unbound"):
        oscar._accepted(spec, "prepare", 1, jobs["prepare"])


def test_measurements_never_gate_on_accuracy():
    spec = c.record("SPEC", {}, recipe=c.recipe("mini"))
    fits = {k:dict(train_seconds=5, validation_seconds=1, export_seconds=1,
                   gpu_reserved_bytes=100, validation=dict(accuracy=0.)) for k in c.STAGES}
    cache = dict(seconds=5, bytes=100)
    assert oscar.measurements(spec, cache, fits, 1000)["peak_reserved"] == 100
    fits["CONCAT"]["gpu_reserved_bytes"] = 999
    with pytest.raises(ValueError, match="memory"):
        oscar.measurements(spec, cache, fits, 1000)


def test_matching_miniature_required(tmp_path, monkeypatch):
    monkeypatch.setattr(oscar, "BASE", tmp_path)
    monkeypatch.setattr(oscar, "SCRATCH", tmp_path)
    monkeypatch.setattr(oscar, "source", lambda commit: {"commit": commit})
    monkeypatch.setattr(oscar, "environment", lambda: {"runtime":"one"})
    commit = "1"*40
    mini = oscar.specification(commit, "mini", "r1")
    with pytest.raises(FileNotFoundError):
        oscar.specification(commit, "pilot", "r1")
    oscar.write_immutable_json(Path(mini["root"])/"campaign_spec.json", mini)
    with pytest.raises(FileNotFoundError):
        oscar.specification(commit, "pilot", "r1")
    monkeypatch.setattr(oscar, "_qualification", lambda s: "passed")
    pilot = oscar.specification(commit, "pilot", "r1")
    assert pilot["parents"]["qualification"] == "passed"
    assert pilot["root"] != mini["root"] and pilot["cache"] != mini["cache"]
    monkeypatch.setattr(oscar, "environment", lambda: {"runtime":"changed"})
    with pytest.raises(ValueError, match="matching Oscar miniature"):
        oscar.specification(commit, "pilot", "r1")


def test_only_successful_named_job_qualifies(monkeypatch):
    monkeypatch.setattr(oscar, "_run", lambda _: "101|r3sc_miniature|rlyang|COMPLETED|0:0")
    oscar._terminal("101", "miniature", success=True)
    with pytest.raises(ValueError):
        oscar._terminal("101", "prepare", success=True)
    monkeypatch.setattr(oscar, "_run", lambda _: "101|r3sc_miniature|rlyang|FAILED|1:0")
    with pytest.raises(ValueError):
        oscar._terminal("101", "miniature", success=True)
    oscar._terminal("101", "miniature")
    monkeypatch.setattr(oscar, "_run", lambda _: "101|r3sc_miniature|rlyang|RUNNING|0:0")
    with pytest.raises(ValueError):
        oscar._terminal("101", "miniature")


def test_cached_rows_are_bound_across_views(tmp_path):
    import hashlib
    arrays = population._allocate("scouting", 6)
    for a in arrays.values():
        a.fill(1)
    ids = np.array(list("abcdef"), dtype="S64")
    name = "train_00.npz"
    path = tmp_path / "scouting" / name
    saved = c.save_arrays(path, dict(arrays, labels=np.arange(6, dtype=np.int64), identities=ids))
    row = dict(name=name, role="train", rows=6, identity_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
               files={"scouting":saved})
    spec = c.record("SPEC", {}, cache=str(tmp_path), recipe={"quotas":{"train":[1]*6}})
    cache = c.record("POPULATION", {"spec": spec["content_hash"]}, shards=[row])
    hlt = population.load(spec, cache, "M0HLT", "train")
    deploy = population.load(spec, cache, "DE000", "train")
    assert np.array_equal(hlt.ids, deploy.ids)
    for k,v in hlt.arrays.items():
        np.testing.assert_array_equal(v, deploy.arrays[k])
    row["identity_sha256"] = "0"*64
    with pytest.raises(ValueError, match="identities"):
        population.load(spec, cache, "DE000", "train")
