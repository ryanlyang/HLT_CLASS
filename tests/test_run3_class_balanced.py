"""Equal-class exposure, identity joins, restart and separate Oscar profile checks."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.data.cache_contracts import canonical_json_bytes, with_content_hash
from hlt_classification.run3_pilot import contracts as c, oscar, sampling


def train_population():
    # Deliberately interleave classes to guard against assuming contiguous pools.
    rng = np.random.default_rng(98)
    labels = rng.permutation(np.repeat(np.arange(6), c.QUOTAS["train"]))
    return SimpleNamespace(role="train", labels=labels,
                           ids=np.array([f"{i:064d}" for i in range(len(labels))], dtype="S64"))


def test_balanced_order_budget_uniformity_identity_and_epoch_replay():
    tr = train_population()
    recipe = sampling.recipe("pilot")
    ix = sampling.order(tr, recipe, 1)
    assert len(ix) == len(tr.ids) == 600_000
    assert np.bincount(tr.labels[ix], minlength=6).tolist() == [100_000]*6
    assert len(np.unique(ix)) < len(ix)
    np.testing.assert_array_equal(ix, sampling.order(tr, recipe, 1))
    assert not np.array_equal(ix, sampling.order(tr, recipe, 2))
    # Each row in a class is equally eligible. Distinct rows appear throughout each pool.
    for cls in range(6):
        values = ix[tr.labels[ix] == cls]
        assert len(np.unique(values)) > .8 * min(100_000, np.sum(tr.labels == cls))
    proof = sampling.evidence(tr, recipe, 1)
    sampling.validate_evidence(proof, recipe, 1)
    assert proof["class_exposures"] == [100_000]*6 and sum(proof["class_unique"]) == proof["unique_jets"]
    altered = with_content_hash(dict(proof, class_exposures=[100_001, 99_999] + [100_000]*4))
    with pytest.raises(ValueError, match="exposure"):
        sampling.validate_evidence(altered, recipe, 1)
    # Repeated exposures gather the same jet's targets on every occurrence.
    targets = np.arange(len(tr.ids))
    repeated = next(i for i in ix[:100] if np.sum(ix == i) > 1)
    assert np.all(targets[ix[ix == repeated]] == repeated)
    tr.role = "validation"
    with pytest.raises(PermissionError):
        sampling.order(tr, recipe, 1)


def test_natural_order_and_recipe_are_identical_to_original():
    tr = train_population()
    r = c.recipe("pilot")
    assert "draws_per_epoch" not in r and "sampling_contract" not in r
    assert sampling.draws(r) == 600_000
    np.testing.assert_array_equal(sampling.order(tr, r, 2),
                                 np.random.default_rng([12345, 2]).permutation(len(tr.ids)))
    new = sampling.recipe("pilot")
    changed = {k for k in r if r[k] != new[k]}
    assert changed == {"sampler"}
    assert new["quotas"] == r["quotas"] and new["contrastive"] == r["contrastive"]
    for n in (1, 0, -6, 600_001):
        with pytest.raises(ValueError):
            sampling.draws(dict(new, draws_per_epoch=n))
    for epoch in (0, -1, 1.5):
        with pytest.raises(ValueError):
            sampling.order(tr, new, epoch)
    with pytest.raises(ValueError, match="Unknown"):
        sampling.order(tr, dict(new, sampler="unknown"), 1)
    tr.labels[0] = 999
    with pytest.raises(ValueError, match="inventory"):
        sampling.order(tr, new, 1)


def test_balanced_measurements_scale_draws_separately_from_population():
    spec = c.record("BALANCED_SPEC", {}, recipe=sampling.recipe("mini"), sampling_profile=sampling.PROFILE)
    cache = dict(seconds=5, bytes=100)
    fits = {k:dict(train_seconds=5, validation_seconds=1, export_seconds=1, gpu_reserved_bytes=100)
            for k in c.STAGES}
    stats = oscar.measurements(spec, cache, fits, 1000)
    expected = 15 * (5*600_000/12_288 + 100_000/1024) + 600_000/8192
    assert stats["seconds"]["DE000"] == pytest.approx(expected)
    assert sampling.draws(sampling.recipe("mini")) == 6*2048


def test_distinct_specs_roots_jobs_and_matching_qualification(tmp_path, monkeypatch):
    monkeypatch.setattr(oscar, "BASE", tmp_path/"home")
    monkeypatch.setattr(oscar, "SCRATCH", tmp_path/"scratch")
    monkeypatch.setattr(oscar, "source", lambda commit: {"commit":commit, "project":"/project"})
    monkeypatch.setattr(oscar, "environment", lambda: {"runtime":"same"})
    commit = "1"*40
    original = oscar.specification(commit, "mini", "r1")
    balanced = oscar.specification(commit, "mini", "r1", True)
    assert balanced["contract"] == c.PREFIX+"BALANCED_SPEC/v1"
    assert original["contract"] == c.PREFIX+"SPEC/v1"
    assert original["root"] != balanced["root"] and original["cache"] != balanced["cache"]
    assert "balanced" in balanced["root"]
    assert "--job-name=r3scb_miniature" in oscar.commands(balanced)["miniature"]
    for obj in (original, balanced):
        path = Path(obj["root"])/"campaign_spec.json"
        c.write_immutable_json(path, obj)
        assert oscar.read_spec(path) == obj
    with pytest.raises(ValueError, match="contract"):
        c.read(Path(balanced["root"])/"campaign_spec.json", "SPEC")
    monkeypatch.setattr(oscar, "_qualification", lambda s: s["content_hash"])
    full = oscar.specification(commit, "pilot", "r1", True)
    assert full["parents"]["qualification"] == balanced["content_hash"]
    path = Path(balanced["root"])/"campaign_spec.json"
    path.write_text(canonical_json_bytes(original).decode())
    with pytest.raises(ValueError, match="matching"):
        oscar.specification(commit, "pilot", "r1", True)


def test_balanced_recipe_and_quotas_before_submission():
    spec = c.record("BALANCED_SPEC", {"qualification":"one"}, sampling_profile=sampling.PROFILE,
                    recipe=sampling.recipe("pilot"), dependencies=oscar.dependencies("pilot"))
    spec["recipe"]["draws_per_epoch"] = 600_006
    with pytest.raises(ValueError, match="Unregistered"):
        oscar.submit(spec, 100, 100, 1)


def test_balanced_accounting_cannot_accept_natural_job(monkeypatch):
    monkeypatch.setattr(oscar, "_run", lambda _: "101|r3sc_miniature|rlyang|COMPLETED|0:0")
    with pytest.raises(ValueError):
        oscar._terminal("101", "miniature", success=True, class_balanced=True)
    monkeypatch.setattr(oscar, "_run", lambda _: "101|r3scb_miniature|rlyang|COMPLETED|0:0")
    oscar._terminal("101", "miniature", success=True, class_balanced=True)


def test_balance_checkpoint_resume_and_teacher_exports(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    from hlt_classification.run3_pilot import population, training, objectives
    from test_run3_campaign import tiny_population
    recipe = sampling.recipe("mini")
    recipe.update(batch=8, epochs=2, draws_per_epoch=96,
                  quotas=dict(train=[8]*6, validation=[2]*6))
    recipe["contrastive"].update(broad=6, same=2, pool=15, hard=2, ranks=[2,8])
    spec = c.record("BALANCED_SPEC", {}, root=str(tmp_path), recipe=recipe,
                    sampling_profile=sampling.PROFILE)
    cache = c.record("POPULATION", {"spec":spec["content_hash"]})
    monkeypatch.setattr(population, "load", lambda s,p,k,r: tiny_population(r, c.VIEWS[k]))
    epoch = training._epoch
    def interrupt(*args):
        if args[-2] == 2:
            raise InterruptedError()
        return epoch(*args)
    monkeypatch.setattr(training, "_epoch", interrupt)
    with pytest.raises(InterruptedError):
        training.fit(spec, cache, "M0HLT", torch.device("cpu"), "1")
    monkeypatch.setattr(training, "_epoch", epoch)
    for name in c.STAGES:
        result = training.fit(spec, cache, name, torch.device("cpu"), "2")
        row = c.read(tmp_path/name/"epoch_02.json", "EPOCH")
        assert row["sampling"]["class_exposures"] == [16]*6
        assert result["epochs"] == 2
        if name != "DE000":
            arrays = training.load_npz_arrays(tmp_path/name/"train_targets.npz")
            tr = tiny_population("train", c.VIEWS[name])
            assert len(arrays["identities"]) == 48   # unique rows, not 96 exposures
            objectives.teacher_bank(tr, arrays, "cpu")
    another = c.record("BALANCED_SPEC", {}, root=str(tmp_path/"again"), recipe=recipe,
                       sampling_profile=sampling.PROFILE)
    other_cache = c.record("POPULATION", {"spec":another["content_hash"]})
    training.fit(another, other_cache, "M0HLT", torch.device("cpu"), "3")
    repeated = c.read(tmp_path/"again/M0HLT/epoch_02.json", "EPOCH")
    resumed = c.read(tmp_path/"M0HLT/epoch_02.json", "EPOCH")
    for key in ("losses", "validation", "sampling"):
        assert resumed[key] == repeated[key]
    training.summarize(spec, cache)
    assert (tmp_path/"results.txt").read_text().startswith("Equal-class TRAIN")
