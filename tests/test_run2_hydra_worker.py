"""Regression checks for Run 2 packed training, physical parents and short qualification."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hlt_classification.run2_campaign import data, sampling
from hlt_classification.run2_hydra import (development, engine, loader, miniature, oscar,
                                           runtime, worker, views)
from hlt_classification.run3_hydra import (contracts as c, graphs, paired, population,
                                          registry, restart, sets, targets, training)
from hlt_classification.run3_pilot import objectives
from test_run2_inputs import sample


def rows(n=1, role="train"):
    return population.Index(role, data.identity_keys("2"*64, np.arange(n)), np.arange(n) % 6)


def compare(x, y):
    if isinstance(x, dict):
        assert set(x) == set(y)
        for k in x:
            compare(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            compare(a, b)
    else:
        assert x.dtype == y.dtype and torch.equal(x, y)


@pytest.mark.parametrize("key", ["M0HLT", "OFFLINE", "COMMON", "FROZEN", "EXTRA",
                                  "T02", "T06", "Q07", "SCOUT_SV_MATCH", "R00",
                                  "R02", "R05", "R06", "R07", "R08", "C03", "M15"])
def test_packed_inputs_match_native_padding_and_targets(key):
    a = sample()
    side, aux = views.build(key, a, role="train")
    spec = registry.FITS[key]
    store = loader.Packed(rows())
    store.put(side, aux)
    store.finish(spec)
    ref = population.HostStore("train", store.ids, store.labels, side, aux)
    if key == "T02":
        assert graphs.normalize(side, "train", None) == store.stats["tree"]
    if spec.physical:
        norm = sets.normalize if spec.physical in sets.SETS else targets.normalize
        assert norm(spec.physical, aux) == store.stats["target"]
    ix = np.zeros(3, np.int64)
    compare(ref.batch(ix, "cpu"), store.batch(ix, "cpu"))


def test_pack_order_across_tiles_and_fail_closed():
    store = loader.Packed(rows(3))
    table = loader.Ragged(3, 4)
    mask = np.arange(4) < np.array([1, 0, 3])[:, None]
    x = np.arange(24).reshape(3, 4, 2)
    for j in range(3):
        table.put(j, mask[j:j+1], children=x[j:j+1])
    table.seal()
    assert len(table.fields["children"]) == 4
    ix = np.array([2, 1, 0, 2])
    valid, fields = table.take(ix)
    np.testing.assert_array_equal(valid, mask[ix])
    np.testing.assert_array_equal(fields["children"], np.where(mask[..., None], x, -1)[ix])
    with pytest.raises(ValueError, match="prefix"):
        table.put(0, mask[:1, ::-1], children=x[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        store.finish(registry.FITS["M0HLT"])
    with pytest.raises(ValueError):
        loader.Packed(rows(role="validation")).put(*views.build("R08", sample(), role="train"))


def test_short_scope_keeps_real_sampler_and_exact_negatives():
    cfg = development.recipe({"train": [500000]*6, "validation": [1]*6})
    mini = miniature.recipe(cfg, "R00")
    assert mini["contrastive"] == cfg["contrastive"]
    assert (mini["steps_per_epoch"], mini["last_batch"], mini["epochs"]) == (8, 64, 2)
    pop = loader.Population.create(SimpleNamespace(rows={
        "train": rows(6000), "validation": rows(216, "validation")}), True)
    train = pop.rows["train"]
    ix = sampling.order(train, mini, 1)
    assert len(ix) == 960 and np.bincount(train.labels[ix]).tolist() == [160]*6
    table = torch.randn(5760, 128)
    negatives = objectives.OfflineMatching(train, table, mini["contrastive"])
    out = negatives.candidates(ix[:3], np.random.default_rng(789))
    assert out.shape == (3, 1025)
    assert torch.equal(out[:, 0], torch.from_numpy(ix[:3]))
    assert all(len(set(row.tolist())) == 1025 for row in out)
    take = engine.HostTarget(table)
    index = torch.tensor([5, 3, 4, 4])
    assert torch.equal(take[index], table[index])
    with pytest.raises(ValueError):
        miniature.recipe(cfg, "DE050")


def test_no_import_or_anchor_substitution():
    cfg = development.recipe({"train": [500000]*6, "validation": [1]*6})
    routes = oscar.execution(cfg)["fresh"]
    assert len(routes) == 58
    pins = {"OSCAR_"+k: str(i)*64 for i, k in enumerate(oscar.TEACHERS)}
    run = object.__new__(worker.Run)
    run.pin, run.routes, run.pins = "b"*64, routes, pins
    assert run.dependencies("OFFLINE", {}) == {"spec": run.pin}
    assert run.dependencies("R00", {}) == dict(spec=run.pin, **pins)
    routes["R00"]["parents"]["OFFLINE"] = "OFFLINE"
    with pytest.raises(ValueError):
        run.dependencies("R00", {})
    with pytest.raises(ValueError):
        worker.manifest("e"*64, {"OFFLINE": "1"*64}, True, {})
    assert worker.manifest("e"*64, pins, False, {}) != worker.manifest("e"*64, pins, True, {})


def test_lineage_and_integrity(tmp_path):
    parents = {"spec": "c"*64}
    doc = worker.record("FIT", parents, key="R00")
    path = tmp_path/"fit.json"
    c.publish(path, doc)
    assert worker.read(path, "FIT", parents) == doc
    with pytest.raises(ValueError):
        worker.read(path, "FIT", {"spec": "d"*64})
    path.write_bytes(c.encode(dict(doc, key="R01")))
    with pytest.raises(ValueError):
        worker.read(path, "FIT", parents)


def test_epoch_recovery_verifies_draws_bytes_and_update_clock(tmp_path):
    cfg = miniature.recipe(development.recipe({"train": [500000]*6, "validation": [1]*6}), "R00")
    train = rows(5760)
    parents = dict(spec="5"*64, inputs="b"*64)
    model = torch.nn.Linear(3, 6)
    model.seeds = {"base": 12345}
    opt = training.optimizer(model, cfg)
    rng = np.random.default_rng(12)
    log = engine.journal(tmp_path, "a"*64, parents, cfg, True, train)
    for _ in range(log.steps):
        opt.zero_grad()
        model(torch.ones(1, 3)).square().sum().backward()
        opt.step()
    val = dict(macro_ovr_auc=.45, cross_entropy=3.)
    ref = log.commit(model, opt, rng, dict(epoch=1), sampling.evidence(train, cfg, 1), val, {})
    assert ref["data"]["update"] == 8
    want_draw = rng.integers(100000)
    fresh = torch.nn.Linear(3, 6)
    fresh.seeds = model.seeds
    adam = training.optimizer(fresh, cfg)
    log = engine.journal(tmp_path, "a"*64, parents, cfg, True, train)
    assert log.recover(fresh, adam, rng) == {"epoch": 1}
    assert torch.equal(fresh.weight, model.weight)
    assert torch.equal(adam.state[fresh.weight]["exp_avg"], opt.state[model.weight]["exp_avg"])
    assert rng.integers(100000) == want_draw
    with pytest.raises(ValueError, match="draws"):
        engine.journal(tmp_path, "a"*64, parents, dict(cfg, seed=999), True, train)
    (log.live/"epoch-01.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Payload changed"):
        log.recover(fresh, adam, rng)


def test_pinned_snapshot_inventory_and_source_drift(tmp_path):
    payload = tmp_path/"entry.py"
    payload.write_bytes(b"# fixture")
    doc = dict(kind=runtime.KIND, files={"entry.py": c.sha256_file(payload)})
    c.publish(tmp_path/"source.json", doc)
    runtime.verify_source(tmp_path, c.digest(doc))
    with pytest.raises(ValueError, match="Unapproved"):
        runtime.verify_source(tmp_path, "a"*64)
    payload.write_bytes(b"# changed")
    with pytest.raises(ValueError, match="Changed source"):
        runtime.verify_source(tmp_path, c.digest(doc))
    (tmp_path/"unexpected.py").touch()
    with pytest.raises(ValueError, match="Unexpected source"):
        runtime.verify_source(tmp_path, c.digest(doc))


def test_qualification_does_not_reward_scores_or_allow_drift():
    table = {op: {"X_bb": {"rejection": None}} for op in ("R50", "R30")}
    evidence = {"encoder": {"norm": 0.}, "particle": {"norm": 0.}, "class": {"norm": 0.}}
    diag = dict(probes={paired.PROBE: evidence}, trace=[{"network": "abc"}], restart_exact=True)
    results = {k: dict(history=[dict(diagnostics=deepcopy(diag), sampling={}) for _ in range(2)],
                       validation=table, replay="a"*64) for k in miniature.KEYS}
    assert miniature.check(results)["C03"]["R50"]["X_bb"] is None
    results["C03"]["history"][0]["diagnostics"]["probes"][paired.PROBE]["encoder"]["norm"] = 1.
    with pytest.raises(ValueError, match="gradient"):
        miniature.check(results)
