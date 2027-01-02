"""Faults, compact storage, inference-only boundaries and actual Oscar data."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from hlt_classification.data import cache_contracts as cache
from hlt_classification.run2_campaign import data
from hlt_classification.run2_hydra import export, oscar, storage, study
from hlt_classification.run3_hydra import banks, registry
from hlt_classification.run3_pilot import objectives


SOURCE = "1" * 64


def sample(n=19):
    def rows(role, h):
        return study.Index(role, data.identity_keys(h * 64, range(n)), np.arange(n) % 6)

    index = dict(content_hash=study.INDEX, parents=dict(inputs="a"*64),
                 identity_sha256=dict(validation="d"*64))
    imports = {k: "OSCAR_" + k for k in oscar.TEACHERS}
    info = dict(fit="e"*64, selected="f"*64, checkpoint=dict(sha256="6"*64),
                predictions=dict(sha256="7"*64))
    teachers = dict(identities={}, models=dict.fromkeys(oscar.TEACHERS, info),
                    execution=dict(fresh=dict(OFFLINE=dict(parents={}), M0HLT=dict(parents={}),
                                              R00=dict(parents=imports))))
    return study.Study(None, None, teachers, index,
                       dict(train=rows("train", "a"), validation=rows("validation", "b")), {})


def values(n=19):
    rng = np.random.default_rng(84)
    z = rng.normal(size=(n, 128)).astype("f4")
    z[:, 0] = 3.25
    z[:, 1] *= .00001
    return dict(E=z, logits=rng.normal(size=(n, 6)).astype("f4"))


def replay(v):
    return storage.compare_logits(v["logits"], v["logits"])


def test_three_persistent_teachers_one_order_and_exact_pilot_moments(tmp_path):
    s, raw, pins = sample(), values(), {}
    expected = objectives.standardize(raw["E"])
    for i, k in enumerate(oscar.TEACHERS):
        v = dict(raw, logits=raw["logits"] + i)
        doc = storage.publish_bank(s, tmp_path, SOURCE, k, v, replay(v), {})
        pins["OSCAR_" + k] = doc["content_hash"]
        assert doc["audit"]["slots"]["E"]["floor_count"] == 2
    assert len(list(tmp_path.rglob("*.npy"))) == 8
    assert not storage.imported_targets(s, tmp_path, "OFFLINE", SOURCE, {})
    targets = storage.imported_targets(s, tmp_path, "R00", SOURCE, pins)
    assert list(targets) == list(oscar.TEACHERS)
    for i, t in enumerate(targets.values()):
        for k, v in zip(("targets", "mean", "scale"), expected):
            np.testing.assert_array_equal(t[k], v)
        np.testing.assert_array_equal(t["logits"], raw["logits"] + i)
    # Exercise the actual student consumer, preserving the original teacher names.
    ready = banks.attach(registry.FITS["R00"], s.rows["train"], targets, "cpu")
    assert set(ready) == set(oscar.TEACHERS)
    ready["OFFLINE"][0][0, 0] = 42
    assert storage.load_bank(s, tmp_path, "OFFLINE", SOURCE, pins["OSCAR_OFFLINE"])["targets"][0, 0] == 0
    s.teachers["execution"]["fresh"]["R00"]["parents"]["OFFLINE"] = "OFFLINE"
    with pytest.raises(ValueError, match="Anchor"):
        storage.imported_targets(s, tmp_path, "R00", SOURCE, pins)


def test_reject_cross_run_wrong_role_and_unreviewed_or_partial_bank(tmp_path):
    s, raw = sample(), values()
    with pytest.raises(ValueError, match="persistent"):
        storage.publish_bank(s, tmp_path, SOURCE, "Q07", raw, replay(raw), {})
    with pytest.raises(ValueError, match="envelope"):
        storage.publish_bank(s, tmp_path, SOURCE, "OFFLINE", raw, dict(replay(raw), rms=.01), {})
    assert not list(tmp_path.iterdir())
    doc = storage.publish_bank(s, tmp_path, SOURCE, "OFFLINE", raw, replay(raw), {})
    pin = doc["content_hash"]
    with pytest.raises(ValueError, match="Unreviewed"):
        storage.load_bank(s, tmp_path, "OFFLINE", SOURCE, "0"*64)
    with pytest.raises(ValueError, match="lineage"):
        storage.load_bank(s, tmp_path, "OFFLINE", "2"*64, pin)
    s.rows["train"].ids = s.rows["train"].ids[::-1]
    with pytest.raises(ValueError, match="Row table"):
        storage.load_bank(s, tmp_path, "OFFLINE", SOURCE, pin)
    s.rows["train"].ids = s.rows["train"].ids[::-1]
    s.rows["train"].role = "validation"
    with pytest.raises(PermissionError):
        storage.load_bank(s, tmp_path, "OFFLINE", SOURCE, pin)
    s.rows["train"].role = "train"
    path = tmp_path / "OSCAR_OFFLINE" / "targets.npy"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        storage.load_bank(s, tmp_path, "OFFLINE", SOURCE, pin)
    with pytest.raises(FileExistsError):
        storage.publish_bank(s, tmp_path, SOURCE, "OFFLINE", raw, replay(raw), {})
    assert path.read_bytes() == b"broken"


def test_validation_join_is_shared_and_cannot_become_a_train_bank(tmp_path):
    s = sample()
    val = s.rows["validation"]
    pred = dict(identities=val.ids, labels=val.labels, logits=values()["logits"])
    parents = dict(spec="4"*64, selected="3"*64, source=SOURCE)
    for key in ("OFFLINE", "M0HLT", "R00"):
        doc = storage.publish_predictions(s, tmp_path, key, parents, pred)
        result = storage.load_predictions(s, tmp_path, key, parents, doc["content_hash"])
        for k in pred:
            np.testing.assert_array_equal(pred[k], result[k])
    assert len(list(tmp_path.rglob("*.npy"))) == 5
    with pytest.raises(ValueError, match="lineage"):
        storage.load_predictions(s, tmp_path, "R00", dict(parents, selected="a"*64), doc["content_hash"])
    with pytest.raises(ValueError, match="fresh fits"):
        storage.publish_predictions(s, tmp_path, "CONCAT", parents, pred)
    for change in (dict(identities=s.rows["train"].ids), dict(labels=val.labels[::-1]),
                   dict(logits=pred["logits"].astype(float)), dict(targets=values()["E"])):
        with pytest.raises(ValueError):
            storage.publish_predictions(s, tmp_path, "OFFLINE", parents, dict(pred, **change))


def test_fp32_replay_checks_drift_not_class_accuracy():
    z = np.zeros((512, 6), "f4")
    v = z.copy()
    v[:, 1] += 2e-6
    d = storage.compare_logits(v, z)
    assert d["changed_classes"] == len(z)
    storage.check_replay(d, len(z))
    for k, limit in storage.REPLAY.items():
        with pytest.raises(ValueError, match="envelope"):
            storage.check_replay(dict(d, **{k: limit*2}), len(z))
    v[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        storage.compare_logits(v, z)


class Recorder(torch.nn.Module):
    def encode(self, group):
        x, p, m = group
        assert torch.is_inference_mode_enabled() and p.ndim == 3 and m.dtype == torch.bool
        return x[:, :, 0].expand(-1, 128)

    def classifier(self, z):
        return z[:, :6]


def test_unordered_tiles_join_exactly_once_and_no_validation_embeddings():
    s = sample(141)
    native = Recorder().eval()
    for role, idx in s.rows.items():
        def tile(a, b):
            v = torch.arange(a, b, dtype=torch.float32)[:, None, None]
            return a, idx.ids[a:b].tobytes(), torch.from_numpy(idx.labels[a:b]), [(v, v, v.bool())]
        x, y = tile(0, 71), tile(71, 141)
        output = export.predict(native, idx, [y, x], "cpu")
        assert ("E" in output) == (role == "train")
        np.testing.assert_array_equal(output["logits"][:, 0], np.arange(141))
        for bad in ([x], [x, x], [(0, b"wrong", *x[2:])], [(0, x[1], x[2]+1, x[3])]):
            with pytest.raises(ValueError):
                export.predict(native, idx, bad, "cpu")
    with pytest.raises(PermissionError):
        export.Tiles("DE050", "test", None, [])
    with pytest.raises(ValueError, match="frozen"):
        export.predict(native.train(), idx, [x, y], "cpu")


def test_source_snapshot_rejects_changed_files(tmp_path):
    doc = dict(kind="run2_bank_export_v1", files={"worker.py":cache.sha256_bytes(b"ok")})
    pin = cache.canonical_sha256(doc)
    cache.write_immutable_json(tmp_path / "source.json", doc)
    (tmp_path / "worker.py").write_bytes(b"ok")
    export.verify_source(tmp_path, pin)
    (tmp_path / "worker.py").write_bytes(b"different")
    with pytest.raises(ValueError, match="drift"):
        export.verify_source(tmp_path, pin)


@pytest.mark.skipif("R2H_BANK_DATA" not in os.environ, reason="requires complete Run 2 development delivery")
def test_real_receipts_and_native_replay():
    base = Path(os.environ["R2H_BANK_DATA"])
    s = study.Study.open(base/"membership", base/"relay", base/"verified_oscar3")
    assert len(s.rows["train"].ids) == 3_000_000 and len(s.rows["validation"].ids) == 1_000_000
    for stage in oscar.TEACHERS:
        model = oscar.load_teacher(s.package, study.TEACHERS, stage)
        scores = cache.load_npz_arrays(s.package/stage/"validation.npz")
        idx = s.rows["validation"]
        assert np.array_equal(idx.ids, scores["identities"]) and np.array_equal(idx.labels, scores["labels"])
        offset, keys, y, groups = next(iter(export.loader(s, stage, "validation", workers=0)))
        ix = slice(0, 64)
        mini = study.Index("validation", idx.ids[ix], idx.labels[ix])
        tile = offset, keys[:64*64], y[ix], [[v[ix] for v in g] for g in groups]
        out = export.predict(model, mini, [tile], "cpu")
        np.testing.assert_allclose(out["logits"], scores["logits"][ix], atol=.001, rtol=0)
