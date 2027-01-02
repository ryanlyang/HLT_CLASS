"""Oscar exports, frozen validation alignment and teacher/anchor separation."""
from collections import Counter
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from hlt_classification.data import cache_contracts as cache
from hlt_classification.run2_campaign import contracts as old, data
from hlt_classification.run2_hydra import bundle, development, oscar, views
from hlt_classification.run3_pilot import reporting


def test_teacher_routes_and_fresh_anchor_are_distinct():
    base = development.recipe(old.QUOTAS)
    graph = oscar.execution(base)
    assert graph["recovery"] == dict(hlt="M0HLT", offline="OFFLINE", reference="R00")
    assert graph["supervision"] == {k: "OSCAR_" + k for k in ("OFFLINE", "DE050", "CONCAT")}
    jobs = graph["fresh"]
    assert len(jobs) == 58 and Counter(r["gpu"] for r in jobs.values()) == {"1080ti":28, "2080ti":30}
    assert jobs["OFFLINE"]["parents"] == jobs["M0HLT"]["parents"] == {}
    assert jobs["R00"]["parents"] == graph["supervision"]
    assert "DE050" not in jobs and "CONCAT" not in jobs
    for k in ("JOINT", "FROZEN", "MULTI", "CONTEXT"):
        assert jobs[k]["parents"]["OFFLINE"] == "OSCAR_OFFLINE"
    for job in jobs.values():
        assert "OFFLINE" not in job["parents"].values()
    assert jobs["M01"]["parents"]["T02"] == "T02"
    assert len(base["fits"]) == 60 and graph["epochs"] == 15 and not graph["final_test"]
    next(f for f in base["fits"] if f["name"] == "R00")["parents"].remove("DE050")
    with pytest.raises(ValueError, match="graph"):
        oscar.execution(base)


def test_approved_payload_set_has_no_training_bank_or_legacy_anchor():
    paths = list(oscar._files())
    assert len(paths) == len(set(paths)) == 74
    assert {p for p in paths if p.endswith(".pt")} == {k + "/selected.pt" for k in oscar.TEACHERS}
    assert not any(any(s in p for s in ["train_targets", "M0HLT", "DE000", "final_test"]) for p in paths)
    with pytest.raises(ValueError, match="No Oscar import"):
        oscar.load_teacher("missing", "0"*64, "DE000")


def test_exact_validation_identity_labels_and_raw_metrics():
    y = np.tile(np.arange(6, dtype=np.int64), 2)
    ids = data.identity_keys("af"*32, range(len(y)))
    z = np.random.default_rng(5).normal(size=(len(y), 6)).astype(np.float32)
    scores = dict(identities=ids, labels=y, logits=z)
    fit = dict(validation=reporting.metrics(y, z))
    oscar._check_predictions("OFFLINE", fit, scores, ids, y)
    for change in [dict(identities=ids[::-1]), dict(labels=y[::-1]), dict(labels=y.astype("i1")),
                   dict(logits=z.astype("f8")), dict(logits=z+np.eye(12, 6, dtype="f4")),
                   dict(logits=np.full_like(z, np.nan)), dict(unknown=z)]:
        with pytest.raises(ValueError):
            oscar._check_predictions("OFFLINE", fit, dict(scores, **change), ids, y)


def test_wrong_native_stage_rejected_before_model_creation(tmp_path):
    path = tmp_path/"selected.pt"
    torch.save(dict(state={}, trim={}, epoch=3, stage="DE050", parents=dict(epoch="a"*64)), path)
    fit = dict(epoch=3, selected="a"*64, checkpoint=old.ref(path))
    with pytest.raises(ValueError, match="wrong selected"):
        oscar._load_native(tmp_path, "CONCAT", fit)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        oscar._load_native(tmp_path, "DE050", fit)


@pytest.mark.skipif("R2H_TEACHERS" not in os.environ, reason="requires the verified Oscar package")
def test_authenticated_package_and_native_replay(tmp_path):
    root = Path(os.environ["R2H_TEACHERS"])
    digest = os.environ["R2H_TEACHER_DIGEST"]
    metadata = Path(os.environ["R2H_WORK"])/"membership"
    sample = Path(os.environ["R2H_SAMPLE"])
    verified = oscar.verify(root, digest)
    with pytest.raises(ValueError, match="Unreviewed"):
        oscar.verify(root, "0"*64)
    assert oscar._inspect(metadata, root) == verified
    assert verified["imported"]["train_rows"] == 4_507_526
    assert verified["imported"]["epochs"] == 20
    assert not verified["imported"]["banks_included"]
    assert verified["identities"]["validation"] == data.foundation(metadata)["identity_sha256"]["validation"]
    # A new valid self-hash cannot replace an externally authenticated receipt.
    other = dict(verified, models={})
    del other["content_hash"]
    cache.write_immutable_json(tmp_path/"teachers.json", cache.with_content_hash(other))
    with pytest.raises(ValueError, match="Unreviewed"):
        oscar.verify(tmp_path, digest)
    # Check a broken chain in a private fixture. Never mutate the package.
    folder = tmp_path/"OFFLINE"
    folder.mkdir()
    for f in (root/"OFFLINE").glob("*.json"):
        if f.name != "epoch_08.json":
            shutil.copyfile(f, folder/f.name)
    spec, proof = oscar._evidence(root)
    with pytest.raises(ValueError, match="incomplete history"):
        oscar._history(folder, "OFFLINE", spec, proof)
    index = cache.load_npz_arrays(root/"index"/"validation.npz")
    sample_doc = cache.load_json(sample/"storage.json")
    cache.validate_content_hash(sample_doc, expected_contract="RUN2_HYDRA_STORAGE_PROBE/v1")
    for key in oscar.TEACHERS:
        model = oscar.load_teacher(root, digest, key)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        scores = cache.load_npz_arrays(root/key/"validation.npz")
        n = 0
        for tile in sample_doc["shards"]:
            if tile["role"] != "validation":
                continue
            path = sample/tile["path"]
            assert cache.sha256_file(path) == tile["sha256"]
            a = cache.load_npz_arrays(path)
            sha = tile["source"]
            ix = sum(len(x) for h, x in index.items() if h < sha) + np.searchsorted(index[sha], a["entry"][:32])
            ids = data.identity_keys(sha, a["entry"][:32])
            np.testing.assert_array_equal(ids, scores["identities"][ix])
            columns = {k: v[:32] for k, v in bundle.unpack(a).items()}
            values, aux = views.build(key, columns, role="validation", identities=ids.astype(str).tolist())
            assert not aux
            groups = [tuple(torch.from_numpy(values[x + str(i)]) for x in "xpm")
                      for i in range(len(model.widths))]
            with torch.inference_mode():
                z = model(*groups).numpy()
            # This fixed CPU sample is a port check. Cross-device FP32 isn't bitwise.
            np.testing.assert_allclose(z, scores["logits"][ix], atol=.001, rtol=0)
            n += len(ids)
        assert n == 64
