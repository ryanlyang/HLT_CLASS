"""Run 2 3M development index and lossless shard boundary."""
from collections import Counter
import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.data import cache_contracts as cache
from hlt_classification.run2_campaign import data, sampling
from hlt_classification.run2_hydra import development as d, bundle as b, verify
from hlt_classification.run2_hydra import physical, views
from hlt_classification.run2_inputs import inputs
from hlt_classification.run3_hydra import registry
from test_run2_inputs import sample


def membership_pair():
    files = [dict(sha256=h * 32, rows=10) for h in ("af", "18")]
    arrays = {f["sha256"]: dict(
        roles=np.array([2, 1, 0, 0, 0, 0, 0, 0, 255, 0], dtype="u1"),
        labels=np.array([0, 1, 1, 0, 1, 0, 1, 0, -1, 1], dtype="i1")) for f in files}
    return files, arrays


def test_stratified_selection_matches_independent_priority_sort_and_rejects_foreign_ids():
    files, arrays = membership_pair()
    counts = [3, 2, 0, 0, 0, 0]
    plan = d._select(files, arrays, counts)
    expected = []
    for y, count in enumerate(counts):
        choices = [(h, i) for h, a in arrays.items() for i, label in enumerate(a["labels"])
                   if label == y and a["roles"][i] == 0]
        choices.sort(key=lambda x: hashlib.sha256(d.DOMAIN + bytes.fromhex(x[0])
                                                 + x[1].to_bytes(8, "little")).digest())
        expected.extend(choices[:count])
    assert sorted((h, i) for h, rows in plan.items() for i in rows["train"]) == sorted(expected)
    assert all(rows["validation"].tolist() == [1] for rows in plan.values())
    for role, quota in [("train", counts), ("validation", [0, 2, 0, 0, 0, 0])]:
        forward = d._index(files, arrays, plan, role, quota)
        reverse = d._index(files[::-1], arrays, d._select(files[::-1], arrays, counts), role, quota)
        assert forward[1] == reverse[1]
    with pytest.raises(PermissionError):
        d._index(files, arrays, plan, "final_test", counts)
    with pytest.raises(ValueError, match="Insufficient"):
        d._select(files, arrays, [7, 2, 0, 0, 0, 0])
    for entries in ([0], [1], [2, 2], [3, 2], [-1], [10], [8]):
        plan["18"*32]["train"] = np.array(entries)
        with pytest.raises(ValueError, match="Foreign"):
            d._index(files, arrays, plan, "train", counts)


def test_recipe_and_sampler():
    cfg = d.recipe(dict(train=[2]*6, validation=[1]*6))
    assert cfg["draws_per_epoch"] == 3_000_000 and cfg["steps_per_epoch"] == 23438
    assert cfg["per_class"] == 500000 and cfg["last_batch"] == 64 and cfg["epochs"] == 15
    assert cfg["pt_sampling"] is None and cfg["loss_class_weights"] is None
    assert cfg["final_test"] is False and cfg["devices"] == 4
    fits = cfg["fits"]
    assert len(fits) == 60 and Counter(x["gpu"] for x in fits) == {"1080ti":30, "2080ti":30}
    assert Counter(x["role"] for x in fits) == {"student":45, "producer":15}
    for row, fit in zip(fits, registry.FITS.values(), strict=True):
        assert row["name"] == fit.name and row["parents"] == list(fit.parents)
        assert row["terms"] == fit.record()["terms"]
        if fit.student or fit.name == "M0HLT":
            assert row["view"] == "hlt"
    assert cfg["embedding_weight"] == 10 and cfg["contrastive"]["weight"] == .3
    cfg["draws_per_epoch"] = 600
    train = SimpleNamespace(role="train", labels=np.repeat(np.arange(6, dtype=np.int64), 2))
    ix = sampling.order(train, cfg, 1)
    assert np.bincount(train.labels[ix]).tolist() == [100]*6
    assert np.array_equal(ix, sampling.order(train, cfg, 1))
    assert not np.array_equal(ix, sampling.order(train, cfg, 2))
    train.role = "validation"
    with pytest.raises(PermissionError):
        sampling.order(train, cfg, 1)


def test_exact_physical_round_trip_and_hlt_only_access():
    a = sample()
    a["forbidden_index"] = np.array([7])
    payload = b.pack(a, [12], [4])
    blob = b.encode(payload)
    assert blob == b.encode(payload)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        pkt = dict(f)
    assert "forbidden_index" not in pkt
    verify._check_arrays(pkt, np.array([12]), np.array([4]))
    full = b.unpack(pkt)
    restricted = b.unpack({k: v for k, v in pkt.items() if k.startswith(("hlt_", "n_hlt_"))},
                          hlt_only=True)
    assert all(k.startswith("hlt_") for k in restricted)
    assert not {"entry", "labels"} & full.keys()
    for builder, x in [(inputs.hlt, restricted), (inputs.offline, full), (inputs.concat, full)]:
        for expected, actual in zip(builder(a), builder(x), strict=True):
            for k in ("features", "vectors", "mask", "raw_lengths"):
                np.testing.assert_array_equal(getattr(actual, k), getattr(expected, k))
    with pytest.raises(ValueError, match="identity"):
        verify._check_arrays(pkt, np.array([13]), np.array([4]))
    with pytest.raises(ValueError, match="fields"):
        verify._check_arrays(dict(pkt, hlt_origin=np.array([0])), np.array([12]), np.array([4]))
    pkt["n_part"] += 1
    with pytest.raises(ValueError, match="Unexpected values"):
        b.unpack(pkt)
    a["part_px"] = [[2.]]
    with pytest.raises(ValueError, match="Misaligned"):
        b.pack(a, [12], [4])


def test_role_guard_precedes_root_access_and_checks_source(tmp_path):
    files, arrays = membership_pair()
    ref = files[0]
    item = arrays[ref["sha256"]]
    path = tmp_path/"absent.root"
    with pytest.raises(PermissionError):
        list(b.blocks(path, ref, item, dict(final_test=np.array([0]))))
    with pytest.raises(ValueError, match="Outside"):
        list(b.blocks(path, ref, item, dict(train=np.array([0]), validation=np.array([1]))))
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unauthenticated"):
        list(b.blocks(path, dict(ref, bytes=3), item, dict(train=np.array([2]), validation=np.array([1]))))


def test_join_displaced_fields_and_hlt_only_validation():
    a = sample()
    a["part_btagSip3dSig"] = [[5., 0., 17.]]
    a["losttrack_btagSip3dSig"] = [[np.nan, np.inf]]
    audit = Counter()
    rec = physical.records(a, "FNV", audit)
    assert audit["losttrack_nan_btagSip3dSig"] == audit["losttrack_inf_btagSip3dSig"] == 1
    assert rec["cpfcandlt_btagSip3dSig"][0].tolist() == [5., 17., 0., 10.]
    common, _ = views.build("COMMON", a, role="train")
    assert common["m0"].sum() == 2
    correction, _ = views.build("MULTI", a, role="train")
    assert correction["join"][0, :4].tolist() == [-1, 0, -1, 1]
    assert correction["ordinary"].sum() == 2
    np.testing.assert_array_equal(correction["x0"], common["x0"])
    assert "F" not in views.build("CONTEXT", a, role="train")[0]
    h = {k: v for k, v in a.items() if k.startswith("hlt_")}
    base, _ = views.build("M0HLT", h, role="validation")
    for name in ("R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "C03", "M15"):
        x, t = views.build(name, a, role="train")
        val, empty = views.build(name, h, role="validation")
        assert t and not empty and all(np.isfinite(v).all() for v in t.values())
        if name == "R07":
            assert t["F_mask"].sum() == 2
        assert x.keys() == val.keys() == base.keys()
        for k in base:
            np.testing.assert_array_equal(x[k], base[k])
            np.testing.assert_array_equal(val[k], base[k])
    with pytest.raises(PermissionError):
        views.build("M0HLT", h, role="final_test")
    tree, _ = views.build("T02", a, role="train")
    assert tree["counts"].tolist() == [2]


def test_match_uses_ordinary_pf_in_sorted_hlt_positions():
    a = sample(hlt_eta=-.7)
    # Copy PF endpoints and their axes, including unsorted charged pT 4 then 8.
    for name in list(a):
        if name.startswith("hlt_part_") and name[4:] in a:
            a[name] = a[name[4:]]
    a["hlt_jet_phi"] = a["jet_phi"]
    a["part_vtxAss"] = [[5., 0., 3.]]
    x, _ = views.build("SCOUT_SV_MATCH", a, role="train")
    np.testing.assert_array_equal(x["matched"][0, :2, 11], [1., 1.])
    np.testing.assert_allclose(x["matched"][0, :2, 1], [-.3, .3])
    assert not x["matched"][0, 2:].any()
    assert x["audit_match"][0, :2, 0].tolist() == [4, 4]


def test_verify_staged_bundle_checks_exact_inventory_and_payload(tmp_path, monkeypatch):
    files, arrays = membership_pair()
    source = dict(files=files, content_hash="m", input_contract=dict(content_hash="i"))
    roles = {"train":{h:np.array([2], "<u8") for h in arrays},
             "validation":{h:np.array([1], "<u8") for h in arrays}}
    refs = dict(content_hash="index", identity_sha256=dict(train="t", validation="v"))
    monkeypatch.setattr(d, "TRAIN", 2)
    monkeypatch.setattr(d, "VALIDATION", 2)
    monkeypatch.setattr(d, "prepare", lambda *a, **kw: refs)
    monkeypatch.setattr(b.data, "foundation", lambda _: source)
    monkeypatch.setattr(b.data, "membership_arrays", lambda _, ref: arrays[ref["sha256"]])
    for role, selected in roles.items():
        (tmp_path/(role+".npz")).write_bytes(cache.deterministic_npz_bytes(selected))
    for f in files:
        f["path"] = f["sha256"]+".root"

    def fake_blocks(path, ref, members, selected):
        for role in d.ROLES:
            ix = selected[role]
            yield 0, role, b.pack(sample(), ix, members["labels"][ix])

    monkeypatch.setattr(b, "blocks", fake_blocks)
    doc = b.prepare(tmp_path, tmp_path, tmp_path, tmp_path)
    assert len(doc["shards"]) == 4
    assert verify.verify(tmp_path, tmp_path, tmp_path, doc["content_hash"]) == doc
    with pytest.raises(ValueError, match="Wrong bundle"):
        verify.verify(tmp_path, tmp_path, tmp_path, "foreign")
    (tmp_path / doc["shards"][-1]["path"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        verify.verify(tmp_path, tmp_path, tmp_path, doc["content_hash"])


@pytest.mark.skipif("R2H_WORK" not in os.environ, reason="requires frozen Run 2 metadata and 3M index")
def test_replay_frozen_development_index():
    root = Path(os.environ["R2H_WORK"])
    doc = d.prepare(root/"membership", root/"index", verify_only=True)
    assert doc["identity_sha256"] == dict(
        train="a8775d92893cea52cd0c621a218ba17f7fe62a119be4cdca222d29aab9938210",
        validation="2a082bd7aaff082b5f0c57eb2737eeda77c6c406b758c18e5cab89718066e466")
    assert doc["recipe"]["quotas"] == dict(
        train=[2537231, 91742, 91888, 91728, 91941, 95470],
        validation=[845744, 30581, 30629, 30576, 30647, 31823])


@pytest.mark.skipif("R2H_SAMPLE" not in os.environ, reason="requires measured Run 2 shards")
def test_every_real_view_uses_registered_hlt_boundary():
    root = Path(os.environ["R2H_SAMPLE"])
    doc = cache.load_json(root/"storage.json")
    cache.validate_content_hash(doc, expected_contract="RUN2_HYDRA_STORAGE_PROBE/v1")
    assert doc["parents"]["builder"] == cache.sha256_file(b.__file__)
    sources = set()
    for shard in doc["shards"]:
        if shard["role"] != "train":
            continue
        sources.add(shard["source"])
        path = root/shard["path"]
        assert cache.sha256_file(path) == shard["sha256"]
        arrays = cache.load_npz_arrays(path)
        tile = {k: v[:32] for k, v in b.unpack(arrays).items()}
        hlt = {k: v for k, v in tile.items() if k.startswith("hlt_")}
        ids = data.identity_keys(shard["source"], arrays["entry"][:32]).astype(str).tolist()
        baseline, _ = views.build("M0HLT", hlt, role="validation")
        for name, fit in registry.FITS.items():
            x, aux = views.build(name, tile, role="train", identities=ids)
            assert bool(aux) == bool(fit.physical)
            assert all(len(a) == 32 and np.isfinite(a).all() for a in (*x.values(), *aux.values()))
            if fit.student:
                val, target = views.build(name, hlt, role="validation")
                assert not target and x.keys() == val.keys() == baseline.keys()
                for k in baseline:
                    np.testing.assert_array_equal(x[k], baseline[k])
                    np.testing.assert_array_equal(val[k], baseline[k])
    assert len(sources) == 2
