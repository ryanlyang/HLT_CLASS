import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path

import numpy as np
import pytest

from hlt_classification.run3_pilot import data, transfer, views


def test_selection_projects_gg_and_excludes_bs_and_final_test():
    y = np.tile(np.arange(-1, 15), 5)
    quotas = (6, 1, 2, 3, 4, 2)
    parts = data.select("train", [y, y], quotas)
    assert data.IDS == (0, 1, 2, 3, 4, 6)
    assert tuple(np.bincount(np.concatenate([p[1] for p in parts]))) == quotas
    for (ix, labels), (again, _) in zip(parts, data.select("train", [y, y], quotas)):
        assert np.all(np.diff(ix) > 0)
        np.testing.assert_array_equal(ix, again)
        np.testing.assert_array_equal(y[ix], np.asarray(data.IDS)[labels])
    with pytest.raises(ValueError, match="Insufficient"):
        data.select("train", [y], quotas)
    with pytest.raises(PermissionError):
        data.select("final_test", [y, y], quotas)


def test_receiver_resume_integrity_and_no_clobber(tmp_path):
    payload = b"abc"
    header = (json.dumps([["train_00.npz", 3, hashlib.sha256(payload).hexdigest()]])+"\n").encode()
    sha = hashlib.sha256(header).hexdigest()
    path = tmp_path / "train_00.npz"
    with pytest.raises(EOFError):
        transfer.receive(tmp_path, sha, BytesIO(header + b"a"), StringIO())
    with pytest.raises(ValueError, match="Checksum"):
        transfer.receive(tmp_path, sha, BytesIO(header + b"xyz"), StringIO())
    assert not path.exists()
    transfer.receive(tmp_path, sha, BytesIO(header + payload), StringIO())
    reply = StringIO()
    transfer.receive(tmp_path, sha, BytesIO(header), reply)
    assert reply.getvalue().splitlines() == ["[]", sha]
    path.write_bytes(b"123")
    with pytest.raises(ValueError, match="Checksum"):
        transfer.receive(tmp_path, sha, BytesIO(header + payload), StringIO())
    assert path.read_bytes() == b"123"


@pytest.mark.parametrize("digest", [transfer.LOCKED_BUNDLE, transfer.REPACKED_BUNDLE])
def test_stage_script_single_connection_and_retry(tmp_path, monkeypatch, digest):
    import shlex
    import subprocess
    import sys
    bundle = tmp_path / "local"
    dest = tmp_path / "remote"
    bundle.mkdir()
    files = []
    for key, payload in [("train_00.npz", b"train"), ("manifest.json", b"{}\n")]:
        (bundle / key).write_bytes(payload)
        files.append((key, len(payload), hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(transfer, "inventory", lambda _: (digest, files))
    monkeypatch.setattr(transfer, "DEST", str(dest))
    popen = subprocess.Popen

    def local_shell(cmd, **kw):
        assert cmd[0] == "ssh" and "\n" not in cmd[-1]
        interpreter, *args = shlex.split(cmd[-1])
        assert interpreter == "/usr/bin/python3"
        return popen([sys.executable, *args], **kw)

    monkeypatch.setattr(subprocess, "Popen", local_shell)
    transfer.stage(bundle, upload=True)
    transfer.stage(bundle, upload=True)
    for key, _, _ in files:
        target = dest / digest[:16] / key
        assert target.read_bytes() == (bundle / key).read_bytes()


def test_stage_rejects_unregistered_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "inventory", lambda _: ("0" * 64, [("manifest.json", 2, "")]))
    with pytest.raises(ValueError, match="Unexpected pilot bundle"):
        transfer.stage(tmp_path, upload=True)


def test_staged_manifest_needs_only_pinned_files(tmp_path, monkeypatch):
    bundle = tmp_path / "scratch"
    bundle.mkdir()
    path = bundle / "train_00.npz"
    path.write_bytes(b"abc")
    manifest = bundle / "manifest.json"
    report = data.with_content_hash(dict(
        contract=data.CONTRACT, schema_version=1, parents=dict(source=data.SOURCE, split=data.SPLIT),
        classes=list(data.NAMES), final_test_included=False,
        quotas={k: list(v) for k, v in data.QUOTAS.items()},
        shards=[dict(path=path.name, bytes=3, sha256=data.sha256_file(path))],
    ))
    monkeypatch.setattr(transfer, "LOCKED_BUNDLE", report["content_hash"])
    manifest.write_text(json.dumps(report))
    assert transfer.staged_manifest(bundle) == report
    # The original local uploader must still authenticate its independent split.
    with pytest.raises(FileNotFoundError, match="split.json"):
        transfer.inventory(bundle)
    path.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="missing or changed"):
        transfer.staged_manifest(bundle)
    path.unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        transfer.staged_manifest(bundle)
    rewritten = data.with_content_hash(dict(report, shards=[]))
    manifest.write_text(json.dumps(rewritten))
    with pytest.raises(ValueError, match="Unregistered"):
        transfer.staged_manifest(bundle)


def test_shard_published_from_bundle_directory(tmp_path, monkeypatch):
    # A hard link from a private temporary directory keeps its Windows ACL.
    path = tmp_path / "sample.npz"
    link = data.os.link
    parents = []

    def publish(source, target):
        parents.append(Path(source).parent)
        link(source, target)

    monkeypatch.setattr(data.os, "link", publish)
    data.write_shard(path, {"x": np.arange(3)})
    assert parents == [tmp_path]
    assert list(tmp_path.iterdir()) == [path]


def test_shard_round_trip_and_boundaries(tmp_path):
    path = tmp_path / "a.npz"
    x = dict(n_cpfcands=np.array([1, 0]), n_lts=np.array([1, 1]),
             cpfcandlt_charge=np.array([1., -1., 1.]))
    assert data.write_shard(path, x) == data.write_shard(path, x)
    with np.load(path, allow_pickle=False) as f:
        unpacked = views.unpack(dict(f), [1, 0])
        assert [v.tolist() for v in unpacked["cpfcandlt_charge"]] == [[1.], [1., -1.]]
    x["cpfcandlt_charge"] = np.array([1.])
    with pytest.raises(ValueError):
        views.unpack(x, [0, 1])
    with pytest.raises(FileExistsError):
        data.write_shard(path, x)


def fixture():
    a = {}
    for prefix, n, fields in (("scoutpfcand", 2, views.CHARGED + views.NEUTRAL),
                              ("cpfcandlt", 2, views.FULL + ("pt_nopuppi",)),
                              ("npfcand", 1, views.NEUTRAL), ("sv", 0, views.VERTEX)):
        for name in fields + views.schema.TOFF_VECTOR_FIELDS:
            if prefix == "scoutpfcand":
                name = name.removesuffix("_nopuppi")
            a[prefix + "_" + name] = [np.zeros(n, np.float32)]
        a[prefix + "_px"][0][:] = np.arange(n) + 1
        a[prefix + "_energy"][0][:] = np.arange(n) + 1.1
    a["scoutpfcand_charge"][0][0] = -1
    a["scoutpfcand_isChargedHad"][0][0] = 1
    a["scoutpfcand_isGamma"][0][1] = 1
    a["cpfcandlt_charge"][0][:] = [1, -1]
    a["cpfcandlt_isChargedHad"][0][:] = 1
    a["cpfcandlt_pt_nopuppi"][0][:] = [1, 2]
    a["npfcand_isGamma"][0][0] = 1
    a.update(n_scoutpfcands=np.array([2]), n_lts=np.array([1]),
             n_cpfcands=np.array([1]), n_npfcands=np.array([1]))
    return a


def test_collection_views_and_no_offline_dependency():
    a = fixture()
    h = views.scouting({k: v for k, v in a.items() if k.startswith("scoutpfcand_")})
    o = views.offline(a)
    assert [x.features.shape[1:] for x in o] == [(30, 90), (7, 60), (11, 10)]
    assert [x.features.shape[1:] for x in h] == [(19, 90), (7, 60)]
    assert not o[2].mask.any() and not o[2].vectors.any()
    assert o[0].vectors[0, 0, :2].tolist() == [2, 1]
    assert h[0].mask.sum() == h[1].mask.sum() == 1
    assert h[1].vectors[0, 0, 0] == h[1].vectors[0, 0, -1] == 2
    assert [x.mask.sum() for x in views.concat(a)] == [3, 2]
    assert sum(x.mask.sum() for x in views.de050(a, ["jet-1"])) == 2
    a["cpfcandlt_charge"][0][:] = 0
    for before, after in zip(h, views.scouting(a)):
        np.testing.assert_array_equal(before.features, after.features)


def test_shared_transformer_and_removable_heads():
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    from hlt_classification.run3_pilot.model import PilotFit, TEACHERS
    for name in ("OFFLINE", "DE050", "DE000"):
        net = PilotFit(name).eval()
        groups = views.offline(fixture()) if name == "OFFLINE" else views.scouting(fixture())
        x = [tuple(torch.from_numpy(v[:, :, :3]) for v in (g.features, g.vectors, g.mask))
             for g in groups]
        scores, jet, pred, logits, q = net(*x)
        assert scores.shape == (1, 6) and jet.shape == (1, 128)
        assert tuple(pred) == tuple(logits) == TEACHERS[name]
        assert (q is not None) == (name == "DE000")
        torch.testing.assert_close(net.native(*x), scores)
        if name == "DE000":
            with pytest.raises(ValueError):
                net.native(*x, x[0])
            pred["OFFLINE"].square().mean().backward()
            for embed in net.native.embeds:
                assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                           for p in embed.parameters())
