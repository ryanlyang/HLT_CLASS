"""Actual binary transfer protocol and a small ROOT schema/merge fixture."""
import shlex
import subprocess
import sys

import awkward as ak
import numpy as np
import pytest
import uproot

from hlt_classification.operations import run2_extra_features as extra


def write_root(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = dict(jet_label=np.array([41,42,161], np.int32), hlt_matched=np.array([True,True,False]),
             jet_pt=np.array([250,500,300], np.float32))
    parts = dict(px=[[1.,3.,2.], [4.,1.], [2.]], py=[[0.,0.,0.], [0.,0.], [0.]],
                 charge=[[1.,0.,-1.], [1.,0.], [0.]], energy=[[2.,4.,3.],[5.,2.],[3.]])
    lost = dict(px=[[5.],[],[1.]], py=[[0.],[],[0.]], charge=[[1.],[],[-1.]], energy=[[6.],[],[2.]])
    a.update({"part_"+k:ak.Array(v) for k,v in parts.items()})
    a.update({"losttrack_"+k:ak.Array(v) for k,v in lost.items()})
    a["part_quality"] = ak.Array([[3,3,3],[4,3],[3]])
    a["sv_mass"] = ak.Array([[2.],[],[1.,3.]])
    with uproot.recreate(path) as f:
        f.mktree("tree", a)


def local_sender(monkeypatch, directory):
    real = subprocess.Popen
    monkeypatch.setattr(extra, "SOURCE", str(directory.resolve()))
    def spawn(cmd, **kwargs):
        assert cmd[0] == "ssh" and cmd[-2] == extra.HOST
        assert "\n" not in cmd[-1] and "\r" not in cmd[-1]
        remote = shlex.split(cmd[-1])
        assert remote[0] == "/usr/bin/python3"
        return real([sys.executable, *remote[1:]], **kwargs)
    monkeypatch.setattr(extra.subprocess, "Popen", spawn)


def test_exact_two_file_download_audit_and_restart(tmp_path, monkeypatch):
    source, dest = tmp_path/"eos", tmp_path/"local"
    for name in extra.MEMBERS:
        write_root(source/name)
    write_root(source/"unexpected.root")
    local_sender(monkeypatch, source)
    transfer = extra.download(dest)
    assert len(transfer["files"]) == 2
    assert not (dest/"raw/unexpected.root").exists()
    result = extra.inspect_local(dest, sample_rows=3)
    for r in result["files"]:
        assert r["entries"] == 3 and r["scalar_rows_counted"] == 3 and r["hlt_matched"] == 2
        merge = r["offline_merge"]
        assert merge["status"] == "shared_field_merge_passed"
        assert merge["losttracks_total"] == 2 and merge["losttracks_retained_in_first_90"] == 2
        assert merge["charged_lengths"] == dict(min=1.,median=1.,max=3.)
        assert merge["missing_in_losttracks"] == ["quality"]
    first = dest/"raw"/extra.MEMBERS[0]
    before = first.stat().st_mtime_ns
    assert extra.download(dest) == transfer
    assert first.stat().st_mtime_ns == before
    assert extra.inspect_local(dest, sample_rows=3) == result
    with first.open("r+b") as f:
        f.write(b"X")
    with pytest.raises(ValueError, match="differs from source"):
        extra.download(dest)
    with pytest.raises(ValueError, match="payload differs"):
        extra.inspect_local(dest)


def test_empty_or_missing_collection_mapping_is_reported():
    assert extra._merge_probe({}, {})["status"] == "needs_branch_mapping"


def test_sender_accepts_eos_namespace_alias(tmp_path, monkeypatch):
    for name in extra.MEMBERS:
        write_root(tmp_path/"source"/name)
    local_sender(monkeypatch, tmp_path/"source")
    # Model a remote namespace alias only in the transported child process.
    import inspect
    original = inspect.getsource
    def source(obj):
        text = original(obj)
        return text.replace("root = Path(directory)",
            'root = Path(directory)\n    Path.resolve = lambda self: Path("/eos/alias") / self.name') if obj is extra._send else text
    monkeypatch.setattr(extra.inspect, "getsource", source)
    receipt = extra.download(tmp_path/"local")
    assert len(receipt["files"]) == 2
