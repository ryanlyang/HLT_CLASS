"""Real scalar ROOT splitting, deterministic identities and frozen-artifact guards."""
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from hlt_classification.data.cache_contracts import (
    canonical_json_bytes, deterministic_npz_bytes, sha256_file, with_content_hash, write_immutable_json,
)
from hlt_classification.run2_inputs import membership as m, membership_oscar as deploy, full_audit as a
from test_run2_full_audit import dataset


def test_hamilton_exact_small_sparse_and_ties():
    assert m.apportion(3,[3,3,3,3]).tolist()==[1,1,1,0]
    assert m.apportion(2,[0,1,10]).tolist()==[0,0,2]
    assert m.apportion(0,[0,0]).tolist()==[0,0]
    for n in range(51):
        q=m.apportion(n,[25,20,5])
        assert q.sum()==n and np.all(q<=np.array([25,20,5]))
    for n,c in ((-1,[2]),(4,[3]),(1,[-1]),(1.5,[4])):
        with pytest.raises(ValueError):
            m.apportion(n,c)


def population_fixture():
    files=[dict(path="signal.root",sha256="2"*64,rows=90),
           dict(path="qcd.root",sha256="1"*64,rows=140)]
    labels={files[0]["sha256"]:np.array(list(range(6))*15,np.int8),
            files[1]["sha256"]:np.array([0]*115+[-1]*25,np.int8)}
    return files,labels


def test_partition_path_order_invariance_role_disjointness_and_train_extension():
    f,x=population_fixture()
    counts=dict(train=100,validation=40,final_test=60)
    roles,q=m.partition(f,x,counts,m.SEED)
    assert {r:sum(v) for r,v in q.items()}==dict(validation=40,final_test=60,train=100,unused=5)
    f2=[dict(v,path="relocated/"+v["path"]) for v in reversed(f)]
    again,q2=m.partition(f2,x,counts,m.SEED)
    assert q==q2 and all(np.array_equal(roles[k],again[k]) for k in roles)
    for k,v in roles.items():
        assert np.array_equal(v==255,x[k]<0)
        assert np.all(sum((v==i).astype(int) for i in range(4))<=1)
    less,_=m.partition(f,x,dict(counts,train=50),m.SEED)
    assert all(np.array_equal(v==i,less[k]==i) for k,v in roles.items() for i in (1,2))
    different,_=m.partition(f,x,counts,m.SEED+1)
    assert any(not np.array_equal(v,different[k]) for k,v in roles.items())
    with pytest.raises(ValueError,match="Duplicate"):
        m.partition(f+[f[0]],x,counts,m.SEED)
    with pytest.raises(ValueError,match="exceed"):
        m.partition(f,x,dict(counts,train=999),m.SEED)


def test_production_quotas_use_all_eligible_jets():
    remaining=np.array(list(m.EXPECTED_CLASSES.values()),dtype=np.int64)
    quotas={}
    for role in m.ALLOCATION_ORDER:
        quotas[role]=m.apportion(m.COUNTS[role],remaining)
        remaining-=quotas[role]
    assert remaining.sum()==0 and sum(m.COUNTS.values())==7_507_526
    assert np.array_equal(sum(quotas.values()),list(m.EXPECTED_CLASSES.values()))
    # Every class remains natural to integer-rounding accuracy in both held-out roles.
    fractions=np.array(list(m.EXPECTED_CLASSES.values()))/7_507_526
    for role in ("validation","final_test"):
        assert np.max(np.abs(quotas[role]/m.COUNTS[role]-fractions))<2/m.COUNTS[role]


@pytest.fixture
def frozen(dataset,tmp_path,monkeypatch):
    _,audit_root,_=dataset
    a.run(audit_root/"audit_spec.json")
    release,payload=deploy.bundle()
    root=tmp_path/"foundation"
    project=root/"attempts"/release["content_hash"]/"tools"
    with zipfile.ZipFile(BytesIO(payload)) as z:
        z.extractall(project)
    spec_path,s=m.register(audit_root,root,project,counts=dict(train=6,validation=3,final_test=3))
    monkeypatch.setattr(m,"__file__",str(project/"src/hlt_classification/run2_inputs/membership.py"))
    return root,spec_path,s


def test_real_root_end_to_end_only_scalars_and_immutable_resume(frozen,monkeypatch):
    root,spec,s=frozen
    original=m.uproot.behaviors.TBranch.HasBranches.arrays
    requested=[]
    def scalar_only(self,expressions=None,*args,**kwargs):
        assert expressions==list(m.SCALARS)
        requested.append(expressions)
        return original(self,expressions,*args,**kwargs)
    monkeypatch.setattr(m.uproot.behaviors.TBranch.HasBranches,"arrays",scalar_only)
    result=m.run(spec,expected_hash=s["content_hash"])
    assert len(requested)==2
    assert result["raw_rows"]==16 and result["eligible_rows"]==12 and result["excluded_rows"]==4
    assert result["counts"]==dict(train=6,validation=3,final_test=3,unused=0)
    assert result["final_test_inference_sealed"] and not result["particle_reads"]
    assert not result["training_ready"] and not result["event_independence_verified"]
    assert "QCD" in (root/"results.txt").read_text()
    stamps={p:p.stat().st_mtime_ns for p in root.rglob("*.npz")}
    assert m.run(spec,expected_hash=s["content_hash"])==result
    assert stamps=={p:p.stat().st_mtime_ns for p in stamps}
    (root/"results.txt").unlink()
    assert m.run(spec,expected_hash=s["content_hash"])==result
    assert (root/"results.txt").is_file()
    for r in result["files"]:
        arrays=m.load_npz_arrays(root/r["membership"]["path"])
        for role in ("train","validation"):
            assert np.all(arrays["roles"][m.ordinary_indices(arrays,role)]==m.ROLES.index(role))
        with pytest.raises(PermissionError):
            m.ordinary_indices(arrays,"final_test")
    with pytest.raises(ValueError,match="Execution"):
        m.run(spec,expected_hash="0"*64)


def test_membership_tamper_and_resigned_reshuffle_rejected(frozen):
    root,path,s=frozen
    result=m.run(path,expected_hash=s["content_hash"])
    ref=result["files"][0]["membership"]
    payload=root/ref["path"]
    good=payload.read_bytes()
    payload.write_bytes(good+b"bad")
    with pytest.raises(ValueError,match="checksum"):
        m.verify(root)
    payload.write_bytes(good)
    arrays=m.load_npz_arrays(payload)
    ix=np.flatnonzero(arrays["roles"]<3)
    arrays["roles"][ix[0]]=(arrays["roles"][ix[0]]+1)%3
    payload.write_bytes(deterministic_npz_bytes(arrays))
    result["files"][0]["membership"].update(bytes=payload.stat().st_size,sha256=sha256_file(payload))
    result=with_content_hash(result)
    (root/"membership_manifest.json").write_bytes(canonical_json_bytes(result))
    with pytest.raises(ValueError,match="replay"):
        m.verify(root)


def test_corrupt_root_parent_and_source_are_blocked(frozen):
    root,path,s=frozen
    source=Path(s["raw"])/s["files"][0]["path"]
    original=source.read_bytes()
    source.write_bytes(original+b"bad")
    with pytest.raises(ValueError,match="ROOT payload checksum"):
        m.run(path,expected_hash=s["content_hash"])
    source.write_bytes(original)
    module=Path(s["project"])/"src/hlt_classification/run2_inputs/membership.py"
    module.write_bytes(module.read_bytes()+b"\n# modified\n")
    with pytest.raises(ValueError,match="source snapshot"):
        m.run(path,expected_hash=s["content_hash"])
    assert not (root/"membership_manifest.json").exists()


def test_changed_budget_cannot_overwrite_policy(frozen):
    root,path,s=frozen
    with pytest.raises(FileExistsError,match="immutable"):
        m.register(s["audit_root"],root,s["project"],counts=dict(train=5,validation=4,final_test=3))
    assert m.read(path,"SPEC")==s


def test_unknown_label_nonboolean_match_and_empty_exclusions():
    arrays=dict(jet_label=np.array([161,0,0,10]),hlt_matched=np.array([True,True,False,True]),
                jet_nparticles=np.array([2,0,2,2]),hlt_jet_nparticles=np.ones(4,int),jet_pt=np.ones(4)*300)
    assert m.class_labels(arrays).tolist()==[0,-1,-1,-1]
    with pytest.raises(ValueError,match="Unknown"):
        m.class_labels(dict(arrays,jet_label=np.array([999,0,0,10])))
    with pytest.raises(ValueError,match="Unknown"):
        m.class_labels(dict(arrays,hlt_matched=arrays["hlt_matched"].astype(int)))


def test_bundle_is_deterministic_isolated_and_source_bound(tmp_path):
    first,payload=deploy.bundle()
    assert deploy.bundle()==(first,payload)
    with zipfile.ZipFile(BytesIO(payload)) as z:
        z.extractall(tmp_path)
    assert m.source(tmp_path)==first["content_hash"]
    code="import sys;sys.path.insert(0,"+repr(str(tmp_path/"src"))+ ");from hlt_classification.run2_inputs import membership;print(membership.COUNTS)"
    result=subprocess.run([sys.executable,"-I","-B","-c",code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert "4507526" in result.stdout
    (tmp_path/"scripts/freeze_run2_membership.py").write_text("altered")
    with pytest.raises(ValueError,match="source snapshot"):
        m.source(tmp_path)


def test_receiver_is_cpu_only_fixed_paths_and_duplicate_guard():
    import inspect
    code=inspect.getsource(deploy._receive)
    compile(code+"\n_receive()","receiver","exec")
    assert "--mem=8G" in code and "--cpus-per-task=2" in code and "--time=02:00:00" in code
    assert "--gres" not in code and "--partition=batch" in code
    assert "submission_claim" in code and "--test-only" in code
    assert code.index('if receipt.exists():')<code.index('"--parsable"')
    assert "PYTHONNOUSERSITE" in code and "LD_LIBRARY_PATH" in code


@pytest.mark.parametrize("failure",[None,"scheduler","transfer","ambiguous"])
def test_receiver_transfer_submission_failure_and_exactly_once(tmp_path,monkeypatch,capsys,failure):
    import inspect
    from types import SimpleNamespace
    release,payload=deploy.bundle()
    root=tmp_path/"oscar_foundation"
    h=dict(output=str(root),runtime=deploy.donor.RUNTIME,audit=m.AUDIT_ROOT,audit_spec=m.AUDIT_SPEC,
           release=release["content_hash"],bytes=len(payload),bundle_sha256=hashlib.sha256(payload).hexdigest())
    code=inspect.getsource(deploy._receive).replace(m.OUTPUT,root.as_posix())
    calls=[]
    def invoke(args,**kwargs):
        calls.append((args,kwargs))
        if "register" in args:
            path=root/"attempts"/h["release"]/"freeze_spec.json"
            write_immutable_json(path,m.record("SPEC",parents={}))
            return SimpleNamespace(returncode=0)
        assert args[0]=="sbatch" and "--partition=batch" in args
        assert not any(arg.startswith("--gres") for arg in args)
        assert kwargs["env"]["PYTHONNOUSERSITE"]=="1"
        if "--test-only" in args:
            return SimpleNamespace(returncode=int(failure=="scheduler"),stdout="estimate",stderr="")
        return SimpleNamespace(returncode=0,stdout="unconfirmed" if failure=="ambiguous" else "12345\n",stderr="")
    monkeypatch.setattr(subprocess,"run",invoke)
    def receive(data):
        monkeypatch.setattr(sys,"stdin",SimpleNamespace(buffer=BytesIO(canonical_json_bytes(h)+b"\n"+data)))
        exec(compile(code+"\n_receive()","receiver","exec"),{})
    if failure=="transfer":
        with pytest.raises(ValueError,match="transfer checksum"):
            receive(payload[:-1]+b"x")
        assert not calls
        return
    if failure in ("scheduler","ambiguous"):
        with pytest.raises(RuntimeError):
            receive(payload)
        assert (root/"submission_claim.json").exists()==(failure=="ambiguous")
        if failure=="ambiguous":
            with pytest.raises(ValueError,match="Existing freeze submission claim"):
                receive(payload)
        return
    receive(payload)
    assert sum("--parsable" in args for args,_ in calls)==1
    receipt=m.read(root/"attempts"/h["release"]/"submission.json","SUBMISSION")
    assert receipt["job_id"]=="12345" and receipt["gpu"] is False
    worker=(root/"attempts"/h["release"]/"worker.sh").read_text()
    assert str(root/"attempts"/h["release"]/"tools/scripts/freeze_run2_membership.py") in worker
    receive(payload)
    assert sum("--parsable" in args for args,_ in calls)==1
    assert "MEMBERSHIP_SUBMISSION" in capsys.readouterr().out
