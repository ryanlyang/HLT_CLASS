"""Binary ROOT audit, immutable reuse, source isolation and failure injection."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import awkward as ak
import numpy as np
import pytest
import uproot

from hlt_classification.data.cache_contracts import canonical_json_bytes,sha256_file,with_content_hash,write_immutable_json
from hlt_classification.run2_inputs import full_audit as a, audit_oscar as deploy, contracts as c
from test_run2_inputs import sample


@pytest.fixture
def dataset(tmp_path,monkeypatch,request):
    root=tmp_path/"dataset"
    members=("jetclass2/train_higgs2p/merged/ntuple_merged_0.root",
             "jetclass2sb/QCD_PT-170to300/merged/ntuple_merged_0.root")
    sums=[]
    for name in members:
        path=root/"raw"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        x=sample()
        n=8
        table={k:np.repeat(v,n) if isinstance(v,np.ndarray) else ak.Array(v*n) for k,v in x.items()}
        table.update(jet_label=np.array([0,1,2,3,9,161,10,161],np.int32),
                     hlt_matched=np.array([True]*7+[False]),jet_nparticles=np.full(n,3,np.int32),
                     hlt_jet_nparticles=np.full(n,2,np.int32),nlosttrack=np.full(n,2,np.int32),
                     nsv=np.ones(n,np.int32))
        if getattr(request,"param",False) and name.startswith("jetclass2sb"):
            table["sv_mass"]=ak.Array([[-.2]]+[[1.5]]*(n-1))
        with uproot.recreate(path) as f:
            f.mktree("tree",table)
        sums.append(sha256_file(path)+"  ./"+name+"\n")
    (root/"SHA256SUMS.txt").write_text("".join(sums))
    monkeypatch.setattr(a,"EXPECTED_MEMBERS",members)
    monkeypatch.setattr(a,"EXPECTED_BYTES",sum((root/"raw"/m).stat().st_size for m in members))
    with uproot.open(root/"raw"/members[0]) as f:
        types=dict(sorted(f["tree"].typenames().items()))
    reference=tmp_path/"reference.json"
    write_immutable_json(reference,with_content_hash(dict(contract="RUN2_AUDIT_REFERENCE/v1",
                                 schema_version=1,parents={},branches=types,
                                 input_contract=c.contract()["content_hash"],
                                 development_payloads=[dict(path=m,bytes=(root/"raw"/m).stat().st_size,
                                     sha256=sha256_file(root/"raw"/m)) for m in members])))
    output=tmp_path/"audit"
    spec=a.create_spec(root,deploy.PROJECT,output,reference,workers=1)
    return root,output,spec


def test_full_binary_scan_counts_schemas_repairs_resume_and_binding(dataset):
    root,out,spec=dataset
    result=a.run(out/"audit_spec.json",expected_hash=spec["content_hash"])
    assert result["complete"] and len(result["files"])==2 and result["schema_count"]==1
    assert result["totals"]["flow"]==dict(raw=16,unmatched=2,matched_empty=0,inputs_built=14)
    assert result["totals"]["six_class_counts"]=={name:2 for name in a.NAMES}
    assert result["totals"]["raw_label_counts"]["10"]==2
    assert result["pt"]["QCD"]["count"]==2 and sum(result["pt"]["QCD"]["histogram"])==2
    assert not result["split_assigned"] and not result["model_inference"] and not result["training_ready"]
    before=[p.stat().st_mtime_ns for p in (out/"files").glob("*.json")]
    assert a.run(out/"audit_spec.json")==result
    assert before==[p.stat().st_mtime_ns for p in (out/"files").glob("*.json")]
    with pytest.raises(ValueError,match="spec hash"):
        a.run(out/"audit_spec.json",expected_hash="0"*64)


def test_checksums_are_exact_and_path_safe(dataset,tmp_path):
    root,_,_=dataset
    sums=root/"SHA256SUMS.txt"
    good=sums.read_text()
    for content in (good+good.splitlines()[0]+"\n",
                    "0"*64+"  ../escape.root\n",
                    good.replace("ntuple_merged_0.root","not_registered.root",1)):
        sums.write_text(content)
        with pytest.raises(ValueError):
            a.checksums(sums)
    sums.write_text(good)
    assert a.inventory(root)["expected_file_count"]==2
    other=root/"another_sha256.txt"
    other.write_text(good.replace(good[:64],"0"*64,1))
    with pytest.raises(ValueError,match="Conflicting"):
        a.inventory(root)


def test_corrupted_payload_never_reuses_completed_file_result(dataset):
    root,out,spec=dataset
    a.run(out/"audit_spec.json")
    path=root/"raw"/a.EXPECTED_MEMBERS[0]
    with path.open("r+b") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError,match="checksum"):
        a.scan_file(spec,spec["inventory"]["files"][0])


def test_unknown_codes_are_reported_and_block_success(dataset,monkeypatch):
    _,out,spec=dataset
    monkeypatch.setattr(a,"KNOWN_CODES",a.KNOWN_CODES-{10})
    with pytest.raises(RuntimeError,match="label diagnostics"):
        a.run(out/"audit_spec.json")
    report=a.read(out/"report.json","REPORT")
    assert report["unknown_raw_codes"]==[10] and report["complete"]
    assert report["totals"]["raw_label_counts"]["10"]==2


def test_inconsistent_collection_count_fails():
    x=sample()
    x["nlosttrack"]=np.array([3])
    with pytest.raises(ValueError,match="Declared collection"):
        a._lengths(x)


def test_source_snapshot_drift_is_rejected(dataset,monkeypatch):
    _,out,_=dataset
    monkeypatch.setattr(a,"source_snapshot",lambda p:dict(kind="changed",files=[]))
    with pytest.raises(ValueError,match="source"):
        a.run(out/"audit_spec.json")


def test_real_parallel_worker_processes_match_serial_counts(dataset):
    root,out,spec=dataset
    target=out.parent/"parallel"
    a.create_spec(root,deploy.PROJECT,target,out.parent/"reference.json",workers=2)
    report=a.run(target/"audit_spec.json")
    assert report["complete"] and len(report["files"])==2
    assert report["totals"]["flow"]["inputs_built"]==14
    assert report["totals"]["six_class_counts"]=={name:2 for name in a.NAMES}


def test_isolated_bundle_has_no_eager_imports_and_registers_locally(dataset,tmp_path,monkeypatch):
    root,_,_=dataset
    release,payload=deploy.bundle()
    assert release["committed_release"] is False
    assert (release,payload)==deploy.bundle()
    tools=tmp_path/"tools"
    with zipfile.ZipFile(BytesIO(payload)) as z:
        z.extractall(tools)
        assert z.read("src/hlt_classification/data/__init__.py").startswith(b'"""Isolated')
    # Real subprocess imports the isolated copied package, with only raw-reader dependencies.
    command=[sys.executable,"-B","-c",
        "import sys;sys.path.insert(0,sys.argv[1]);"
        "from hlt_classification.run2_inputs import contracts,inputs,full_audit;"
        "print(contracts.CONTRACT)",str(tools/"src")]
    done=subprocess.run(command,capture_output=True,text=True,check=True)
    assert "RUN2_EXTRA_FEATURES_INPUTS/v3" in done.stdout
    assert len(release["files"])<20


@pytest.mark.parametrize("submit_success",[True,False])
@pytest.mark.parametrize("recover",[False,True])
def test_receiver_cpu_submission_protocol_and_duplicate_protection(tmp_path,monkeypatch,submit_success,recover):
    import inspect
    import io
    from types import SimpleNamespace
    release,payload=deploy.bundle()
    short=release["content_hash"][:12]
    reports=tmp_path/"reports"
    root=reports/("run2_extrafeatures_audit_"+short+"_r1")
    header=dict(name=root.name,runtime="mock_runtime",dataset=(tmp_path/"dataset").as_posix(),
                release=release["content_hash"],bytes=len(payload),
                bundle_sha256=__import__("hashlib").sha256(payload).hexdigest())
    if recover:
        header["reuse_from"]=(reports/"run2_extrafeatures_audit_7cf72102fd33_r1").as_posix()
    code=inspect.getsource(deploy._receive)
    code=code.replace(deploy.RUNTIME,"mock_runtime")
    code=code.replace("/oscar/home/rlyang/hlt_classification/reports",reports.as_posix())
    code=code.replace("/oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1",
                      header["dataset"])
    scope={}
    exec(compile(code,"<tested-ssh-receiver>","exec"),scope)
    calls=[]
    def run(cmd,**kwargs):
        calls.append(cmd)
        if "register" in cmd:
            write_immutable_json(root/"audit_spec.json",with_content_hash(dict(
                contract="TEST_RECEIVER_SPEC/v1",schema_version=1,parents={})))
            return SimpleNamespace(returncode=0,stdout="",stderr="")
        assert cmd[0]=="sbatch"
        assert f"--cpus-per-task={2 if recover else 4}" in cmd and "--mem=12G" in cmd
        assert not any("gres" in s or "gpu" in s for s in cmd)
        if "--test-only" in cmd:
            return SimpleNamespace(returncode=0,stdout="",stderr="estimate")
        return SimpleNamespace(returncode=0 if submit_success else 1,
                               stdout="123456;oscar\n" if submit_success else "",stderr="")
    monkeypatch.setattr(subprocess,"run",run)
    def receive():
        output=io.StringIO()
        with monkeypatch.context() as m:
            m.setattr(sys,"stdin",io.TextIOWrapper(BytesIO(canonical_json_bytes(header)+b"\n"+payload)))
            m.setattr(sys,"stdout",output)
            scope["_receive"]()
        return output.getvalue()
    if submit_success:
        output=receive()
        receipt=json.loads(next(s.removeprefix("AUDIT_SUBMISSION ") for s in output.splitlines()
                                if s.startswith("AUDIT_SUBMISSION ")))
        assert receipt["job_id"]=="123456" and receipt["gpu"] is False
        count=len(calls)
        assert "AUDIT_SUBMISSION " in receive()
        assert len(calls)==count
    else:
        with pytest.raises(RuntimeError,match="not confirmed"):
            receive()
        assert (root/"submission_claim.json").exists() and not (root/"submission.json").exists()
        count=len(calls)
        with pytest.raises(ValueError,match="submission claim"):
            receive()
        assert len(calls)==count


@pytest.mark.parametrize("dataset",[True],indirect=True)
def test_v2_domain_recovery_reuses_only_authenticated_completed_files(dataset,monkeypatch):
    from test_run2_inputs import legacy_inputs
    root,out,spec=dataset
    parent_root=out.parent/"parent"
    old_project=parent_root/"tools"
    with zipfile.ZipFile(deploy.PROJECT/"artifacts/run2_full_audit_oscar_7cf72102fd33/source_bundle.zip") as z:
        z.extractall(old_project)
    v2=json.loads((deploy.PROJECT/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1/inputs_audit_v2.json").read_bytes())["input_contract"]
    parent=deepcopy(spec)
    parent.update(project=str(old_project),output=str(parent_root),source=a.source_snapshot(old_project),
                  input_contract=v2,reuse=None)
    parent["parents"]["inputs"]=v2["content_hash"]
    parent=with_content_hash(parent)
    write_immutable_json(parent_root/"audit_spec.json",parent)
    monkeypatch.setattr(a,"LEGACY_SPEC_HASH",parent["content_hash"])
    first=a.scan_file(parent,parent["inventory"]["files"][0])
    old=legacy_inputs()
    # The second fixture contains a signed-mass SV that the old source rejects.
    with monkeypatch.context() as m:
        m.setattr(a.inputs,"offline",old["offline"])
        with pytest.raises(ValueError,match="Invalid SV pt or mass"):
            a.scan_file(parent,parent["inventory"]["files"][1])
    report=a.record("REPORT",parents=dict(spec=parent["content_hash"]),files=[first],
                    unknown_raw_codes=[],duplicate_payloads=[],
                    environment=dict(python=sys.version,packages={
                        k:__import__("importlib.metadata",fromlist=["version"]).version(k)
                        for k in ("numpy","awkward","uproot")}))
    write_immutable_json(parent_root/"report.json",report)
    target=out.parent/"recovered"
    recovered=a.create_spec(root,deploy.PROJECT,target,out.parent/"reference.json",
                            workers=1,reuse_from=parent_root)
    result=a.run(target/"audit_spec.json")
    assert result["complete"] and result["reused_file_count"]==1
    assert result["totals"]["flow"]["inputs_built"]==14
    assert result["totals"]["repairs"]["sv_signed_negative_mass_objects"]==1
    assert result["files"][0]["parents"]["previous_file"]==first["content_hash"]
    assert (parent_root/"report.json").read_bytes()
    # Changed historical metadata cannot silently authorize another reuse.
    with (parent_root/"report.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError,match="Parent metadata changed"):
        a.run(target/"audit_spec.json")



