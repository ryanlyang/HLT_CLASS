"""Stage one authenticated, CPU-only membership freeze on Oscar."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
from io import BytesIO
from pathlib import Path
import shlex
import subprocess
import zipfile
import zlib

from ..data.cache_contracts import canonical_json_bytes, validate_content_hash, with_content_hash, write_immutable_json
from . import audit_oscar as donor, membership as m


def bundle(project=donor.PROJECT):
    _,parent = donor.bundle(project)
    with zipfile.ZipFile(BytesIO(parent)) as z:
        files = {n:z.read(n) for n in z.namelist() if n!="release_manifest.json"}
    for name in ("src/hlt_classification/run2_inputs/membership.py",
                 "src/hlt_classification/run2_inputs/membership_oscar.py",
                 "src/hlt_classification/run2_inputs/audit_oscar.py",
                 "scripts/freeze_run2_membership.py"):
        files[name] = (Path(project)/name).read_bytes()
    head = subprocess.run(["git","-C",str(project),"rev-parse","HEAD"],check=True,
                          capture_output=True,text=True).stdout.strip()
    release = m.record("SOURCE",parents={},working_tree_base_commit=head,committed_release=False,
                       generated_namespace_initializers=True,
                       files=[dict(path=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
                              for n,b in sorted(files.items())])
    files["release_manifest.json"] = canonical_json_bytes(release)
    out = BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    return release,out.getvalue()


def _receive():
    """Standalone stdlib receiver; native data are read only by the CPU worker."""
    import hashlib
    import json
    import os
    from pathlib import Path, PurePosixPath
    import re
    import shlex
    import subprocess
    import sys
    import tempfile
    import zipfile
    from io import BytesIO

    def sha(data):
        return hashlib.sha256(data).hexdigest()
    def hashed(obj):
        body = {k:v for k,v in obj.items() if k!="content_hash"}
        if sha(json.dumps(body,sort_keys=True,separators=(",",":"),ensure_ascii=True,
                          allow_nan=False).encode())!=obj.get("content_hash"):
            raise ValueError("Metadata content hash differs")
        return obj
    def js(obj):
        return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()
    def save(path,data):
        if path.resolve()!=path or path.is_symlink():
            raise ValueError("Redirected membership destination")
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.read_bytes()!=data:
                raise ValueError("Conflicting immutable file: "+str(path))
            return
        fd,tmp = tempfile.mkstemp(dir=path.parent,prefix=".membership-")
        try:
            with os.fdopen(fd,"wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp,path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes()!=data:
                    raise ValueError("Conflicting publication")
        finally:
            os.unlink(tmp)

    h = json.loads(sys.stdin.buffer.readline(1024**2))
    root = Path("/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1")
    runtime = "/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1"
    audit = "/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_5d9ded1048ff_r1"
    audit_spec = "69bc7f5d4644ee24b87fd911b94cc00e930304a0e4be9d9352392bd423f20704"
    if (h["output"]!=str(root) or h["runtime"]!=runtime or h["audit"]!=audit or h["audit_spec"]!=audit_spec
            or not re.fullmatch("[0-9a-f]{64}",h["release"])
            or not 1<=h["bytes"]<=4*1024**2):
        raise ValueError("Unexpected freeze intent")
    data = sys.stdin.buffer.read(h["bytes"])
    if len(data)!=h["bytes"] or sha(data)!=h["bundle_sha256"] or sys.stdin.buffer.read(1):
        raise ValueError("Source transfer checksum differs")
    attempt = root/"attempts"/h["release"]
    tools = attempt/"tools"
    if tools.resolve()!=tools:
        raise ValueError("Redirected source directory")
    with zipfile.ZipFile(BytesIO(data)) as z:
        release = hashed(json.loads(z.read("release_manifest.json")))
        expected = {r["path"]:r for r in release["files"]}
        if (release["content_hash"]!=h["release"] or release["contract"]!="RUN2_SIXCLASS_MEMBERSHIP_SOURCE/v1"
                or set(z.namelist())!=set(expected)|{"release_manifest.json"}
                or len(z.namelist())!=len(expected)+1
                or sum(i.file_size for i in z.infolist())>8*1024**2):
            raise ValueError("Source release inventory differs")
        for name in z.namelist():
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or ":" in name or "\\" in name:
                raise ValueError("Unsafe source path")
            b = z.read(name)
            if name in expected and (len(b)!=expected[name]["bytes"] or sha(b)!=expected[name]["sha256"]):
                raise ValueError("Source member checksum differs")
            save(tools/name,b)
    print("MEMBERSHIP TOOLS VERIFIED "+h["release"],flush=True)
    receipt = attempt/"submission.json"
    if receipt.exists():
        obj = hashed(json.loads(receipt.read_bytes()))
        if obj["release"]!=h["release"] or obj["output"]!=str(root):
            raise ValueError("Existing receipt binding differs")
        print("MEMBERSHIP_SUBMISSION "+json.dumps(obj,sort_keys=True),flush=True)
        return
    # One root-wide claim prevents two distinct source attempts from submitting concurrently.
    claim = root/"submission_claim.json"
    if claim.exists():
        raise ValueError("Existing freeze submission claim; inspect its exact job before any recovery")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("SBATCH_","SLURM_"))
           and k not in ("PYTHONHOME","PYTHONPATH","LD_PRELOAD")}
    env.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",LD_LIBRARY_PATH=runtime+"/lib",
               OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    python = runtime+"/bin/python"
    entry = str(tools/"scripts/freeze_run2_membership.py")
    subprocess.run([python,"-u","-B","-s",entry,"register","--audit",audit,"--audit-spec",audit_spec,
                    "--output",str(root)],env=env,check=True)
    spec_path = attempt/"freeze_spec.json"
    spec = hashed(json.loads(spec_path.read_bytes()))
    worker = attempt/"worker.sh"
    text = "#!/bin/bash\nset -euo pipefail\nunset PYTHONHOME PYTHONPATH LD_PRELOAD\n"
    text += "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n"
    text += "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
    text += "export LD_LIBRARY_PATH="+shlex.quote(runtime+"/lib")+"\n"
    text += "exec "+shlex.join([python,"-u","-B","-s",entry,"run","--spec",str(spec_path),
                               "--spec-hash",spec["content_hash"]])+"\n"
    save(worker,text.encode())
    args = ["sbatch","--partition=batch","--account=default","--nodes=1","--ntasks=1",
            "--cpus-per-task=2","--mem=8G","--time=02:00:00","--export=NONE",
            "--job-name=r2membership","--comment=run2-membership:"+h["release"],
            "--output="+str(attempt/"freeze-%j.out")]
    probe = subprocess.run(args+["--test-only",str(worker)],env=env,text=True,capture_output=True)
    save(attempt/"scheduler_estimate.txt",(probe.stdout+probe.stderr).encode())
    if probe.returncode:
        raise RuntimeError("Membership CPU request rejected: "+probe.stderr)
    # Exclusive mkdir distinguishes a new claim from simultaneous identical launchers.
    (root/"submission_claim").mkdir()
    save(claim,js(dict(release=h["release"],spec=spec["content_hash"],args=args)))
    result = subprocess.run(args+["--parsable",str(worker)],env=env,text=True,capture_output=True)
    save(attempt/"sbatch_result.json",js(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)))
    job = result.stdout.strip().split(";")[0]
    if result.returncode or not re.fullmatch("[0-9]+",job):
        raise RuntimeError("Freeze submission unconfirmed; inspect claim and Slurm before retrying")
    obj = dict(contract="RUN2_SIXCLASS_MEMBERSHIP_SUBMISSION/v1",schema_version=1,
               parents=dict(source=h["release"],spec=spec["content_hash"]),
               release=h["release"],spec=spec["content_hash"],job_id=job,output=str(root),
               log=str(attempt/("freeze-"+job+".out")),report=str(root/"results.txt"),
               cpus=2,memory="8G",walltime="02:00:00",gpu=False)
    obj["content_hash"] = sha(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,
                                        allow_nan=False).encode())
    save(receipt,js(obj))
    print("MEMBERSHIP_SUBMISSION "+json.dumps(obj,sort_keys=True),flush=True)


def stage(*, upload=False):
    release,payload = bundle()
    folder = donor.PROJECT/"artifacts"/("run2_membership_oscar_"+release["content_hash"][:12])
    folder.mkdir(parents=True,exist_ok=True)
    from ..data.cache_contracts import atomic_publish_bytes
    atomic_publish_bytes(folder/"source_bundle.zip",payload)
    write_immutable_json(folder/"release_manifest.json",release)
    header = dict(output=m.OUTPUT,audit=m.AUDIT_ROOT,audit_spec=m.AUDIT_SPEC,runtime=donor.RUNTIME,
                  release=release["content_hash"],bytes=len(payload),bundle_sha256=hashlib.sha256(payload).hexdigest())
    write_immutable_json(folder/"upload_intent.json",with_content_hash(header))
    print("Membership source bundle:",folder,flush=True)
    if not upload:
        return folder
    code = inspect.getsource(_receive)+"\n_receive()\n"
    encoded = base64.b64encode(zlib.compress(code.encode())).decode()
    command = "/usr/bin/python3 -I -u -B -c "+shlex.quote(
        "import base64,zlib;exec(zlib.decompress(base64.b64decode("+repr(encoded)+")))")
    p = subprocess.Popen(["ssh","-o","ServerAliveInterval=30","-o","ServerAliveCountMax=6",
                          donor.HOST,command],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        p.stdin.write(canonical_json_bytes(header)+b"\n"+payload)
        p.stdin.close()
        receipt = None
        for line in p.stdout:
            text = line.decode("utf-8",errors="replace").strip()
            print(text,flush=True)
            if text.startswith("MEMBERSHIP_SUBMISSION "):
                receipt = json.loads(text.removeprefix("MEMBERSHIP_SUBMISSION "))
        status = p.wait()
        if status or receipt is None:
            raise RuntimeError("Membership submission not confirmed; inspect sign-in/output before retrying")
        validate_content_hash(receipt,expected_contract=m.PREFIX+"SUBMISSION/v1")
        if receipt["release"]!=release["content_hash"] or receipt["output"]!=m.OUTPUT:
            raise ValueError("Returned submission binding differs")
        write_immutable_json(folder/"oscar_submission.json",receipt)
        return receipt
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
