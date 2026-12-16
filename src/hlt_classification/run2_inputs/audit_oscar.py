"""Freeze a small audit source bundle and stage one CPU-only Oscar audit."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import zipfile
import zlib
from io import BytesIO

from ..data.cache_contracts import canonical_json_bytes, validate_content_hash, with_content_hash, write_immutable_json
from . import contracts as c

PROJECT = Path(__file__).resolve().parents[3]
HOST = "rlyang@ssh.ccv.brown.edu"
FILES = (
    "src/hlt_classification/run2_inputs/__init__.py",
    "src/hlt_classification/run2_inputs/contracts.py",
    "src/hlt_classification/run2_inputs/inputs.py",
    "src/hlt_classification/run2_inputs/full_audit.py",
    "src/hlt_classification/scouting/inputs.py",
    "src/hlt_classification/scouting/schema.py",
    "src/hlt_classification/data/cache_contracts.py",
    "src/hlt_classification/data/schema.py",
    "scripts/audit_run2_dataset.py",
)
RUNTIME = "/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1"


def bundle(project=PROJECT):
    project = Path(project)
    files = {name:(project/name).read_bytes() for name in FILES}
    # Avoid eager imports of unrelated sibling data pipelines in the isolated auditor.
    for package in ("hlt_classification","hlt_classification/data","hlt_classification/scouting"):
        files["src/"+package+"/__init__.py"] = b'"""Isolated audit namespace; no eager sibling imports."""\n'
    local = json.loads((project/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1/inspection.json").read_bytes())
    validate_content_hash(local,expected_contract="LUKA_RUN2_EXTRA_FEATURES_DEV_AUDIT/v1")
    transfer = json.loads((project/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1/transfer.json").read_bytes())
    validate_content_hash(transfer,expected_contract="LUKA_RUN2_EXTRA_FEATURES_DEV_TRANSFER/v1")
    schemas = [r["branches"] for r in local["files"]]
    if any(x!=schemas[0] for x in schemas) or len(schemas[0])!=127:
        raise ValueError("Development reference schemas differ")
    reference = with_content_hash(dict(contract="RUN2_AUDIT_REFERENCE/v1",schema_version=1,
                        parents=dict(development_inspection=local["content_hash"]),
                        branches=schemas[0],input_contract=c.contract()["content_hash"],
                        development_payloads=transfer["files"]))
    files["reference_schema.json"] = canonical_json_bytes(reference)
    head = subprocess.run(["git","-C",str(project),"rev-parse","HEAD"],check=True,
                           capture_output=True,text=True).stdout.strip()
    release = with_content_hash(dict(contract="RUN2_AUDIT_SOURCE_BUNDLE/v1",schema_version=1,
                        parents=dict(inputs=c.contract()["content_hash"],reference=reference["content_hash"]),
                        working_tree_base_commit=head,committed_release=False,
                        generated_namespace_initializers=True,
                        files=[dict(path=k,bytes=len(v),sha256=hashlib.sha256(v).hexdigest())
                               for k,v in sorted(files.items())]))
    files["release_manifest.json"] = canonical_json_bytes(release)
    buf = BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    payload = buf.getvalue()
    return release,payload


def _receive():
    """Standalone standard-library SSH receiver; never decodes ROOT particles on login."""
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
    def save(path,data):
        if path.exists():
            if path.is_symlink() or path.read_bytes()!=data:
                raise ValueError("Conflicting existing audit file: "+str(path))
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            fd,temporary = tempfile.mkstemp(dir=path.parent,prefix=".audit-")
            try:
                with os.fdopen(fd,"wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.link(temporary,path)
                except FileExistsError:
                    if path.is_symlink() or path.read_bytes()!=data:
                        raise ValueError("Conflicting audit publication")
            finally:
                os.unlink(temporary)
    def js(obj):
        return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()

    h = json.loads(sys.stdin.buffer.readline(1024*1024))
    if (h["runtime"]!="/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1"
            or h["dataset"]!="/oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1"
            or not re.fullmatch("[0-9a-f]{64}",h["bundle_sha256"])
            or not 1<=h["bytes"]<=4*1024**2):
        raise ValueError("Unexpected audit upload intent")
    reuse_from = h.get("reuse_from")
    if reuse_from not in (None,"/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_7cf72102fd33_r1"):
        raise ValueError("Unexpected recovery parent")
    cpus = 2 if reuse_from else 4
    walltime = "04:00:00" if reuse_from else "12:00:00"
    root = Path("/oscar/home/rlyang/hlt_classification/reports")/h["name"]
    if not re.fullmatch("run2_extrafeatures_audit_[0-9a-f]{12}_r1",h["name"]):
        raise ValueError("Unexpected report name")
    root.mkdir(parents=True,exist_ok=True)
    if root.is_symlink() or root.resolve()!=root:
        raise ValueError("Redirected audit directory")
    data = sys.stdin.buffer.read(h["bytes"])
    if len(data)!=h["bytes"] or sha(data)!=h["bundle_sha256"] or sys.stdin.buffer.read(1):
        raise ValueError("Source bundle transfer differs")
    tools = root/"tools"
    if tools.is_symlink():
        raise ValueError("Redirected audit source")
    with zipfile.ZipFile(BytesIO(data)) as z:
        release = hashed(json.loads(z.read("release_manifest.json")))
        if (release["content_hash"]!=h["release"]
                or h["name"]!="run2_extrafeatures_audit_"+release["content_hash"][:12]+"_r1"):
            raise ValueError("Source release differs")
        expected = {r["path"]:r for r in release["files"]}
        if (set(z.namelist())!=set(expected)|{"release_manifest.json"}
                or len(z.namelist())!=len(expected)+1
                or sum(i.file_size for i in z.infolist())>8*1024**2):
            raise ValueError("Unexpected audit bundle inventory")
        for name in z.namelist():
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or ":" in name or "\\" in name:
                raise ValueError("Unsafe source member")
            content = z.read(name)
            if name in expected and (len(content)!=expected[name]["bytes"] or sha(content)!=expected[name]["sha256"]):
                raise ValueError("Source file checksum differs")
            target = tools/name
            if target.resolve()!=target:
                raise ValueError("Redirected source member")
            save(target,content)
    print("AUDIT TOOLS VERIFIED "+release["content_hash"],flush=True)
    receipt = root/"submission.json"
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if saved["release"]!=release["content_hash"]:
            raise ValueError("Saved submission has a different source release")
        print("AUDIT_SUBMISSION "+json.dumps(saved,sort_keys=True),flush=True)
        return
    if (root/"submission_claim.json").exists():
        raise ValueError("Existing submission claim without receipt; inspect Slurm before retrying")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("SBATCH_","SLURM_"))
           and k not in ("PYTHONHOME","PYTHONPATH","LD_PRELOAD")}
    env.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",LD_LIBRARY_PATH=h["runtime"]+"/lib",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    python = h["runtime"]+"/bin/python"
    entry = tools/"scripts/audit_run2_dataset.py"
    subprocess.run([python,"-u","-B","-s",str(entry),"register","--dataset",h["dataset"],
                    "--output",str(root),"--reference",str(tools/"reference_schema.json"),"--workers",str(cpus)]
                   +(["--reuse-from",reuse_from] if reuse_from else []),
                   env=env,check=True)
    spec = hashed(json.loads((root/"audit_spec.json").read_bytes()))
    worker = root/"worker.sh"
    text = "#!/bin/bash\nset -euo pipefail\nunset PYTHONHOME PYTHONPATH LD_PRELOAD\n"
    text += "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n"
    text += "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
    text += "export LD_LIBRARY_PATH="+shlex.quote(h["runtime"]+"/lib")+"\n"
    text += "exec "+shlex.join([python,"-u","-B","-s",str(entry),"run","--spec",str(root/"audit_spec.json"),
                               "--spec-hash",spec["content_hash"]])+"\n"
    save(worker,text.encode())
    args = ["sbatch","--partition=batch","--account=default","--nodes=1","--ntasks=1",f"--cpus-per-task={cpus}",
            "--mem=12G","--time="+walltime,"--job-name=r2fullaudit","--export=NONE",
            "--comment=run2-audit:"+release["content_hash"],"--output="+str(root/"audit-%j.out")]
    probe = subprocess.run(args+["--test-only",str(worker)],env=env,text=True,capture_output=True)
    save(root/"scheduler_estimate.txt",(probe.stdout+probe.stderr).encode())
    if probe.returncode:
        raise RuntimeError("CPU audit request rejected: "+probe.stderr)
    save(root/"submission_claim.json",js(dict(release=release["content_hash"],spec=spec["content_hash"],args=args)))
    result = subprocess.run(args+["--parsable",str(worker)],env=env,text=True,capture_output=True)
    save(root/"sbatch_result.json",js(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)))
    job = result.stdout.strip().split(";")[0]
    if result.returncode or not re.fullmatch("[0-9]+",job):
        raise RuntimeError("Submission not confirmed; inspect the claim and Slurm before retrying")
    obj = dict(job_id=job,output=str(root),log=str(root/("audit-"+job+".out")),
               report=str(root/"results.txt"),release=release["content_hash"],spec=spec["content_hash"],
               cpus=cpus,memory="12G",walltime=walltime,gpu=False)
    save(receipt,js(obj))
    print("AUDIT_SUBMISSION "+json.dumps(obj,sort_keys=True),flush=True)


def stage(*, upload=False, reuse_from=None):
    release,payload = bundle()
    short = release["content_hash"][:12]
    folder = PROJECT/"artifacts"/("run2_full_audit_oscar_"+short)
    folder.mkdir(parents=True,exist_ok=True)
    archive = folder/"source_bundle.zip"
    if archive.exists() and archive.read_bytes()!=payload:
        raise ValueError("Existing local bundle differs")
    if not archive.exists():
        archive.write_bytes(payload)
    write_immutable_json(folder/"release_manifest.json",release)
    header = dict(name="run2_extrafeatures_audit_"+short+"_r1",
                  dataset="/oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1",
                  runtime=RUNTIME,release=release["content_hash"],bytes=len(payload),
                  bundle_sha256=hashlib.sha256(payload).hexdigest(),reuse_from=reuse_from)
    write_immutable_json(folder/"upload_intent.json",with_content_hash(header))
    print("Audit bundle:",folder,flush=True)
    if not upload:
        return folder
    code = inspect.getsource(_receive)+"\n_receive()\n"
    encoded = base64.b64encode(zlib.compress(code.encode())).decode()
    command = "/usr/bin/python3 -I -u -B -c "+shlex.quote(
        "import base64,zlib;exec(zlib.decompress(base64.b64decode("+repr(encoded)+")))")
    p = subprocess.Popen(["ssh","-o","ServerAliveInterval=30","-o","ServerAliveCountMax=6",
                          HOST,command],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        p.stdin.write(canonical_json_bytes(header)+b"\n")
        p.stdin.write(payload)
        p.stdin.close()
        receipt = None
        for line in p.stdout:
            text = line.decode("utf-8",errors="replace").strip()
            print(text,flush=True)
            if text.startswith("AUDIT_SUBMISSION "):
                receipt = json.loads(text.removeprefix("AUDIT_SUBMISSION "))
        status = p.wait()
        if status or receipt is None:
            raise RuntimeError("Oscar audit submission not confirmed; inspect the messages above")
        write_immutable_json(folder/"oscar_submission.json",with_content_hash(dict(
            contract="RUN2_AUDIT_OSCAR_SUBMISSION/v1",schema_version=1,
            parents=dict(release=release["content_hash"]),**receipt)))
        return receipt
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()

