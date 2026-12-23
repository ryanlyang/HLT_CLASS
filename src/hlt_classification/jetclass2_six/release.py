"""Package the six-strategy workers against the exact public benchmark inputs."""
from __future__ import annotations

import base64
import inspect
import io
from pathlib import Path
import shlex
import subprocess
import zipfile
import zlib
from . import contracts as c, design as cfg

ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/"artifacts/jc2_six_v1"


def build(*, scaled=False, ipsafe=False):
    cfg.require(not (scaled and ipsafe),"Conflicting study layouts")
    folder=ROOT/"artifacts/jc2_soft3" if scaled else ART
    parent=ROOT/"artifacts/jc2_gpu_comparison"/f"source_{cfg.BASELINE[:16]}.zip"
    files={}
    with zipfile.ZipFile(parent) as archive:
        sums=archive.read("SHA256SUMS")
        cfg.require(c.digest(sums)==cfg.BASELINE,"Wrong benchmark parent")
        for line in sums.decode().splitlines():
            key,name=line.split("  ")
            if name.startswith(("src/","recipe/")) or name=="sbatch/run3_hydra_environment.sh":
                files[name]=archive.read(name)
                cfg.require(c.digest(files[name])==key,"Dependency differs "+name)
    if ipsafe:
        recipe=(ROOT/"new_loukas_files/make_trigger_view(1).py").read_bytes()
        cfg.require(c.digest(recipe)==cfg.IP_SCRIPT,"Wrong IPSafe revision")
        files["recipe/make_trigger_view.py"]=recipe
    scripts=("scripts/jetclass2_six_worker.py","scripts/queue_jetclass2_six.py","sbatch/jetclass2_six.sh")
    for p in [*(ROOT/n for n in scripts),*sorted(Path(__file__).parent.glob("*.py"))]:
        files[p.relative_to(ROOT).as_posix()]=p.read_bytes().replace(b"\r\n",b"\n")
    c.read_record(folder/"membership.json","MEMBERSHIP",cfg.SCALE_MEMBERSHIP if scaled else cfg.MEMBERSHIP)
    files["membership.json"]=(folder/"membership.json").read_bytes()
    sums="".join(c.digest(files[n])+"  "+n+"\n" for n in sorted(files)).encode()
    key=c.digest(sums)
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w") as archive:
        for name,payload in sorted(dict(files,SHA256SUMS=sums).items()):
            archive.writestr(zipfile.ZipInfo(name),payload,compress_type=zipfile.ZIP_DEFLATED)
    if ipsafe:
        folder=ROOT/"artifacts/jc2_ipsafe"
    path=folder/f"source_{key[:16]}.zip"
    if not path.exists():
        c.atomic(path,data.getvalue())
    cfg.require(path.read_bytes()==data.getvalue(),"Conflicting archive")
    return path,key


def receive(base,key,size,digest,action,approval=None,scaled=False,ipsafe=False,retry=False,directw=False):
    import hashlib
    import io
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import zipfile
    os.umask(0o077)
    if sum((scaled,ipsafe,directw))>1 or (retry and not scaled):
        raise ValueError("Ambiguous release")
    allowed=("qualify","watch","submit") if scaled or ipsafe or directw else ("qualify","watch","switch")
    if action not in allowed or (action in ("switch","submit") and approval is None):
        raise ValueError("Unsupported or unauthorized launch")
    print("Hydra connection established. Receiving qualification release.",flush=True)
    payload=sys.stdin.buffer.read(size)
    if hashlib.sha256(payload).hexdigest()!=digest or sys.stdin.buffer.read(1):
        raise ValueError("Transfer differs")
    target=Path(base)/("source_"+key[:16])
    if target.resolve()!=target:
        raise ValueError("Unexpected destination")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if hashlib.sha256(z.read("SHA256SUMS")).hexdigest()!=key:
            raise ValueError("Wrong source")
        if not target.exists():
            tmp=Path(tempfile.mkdtemp(dir=base))
            for name in z.namelist():
                if (tmp/name).resolve()!=tmp/name or tmp not in (tmp/name).parents:
                    raise ValueError("Bad archive entry")
                z.extract(name,tmp)
            tmp.rename(target)
        for name in z.namelist():
            if (target/name).resolve()!=target/name or (target/name).read_bytes()!=z.read(name):
                raise ValueError("Unverified source "+name)
    print("Verified six-strategy source",key,flush=True)
    cli=["/usr/bin/python3","-I","-B","-u",str(target/"scripts/queue_jetclass2_six.py")]
    layout="soft3retry" if retry else "ipsafe" if ipsafe else "soft3" if scaled else None
    if directw:
        layout="directw"
    if approval is None:
        subprocess.run(cli+[action,key]+(["--layout",layout] if layout else []),cwd=target,check=True)
        return
    import time
    commit,token=approval
    if directw:
        if action not in ("submit","qualify") or token!="AUTHORIZE_PUBLIC_JC2_DIRECTW_RETRY_V6":
            raise ValueError("Unexpected DirectW launch")
    elif retry:
        if action not in ("submit","qualify") or token!="AUTHORIZE_PUBLIC_JC2_SOFTW_RETRY_V5":
            raise ValueError("Unexpected SoftW repair launch")
    elif ipsafe:
        if action not in ("submit","qualify") or token!="AUTHORIZE_PUBLIC_JC2_IPSAFE_LADDERS_V4":
            raise ValueError("Unexpected IPSafe launch")
    elif scaled:
        if action not in ("submit","qualify") or token!="AUTHORIZE_PUBLIC_JC2_SOFTW_3M_V3":
            raise ValueError("Unexpected SoftW launch")
    elif action not in ("qualify","switch") or token!="AUTHORIZE_PUBLIC_JC2_WEAKER_FOUR_V2":
        raise ValueError("Unexpected operation")
    out=Path(base)/"runs"/("six_"+key[:16]+"_r1")
    options=["--layout",layout or "weaker","--pushed-commit",commit,"--authorize",token]
    if action=="submit":
        subprocess.run(cli+[action,key]+options,cwd=target,check=True)
        return
    if os.path.lexists(out):
        raise FileExistsError("Inspect existing campaign "+str(out))
    log=target.parent/"runs"/(out.name+".launch.log")
    # Detach the two steps together. Only a successful qualification can trigger submission.
    runner=("import json,subprocess,sys; a,b=json.loads(sys.argv[1]); "
            "subprocess.run(a,check=True); subprocess.run(b,check=True)")
    import json
    steps=[cli+[action,key]+options,cli+["submit",key]+options]
    with log.open("xb") as f:
        proc=subprocess.Popen(["/usr/bin/python3","-I","-B","-u","-c",runner,json.dumps(steps)],
                              cwd=target,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                              start_new_session=True)
    print("Detached campaign controller",proc.pid,log,flush=True)
    with log.open() as f:
        while proc.poll() is None:
            print(f.read(),end="",flush=True)
            time.sleep(2)
        print(f.read(),end="",flush=True)
    if proc.returncode:
        raise RuntimeError("Check the saved log and job receipts before retrying")


def stage(action):
    cfg.require(action in ("local","qualify","watch"),"Unsupported upload")
    path,key=build()
    print("Release",key,"archive",path,flush=True)
    if action=="local":
        return
    transfer(path,key,action)


def transfer(path,key,action,approval=None,*,scaled=False,ipsafe=False,retry=False,directw=False):
    data=path.read_bytes()
    args=(cfg.BASE,key,len(data),c.digest(data),action,approval,scaled,ipsafe,retry,directw)
    script=inspect.getsource(receive)+"\nreceive(*"+repr(args)+")\n"
    blob=base64.b64encode(zlib.compress(script.encode())).decode()
    remote=shlex.join(["/usr/bin/python3","-I","-u","-B","-c",
                       f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{blob}')))"])
    ssh=["ssh","-T","-o","StrictHostKeyChecking=yes","-o","ServerAliveInterval=30",
         "-o","IdentitiesOnly=yes","-o","ConnectTimeout=25","-i",str(Path.home()/".ssh/id_rsa_brown_cs"),
         "rlyang@ssh.cs.brown.edu",remote]
    result=subprocess.run(ssh,input=data)
    if result.returncode:
        raise RuntimeError("Hydra exit "+str(result.returncode)+". Check receipts before retrying.")
