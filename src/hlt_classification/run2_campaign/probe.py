"""Fetch authenticated role metadata and check local real TRAIN jets without updates."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import zlib

from . import contracts as c, data, ema

PROJECT=Path(__file__).resolve().parents[3]
LOCAL_DATA=PROJECT/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1"
WORK=PROJECT/"artifacts/run2_campaign_real_probe"


def _source():
    files=list(Path(__file__).parent.glob("*.py"))
    for folder in ("run2_inputs","run3_pilot","scouting","models"):
        files.extend((PROJECT/"src/hlt_classification"/folder).glob("*.py"))
    return {p.relative_to(PROJECT).as_posix():c.sha256_file(p) for p in sorted(files)}


def _send():
    import hashlib,json,re,sys
    from pathlib import Path
    root=Path('/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1')
    expected='1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19'
    hashes=json.loads(sys.stdin.buffer.readline(4096))
    if len(hashes)!=2 or any(not re.fullmatch('[0-9a-f]{64}',x) for x in hashes):
        raise ValueError('Expected exactly two development payload identities')
    manifest=(root/'membership_manifest.json').read_bytes()
    obj=json.loads(manifest)
    body={k:v for k,v in obj.items() if k!='content_hash'}
    actual=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()
    if obj['content_hash']!=expected or actual!=expected:
        raise ValueError('Frozen manifest differs')
    blobs={'membership_manifest.json':manifest}
    selected=[r for r in obj['files'] if r['sha256'] in hashes]
    if len(selected)!=2:
        raise ValueError('Development ROOTs are not members of this frozen source')
    for row in selected:
        ref=row['membership'];p=root/ref['path']
        if p.resolve()!=p or p.is_symlink():
            raise ValueError('Redirected membership metadata')
        b=p.read_bytes()
        if len(b)!=ref['bytes'] or hashlib.sha256(b).hexdigest()!=ref['sha256']:
            raise ValueError('Membership payload differs')
        blobs[ref['path']]=b
    header=[dict(path=k,bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in blobs.items()]
    sys.stdout.buffer.write(json.dumps(header,separators=(',',':')).encode()+b'\n')
    for b in blobs.values():
        sys.stdout.buffer.write(b)
    sys.stdout.buffer.flush()


def fetch():
    transfer=c.load_json(LOCAL_DATA/"transfer.json")
    c.validate_content_hash(transfer,expected_contract="LUKA_RUN2_EXTRA_FEATURES_DEV_TRANSFER/v1")
    hashes=[r["sha256"] for r in transfer["files"]]
    code=inspect.getsource(_send)+"\n_send()\n"
    encoded=base64.b64encode(zlib.compress(code.encode())).decode()
    command="/usr/bin/python3 -I -u -B -c "+shlex.quote(
        "import base64,zlib;exec(zlib.decompress(base64.b64decode("+repr(encoded)+")))")
    p=subprocess.Popen(["ssh","-o","ServerAliveInterval=30","rlyang@ssh.ccv.brown.edu",command],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        p.stdin.write(json.dumps(hashes).encode()+b"\n");p.stdin.close()
        header=p.stdout.readline(1024**2)
        if not header:
            raise RuntimeError("Oscar sign-in or metadata transfer did not complete")
        refs=json.loads(header)
        if len(refs)!=3 or sum(r["bytes"] for r in refs)>32*1024**2:
            raise ValueError("Unexpected probe metadata inventory")
        for ref in refs:
            target=data.frozen.checked_path(WORK,ref["path"])
            remaining=ref["bytes"];blocks=[]
            while remaining:
                b=p.stdout.read(min(remaining,1024**2))
                if not b:
                    raise EOFError("Short membership metadata transfer")
                blocks.append(b);remaining-=len(b)
            b=b"".join(blocks)
            if hashlib.sha256(b).hexdigest()!=ref["sha256"]:
                raise ValueError("Probe metadata checksum differs")
            c.atomic_publish_bytes(target,b)
        if p.stdout.read(1) or p.wait():
            raise RuntimeError("Membership metadata transfer did not close cleanly")
        m=data.foundation(WORK)
        selected=[r for r in m["files"] if r["sha256"] in hashes]
        for ref in selected:
            data.membership_arrays(WORK,ref)
        print("FROZEN PROBE METADATA VERIFIED",WORK,flush=True)
        print("Read-only Oscar metadata transfer; no particles, inference or jobs on Oscar.",flush=True)
    finally:
        if p.poll() is None:
            p.terminate();p.wait()


def run(device="cuda"):
    import awkward as ak
    import numpy as np
    import torch
    import uproot
    import sys
    import weaver.nn.model.ParticleTransformer as weaver_part
    from . import views
    from ..run3_pilot.model import PilotFit
    from ..run2_inputs import membership as membership
    from time import monotonic
    start=monotonic()
    source=_source()
    environment=dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__),
                     weaver_file=str(Path(weaver_part.__file__).resolve()),
                     weaver_sha256=c.sha256_file(weaver_part.__file__))
    m=data.foundation(WORK)
    transfer=c.load_json(LOCAL_DATA/"transfer.json")
    refs={r["sha256"]:r for r in transfer["files"]}
    selected=[];ids=[];ys=[]
    for ref in m["files"]:
        if ref["sha256"] not in refs:
            continue
        p=LOCAL_DATA/"raw"/ref["path"]
        if p.stat().st_size!=ref["bytes"] or c.sha256_file(p)!=ref["sha256"]:
            raise ValueError("Local source differs from frozen Oscar payload")
        a=data.membership_arrays(WORK,ref)
        ix=[]
        for label in range(6):
            eligible=np.flatnonzero((a["roles"]==0)&(a["labels"]==label))
            if len(eligible):
                ix.extend(eligible[:2].tolist())
        ix=np.array(sorted(ix),np.int64)
        if not len(ix):continue
        if not np.all(a["roles"][ix]==membership.ROLES.index("train")):
            raise PermissionError("Real mechanics are TRAIN-only")
        with uproot.open(p,num_workers=1) as f:
            tree=f[ref["tree"]]
            packets=[]
            # Tiny contiguous runs avoid materializing any other logical row locally.
            for entry in ix:
                packets.append(tree.arrays(entry_start=int(entry),entry_stop=int(entry)+1,library="ak",how=dict))
            arrays={k:ak.concatenate([v[k] for v in packets]) for k in packets[0]}
        selected.append(arrays);ids.extend(data.identity_keys(ref["sha256"],ix));ys.extend(a["labels"][ix])
    if not selected:
        raise ValueError("No authenticated real TRAIN probe rows")
    a={k:ak.concatenate([p[k] for p in selected]) for k in selected[0]}
    groups,diagnostics=views.build(a,[x.decode() for x in ids])
    dev=torch.device(device)
    if dev.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    outcomes={}
    for stage in c.STAGES:
        view=c.VIEWS[stage];native=groups[view]
        packed=data.pack_groups(native)
        for i,(width,_) in enumerate(c.LAYOUTS[view]):
            packed[f"values{i}"]=np.r_[packed[f"values{i}"],np.zeros((1,width+4),np.float32)]
        pop=data.Population("train",view,np.array(ids,"S64"),np.array(ys,np.int64),packed)
        torch.manual_seed(12345)
        fit=PilotFit(stage).to(dev)
        fit.eval()
        direct=[tuple(torch.from_numpy(v).to(dev) for v in (g.features,g.vectors,g.mask)) for g in native]
        with torch.no_grad():
            reference=fit.native(*direct)
            replay=fit.native(*pop.batch(slice(None),dev))
        if not torch.equal(reference,replay):
            raise ValueError("Packed/direct native replay differs: "+stage)
        # Copy/update/restart mechanics only: this probe performs no optimizer
        # updates and cannot qualify an EMA training run or measure its quality.
        cpu_rng=torch.get_rng_state().clone()
        cuda_rng=torch.cuda.get_rng_state(dev).clone() if dev.type=="cuda" else None
        average=ema.Average(fit.native)
        average.update(fit.native);average.update(fit.native)
        with torch.no_grad():
            ema_replay=average.model(*pop.batch(slice(None),dev))
        shadow=average.state()
        restored=ema.Average(fit.native);restored.restore(shadow,2)
        with torch.no_grad():
            ema_restored=restored.model(*pop.batch(slice(None),dev))
        if (not torch.equal(replay,ema_replay) or not torch.equal(ema_replay,ema_restored)
                or not torch.equal(cpu_rng,torch.get_rng_state())
                or cuda_rng is not None and not torch.equal(cuda_rng,torch.cuda.get_rng_state(dev))):
            raise ValueError("EMA copy/restart/RNG mechanics differ: "+stage)
        del average,restored,shadow,ema_replay,ema_restored
        fit.train();fit.zero_grad(set_to_none=True)
        output=fit(*pop.batch(slice(None),dev))
        loss=torch.nn.functional.cross_entropy(output[0].float(),torch.as_tensor(ys,device=dev).long())
        for pred in (*output[2].values(),*output[3].values()):
            loss=loss+pred.float().square().mean()
        if output[4] is not None:loss=loss+output[4].float().square().mean()
        loss.backward()
        trainable=[p.grad for p in fit.parameters() if p.requires_grad]
        if any(g is None or not torch.isfinite(g).all() for g in trainable):
            raise ValueError("Missing/nonfinite native or auxiliary gradient: "+stage)
        outcomes[stage]=dict(rows=len(ids),native_packed_replay_exact=True,all_gradients_finite=True,
                             ema_native_copy_replay_exact=True,ema_restore_exact=True,ema_rng_preserved=True)
        del fit,output,reference,replay
        if dev.type=="cuda":torch.cuda.empty_cache()
    if source!=_source():
        raise ValueError("Runtime source changed during real mechanics")
    result=c.record("LOCAL_REAL_MECHANICS",
                     dict(membership=c.MEMBERSHIP),source=source,environment=environment,device=str(dev),
                     gpu=torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
                     identities=[x.decode() for x in ids],stages=outcomes,diagnostics=diagnostics,
                     role="train",optimizer_updates=0,final_test_accessed=False,seconds=monotonic()-start,
                     oscar_qualification=False)
    key=c.canonical_sha256(dict(source=source,environment=environment,device=str(dev)))
    path=WORK/("mechanics_"+key[:12]+"_"+dev.type+".json")
    if path.exists():
        previous=c.read(path,"LOCAL_REAL_MECHANICS")
        omit=("seconds","content_hash")
        if {k:v for k,v in result.items() if k not in omit}!={k:v for k,v in previous.items() if k not in omit}:
            raise ValueError("Real mechanics changed under identical source")
        return previous
    c.write_immutable_json(path,result)
    return result
