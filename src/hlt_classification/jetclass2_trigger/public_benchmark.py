"""Timing only. Exercise public Direct models without producing fitted artifacts."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import socket
import tempfile
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from . import data as d, population as pop, public_data as src, public_views as views
from . import four_students as four, training as base, speed_probe as speed
from ..run3_pilot import contracts as files, sampling, objectives

BUNDLE = "8501680ca0bb83e36f8378034b15fd17bef16af1cf22ce30da7f0a38c9790200"
SOURCE = "1730e0a7161e76befdddbea19e18bae3d4cc465147621b8ea3931f3412dbeaad"
CARDS = {"1080": (4, "1080 Ti"), "2080": (4, "2080 Ti"),
         "a6000": (2, "RTX A6000"), "pro6000": (1, "RTX PRO 6000")}
STAGES = ("M0HLT", "CONCAT", "DE000")
# Class order from the pinned public development bundle. Only the draw pool
# is balanced. Validation approximates the public development proportions.
SHARDS = {"train": (4, 24), "validation": (41, 50)}
QUOTAS = {"train": [2048]*6, "validation": [2328, 123, 123, 123, 247, 128]}
WARM, TIMED = 1536, 6144
VAL_WARM = 512
VAL = sum(QUOTAS["validation"])-VAL_WARM
BANK_SIZE = 500_000
SEED = 87321


def recipe():
    r = base.recipe(False)
    aux = files.recipe("pilot")
    r.update({k: aux[k] for k in ("embedding", "embedding_weight", "logit_weight",
                                  "kd_temperature", "contrastive")})
    for key in ("batch", "microbatch", "epochs", "selection"):
        del r[key]
    r.update(public_jetclass2=True, recovery_view="direct", preset=d.PRESETS["direct"],
             objective="timing_only", quotas=QUOTAS, draws_per_epoch=TIMED)
    return r


def pick(bundle, m, role, trigger):
    """Take the same uncut jets on every node. Pair before any permutation."""
    if role not in d.ROLES:
        raise PermissionError("Development samples only")
    pieces = []
    stress = None
    for i in SHARDS[role]:
        s, row = m["shards"][i], m["files"][i]
        if s["role"] != role or s["index"] != i:
            raise ValueError("Unexpected shard")
        with np.load(views.offline_path(bundle, s), allow_pickle=False) as z:
            a = dict(z)
        if (not np.array_equal(a["entries"], src.unpack(row))
                or np.bincount(a["labels"], minlength=6).tolist() != row["counts"]
                or a["offsets"][-1] != s["particles"]):
            raise ValueError("Unregistered source rows")
        rng = np.random.default_rng([SEED, i])
        ix = np.concatenate([rng.choice(np.flatnonzero(a["labels"] == k), n, replace=False)
                             for k, n in enumerate(QUOTAS[role]) if row["counts"][k]])
        if role == "train" and i == SHARDS[role][0]:
            lengths = np.diff(a["offsets"])
            if lengths.max() != max(x["maximum"] for x in m["shards"] if x["role"] == role):
                raise ValueError("Stress shard no longer contains longest offline jet")
            # Keep this additional entry out of the timing sampler.
            stress = int(np.argmax(lengths))
            if stress in ix:
                ix[ix == stress] = np.setdiff1d(np.arange(len(lengths)), ix)[0]
            ix = np.r_[ix, stress]
        a = views.slice_rows(a, ix)
        direct = views.generate(a, trigger, s["flip"])["direct"]
        pieces.append((i, a, direct))
    ids = np.concatenate([np.column_stack((np.full_like(a["entries"], i), a["entries"]))
                          for i, a, _ in pieces])
    labels, pt = (np.concatenate([a[k] for _, a, _ in pieces]) for k in ("labels", "pt"))
    order = np.arange(len(ids))
    if stress is not None:
        stress = QUOTAS[role][0]
        order = np.delete(order, stress)
    if (np.bincount(labels[order]).tolist() != QUOTAS[role] or len(np.unique(ids, axis=0)) != len(ids)
            or not np.isfinite(pt).all()):
        raise ValueError("Invalid selected population")
    order = np.random.default_rng(SEED).permutation(order)
    if stress is not None:
        order = np.r_[order, stress]
    arrays = dict(ids=ids[order], labels=labels[order], pt=pt[order])
    for j, name in enumerate(("offline", "direct"), 1):
        lengths = np.concatenate([np.diff(p[j]["offsets"]) for p in pieces])
        off = np.cumsum(np.r_[0, lengths], dtype=np.int64)
        offsets = np.cumsum(np.r_[0, lengths[order]], dtype=np.int64)
        pos = np.repeat(off[order]-offsets[:-1], lengths[order]) + np.arange(offsets[-1])
        raw = np.concatenate([p[j]["values"].T for p in pieces])[pos]
        arrays[name+"_offsets"] = offsets
        arrays[name+"_particles"] = pop._features(raw, offsets)
    return arrays


def prepare(bundle, folder, scratch):
    m = src.registered(bundle, BUNDLE)
    trigger = d.load_recipe(folder)
    refs = {}
    def save(key, a):
        path = scratch/(key+".npy")
        np.save(path, a, allow_pickle=False)
        refs[key] = files.ref(path)
    for role in d.ROLES:
        a = pick(bundle, m, role, trigger)
        for k, v in a.items():
            save(role+"_"+k, v)
        print(role, len(a["ids"]), "jets, maximum offline and Direct lengths",
              *(int(np.diff(a[v+"_offsets"]).max()) for v in ("offline", "direct")), flush=True)
        del a
    # Separate timing fixtures, never exported as teacher predictions.
    rng = np.random.default_rng(SEED)
    for teacher in files.TEACHERS["DE000"]:
        for suffix, size in (("_h", 128), ("_z", 6)):
            save(teacher+suffix, rng.standard_normal((BANK_SIZE, size), dtype=np.float32))
    for k, ref in refs.items():
        files.verified(scratch, ref, k+".npy")
    return refs


def workload(scratch, refs, stage, device, r):
    if stage not in STAGES:
        raise ValueError("Unsupported stage")
    def get(key):
        p = scratch/(key+".npy")
        if p.is_symlink() or p.stat().st_size != refs[key]["bytes"]:
            raise ValueError("Bad temporary mapping")
        return np.load(p, mmap_mode="c", allow_pickle=False)
    samples = []
    for role in d.ROLES:
        def read(k):
            return get(role+"_"+k)
        meta = {k:read(k) for k in ("ids", "pt", "labels")}
        def sample(view):
            return pop.Sample(role, **meta, offsets=read(view+"_offsets"),
                              particles=read(view+"_particles"))
        h = sample("direct")
        samples.append(four.inputs.Concat(sample("offline"), h) if stage == "CONCAT" else h)
    train, val = samples
    banks, matching = {}, None
    if stage == "DE000":
        for name in files.TEACHERS[stage]:
            pair = [torch.from_numpy(get(name+s)) for s in ("_h", "_z")]
            banks[name] = tuple(t.to(device) if name == "OFFLINE" else four.HostRows(t, device)
                                for t in pair)
        # Anchors index the first TRAIN rows, additional keys mimic the 500k bank.
        labels = np.resize(train.labels, len(banks["OFFLINE"][0]))
        matching = objectives.OfflineMatching(SimpleNamespace(role="train", labels=labels),
                                             banks["OFFLINE"][0], r["contrastive"])
    return train, val, banks, matching


def draws(train, r):
    if train.role != "train":
        raise PermissionError("TRAIN draws only")
    n = sum(QUOTAS["train"])
    pool = SimpleNamespace(role="train", labels=train.labels[:n], ids=train.ids[:n])
    warm = sampling.order(pool, dict(r, draws_per_epoch=WARM), 1)
    timed = sampling.order(pool, r, 2)
    if len(timed) != TIMED or np.bincount(train.labels[timed]).tolist() != [TIMED//6]*6:
        raise ValueError("Invalid timing draws")
    return np.concatenate((warm, timed))


def loss(net, train, ix, device, stage, banks, matching, r, rng):
    y = torch.from_numpy(train.labels[ix]).to(device)
    output = net(train, ix, device)
    if stage == "DE000":
        return objectives.objective(stage, output, y, banks, ix, r, 1.,
                                    matching=matching, rng=rng)[0]
    return nn.functional.cross_entropy(output, y)


def local_slices(batch, micro, rank, width):
    if (width not in (1, 2, 4) or rank not in range(width)
            or (batch, micro) not in ((512,128), (256,64), (512,32))):
        raise ValueError("Unregistered batch division")
    local = batch//width
    return tuple(slice(i, i+micro) for i in range(rank*local, (rank+1)*local, micro))


@torch.no_grad()
def merge(layers, states, before, rank, width, steps):
    """Compose ordered local BatchNorm updates including the 16-group fallback."""
    value = torch.cat(states)
    if rank < width-1:
        value = (value-before) * (1-layers[0].momentum)**((width-rank-1)*steps)
    dist.all_reduce(value)
    for dest, chunk in zip(states, value.split([s.numel() for s in states])):
        dest.copy_(chunk)
    for m in layers:
        m.num_batches_tracked.add_((width-1)*steps)


def longest(train):
    lengths = sum(np.diff(s.offsets) for s in getattr(train, "views", (train,)))
    return int(np.argmax(lengths)), int(lengths.max())


def agree(net, device):
    """Verify training state on exactly the ranks in this probe allocation."""
    digest = hashlib.sha256()
    for value in net.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    local = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=device)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    if any(not torch.equal(local, other) for other in gathered):
        raise ValueError("Distributed state differs")


def measure(rank, width, device, stage, batch, micro, scratch, refs):
    r = dict(recipe(), batch=batch, microbatch=micro)
    train, val, banks, matching = workload(scratch, refs, stage, device, r)
    order = draws(train, r)
    segments = local_slices(batch, micro, rank, width)
    torch.manual_seed(SEED)
    student = four.Student(stage, r).to(device)
    net = student if width == 1 else DistributedDataParallel(
        student, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(student.parameters(), lr=r["peak_lr"], betas=tuple(r["betas"]),
                            weight_decay=r["weight_decay"], eps=r["eps"])
    layers, states = speed.buffers(student.native)
    torch.manual_seed(SEED+rank)
    rng = np.random.default_rng([SEED, rank])
    group = dist.group.WORLD
    total = torch.zeros((), device=device, dtype=torch.float64)

    def update(rows):
        opt.zero_grad(set_to_none=True)
        before = torch.cat(states) if width > 1 else None
        for j, sl in enumerate(segments):
            context = net.no_sync() if width > 1 and j+1 < len(segments) else nullcontext()
            with context:
                term = loss(net, train, rows[sl], device, stage, banks, matching, r, rng)/len(segments)
                term.backward()
            total.add_(term.detach())
        if width > 1:
            merge(layers, states, before, rank, width, len(segments))
        nn.utils.clip_grad_norm_(student.parameters(), float("inf"), error_if_nonfinite=True)
        opt.step()

    def sync():
        speed.synchronize(device, width, group)
        return perf_counter()

    def maximum(values):
        a = torch.tensor(values, dtype=torch.float64, device=device)
        if width > 1:
            dist.all_reduce(a, op=dist.ReduceOp.MAX)
        return a.tolist()

    for first in range(0, WARM, batch):
        update(order[first:first+batch])
    start = sync()
    for first in range(WARM, WARM+TIMED, batch):
        update(order[first:first+batch])
    train_s = sync()-start
    if any(int(m.num_batches_tracked) != (WARM+TIMED)//micro for m in layers):
        raise ValueError("BatchNorm update count differs")
    if not torch.isfinite(total):
        raise ValueError("Nonfinite timed loss")
    if width > 1:
        agree(student, device)
    speed.score(student.native, val, 0, VAL_WARM//speed.MICRO, device, rank, width, group)
    start = sync()
    speed.score(student.native, val, VAL_WARM, VAL//speed.MICRO, device, rank, width, group)
    val_s = sync()-start
    t, v, peak, alloc = maximum([train_s, val_s, torch.cuda.max_memory_reserved(device),
                                  torch.cuda.max_memory_allocated(device)])
    if not (0 < t < 1800 and 0 < v < 1800):
        raise ValueError("Invalid timers")
    # Test one longest TRAIN jet in each local group, after timing. Use the
    # unwrapped network so memory pressure cannot strand a peer in backward.
    student.train()
    idx, length = longest(train)
    rows = order[:micro].copy()
    rows[0] = idx
    opt.zero_grad(set_to_none=True)
    failed = False
    try:
        term = loss(student, train, rows, device, stage, banks, matching, r, rng)
        term.backward()
        nn.utils.clip_grad_norm_(student.parameters(), float("inf"), error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        failed = True
    opt.zero_grad(set_to_none=True)
    if failed:
        torch.cuda.empty_cache()
    oom, stress = maximum([failed, torch.cuda.max_memory_reserved(device)])
    return dict(train_rate=TIMED/t, validation_rate=VAL/v, train_seconds=t, val_seconds=v,
                epoch_minutes=(500000*t/TIMED+200000*v/VAL)/60,
                peak_bytes=int(peak), allocated_bytes=int(alloc), stress_bytes=int(stress),
                longest=length, status="stress_oom" if oom else "ok",
                order=hashlib.sha256(train.ids[order].tobytes()).hexdigest())


def worker(rank, spec, scratch, case, stage, batch, micro):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    width, model = CARDS[spec["card"]]
    name = torch.cuda.get_device_name(device)
    if torch.cuda.device_count() != width or model not in name:
        raise RuntimeError("Unexpected device allocation "+name)
    if width > 1:
        dist.init_process_group("nccl", init_method=(case/"comm").as_uri(),
                                rank=rank, world_size=width, timeout=timedelta(minutes=3))
    try:
        row = measure(rank, width, device, stage, batch, micro, scratch, spec["refs"])
    except torch.cuda.OutOfMemoryError:
        (case/f"oom_{rank}").touch(exist_ok=False)
        raise
    if width > 1:
        dist.destroy_process_group()
    if rank == 0:
        d.write_immutable_json(case/"timed.json", d.record("PUBLIC_SPEED_TIMING",
                               dict(spec=spec["content_hash"]), **row))


def trial(spec, scratch, root, stage, batch, micro):
    case = scratch/f"{stage}_{batch}_{micro}"
    case.mkdir()
    width = CARDS[spec["card"]][0]
    parents = dict(spec=spec["content_hash"])
    print("Starting", stage, "batch", batch, "local group", micro, flush=True)
    try:
        torch.multiprocessing.spawn(worker, (spec, scratch, case, stage, batch, micro),
                                    nprocs=width, join=True)
    except torch.multiprocessing.ProcessRaisedException:
        if not any(case.glob("oom_*")):
            raise
        data = dict(status="oom")
    else:
        data = d.read(case/"timed.json", d.PREFIX+"PUBLIC_SPEED_TIMING/v1")
        if data["parents"] != parents:
            raise ValueError("Wrong timing result")
        data = {k:v for k,v in data.items() if k not in
                ("contract", "parents", "schema_version", "content_hash", "final_test_accessed")}
    row = d.record("PUBLIC_SPEED_TRIAL", parents, stage=stage, batch=batch, micro=micro, **data)
    d.write_immutable_json(root/(case.name+".json"), row)
    print(format_row(row), flush=True)
    return row


def format_row(row):
    text = "{stage:6} {batch:4} {micro:4} {status:11}".format(**row)
    if row["status"] == "oom":
        return text
    return text + (" {train_rate:8.1f} {validation_rate:8.1f} {epoch_minutes:9.2f}".format(**row)
                   + f" {row['peak_bytes']/2**30:7.2f} {row['stress_bytes']/2**30:7.2f}")


def run(project, bundle, root, card, release):
    job = os.environ["SLURM_JOB_ID"]
    width, model = CARDS[card]
    if (not job.isdigit() or (root/"job").read_text().strip() != job
            or (root.parent/"intent").read_text().strip() != release
            or root.name != card or d.sha256_file(project/"SHA256SUMS") != release
            or os.environ.get("NCCL_P2P_DISABLE") != "1"):
        raise ValueError("Unbound allocation or source")
    if torch.cuda.device_count() != width:
        raise RuntimeError("Unexpected GPU count")
    devices = []
    for i in range(width):
        p = torch.cuda.get_device_properties(i)
        if model not in p.name:
            raise RuntimeError("Unexpected device "+p.name)
        devices.append(dict(name=p.name, memory=p.total_memory, capability=[p.major,p.minor]))
    print("Timing only", devices, flush=True)
    # Detect unsupported architectures before spending time on input preparation.
    if torch.ones(8, device="cuda").sum().item() != 8:
        raise RuntimeError("CUDA smoke failed")
    torch.cuda.empty_cache()
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="jc2_bench_") as temp:
        scratch = Path(temp).resolve()
        refs = prepare(bundle, project/"recipe", scratch)
        spec = d.record("PUBLIC_SPEED_SPEC", dict(source=release, public_source=SOURCE, bundle=BUNDLE),
                        scope="timing_only", synthetic_teacher_rows=BANK_SIZE, job=job, card=card,
                        host=socket.gethostname(), devices=devices, refs=refs, environment=base._runtime(),
                        warmup=WARM, timed=TIMED, validation=VAL, validation_group=speed.MICRO,
                        recipe=recipe(), cases=[[512,128],[256,64]], fallback=[512,32])
        d.write_immutable_json(root/"spec.json", spec)
        rows = []
        for stage in STAGES:
            for batch, micro in spec["cases"]:
                rows.append(trial(spec, scratch, root, stage, batch, micro))
            first = rows[-2]
            if first["status"] != "ok" or first["stress_bytes"] >= .9*min(p["memory"] for p in devices):
                rows.append(trial(spec, scratch, root, stage, *spec["fallback"]))
    if len({r["order"] for r in rows if "order" in r}) > 1:
        raise ValueError("Unpaired training workloads")
    report = d.record("PUBLIC_SPEED_REPORT", dict(spec=spec["content_hash"],
                      **{str(i):r["content_hash"] for i,r in enumerate(rows)}),
                      measurements=rows, job=job, card=card, elapsed=perf_counter()-start)
    d.write_immutable_json(root/"report.json", report)
    lines = [f"{width} x {devices[0]['name']} | Public Direct FP32 | synthetic DE000 targets",
             "Stage     B   BN Status       train/s     val/s min/epoch    peak  stress (GiB)",
             *map(format_row, rows),
             "500k train + 200k validation estimate excludes setup, metrics, exports and checkpoints.",
             "Stress uses the longest sampled TRAIN jet. No final test, fits or saved predictions."]
    text = "\n".join(lines)+"\n"
    d.atomic_publish_bytes(root/"results.txt", text.encode())
    print(text, flush=True)
