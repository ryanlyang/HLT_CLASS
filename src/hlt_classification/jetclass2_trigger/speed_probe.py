"""One-node timing of the unchanged Matched microbatch workload."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import random
import socket
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from ..run3_pilot import contracts as files, sampling
from . import data as d, population as pop, training as base

ORDER = ((1, 2, 4), (2, 4, 1), (4, 1, 2))
TRAIN = 48
VAL = 192
WARM = 8
MICRO = 32
BATCH = 128
WIDTHS = ORDER[0]
PHASE1 = "d955b7ef6e0c8110de3171083d6c106f79dc290690675e93cafce6e8c2db24a9"


def indices(sample, recipe):
    if sample.role == "train":
        draws = sampling.order(sample, recipe, 1)
        return draws[:len(ORDER)*(TRAIN+WARM)*BATCH]
    if sample.role != "validation":
        raise PermissionError("The timing probe uses only TRAIN and validation")
    rng = np.random.default_rng([recipe["seed"], 501])
    blocks = rng.choice(len(sample.ids)//MICRO, len(ORDER)*(VAL+WARM), replace=False)
    return (blocks[:, None]*MICRO + np.arange(MICRO)).ravel()


def compact(sample, ix):
    """Keep selected draws, including repetitions, in their exact processing order."""
    if sample.role not in d.ROLES:
        raise PermissionError("Unexpected population")
    lengths = sample.offsets[ix+1] - sample.offsets[ix]
    offsets = np.cumsum(np.r_[0, lengths], dtype=np.int64)
    pos = np.repeat(sample.offsets[ix]-offsets[:-1], lengths) + np.arange(offsets[-1])
    return dict(ids=sample.ids[ix], labels=sample.labels[ix], pt=sample.pt[ix],
                offsets=offsets, particles=sample.particles[pos])


def prepare(bundle, scratch, r):
    if (r != base.recipe(False) or r["batch"] != BATCH or r["microbatch"] != MICRO
            or r["pt_sampling"] is not None):
        raise ValueError("Unrecognized baseline recipe")
    refs = {}
    for role in d.ROLES:
        print("Checking Matched", role, flush=True)
        sample = pop.load(bundle, role, "matched")
        if np.bincount(sample.labels).tolist() != r["quotas"][role]:
            raise ValueError("Unexpected pilot rows")
        ix = indices(sample, r)
        a = compact(sample, ix)
        refs[role] = dict(payload=files.save_arrays(scratch/(role+".npz"), a),
                          order=hashlib.sha256(a["ids"].tobytes()).hexdigest(),
                          n=len(ix), unique=len(np.unique(ix)))
        print(role, len(ix), "draws for three rounds", flush=True)
        del a, sample
    return refs


def read_sample(scratch, role, meta):
    if role not in d.ROLES:
        raise PermissionError("Unexpected probe role")
    path = files.verified(scratch, meta["payload"], role+".npz")
    with np.load(path, allow_pickle=False) as z:
        return pop.Sample(role=role, **dict(z))


def shard(start, rank, width):
    if width not in WIDTHS or not 0 <= rank < width:
        raise ValueError("Bad device split")
    first = start + rank*(BATCH//width)
    return range(first, first+BATCH//width, MICRO)


def buffers(net):
    """Collect fixed-momentum running statistics in a stable order."""
    layers = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not layers or any(not m.track_running_stats or m.momentum != layers[0].momentum
                         or m.momentum is None for m in layers):
        raise ValueError("Expected tracked BatchNorm layers with the same fixed momentum")
    return layers, [v for m in layers for v in (m.running_mean, m.running_var)]


def contribution(before, local, momentum, width, rank):
    # Each rank has applied k = 4/width consecutive exponential updates to the
    # same starting state. Compose those affine maps in original group order.
    if rank == width-1:
        return local
    exponent = (width-1-rank)*(BATCH//MICRO//width)
    return (local-before) * ((1.-momentum)**exponent)


@torch.no_grad()
def merge_stats(layers, states, before, rank, width, group):
    value = contribution(before, torch.cat(states), layers[0].momentum, width, rank)
    dist.all_reduce(value, group=group)
    for dest, chunk in zip(states, value.split([s.numel() for s in states])):
        dest.copy_(chunk)
    for m in layers:
        m.num_batches_tracked.add_(BATCH//MICRO - BATCH//MICRO//width)


def update(model, opt, bn, sample, start, device, rank, width, group):
    opt.zero_grad(set_to_none=True)
    if width > 1:
        before = torch.cat(bn[1])
    steps = shard(start, rank, width)
    total = torch.zeros((), device=device, dtype=torch.float64)
    y = torch.from_numpy(sample.labels[steps.start:steps.stop]).to(device)
    for j, lo in enumerate(steps):
        ctx = model.no_sync() if width > 1 and j+1 < len(steps) else nullcontext()
        with ctx:
            z = base.logits(model, sample, np.arange(lo, lo+MICRO), device)
            loss = F.cross_entropy(z, y[j*MICRO:(j+1)*MICRO], reduction="sum") * (width/BATCH)
            loss.backward()
        total += loss.detach().double()
    if width > 1:
        merge_stats(*bn, before, rank, width, group)
    nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    return total


@torch.no_grad()
def score(net, sample, start, blocks, device, rank, width, group):
    if blocks % width or sample.role != "validation":
        raise ValueError("Invalid validation workload")
    net.eval()
    out = np.empty((blocks//width, MICRO, 6), np.float32)
    for j, block in enumerate(range(rank, blocks, width)):
        lo = start + block*MICRO
        out[j] = base.logits(net, sample, np.arange(lo, lo+MICRO), device).cpu().numpy()
    if width > 1:
        part = torch.from_numpy(out).to(device)
        pieces = [torch.empty_like(part) for _ in range(width)]
        dist.all_gather(pieces, part, group=group)
        out = torch.stack(pieces, dim=1).cpu().numpy()
    if out.size != blocks*MICRO*6 or not np.isfinite(out).all():
        raise ValueError("Bad validation output")


def synchronize(device, width, group):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if width > 1:
        dist.barrier(group=group, device_ids=[device.index])


def trial(samples, r, turn, width, rank, device, group=None):
    seed = r["seed"] + turn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    net = base.load_weaver_particle_transformer_class()(**r["config"]).to(device)
    bn = buffers(net)
    model = net if width == 1 else DistributedDataParallel(
        net, device_ids=[device.index], process_group=group, broadcast_buffers=False,
        gradient_as_bucket_view=True)
    torch.manual_seed(seed + rank)
    opt = torch.optim.AdamW(net.parameters(), lr=r["peak_lr"], betas=tuple(r["betas"]),
                            weight_decay=r["weight_decay"], eps=r["eps"])
    steps = r["draws_per_epoch"]//BATCH
    train, val = samples
    ti, vi = turn*(TRAIN+WARM)*BATCH, turn*(VAL+WARM)*MICRO
    total = torch.zeros((), dtype=torch.float64, device=device)
    for j in range(WARM+TRAIN):
        if j == WARM:
            synchronize(device, width, group)
            start = perf_counter()
        opt.param_groups[0]["lr"] = base.lr(r, j+1, steps)
        total += update(model, opt, bn, train, ti+BATCH*j, device, rank, width, group)
    synchronize(device, width, group)
    train_s = perf_counter()-start
    if not torch.isfinite(total) or any(int(m.num_batches_tracked) != (WARM+TRAIN)*4 for m in bn[0]):
        raise ValueError("Nonfinite training loss or incorrect BatchNorm count")
    score(net, val, vi, WARM, device, rank, width, group)
    synchronize(device, width, group)
    start = perf_counter()
    score(net, val, vi+WARM*MICRO, VAL, device, rank, width, group)
    synchronize(device, width, group)
    val_s = perf_counter()-start
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    timing = torch.tensor([train_s, val_s, peak, allocated], device=device, dtype=torch.float64)
    if width > 1:
        dist.all_reduce(timing, op=dist.ReduceOp.MAX, group=group)
    train_s, val_s, peak, allocated = timing.tolist()
    if not 0 < train_s < 1800 or not 0 < val_s < 1800:
        raise ValueError("Invalid wall time")
    return dict(round=turn+1, gpus=width, train_seconds=train_s, validation_seconds=val_s,
                train_rate=TRAIN*BATCH/train_s, val_rate=VAL*MICRO/val_s,
                reserved_bytes=int(peak), allocated_bytes=int(allocated))


def _worker(rank, sync, scratch, spec, root):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    name = torch.cuda.get_device_name(device)
    if torch.cuda.device_count() != 4 or not name.endswith("2080 Ti"):
        raise ValueError(f"Expected four 2080 Ti cards, got {torch.cuda.device_count()} and {name}")
    print("Device", rank, name, flush=True)
    data = [read_sample(scratch, role, spec["selection"][role]) for role in d.ROLES]
    deadline = timedelta(minutes=4)
    dist.init_process_group("nccl", init_method=(scratch/"comm").as_uri(), rank=rank,
                            world_size=4, timeout=deadline)
    pair = dist.new_group([0, 1], timeout=deadline)
    try:
        for turn, widths in enumerate(ORDER):
            for width in widths:
                sync.wait(timeout=300)
                if rank < width:
                    group = pair if width == 2 else dist.group.WORLD
                    row = trial(data, spec["recipe"], turn, width, rank, device, group)
                    if rank == 0:
                        obj = d.record("SPEED_TRIAL", {"spec": spec["content_hash"]}, **row)
                        d.write_immutable_json(root/f"round_{turn+1}_{width}.json", obj)
                        print(f"Round {turn+1} {width} GPU | {row['train_rate']:.1f} train jets/s | "
                              f"{row['val_rate']:.1f} validation jets/s", flush=True)
                # Idle ranks sleep on a host barrier, never on a spinning GPU collective.
                sync.wait(timeout=300)
    finally:
        if rank < 2:
            dist.destroy_process_group(pair)
        dist.destroy_process_group()


def summarize(rows, r):
    if (len(rows) != 9 or {(v["round"], v["gpus"]) for v in rows} !=
            {(i, w) for i in (1, 2, 3) for w in WIDTHS}):
        raise ValueError("Expected three rounds per width")
    summary = []
    for width in WIDTHS:
        group = [a for a in rows if a["gpus"] == width]
        tr = median(a["train_rate"] for a in group)
        va = median(a["val_rate"] for a in group)
        mins = (r["draws_per_epoch"]/tr + sum(r["quotas"]["validation"])/va)/60
        hours = r["epochs"]*mins/60
        speed = summary[0]["hours"]/hours if summary else 1.
        summary.append(dict(gpus=width, train_rate=tr, val_rate=va, minutes=mins, hours=hours,
                            speedup=speed, efficiency=speed/width, gpu_hours=width*hours,
                            peak_gib=max(a["reserved_bytes"] for a in group)/2**30))
    return summary


def run(bundle, parent, root, release):
    job = os.environ["SLURM_JOB_ID"]
    if (not job.isdigit() or os.environ["SLURM_JOB_NODELIST"] == "gpu1904"
            or os.environ.get("NCCL_P2P_DISABLE") != "1"
            or d.sha256_file(Path(__file__).resolve().parents[3]/"SHA256SUMS") != release):
        raise ValueError("Invalid allocation or release")
    old = base.specification(False)
    if d.read(parent/"pilot/spec.json", d.PREFIX+"SPEC/v1") != old:
        raise ValueError("Phase 1 spec differs")
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="jc2_matched_") as path:
        scratch = Path(path).resolve()
        refs = prepare(bundle, scratch, old["recipe"])
        spec = d.record("SPEED_SPEC", dict(source=release, phase1=PHASE1, baseline=old["content_hash"],
                        bundle=pop.BUNDLE), recipe=old["recipe"], selection=refs, job=job,
                        host=socket.gethostname(), profile="matched_ce_fp32_ddp_local_bn32",
                        rounds=[list(w) for w in ORDER], warmup=WARM, train=TRAIN, validation=VAL,
                        platform=old["environment"], scope="timing_only")
        d.write_immutable_json(root/"speed_spec.json", spec)
        sync = torch.multiprocessing.get_context("spawn").Barrier(4)
        torch.multiprocessing.spawn(_worker, (sync, scratch, spec, root), nprocs=4, join=True)
    trials, parents = [], dict(spec=spec["content_hash"])
    for turn, widths in enumerate(ORDER, 1):
        for width in widths:
            key = f"round_{turn}_{width}"
            row = d.read(root/(key+".json"), d.PREFIX+"SPEED_TRIAL/v1")
            if row["parents"] != {"spec": spec["content_hash"]} or (row["round"], row["gpus"]) != (turn, width):
                raise ValueError("Wrong trial binding")
            parents[key] = row["content_hash"]
            trials.append(row)
    results = summarize(trials, old["recipe"])
    report = d.record("SPEED_REPORT", parents, measurements=trials, summary=results, job=job,
                      host=spec["host"], elapsed_seconds=perf_counter()-started)
    d.write_immutable_json(root/"report.json", report)
    lines = ["Matched CE | FP32 | 128 jets/update | medians of 3 rounds",
             "GPUs   train/s     val/s   min/epoch   20ep h    speedup  GPU-hours   peak GiB"]
    for v in results:
        lines.append("{gpus:4d} {train_rate:9.1f} {val_rate:9.1f} {minutes:11.2f} {hours:8.2f} "
                     "{speedup:9.2f} {gpu_hours:10.2f} {peak_gib:10.2f}".format(**v))
    lines.extend(["20-epoch projections include training and validation prediction.",
                  "Queue, setup, metrics, checkpoints and final replay excluded. No science or test outputs."])
    text = "\n".join(lines)+"\n"
    d.atomic_publish_bytes(root/"results.txt", text.encode())
    print(text, flush=True)
    print("SPEED_REPORT", report["content_hash"], flush=True)
