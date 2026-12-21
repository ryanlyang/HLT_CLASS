"""Four-rank Phase 2 students consuming the original, read-only Matched teachers."""
from __future__ import annotations

from datetime import timedelta
import hashlib
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ..run3_pilot import contracts as files, objectives, reporting, sampling
from . import data as d, population as pop, training as base, recovery as one
from . import recovery_report as report, recovery_inputs as inputs, speed_probe as speed


PREVIOUS = "5ecb1ab3e9c94f58ffe28a87be8795a89a4f141dfb6057963e9d0fdff21e74ce"
TIMING = "f817ff75618d1e71e93294c71982074c58c0d42442cb46b9da0dee348f7ce995"
STAGES = ("DirectKD", "DE050", "DE000")
INHERITED = ("M0HLT", "OFFLINE", "CONCAT")
WORLD = 4
MICRO = 32
BATCH = WORLD*MICRO


def original_spec(previous, mini, source):
    current = one.specification(mini)
    if current["parents"]["source"] != source:
        raise ValueError("Distributed source differs")
    current["parents"]["source"] = PREVIOUS
    old = d.read(previous/"spec.json", d.PREFIX+"RECOVERY_SPEC/v1")
    if old != d.with_content_hash(current):
        raise ValueError("Phase 2 parent differs")
    r = old["recipe"]
    if (r["preset"] != "cms-jetclass" or r["pt_sampling"] is not None or r["batch"] != BATCH
            or r["microbatch"] != MICRO or r["draws_per_epoch"] % BATCH):
        raise ValueError("Unexpected pilot profile")
    return old


def student_spec(old, source, acceptance=None):
    r = old["recipe"]
    parents = dict(source=source, original=old["content_hash"], timing=TIMING,
                   bundle=pop.BUNDLE, baseline=old["parents"]["baseline"])
    if (acceptance is None) != (r["mode"] == "mini"):
        raise ValueError("Missing or unexpected miniature acceptance")
    if acceptance is not None:
        parents["acceptance"] = acceptance
    return d.record("FOUR_SPEC", parents, recipe=r, stages=list(STAGES), ranks=WORLD,
                    profile="fp32_ddp_ordered_local_bn32", rng="seed_plus_rank_and_epoch_rank_negatives",
                    inherited=list(INHERITED), scope="development_validation")


def registration(previous, root, mini, source):
    old = original_spec(previous, mini, source)
    acceptance = None
    if not mini:
        technical, _ = registration(previous.parent/"mini", root.parent/"mini", True, source)
        receipt = d.read(root.parent/"mini/results.json", d.PREFIX+"FOUR_RESULTS/v1")
        if (receipt["parents"]["spec"] != technical["content_hash"]
                or receipt["job"] != one._bound_job(root.parent/"mini", technical, "mini")):
            raise ValueError("Unrelated four-GPU technical run")
        acceptance = receipt["content_hash"]
    return student_spec(old, source, acceptance), old


class Lineage(one.Lineage):
    stages = STAGES
    inherited = INHERITED

    def __init__(self, parent, previous, root, spec, old):
        super().__init__(parent, root, spec)
        self.original = one.Lineage(parent, previous, old)

    def stage_spec(self, stage):
        if stage not in self.stages:
            raise ValueError("Unregistered distributed fit")
        parents = dict(spec=self.spec["content_hash"])
        for teacher in one.TEACHERS[stage]:
            parents[teacher] = self.bank(teacher)["content_hash"]
        if stage == "DE050":
            parents["half"] = inputs.manifest(self.original.root, self.original.spec)["content_hash"]
        return d.record("FOUR_STAGE", parents, stage=stage, recipe=self.spec["recipe"])

    def selected(self, name):
        if name in self.inherited:
            return self.original.selected(name)
        if name not in self.fits:
            wanted = self.stage_spec(name)
            if d.read(self.root/name/"stage.json", d.PREFIX+"FOUR_STAGE/v1") != wanted:
                raise ValueError("Distributed teacher parent differs")
            result = one._selected(self.root, wanted, name)
            if result[0]["job"] != one._bound_job(self.root, self.spec, name):
                raise ValueError("Distributed teacher producer differs")
            self.fits[name] = result
        return self.fits[name]

    def bank(self, name):
        if name in self.inherited:
            return self.original.bank(name)
        if name not in self.stages or name not in one.EXPORTS:
            raise ValueError("Unregistered teacher")
        return super().bank(name)

    def targets(self, name, train, device):
        if name in self.inherited:
            return self.original.targets(name, train, device)
        return super().targets(name, train, device)


def public_baseline(stage, recipe):
    if not recipe.get("public_jetclass2"):
        return False
    comparison = "Matched" if recipe.get("recovery_view") == "direct" else "Direct"
    return stage in ("OFFLINE", "M0HLT", comparison)


class Student(nn.Module):
    def __init__(self, stage, r):
        super().__init__()
        if stage not in one.TEACHERS and not public_baseline(stage,r):
            raise ValueError("Unexpected four-GPU stage")
        self.native = one.model(stage, r)
        self.heads = one.Heads(stage) if stage in ("DE050", "DE000") else None

    def forward(self, data, ix, device):
        if self.heads is None:
            return base.logits(self.native, data, ix, device)
        z, h = one.with_embedding(self.native, data, ix, device)
        return self.heads(z, h)


def cache_inputs(bundle, lineage, stage, scratch):
    """Stage verified arrays once on local disk. All ranks map the same pages."""
    old = lineage.original
    refs = {}
    def save(name, array):
        path = scratch/(name+".npy")
        np.save(path, array, allow_pickle=False)
        refs[name] = files.ref(path)
    for role in d.ROLES:
        sample = inputs.sample(bundle, old.root, old.spec, stage, role)
        if np.bincount(sample.labels).tolist() != lineage.spec["recipe"]["quotas"][role]:
            raise ValueError("Wrong split counts")
        for name in ("labels", "ids", "pt"):
            save(role+"_"+name, getattr(sample, name))
        views = sample.views if stage == "CONCAT" else (sample,)
        for i, view in enumerate(views):
            for name in ("offsets", "particles"):
                save(f"{role}_{i}_{name}", getattr(view, name))
        del views, view
        for teacher in one.TEACHERS[stage]:
            if role == "train":
                bank = lineage.targets(teacher, sample, "cpu")
                save(teacher+"_h", bank[0].numpy())
                save(teacher+"_z", bank[1].numpy())
            else:
                one._check_rows(lineage.selected(teacher)[1], sample)
        del sample
    return refs


class HostRows:
    """Gather only selected teacher rows to save device memory for the 3M-jet pilot."""
    def __init__(self, values, device):
        self.values, self.device = values, device

    def __getitem__(self, ix):
        return self.values[ix.cpu()].to(self.device)


def mapped(scratch, refs, stage, device, *, public=False):
    def get(key):
        path = scratch/(key+".npy")
        if path.is_symlink() or path.stat().st_size != refs[key]["bytes"]:
            raise ValueError("Invalid temporary mapping")
        return np.load(path, mmap_mode="c", allow_pickle=False)
    samples = []
    for role in d.ROLES:
        shared = {name: get(role+"_"+name) for name in ("labels", "ids", "pt")}
        views = [pop.Sample(role, **shared, offsets=get(f"{role}_{i}_offsets"),
                            particles=get(f"{role}_{i}_particles"))
                 for i in range(2 if stage == "CONCAT" else 1)]
        samples.append(inputs.Concat(*views) if stage == "CONCAT" else views[0])
    banks = {}
    for name in (one.TEACHERS.get(stage, ()) if public else one.TEACHERS[stage]):
        tensors = [torch.from_numpy(get(name+s)) for s in ("_h", "_z")]
        if public and device.type == "cuda" and not (stage == "DE000" and name == "OFFLINE"):
            banks[name] = tuple(HostRows(t, device) for t in tensors)
        else:
            banks[name] = tuple(t.to(device) for t in tensors)
    return samples[0], samples[1], banks


def val_batches(size, rank):
    if not 0 <= rank < WORLD or size < 1:
        raise ValueError("Invalid prediction shard")
    for first in range(rank*MICRO, size, BATCH):
        yield np.arange(first, min(size, first+MICRO))


@torch.no_grad()
def predict(net, sample, rank, device):
    if sample.role != "validation":
        raise PermissionError("Validation only")
    net.eval()
    n = len(sample.ids)
    part = np.zeros(((n+BATCH-1)//BATCH, MICRO, 6), np.float32)
    for block, ix in enumerate(val_batches(n, rank)):
        part[block, :len(ix)] = base.logits(net, sample, ix, device).cpu().numpy()
    shared = torch.from_numpy(part).to(device)
    pieces = [torch.empty_like(shared) for _ in range(WORLD)]
    dist.all_gather(pieces, shared)
    if rank == 0:
        return torch.stack(pieces, dim=1).view(-1, 6)[:n].cpu().numpy()


def epoch_train(net, opt, train, banks, matching, ix, stage, epoch, rank, device, r):
    net.train()
    rng = np.random.default_rng([r["seed"], epoch, 1, rank])
    layers, stats = speed.buffers(net.module.native)
    total = torch.zeros((), dtype=torch.float64, device=device)
    steps = len(ix)//BATCH
    start = perf_counter()
    for j in range(steps):
        k = (epoch-1)*steps+j+1
        opt.param_groups[0]["lr"] = base.lr(r, k, steps)
        opt.zero_grad(set_to_none=True)
        lo = j*BATCH + rank*MICRO
        rows = ix[lo:lo+MICRO]
        y = torch.from_numpy(train.labels[rows]).to(device)
        before = torch.cat(stats)
        outputs = net(train, rows, device)
        if stage == "CONCAT" or public_baseline(stage,r):
            loss = nn.functional.cross_entropy(outputs, y)
        elif stage == "DirectKD":
            teacher = banks["OFFLINE"][1][torch.as_tensor(rows, device=device)]
            loss = one.direct_loss(outputs, y, teacher, r)
        else:
            loss, _ = objectives.objective(stage, outputs, y, banks, rows, r, k/steps,
                                            matching=matching, rng=rng)
        # Each rank contributes the mean of 32 draws. DDP averages all four.
        loss.backward()
        speed.merge_stats(layers, stats, before, rank, WORLD, dist.group.WORLD)
        nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
        opt.step()
        total += loss.detach().double()
        if rank == 0 and (j+1) % 500 == 0:
            print(f"{stage} epoch {epoch}, batch {j+1}/{steps}, {perf_counter()-start:.1f}s", flush=True)
    if any(int(m.num_batches_tracked) != epoch*steps*WORLD for m in layers):
        raise ValueError("BatchNorm counters differ")
    dist.all_reduce(total)
    if not torch.isfinite(total):
        raise ValueError("Nonfinite distributed loss")
    return total.item()/(steps*WORLD)


def agree(net, device):
    h = hashlib.sha256()
    for tensor in net.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    digest = torch.tensor(list(h.digest()), dtype=torch.uint8, device=device)
    copies = [torch.empty_like(digest) for _ in range(WORLD)]
    dist.all_gather(copies, digest)
    if any(not torch.equal(v, digest) for v in copies):
        raise ValueError("Distributed parameters or buffers diverged")


def check_margin(peak, capacity, mode):
    """Keep resource qualification strict. Completed pilot fits already passed replay."""
    if not 0 <= peak <= capacity or capacity <= 0:
        raise ValueError("Invalid GPU reservation reading")
    if peak >= capacity*.9:
        if mode != "pilot":
            raise RuntimeError("Insufficient GPU memory margin")
        print(f"WARNING: peak reserved {peak}/{capacity} bytes after verified replay", flush=True)


def collective_fit(rank, device, scratch, refs, spec, task, folder, draws):
    r, stage = spec["recipe"], task["stage"]
    started = perf_counter()
    train, val, banks = mapped(scratch, refs, stage, device, public=r.get("public_jetclass2", False))
    seed = r["seed"]
    torch.manual_seed(seed)
    student = Student(stage, r).to(device)
    cuda = device.type == "cuda"
    net = DistributedDataParallel(student, device_ids=[rank] if cuda else None,
                                 broadcast_buffers=False, gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(student.parameters(), lr=r["peak_lr"], betas=tuple(r["betas"]),
                            weight_decay=r["weight_decay"], eps=r["eps"])
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    matching = (objectives.OfflineMatching(train, banks["OFFLINE"][0], r["contrastive"])
                if stage == "DE000" else None)
    parents = dict(spec=task["content_hash"])
    best = None
    for epoch in range(1, r["epochs"]+1):
        t0 = perf_counter()
        ix = sampling.order(train, r, epoch)
        order = hashlib.sha256(train.ids[ix].tobytes()).hexdigest()
        if ((draws is not None and order != draws[epoch-1]) or len(ix) % BATCH
                or np.bincount(train.labels[ix]).tolist() != [len(ix)//6]*6):
            raise ValueError("Class counts or comparison order differ")
        loss = epoch_train(net, opt, train, banks, matching, ix, stage, epoch, rank, device, r)
        t1 = perf_counter()
        agree(student, device)
        z = predict(student.native, val, rank, device)
        if rank == 0:
            m = reporting.metrics(val.labels, z)
            row = d.record("EPOCH", parents.copy(), view=stage, epoch=epoch, job=one._job(),
                           objective_mean=loss, validation=m, train_seconds=t1-t0,
                           validation_seconds=perf_counter()-t1, order_sha256=order,
                           unique_jets=len(np.unique(ix)))
            d.write_immutable_json(folder/f"epoch_{epoch:02}.json", row)
            parents["previous"] = row["content_hash"]
            if best is None or reporting.selection(row) > reporting.selection(best):
                best, selected = row, z.copy()
                weights = {k: v.detach().cpu().clone() for k, v in student.native.state_dict().items()}
            print(f"{stage} epoch {epoch} | train {t1-t0:.1f}s | val {row['validation_seconds']:.1f}s "
                  f"| loss {loss:.6f} | AUC {m['macro_ovr_auc']:.8f}", flush=True)
        dist.barrier()
    receipt = [None]
    if rank == 0:
        receipt[0] = files.save_state(folder/"selected.pt", dict(view=stage, epoch=best["epoch"],
                                      spec=task["content_hash"], model=weights))
    dist.broadcast_object_list(receipt, src=0)
    state = files.load_state(folder, receipt[0], "selected.pt")
    if state["spec"] != task["content_hash"] or state["view"] != stage:
        raise ValueError("Checkpoint identity differs")
    student.native.load_state_dict(state["model"], strict=True)
    replay = predict(student.native, val, rank, device)
    peak = torch.tensor(torch.cuda.max_memory_reserved(device) if cuda else 0, device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        if state["epoch"] != best["epoch"] or not np.array_equal(replay, selected):
            raise ValueError("Selected checkpoint replay differs")
        if cuda:
            check_margin(peak.item(), torch.cuda.get_device_properties(device).total_memory, r["mode"])
        predictions = files.save_arrays(folder/"validation.npz", dict(ids=val.ids, logits=selected,
                                        labels=val.labels, pt=val.pt))
        fit = d.record("FIT", dict(spec=task["content_hash"], selected=best["content_hash"],
                                  last=row["content_hash"]), view=stage, epoch=best["epoch"], job=one._job(),
                       checkpoint=receipt[0], predictions=predictions, validation=best["validation"],
                       seconds=perf_counter()-started, gpu=torch.cuda.get_device_name(device) if cuda else "cpu",
                       peak_bytes=int(peak.item()), ranks=WORLD)
        d.write_immutable_json(folder/"training_report.json", fit)
        print(f"{stage} selected epoch {best['epoch']}, peak per card {peak.item()/2**30:.2f} GiB", flush=True)
        return fit, train, student.native


def worker(rank, scratch, refs, spec, task, folder, draws, backend):
    torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        if torch.cuda.device_count() != WORLD or not torch.cuda.get_device_name(device).endswith("2080 Ti"):
            raise RuntimeError("Expected four RTX 2080 Ti GPUs")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif backend == "gloo" and one._job() == "local" and spec["recipe"]["mode"] == "mini":
        device = torch.device("cpu")
    else:
        raise PermissionError("Real fits require NCCL")
    dist.init_process_group(backend, init_method=(scratch/"comm").as_uri(), rank=rank,
                            world_size=WORLD, timeout=timedelta(minutes=10))
    try:
        if task["stage"] == "CONCAT" and spec["recipe"]["mode"] == "mini" and backend == "nccl":
            from .concat_four import check_capacity
            check_capacity(rank, device, scratch, refs, spec)
        result = collective_fit(rank, device, scratch, refs, spec, task, folder, draws)
    finally:
        dist.destroy_process_group()
    exports = one.EXPORTS if spec["recipe"].get("public_jetclass2") else ("DE050", "CONCAT")
    if task["stage"] in exports and rank == 0:
        fit, train, net = result
        one.export(folder.parent, spec, task["stage"], fit, train, net, device)


def fit_stage(bundle, lineage, stage, backend):
    root = lineage.root
    folder = root/stage
    folder.mkdir(exist_ok=False)
    task = lineage.stage_spec(stage)
    d.write_immutable_json(folder/"stage.json", task)
    orders = [lineage.selected(v)[2] for v in one.TEACHERS[stage]]
    if (not orders) != (stage == "CONCAT") or any(x != orders[0] for x in orders):
        raise ValueError("Parent TRAIN orders differ")
    print(f"Preparing verified {stage} data and banks", flush=True)
    with tempfile.TemporaryDirectory(prefix="jc2_four_") as temp:
        scratch = Path(temp).resolve()
        refs = cache_inputs(bundle, lineage, stage, scratch)
        for key, ref in refs.items():
            files.verified(scratch, ref, key+".npy")
        torch.multiprocessing.spawn(worker, (scratch, refs, lineage.spec, task, folder,
                                             orders[0] if orders else None, backend), nprocs=WORLD, join=True)
    lineage.selected(stage)


def summarize(lineage, *, public_direct=False):
    fits, scores = {}, {}
    ref = None
    for name in (*one.ANCHORS, *one.TEACHERS):
        f, a, order = lineage.selected(name)
        if ref is None:
            ref, expected = a, order
        elif order != expected or any(not np.array_equal(a[k], ref[k]) for k in ("ids", "pt", "labels")):
            raise ValueError("Validation rows or training order differ")
        fits[name], scores[name] = f, a["logits"]
    pt, y = ref["pt"], ref["labels"]
    if (len(np.unique(ref["ids"], axis=0)) != len(y) or not np.isfinite(pt).all()
            or np.bincount(y).tolist() != lineage.spec["recipe"]["quotas"]["validation"]):
        raise ValueError("Unexpected validation inventory")
    regions = {"inclusive": report.region(y, scores)}
    for name, (lo, hi) in pop.BINS.items():
        ix = (pt >= lo) & (pt < hi)
        regions[name] = report.region(y[ix], {k: z[ix] for k, z in scores.items()})
    if public_direct != (lineage.spec["recipe"].get("recovery_view") == "direct"):
        raise ValueError("Wrong recovery reference for this report")
    kind = "PUBLIC_DIRECT_RESULTS" if public_direct else "FOUR_RESULTS"
    result = d.record(kind, dict(spec=lineage.spec["content_hash"],
                      **{k: f["content_hash"] for k,f in fits.items()}),
                      mode=lineage.spec["recipe"]["mode"], job=one._job(),
                      epochs={k: f["epoch"] for k,f in fits.items()}, regions=regions)
    d.write_immutable_json(lineage.root/"results.json", result)
    text = report.display(result)
    d.atomic_publish_bytes(lineage.root/"results.txt", text.encode())
    print(text, flush=True)
    print("VERIFIED_FOUR", result["job"], result["content_hash"], flush=True)


def run(task, bundle, phase1, previous, out, source, *, backend="nccl"):
    if task not in ("mini", *STAGES, "report"):
        raise ValueError("Unregistered task")
    mini = task == "mini"
    mode = "mini" if mini else "pilot"
    root = out/mode
    if backend == "nccl" and (not one._job().isdigit() or os.environ["SLURM_JOB_NODELIST"] == "gpu1904"):
        raise PermissionError("Unexpected four-GPU allocation")
    spec, old = registration(previous/mode, root, mini, source)
    one.check_worker(root, spec, task)
    lineage = Lineage(phase1/mode, previous/mode, root, spec, old)
    for stage in STAGES:
        if mini or task == stage:
            fit_stage(bundle, lineage, stage, backend)
    if mini or task == "report":
        summarize(lineage)
