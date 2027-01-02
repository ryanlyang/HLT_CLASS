"""One frozen model per allocation. GPU inference is independent of sampling."""
from pathlib import Path
import os
import shutil
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old, data
from ..run2_inputs.membership import checked_path
from ..run3_hydra import placement, site
from ..run3_hydra.contracts import require
from . import bundle, development, oscar, storage, study, views

TILE = 512
BATCH = 64
WORKERS = 7


def verify_source(project, pin):
    """A data-preparation snapshot is never a release for training."""
    project = Path(project).absolute()
    manifest = cache.load_json(checked_path(project, "source.json"))
    require(cache.canonical_sha256(manifest) == pin and manifest["kind"] == "run2_bank_export_v1",
            "Unexpected source snapshot")
    files = {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}
    require(files == set(manifest["files"]) | {"source.json"}, "Snapshot inventory changed")
    for name, expected in manifest["files"].items():
        require(cache.sha256_file(checked_path(project, name)) == expected, "Source drift " + name)


class Tiles(IterableDataset):
    """Workers own disjoint shards. Offsets survive out-of-order delivery."""

    def __init__(self, stage, role, particles, shards):
        if stage not in oscar.TEACHERS or role not in development.ROLES:
            raise PermissionError("Only imported teachers and development rows")
        self.stage, self.role = stage, role
        self.particles, self.shards = particles, shards

    def __iter__(self):
        worker = get_worker_info()
        shards = self.shards if worker is None else self.shards[worker.id::worker.num_workers]
        for shard in shards:
            ref = shard.record
            require(ref["role"] == self.role, "Wrong role in reader")
            a = shard.read(self.particles)
            columns = bundle.unpack(a)
            for start in range(0, len(shard.entries), TILE):
                ix = slice(start, start + TILE)
                ids = data.identity_keys(ref["source"], a["entry"][ix])
                values, aux = views.build(
                    self.stage, {k: v[ix] for k, v in columns.items()}, role=self.role,
                    identities=ids.astype(str).tolist() if self.stage == "DE050" else None)
                require(not aux, "Unexpected supervision in teacher forward")
                groups = []
                for i, (width, cap) in enumerate(old.LAYOUTS[old.VIEWS[self.stage]]):
                    x, p, m = (values[key + str(i)] for key in "xpm")
                    require(x.shape == (len(ids), width, cap) and p.shape == (len(ids), 4, cap)
                            and m.shape == (len(ids), 1, cap) and m.dtype == np.bool_
                            and x.dtype == p.dtype == np.float32 and np.isfinite(x).all()
                            and np.isfinite(p).all(), "Invalid native teacher inputs")
                    groups.append((x, p, m))
                yield shard.offset + start, ids.tobytes(), a["labels"][ix].astype(np.int64), groups


def loader(study_data, stage, role, workers=WORKERS):
    tiles = Tiles(stage, role, study_data.particles, study_data.shards[role])
    options = dict(multiprocessing_context="spawn", prefetch_factor=1) if workers else {}
    return DataLoader(tiles, batch_size=None, num_workers=workers, **options)


@torch.inference_mode()
def predict(native, rows, tiles, device):
    if rows.role not in development.ROLES:
        raise PermissionError("Sealed population")
    require(not native.training and not any(p.requires_grad for p in native.parameters()),
            "Expected frozen native teacher")
    n = len(rows.ids)
    require(n > 0, "No development rows")
    out = {"logits": np.empty((n, 6), np.float32)}
    if rows.role == "train":
        out["E"] = np.empty((n, 128), np.float32)
    seen = np.zeros(n, bool)
    count = 0
    last = start = time.monotonic()
    for offset, keys, labels, groups in tiles:
        size = len(labels)
        ix = slice(offset, offset + size)
        require(0 < size <= TILE and 0 <= offset <= n - size and not seen[ix].any()
                and keys == rows.ids[ix].tobytes() and np.array_equal(rows.labels[ix], labels),
                "Foreign, overlapping or misordered input rows")
        for j in range(0, size, BATCH):
            batch = slice(j, j + BATCH)
            dst = slice(offset + j, offset + min(size, j + BATCH))
            x = [tuple(v[batch].to(device) for v in group) for group in groups]
            z = native.encode(*x)
            logits = native.classifier(z)
            require(z.dtype == logits.dtype == torch.float32 and z.shape == (dst.stop-dst.start, 128)
                    and logits.shape == (len(z), 6), "Invalid native output")
            out["logits"][dst] = logits.cpu().numpy()
            if rows.role == "train":
                out["E"][dst] = z.cpu().numpy()
            else:
                require(torch.isfinite(z).all().item(), "Nonfinite validation embedding")
        require(all(np.isfinite(a[ix]).all() for a in out.values()), "Nonfinite teacher output")
        seen[ix] = True
        count += size
        now = time.monotonic()
        if count == size or count == n or now - last >= 120:
            print(rows.role, count, "of", n, "elapsed_s", round(now-start, 2), flush=True)
            last = now
    require(seen.all(), "Missing development rows")
    return out


def device_report(family):
    env = site.environment()
    site.deterministic()
    name, capability = placement.DEVICES[family]
    node = os.environ["SLURMD_NODENAME"]
    require(node not in {"gpu1701", "gpu1902"} and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name(0) in (name, "NVIDIA " + name)
            and torch.cuda.get_device_capability(0) == capability, "Wrong export allocation")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
    versions = sorted(set(driver.splitlines()))
    require(len(versions) == 1 and versions[0].strip(), "Missing driver version")
    return dict(environment=env, family=family, node=node, driver=versions[0],
                gpu=torch.cuda.get_device_name(0), job=os.environ["SLURM_JOB_ID"],
                batch=BATCH, workers=WORKERS, tile=TILE)


def check_space(path, remaining):
    # Keep project reserve even if several workers are simultaneous writers.
    free = shutil.disk_usage(path).free
    require(free >= (8 + remaining) * 2**30, f"Insufficient free space ({free} bytes)")
    require(os.statvfs(path).f_favail >= 10000, "Insufficient inodes")
    print("Free bytes", free, flush=True)


def export(base, source, stage, family):
    """Only training banks are durable. Validation replay finishes before TRAIN begins."""
    if stage not in oscar.TEACHERS:
        raise ValueError("Unknown imported teacher")
    project = Path(__file__).resolve().parents[3]
    verify_source(project, source)
    runtime = device_report(family)
    print(stage, runtime, flush=True)
    check_space(base, 6)
    root = checked_path(base, "banks/" + source)
    dest = checked_path(root, "OSCAR_" + stage)
    require(not dest.exists(), "Existing bank or incomplete publication. Inspect before recovery.")
    t = time.monotonic()
    inputs = study.Study.open(checked_path(base, "membership/" + old.MEMBERSHIP),
                              checked_path(base, "datasets/" + study.PARTICLES),
                              checked_path(base, "imports/" + study.TEACHERS))
    native = oscar.load_teacher(inputs.package, study.TEACHERS, stage).to("cuda:0")
    folder = checked_path(inputs.package, stage)
    fit = old.read(checked_path(folder, "training_report.json"), "FIT")
    require(fit["content_hash"] == inputs.teachers["models"][stage]["fit"], "Foreign FIT")
    saved = cache.load_npz_arrays(old.verified(folder, fit["predictions"], "validation.npz"))
    val = inputs.rows["validation"]
    oscar._check_predictions(stage, fit, saved, val.ids, val.labels)
    runtime["setup_s"] = time.monotonic() - t
    t = time.monotonic()
    actual = predict(native, val, loader(inputs, stage, "validation"), "cuda:0")
    replay = storage.compare_logits(actual["logits"], saved["logits"])
    print("GPU validation replay", replay, flush=True)
    storage.check_replay(replay, development.VALIDATION)
    runtime["validation_s"] = time.monotonic() - t
    t = time.monotonic()
    raw = predict(native, inputs.rows["train"], loader(inputs, stage, "train"), "cuda:0")
    runtime.update(train_s=time.monotonic()-t, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    verify_source(project, source)
    check_space(base, 6)
    doc = storage.publish_bank(inputs, root, source, stage, raw, replay, runtime)
    print("BANK_VERIFIED", stage, doc["content_hash"], flush=True)
