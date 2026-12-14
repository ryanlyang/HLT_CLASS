"""Prepare four paired views once, then materialize one view in host memory per fit."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

from ..data.cache_contracts import load_npz_arrays
from . import contracts as c, views
from .data import IDS, labels
from .transfer import staged_manifest

LAYOUTS = {
    "scouting": ((19, 90), (7, 60)),
    "offline": ((30, 90), (7, 60), (11, 10)),
    "concat": ((19, 180), (7, 120)),
    "de050": ((19, 90), (7, 60)),
}
FIELDS = ("features", "vectors", "mask")


def _allocate(view, n):
    arrays = {}
    for i, (width, cap) in enumerate(LAYOUTS[view]):
        for key, channels in zip(FIELDS, (width, 4, 1)):
            dtype = bool if key == "mask" else np.float32
            arrays[f"{key}{i}"] = np.empty((n, channels, cap), dtype)
    return arrays


def _plan(bundle, manifest, recipe):
    """Stratify the site miniature across the whole split, never by first shards."""
    for role in ("train", "validation"):
        records = [r for r in manifest["shards"] if r["role"] == role]
        labels_by_shard = []
        for r in records:
            with np.load(bundle / r["path"], allow_pickle=False) as data:
                y = data["class_id"]
            if (y.shape != (r["rows"],) or y.dtype != np.int8
                    or np.bincount(y, minlength=6).tolist() != r["counts"]):
                raise ValueError("Source label counts differ")
            labels_by_shard.append(y)
        y = np.concatenate(labels_by_shard)
        keep = np.zeros(len(y), dtype=bool)
        for k, n in enumerate(recipe["quotas"][role]):
            ids = np.flatnonzero(y == k)
            if recipe["mode"] == "mini":
                rng = np.random.default_rng([recipe["seed"], int(role == "validation"), k])
                ids = rng.choice(ids, n, replace=False)
            if len(ids) != n:
                raise ValueError("Pilot class quota differs")
            keep[ids] = True
        offset = 0
        for r in records:
            ix = np.flatnonzero(keep[offset:offset+r["rows"]])
            offset += r["rows"]
            if len(ix):
                yield r, ix


def _build(args):
    bundle, cache, tree, row, ix = args
    columns = load_npz_arrays(bundle / row["path"])
    entries = columns["source_entry"][ix]
    y = columns["class_id"][ix].astype(np.int64)
    if (entries.dtype != np.int64 or entries[0] < 0 or np.any(np.diff(entries) <= 0)
            or not labels.baseline_mask(columns)[ix].all()
            or not np.array_equal(labels.multiclass_labels(columns)[ix], np.asarray(IDS)[y])):
        raise ValueError("Unexpected source entries or six-class mapping")
    prefix = f"{row['source']}\0{tree}\0"
    keys = [hashlib.sha256((prefix + str(entry)).encode()).hexdigest() for entry in entries]
    ids = np.asarray(keys, dtype="S64")
    output = {name: _allocate(name, len(ix)) for name in LAYOUTS}
    seconds = dict.fromkeys(LAYOUTS, 0.)
    for start in range(0, len(ix), 256):
        batch = slice(start, start + 256)
        a = views.unpack(columns, ix[batch])
        scout = {k: x for k, x in a.items() if k.startswith("scoutpfcand_")}
        builders = {"scouting": lambda: views.scouting(scout), "offline": lambda: views.offline(a),
                    "concat": lambda: views.concat(a), "de050": lambda: views.de050(a, keys[batch])}
        for name, build in builders.items():
            begin = monotonic()
            groups = build()
            if len(groups) != len(LAYOUTS[name]) or not np.logical_or.reduce(
                    [g.mask.any(axis=(1, 2)) for g in groups]).all():
                raise ValueError(f"Empty or invalid {name} jet")
            for i, group in enumerate(groups):
                for field in FIELDS:
                    output[name][f"{field}{i}"][batch] = getattr(group, field)
            seconds[name] += monotonic() - begin
    del columns
    files = {}
    for view, arrays in output.items():
        files[view] = c.save_arrays(cache / view / row["path"], dict(arrays, identities=ids, labels=y))
    return dict(name=row["path"], role=row["role"], rows=len(ix), files=files, seconds=seconds,
                identity_sha256=hashlib.sha256(ids.tobytes()).hexdigest())


def prepare(spec, *, workers=5, job=None):
    begin = monotonic()
    bundle, cache = Path(spec["bundle"]), Path(spec["cache"])
    manifest = staged_manifest(bundle)
    if manifest["content_hash"] != spec["parents"]["bundle"]:
        raise ValueError("Staged population changed")
    tasks = [(bundle, cache, manifest["tree"], r, ix) for r, ix in _plan(bundle, manifest, spec["recipe"])]
    shards = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for shard in pool.map(_build, tasks):
            shards.append(shard)
            print(f"Built {len(shards)}/{len(tasks)} {shard['name']} ({shard['rows']:,} pairs)", flush=True)
    return c.publish(Path(spec["root"]) / "population.json", "POPULATION", {"spec": spec["content_hash"]},
                     shards=shards, seconds=monotonic()-begin, job=job,
                     bytes=sum(f["bytes"] for s in shards for f in s["files"].values()))


@dataclass
class Population:
    role: str
    view: str
    ids: np.ndarray
    labels: np.ndarray
    arrays: dict

    def batch(self, ix, device):
        import torch
        return [tuple(torch.from_numpy(self.arrays[f"{key}{i}"][ix]).to(device) for key in FIELDS)
                for i in range(len(LAYOUTS[self.view]))]


def load(spec, population, stage, role):
    if role not in ("train", "validation"):
        raise PermissionError("Pilot has no final-test access")
    if population["parents"] != {"spec": spec["content_hash"]}:
        raise ValueError("Foreign population")
    view = c.VIEWS[stage]
    quotas = spec["recipe"]["quotas"][role]
    n = sum(quotas)
    ids, y = np.empty(n, "S64"), np.empty(n, np.int64)
    arrays = _allocate(view, n)
    offset = 0
    for row in population["shards"]:
        if row["role"] != role:
            continue
        path = c.verified(Path(spec["cache"]) / view, row["files"][view], row["name"])
        target = slice(offset, offset+row["rows"])
        with np.load(path, allow_pickle=False) as src:
            destinations = dict(arrays, identities=ids, labels=y)
            if set(src.files) != set(destinations):
                raise ValueError("View fields differ")
            for key, dest in destinations.items():
                a = src[key]
                if (a.shape != dest[target].shape or a.dtype != dest.dtype
                        or a.dtype.kind == "f" and not np.isfinite(a).all()):
                    raise ValueError(f"Invalid {view} array {key}")
                dest[target] = a
        if hashlib.sha256(ids[target].tobytes()).hexdigest() != row["identity_sha256"]:
            raise ValueError("View identities differ")
        offset += row["rows"]
    if offset != n or np.bincount(y, minlength=6).tolist() != quotas or len(np.unique(ids)) != n:
        raise ValueError("Missing, duplicate or mislabeled pilot rows")
    return Population(role, view, ids, y, arrays)
