"""Privileged controls for the Matched pilot. Students always use the Phase 1 view."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from fractions import Fraction
from time import perf_counter

import numpy as np

from ..jetclass2_delphes import reader, salience_views
from ..run3_pilot import contracts as files
from . import data as d, population as pop

CANDIDATE = "SALIENCE_PT_LINEAR"


class Concat:
    def __init__(self, offline, matched):
        if offline.role != matched.role or any(
            not np.array_equal(getattr(offline, k), getattr(matched, k))
            for k in ("ids", "labels", "pt")
        ):
            raise ValueError("Unpaired CONCAT inputs")
        self.views = (offline, matched)
        self.role, self.ids = matched.role, matched.ids
        self.labels, self.pt = matched.labels, matched.pt

    def batch(self, ix, device):
        import torch
        counts = [v.offsets[ix+1] - v.offsets[ix] for v in self.views]
        lengths = sum(counts)
        slots = np.arange(max(16, int(lengths.max())))[None, :]
        packed = np.zeros((len(ix), slots.size, 22), dtype=np.float32)
        packed[:, :, 17] = -1
        first = np.zeros((len(ix), 1), dtype=np.int64)
        for code, (v, count) in enumerate(zip(self.views, counts)):
            rel = slots - first
            valid = (rel >= 0) & (rel < count[:, None])
            rows = v.particles[(v.offsets[ix, None]+rel)[valid]]
            packed[valid, :17] = rows[:, :17]
            packed[valid, 17] = code
            packed[valid, 18:] = rows[:, 17:]
            first += count[:, None]
        t = torch.from_numpy(packed.transpose(0, 2, 1).copy()).to(device)
        mask = torch.from_numpy(slots < lengths[:, None]).to(device)
        return t[:, :18], t[:, 18:], mask[:, None]


def _shard(args):
    bundle, out, s, wanted = args
    i = s["index"]
    raw = {}
    for view in ("offline", "matched"):
        path = files.verified(bundle, s["views"][view], f"{view}_{i:03d}.npz")
        with np.load(path, allow_pickle=False) as a:
            raw[view] = dict(a)
    o, h = raw["offline"], raw["matched"]
    if any(not np.array_equal(o[k], h[k]) for k in ("entries", "labels", "pt")):
        raise ValueError("DE050 raw row mismatch")
    ix = np.arange(len(h["entries"])) if wanted is None else np.flatnonzero(np.isin(h["entries"], wanted))
    if wanted is not None and not np.array_equal(h["entries"][ix], wanted):
        raise ValueError("Miniature membership differs")

    def particles(a, j):
        start, end = a["offsets"][j:j+2]
        return reader.Particles(a["values"][:, start:end].T)

    values = []
    for j in ix:
        identity = f"{pop.BUNDLE}:{i}:{int(h['entries'][j])}"
        jet = reader.Jet(identity, int(h["labels"][j]), particles(h, j), particles(o, j))
        shell = salience_views.build_view(jet, u=Fraction(1), f=Fraction(1, 2), candidate=CANDIDATE)
        if len(shell) != len(jet.hlt):
            raise ValueError("DE050 cardinality changed")
        values.append(shell.values)
    ref = files.save_arrays(out/f"half_{i:03d}.npz", dict(
        entries=h["entries"][ix], counts=np.diff(h["offsets"])[ix], values=np.concatenate(values)))
    return dict(index=i, role=s["role"], payload=ref, rows=len(ix))


def prepare(bundle, root, spec, workers):
    start = perf_counter()
    _, b = pop.registered(bundle)
    mini = spec["recipe"]["mode"] == "mini"
    wanted = {}
    if mini:
        for role in d.ROLES:
            ids = pop.load(bundle, role, "matched", True).ids
            for i in np.unique(ids[:, 0]):
                wanted[i] = ids[ids[:, 0] == i, 1]
    out = root/"half"
    out.mkdir(exist_ok=False)
    args = [(bundle, out, s, wanted.get(s["index"])) for s in b["shards"]
            if not mini or s["index"] in wanted]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for row in (pool.map if pool else map)(_shard, args):
            rows.append(row)
            print(f"DE050 {len(rows)}/{len(args)} shards, {sum(r['rows'] for r in rows):,} jets, "
                  f"{perf_counter()-start:.1f}s", flush=True)
    for role in d.ROLES:
        if sum(r["rows"] for r in rows if r["role"] == role) != sum(spec["recipe"]["quotas"][role]):
            raise ValueError("DE050 population differs")
    record = d.record("RECOVERY_HALF", dict(spec=spec["content_hash"], bundle=pop.BUNDLE),
                      shards=rows, seconds=perf_counter()-start)
    d.write_immutable_json(out/"manifest.json", record)
    return record


def manifest(root, spec):
    obj = d.read(root/"half/manifest.json", d.PREFIX+"RECOVERY_HALF/v1")
    if obj["parents"] != dict(spec=spec["content_hash"], bundle=pop.BUNDLE):
        raise ValueError("Unrelated intermediate view")
    return obj


def sample(bundle, root, spec, stage, role):
    mini = spec["recipe"]["mode"] == "mini"
    if stage == "OFFLINE":
        return pop.load(bundle, role, "offline", mini)
    if stage not in ("CONCAT", "M0HLT", "DirectKD", "DE050", "DE000"):
        raise ValueError("Unknown recovery stage")
    h = pop.load(bundle, role, "matched", mini)
    if stage == "CONCAT":
        return Concat(pop.load(bundle, role, "offline", mini), h)
    if stage != "DE050":
        return h
    # Overwrite only this private in-memory copy. Check lengths and order before replacing.
    start = 0
    for row in manifest(root, spec)["shards"]:
        if row["role"] != role:
            continue
        i = row["index"]
        end = start + row["rows"]
        path = files.verified(root/"half", row["payload"], f"half_{i:03d}.npz")
        with np.load(path, allow_pickle=False) as a:
            offsets = h.offsets[start:end+1]
            if (end > len(h.ids) or not np.all(h.ids[start:end, 0] == i)
                    or not np.array_equal(h.ids[start:end, 1], a["entries"])
                    or not np.array_equal(np.diff(offsets), a["counts"])):
                raise ValueError("DE050 identity or length mismatch")
            h.particles[offsets[0]:offsets[-1]] = pop._features(a["values"], offsets-offsets[0])
        start = end
    if start != len(h.ids):
        raise ValueError("Incomplete intermediate view")
    return h
