"""Authenticated native input stores. Only a single batch is padded on the model path."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from collections import deque
import multiprocessing
import time

import numpy as np
import torch

from ..run2_campaign import data
from ..run3_hydra import contracts as c, population, registry, sets, targets
from . import bundle, views


@dataclass
class Population:
    study: object
    rows: dict
    indices: dict

    @classmethod
    def create(cls, study, miniature):
        indices, rows = {}, {}
        for role, per_class in (("train", 960), ("validation", 32)):
            full = study.rows[role]
            if miniature:
                ix = np.sort(np.concatenate([np.flatnonzero(full.labels == k)[:per_class]
                                             for k in range(6)]))
                c.require(len(ix) == 6 * per_class, "Missing miniature class")
                rows[role] = population.Index(role, full.ids[ix], full.labels[ix])
            else:
                ix = np.arange(len(full.labels))
                rows[role] = full
            indices[role] = ix
        return cls(study, rows, indices)

    def requests(self, key, role):
        if role not in ("train", "validation"):
            raise PermissionError("Development inputs only")
        ix = self.indices[role]
        for shard in self.study.shards[role]:
            start, end = np.searchsorted(ix, [shard.offset, shard.offset + len(shard.labels)])
            if end > start:
                yield key, role, self.study.particles, shard, ix[start:end] - shard.offset


def _read(request):
    key, role, root, shard, ix = request
    spec = registry.FITS[key]
    c.require(shard.record["role"] == role, "Wrong role")
    a = shard.read(root)
    hlt = (spec.student or key == "M0HLT") and (role != "train" or not spec.physical)
    cols = bundle.unpack(a, hlt_only=hlt)
    ids = data.identity_keys(shard.record["source"], a["entry"][ix])
    audit = Counter()
    parts = []
    for start in range(0, len(ix), 256):
        sl = slice(start, start+256)
        raw = {k: v[ix[sl]] for k, v in cols.items()}
        parts.append(views.build(key, raw, role=role, audit=audit,
                                 identities=ids[sl].astype(str).tolist() if key == "DE050" else None))
    return ids, a["labels"][ix], parts, audit


def _ordered(requests, workers):
    if not workers:
        yield from map(_read, requests)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = deque()
        for request in requests:
            pending.append(pool.submit(_read, request))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class Ragged:
    """One contiguous address range per collection. Only valid prefixes are written."""
    def __init__(self, n, cap):
        self.cap = cap
        self.offset = np.zeros(n+1, np.int64)
        self.fields = {}
        self.tree_pad = None

    def put(self, start, valid, **fields):
        cap = self.cap
        length = valid.sum(1)
        c.require(valid.dtype == bool and np.array_equal(valid, np.arange(cap) < length[:, None]),
                  "Non-prefix mask")
        end = start + len(valid)
        self.offset[start+1:end+1] = self.offset[start] + np.cumsum(length)
        for k, x in fields.items():
            if not start:
                # Linux demand paging. Never clear or concatenate unused capacity.
                self.fields[k] = np.empty(((len(self.offset)-1)*cap, *x.shape[2:]), x.dtype)
            dest = self.fields[k][self.offset[start]:self.offset[end]]
            c.require(x.shape[:2] == valid.shape and dest.dtype == x.dtype
                      and dest.shape[1:] == x.shape[2:], "Changed token shape")
            dest[:] = x[valid]

    def take(self, ix):
        start = self.offset[ix]
        lengths = (self.offset[ix+1] - start)[:, None]
        valid = np.arange(self.cap) < lengths
        wrap = start[:, None] + np.arange(self.cap) % np.maximum(lengths, 1)
        row, slot = np.nonzero(valid)
        source = start[row] + slot
        out = {}
        for k, x in self.fields.items():
            # Native Run 2 v3 repeats physical fields cyclically up to the cap.
            # Zero-fill only empty collections. Masks, joins and targets never wrap.
            if k in ("x", "p", "F", "V") and len(x):
                y = x[np.where(lengths > 0, wrap, 0)]
                y[lengths[:, 0] == 0] = 0
                out[k] = y
                continue
            y = np.full((*valid.shape, *x.shape[1:]), -1 if k in ("join", "children") else 0, x.dtype)
            if k == "nodes":
                y[:] = self.tree_pad
            y[row, slot] = x[source]
            out[k] = y
        return valid, out

    def seal(self):
        for k, v in self.fields.items():
            self.fields[k] = v[:self.offset[-1]]


class Packed(population.HostStore):
    def __init__(self, rows):
        super().__init__(rows.role, rows.ids, rows.labels, {})
        self.groups = {}
        self.objects = {}
        self.audit = Counter()
        self.progress = 0

    def put(self, side, aux):
        n, pos = len(self.ids), self.progress
        size = len(next(iter(side.values())))
        keys = (sorted(side), sorted(aux))
        if not pos:
            self.layout = keys
        c.require(self.layout == keys and pos+size <= n and (self.role == "train" or not aux),
                  "Unexpected TRAIN data or changed layout")
        for x in (*side.values(), *aux.values()):
            c.require(len(x) == size and np.isfinite(x).all(), "Invalid tile")
        side, aux = side.copy(), aux.copy()

        def append(table, key, mask, **fields):
            if not pos:
                table[key] = Ragged(n, mask.shape[1])
            table[key].put(pos, mask, **fields)

        j = 0
        while "x"+str(j) in side:
            x, p, m, slots = [side.pop(k+str(j)) for k in ("x", "p", "m", "slot")]
            c.require(np.array_equal(slots, np.where(m[:, 0], np.arange(m.shape[2]), -1)),
                      "Unstable packed coordinates")
            append(self.groups, str(j), m[:, 0], x=x.transpose(0, 2, 1), p=p.transpose(0, 2, 1))
            j += 1
        for kind in ("F", "V"):
            if kind in side:
                fields = {k: side.pop(k) for k in (kind, "ordinary", "join") if k in side}
                append(self.groups, kind, side.pop(kind+"_valid"), **fields)
        if "nodes" in side:
            append(self.groups, "tree", np.arange(149) < side["counts"][:, None],
                   nodes=side.pop("nodes"), children=side.pop("children"))
        for kind in "FNV":
            if kind in aux:
                append(self.objects, kind, aux.pop(kind+"_mask"), y=aux.pop(kind))
        if "audit_match" in side:
            detail = side.pop("audit_match")
            for label in range(6):
                reasons = detail[self.labels[pos:pos+size] == label, :, 0].astype(int)
                self.audit.update({f"match_{label}_{k}": int(v) for k, v in enumerate(
                    np.bincount(reasons.ravel(), minlength=5))})
        for dest, d in ((self.arrays, side), (self.targets, aux)):
            for k, v in d.items():
                if not pos:
                    dest[k] = np.empty((n, *v.shape[1:]), v.dtype)
                c.require(dest[k].shape[1:] == v.shape[1:] and dest[k].dtype == v.dtype,
                          "Changed dense shape")
                dest[k][pos:pos+size] = v
        self.progress += size

    def finish(self, spec, moments=None):
        c.require(self.progress == len(self.ids), "Incomplete input materialization")
        for table in (*self.groups.values(), *self.objects.values()):
            table.seal()
        if "tree" in self.groups:
            table = self.groups["tree"]
            x = table.fields["nodes"]
            if self.role == "train":
                c.require(moments is None, "Cannot supply TRAIN moments")
                moments = dict(mean=x.mean(0).tolist(), scale=x.std(0).clip(.001).tolist()) if len(x) else (
                    dict(mean=[0.]*5, scale=[1.]*5))
            c.require(moments is not None, "Missing TRAIN tree moments")
            self.stats["tree"] = moments
            table.tree_pad = (-np.asarray(moments["mean"])/moments["scale"]).astype(np.float32)
            x -= moments["mean"]
            x /= moments["scale"]
            table.fields["nodes"] = x.astype(np.float32)
        if spec.physical and self.role == "train":
            if self.objects:
                data_set = {}
                for k, table in self.objects.items():
                    data_set[k] = table.fields["y"][:, None, :]
                    data_set[k+"_mask"] = np.ones(data_set[k].shape[:2], bool)
                stats = sets.normalize(spec.physical, data_set)
            else:
                stats = targets.normalize(spec.physical, self.targets)
            self.stats["target"] = stats
        self.stats["audit"] = dict(self.audit)
        return self

    def signature(self):
        result = super().signature()
        for name, tables in (("packed", self.groups), ("objects", self.objects)):
            result[name] = {k: dict(cap=t.cap, offset=c.array_hash(k, t.offset),
                                   fields={f: c.array_hash(f, x) for f, x in t.fields.items()})
                            for k, t in tables.items()}
        return result

    def batch(self, ix, device):
        out = super().batch(ix, device)
        def tensor(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device)
        for key, table in self.groups.items():
            valid, fields = table.take(ix)
            if key.isdigit():
                slot = np.where(valid, np.arange(table.cap, dtype=np.int64), -1)
                out["groups"].append(tuple(tensor(x) for x in (
                    fields["x"].transpose(0, 2, 1), fields["p"].transpose(0, 2, 1), valid[:, None], slot)))
            else:
                if key != "tree":
                    fields[key+"_valid"] = valid
                out["side"].update({k: tensor(v) for k, v in fields.items()})
        for k, table in self.objects.items():
            valid, fields = table.take(ix)
            out["target"].update({k: tensor(fields["y"]), k+"_mask": tensor(valid)})
        return out


def prepare(pop, key, role, *, moments=None, workers=0):
    store = Packed(pop.rows[role])
    started = time.monotonic()
    for ids, labels, parts, audit in _ordered(pop.requests(key, role), workers):
        sl = slice(store.progress, store.progress+len(ids))
        c.require(ids.tobytes() == store.ids[sl].tobytes() and np.array_equal(labels, store.labels[sl]),
                  "Materialization lost row alignment")
        store.audit.update(audit)
        for side, aux in parts:
            store.put(side, aux)
        c.require(store.progress == sl.stop, "Tile length drift")
        if store.progress == len(store.ids) or store.progress // 250000 > sl.start // 250000:
            print("Loaded", key, role, store.progress, "rows in", round(time.monotonic()-started, 2), "s",
                  flush=True)
    return store.finish(registry.FITS[key], moments)
