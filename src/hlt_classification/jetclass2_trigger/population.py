"""Verified, single-view particle tensors for the JetClass2 development pilot."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..jetclass2_delphes import inputs, reader, schema, split_registry
from ..run3_pilot import contracts as files
from . import data as d


MEMBERSHIP = "f899f506350ac6a946adccf1190c76cebbbe19e00dd8a89fa5a2ece3b526cc78"
BUNDLE = "3a717b70ca8303b6609401f6eb9669f99bfec1d7933e9a9f7fed62a00ff0b152"
BINS = {"200-500": (200, 500), "500-1000": (500, 1000), "1000+": (1000, np.inf)}


def registered(bundle):
    """Pin both hashes before using any relative path from a staged bundle."""
    m = d.read(bundle/"membership.json", d.PREFIX+"MEMBERSHIP/v1", MEMBERSHIP)
    b = d.read(bundle/"manifest.json", d.PREFIX+"BUNDLE/v1", BUNDLE)
    if (b["parents"] != dict(membership=MEMBERSHIP, example_check=d.CHECK, script=d.SCRIPT, model=d.MODEL)
            or b["presets"] != d.PRESETS or b["classes"] != list(d.NAMES)
            or b["fields"] != list(schema.PARTICLE_FIELDS) or m["native_hlt_used"]
            or len(m["files"]) != len(b["shards"]) or m["final_test_accessed"] or b["final_test_accessed"]):
        raise ValueError("Unregistered pilot data")
    for i, (s, row) in enumerate(zip(b["shards"], m["files"], strict=True)):
        if (row["role"] not in d.ROLES or s["role"] != row["role"] or s["index"] != i
                or set(s["views"]) != set(d.VIEWS)):
            raise ValueError("Role, ordering or view mismatch")
    return m, b


def inventory(bundle):
    _, b = registered(bundle)
    records = []
    for s in b["shards"]:
        for view, item in s["views"].items():
            name = f"{view}_{s['index']:03d}.npz"
            files.verified(bundle, item, name)
            records.append((name, item["bytes"], item["sha256"]))
    for name in ("membership.json", "manifest.json"):
        path = bundle/name
        if path.is_symlink():
            raise ValueError("Linked metadata")
        records.append((name, path.stat().st_size, d.sha256_file(path)))
    return records


def _features(values, offsets):
    """Vectorized inputs.build_inputs, with the visible axis computed within this view."""
    raw = reader.Particles(values).values.astype(np.float64)
    counts = np.diff(offsets)
    if (offsets.dtype != np.int64 or offsets.ndim != 1 or offsets[0] != 0
            or offsets[-1] != len(raw) or np.any(counts <= 0)):
        raise ValueError("Invalid ragged particle offsets")
    p = raw[:, :4]
    jets = np.add.reduceat(p, offsets[:-1], axis=0)
    jet_pt = np.maximum(np.hypot(jets[:, 0], jets[:, 1]), 1e-8)
    jet_e = np.maximum(jets[:, 3], 1e-8)
    jet_eta, jet_phi = inputs.eta_phi(jets)
    eta, phi = inputs.eta_phi(p)
    deta = (eta - np.repeat(jet_eta, counts)) * np.repeat(np.where(jet_eta < 0, -1, 1), counts)
    dphi = inputs.wrap_phi(phi - np.repeat(jet_phi, counts))
    pt = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-8)
    energy = np.maximum(p[:, 3], 1e-8)
    x = np.column_stack((
        np.clip((np.log(pt)-1.7)*.7, -5, 5), np.clip((np.log(energy)-2)*.7, -5, 5),
        np.clip((np.log(pt/np.repeat(jet_pt, counts))+4.7)*.7, -5, 5),
        np.clip((np.log(energy/np.repeat(jet_e, counts))+4.7)*.7, -5, 5),
        np.clip((np.hypot(deta, dphi)-.2)*4, -5, 5), raw[:, 4:10],
        np.tanh(raw[:, 10]), np.clip(raw[:, 11], 0, 1), np.tanh(raw[:, 12]),
        np.clip(raw[:, 13], 0, 1), deta, dphi, p,
    )).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite transformed inputs")
    return x


@dataclass
class Sample:
    role: str
    ids: np.ndarray
    labels: np.ndarray
    pt: np.ndarray
    offsets: np.ndarray
    particles: np.ndarray

    def batch(self, ix, device):
        import torch
        indices = np.atleast_1d(ix)
        starts = self.offsets[indices]
        lengths = self.offsets[indices+1] - starts
        slots = np.arange(max(16, int(lengths.max())))[None, :]
        valid = slots < lengths[:, None]
        rows = self.particles[np.where(valid, starts[:, None]+slots, 0)]
        rows[~valid] = 0
        packed = torch.from_numpy(rows.transpose(0, 2, 1).copy()).to(device)
        return packed[:, :17], packed[:, 17:], torch.from_numpy(valid[:, None, :]).to(device)


def _mini(labels, pt, role):
    selected = []
    groups = [(200, np.inf)] if role == "train" else BINS.values()
    for lo, hi in groups:
        for k in range(6):
            ix = np.flatnonzero((labels == k) & (pt >= lo) & (pt < hi))
            count = 64 if role == "train" else 16
            if len(ix) < count:
                raise ValueError("Insufficient miniature coverage")
            selected.extend(ix[:count])
    return np.sort(selected)


def load(bundle: Path, role, view, mini=False):
    if role not in d.ROLES or view not in d.VIEWS:
        raise PermissionError("Only one registered development view may be loaded")
    m, b = registered(bundle)
    positions, labels, pts, keys = [], [], [], []
    for row, s in zip(m["files"], b["shards"], strict=True):
        if row["role"] != role:
            continue
        i = s["index"]
        path = files.verified(bundle, s["views"][view], f"{view}_{i:03d}.npz")
        entries = split_registry.unpack_entries(row["mask"], row["source"]["entries"])
        with np.load(path, allow_pickle=False) as arrays:
            y, pt = arrays["labels"], arrays["pt"]
            if (set(arrays.files) != {"entries", "pt", "values", "offsets", "labels"}
                    or not np.array_equal(arrays["entries"], entries)
                    or y.shape != entries.shape or y.dtype != np.int64
                    or pt.shape != y.shape or not np.isfinite(pt).all() or np.any(pt < 200)
                    or np.bincount(y, minlength=6).tolist() != row["counts"]):
                raise ValueError("Membership or scalar fields differ")
        positions.append((path, len(y)))
        labels.append(y)
        pts.append(pt)
        keys.append(np.column_stack((np.full_like(entries, i), entries)))
    y, pt, ids = np.concatenate(labels), np.concatenate(pts), np.concatenate(keys)
    if np.bincount(y, minlength=6).tolist() != b["counts"][role]:
        raise ValueError("Class quotas differ")
    chosen = _mini(y, pt, role) if mini else np.arange(len(y))
    lengths, values = [], []
    start = 0
    for path, n in positions:
        ix = chosen[(chosen >= start) & (chosen < start+n)] - start
        start += n
        if not len(ix):
            continue
        with np.load(path, allow_pickle=False) as arrays:
            offsets, particles = arrays["offsets"], arrays["values"].T
        if (offsets.shape != (n+1,) or offsets[0] != 0 or offsets[-1] != len(particles)
                or np.any(np.diff(offsets) <= 0) or particles.dtype != np.float32):
            raise ValueError("Invalid particle layout")
        count = np.diff(offsets)[ix]
        local = np.cumsum(np.r_[0, count], dtype=np.int64)
        if len(ix) < n:
            particles = np.concatenate([particles[offsets[j]:offsets[j+1]] for j in ix])
        lengths.append(count)
        values.append(_features(particles, local))
    return Sample(role, ids[chosen], y[chosen], pt[chosen],
                  np.cumsum(np.r_[0, np.concatenate(lengths)], dtype=np.int64),
                  np.concatenate(values))
