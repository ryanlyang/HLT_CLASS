"""Materialize aligned trigger views in bounded batches, without opening public test files."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import awkward as ak
import numpy as np

from . import data as d, population as pop, public_data as src
from .recovery_inputs import CANDIDATE, reader, salience_views
from ..run3_pilot import contracts as files


def payload(ref):
    return {k:ref[k] for k in ("name", "bytes", "sha256")}


def offline_path(bundle, s):
    if s["role"] not in d.ROLES:
        raise PermissionError("Only public development shards are allowed")
    return files.verified(bundle, s["payload"], f"offline_{s['index']:03d}.npz")


def mini_indices(bundle, manifest):
    choices = {}
    for role in d.ROLES:
        ys, pts, sizes = [], [], []
        for s in manifest["shards"]:
            if s["role"] != role:
                continue
            with np.load(offline_path(bundle, s), allow_pickle=False) as a:
                ys.append(a["labels"])
                pts.append(a["pt"])
                sizes.append((s["index"], len(ys[-1])))
        ix = pop._mini(np.concatenate(ys), np.concatenate(pts), role)
        first = 0
        for i, n in sizes:
            local = ix[(ix >= first) & (ix < first+n)]-first
            if len(local):
                choices[i] = local
            first += n
    return choices


def slice_rows(a, ix):
    if ix is None:
        return a
    bounds = a["offsets"]
    counts = np.diff(bounds)[ix]
    return dict(**{k:a[k][ix] for k in ("labels", "pt", "eta", "phi", "entries")},
                values=np.concatenate([a["values"][:, bounds[j]:bounds[j+1]] for j in ix], axis=1),
                offsets=np.cumsum(np.r_[0, counts], dtype=np.int64))


def generate(a, recipe, flip):
    script, weights = recipe
    views = {k: [] for k in d.PRESETS}
    for first in range(0, len(a["labels"]), 1024):
        last = min(first+1024, len(a["labels"]))
        off = a["offsets"][first:last+1]
        raw = a["values"][:, off[0]:off[-1]]
        counts = np.diff(off)
        arr = {"part_"+name: ak.unflatten(x, counts) for name, x in zip(src.FIELDS, raw, strict=True)}
        arr.update({"jet_"+k: a[k][first:last] for k in ("eta", "phi", "pt")})
        arr["jet_nparticles"] = counts
        generated = d.transform(ak.Array(arr), script, weights, flip)
        for name in views:
            views[name].append(generated[name])
    return {name:dict(offsets=np.cumsum(np.r_[0, np.concatenate([n for n,_ in parts])],
                                        dtype=np.int64),
                      values=np.concatenate([v for _,v in parts]).T)
            for name, parts in views.items()}


def halfway(a, h, key, i):
    def particles(view, j):
        start, end = view["offsets"][j:j+2]
        return reader.Particles(view["values"][:, start:end].T)
    out = np.empty_like(h["values"])
    for j, entry in enumerate(a["entries"]):
        jet = reader.Jet(f"{key}:{i}:{int(entry)}", int(a["labels"][j]),
                         particles(h, j), particles(a, j))
        shell = salience_views.build_view(jet, u=Fraction(1), f=Fraction(1, 2), candidate=CANDIDATE)
        start, end = h["offsets"][j:j+2]
        if len(shell) != end-start:
            raise ValueError("Intermediate view changed cardinality")
        out[:, start:end] = shell.values.T
    return dict(offsets=h["offsets"], values=out)


def make_one(args):
    bundle, dest, recipe, key, row, s, ix, half = args
    i = s["index"]
    with np.load(offline_path(bundle, s), allow_pickle=False) as arrays:
        a = dict(arrays)
    if (not np.array_equal(a["entries"], src.unpack(row))
            or np.bincount(a["labels"], minlength=6).tolist() != row["counts"]
            or a["offsets"][-1] != s["particles"]):
        raise ValueError("Source membership mismatch")
    a = slice_rows(a, ix)
    meta = {k:a[k] for k in ("labels", "entries", "pt")}
    if half:
        path = files.verified(dest/"views", payload(s["direct"]), f"direct_{i:03d}.npz")
        with np.load(path, allow_pickle=False) as f:
            h = dict(f)
        if any(not np.array_equal(h[k], v) for k,v in meta.items()):
            raise ValueError("Unpaired Direct view")
        views = {"half": halfway(a, h, key, i)}
    else:
        views = generate(a, d.load_recipe(recipe), s["flip"])
        if ix is not None:
            views["offline"] = {k:a[k] for k in ("offsets", "values")}
    refs = {}
    for name, v in views.items():
        ref = d._save(dest/("half" if half else "views")/f"{name}_{i:03d}.npz", **meta, **v)
        refs[name] = dict(ref, particles=int(v["offsets"][-1]), maximum=int(np.diff(v["offsets"]).max()))
    if not half and ix is None:
        refs["offline"] = dict(s["payload"], particles=s["particles"], maximum=s["maximum"])
    return dict(index=i, role=s["role"], views=refs, counts=np.bincount(a["labels"], minlength=6).tolist(),
                mask=d.split_registry.pack_entries(meta["entries"], row["source"]["entries"]))


def manifest_kind(half):
    return "PUBLIC_DIRECT_HALF" if half else "PUBLIC_VIEWS"


def load(root, spec, half=False):
    kind = "half" if half else "views"
    b = d.read(root/kind/"manifest.json", d.PREFIX+manifest_kind(half)+"/v1")
    parents = dict(spec=spec["content_hash"])
    if half:
        parents["views"] = load(root, spec)["content_hash"]
    if b["parents"] != parents or b["final_test_accessed"]:
        raise ValueError("Mismatched public views")
    if any(s["role"] not in d.ROLES for s in b["shards"]):
        raise PermissionError("Unapproved role")
    for role in d.ROLES:
        counts = np.sum([s["counts"] for s in b["shards"] if s["role"] == role], axis=0)
        if counts.tolist() != spec["recipe"]["quotas"][role]:
            raise ValueError("Incomplete public views")
    return b


def prepare(bundle, root, recipe, manifest, spec, workers, half=False):
    started = perf_counter()
    kind = "half" if half else "views"
    (root/kind).mkdir(exist_ok=False)
    mini = spec["recipe"]["mode"] == "mini"
    choices = mini_indices(bundle, manifest) if mini else None
    parents = dict(spec=spec["content_hash"])
    direct = {}
    if half:
        original = load(root, spec)
        parents["views"] = original["content_hash"]
        if spec["recipe"]["half_shell"] != "direct":
            raise ValueError("DE050 requires the Direct shell")
        direct = {r["index"]:r["views"]["direct"] for r in original["shards"]}
    args = [(bundle, root, recipe, manifest["content_hash"], row, dict(s, direct=direct.get(i)),
             choices[i] if mini else None, half)
            for i,(row,s) in enumerate(zip(manifest["files"], manifest["shards"], strict=True))
            if not mini or i in choices]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(make_one, args):
            rows.append(item)
            print(f"{kind} {len(rows)}/{len(args)} {perf_counter()-started:.1f}s", flush=True)
    b = d.record(manifest_kind(half), parents, shards=rows, seconds=perf_counter()-started)
    d.write_immutable_json(root/kind/"manifest.json", b)
    load(root, spec, half)
