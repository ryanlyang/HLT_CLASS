"""Select five million public jets. Only development rows can become particle arrays."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np

from . import data as d, public_source as p

RECIPE = Path("artifacts/jetclass2_loukas_trigger_check_v1/source")
RAW = (0, 1, 2, 3, 9)
FIELDS = d.schema.PARTICLE_FIELDS


def labels(a, kind):
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError("Expected integer raw labels")
    if kind == "QCD" and np.isin(a, d.schema.QCD_IDS).all():
        return np.zeros(len(a), np.int64)
    if kind != "Res2P" or np.any((a < 0) | (a > 14)):
        raise ValueError("Unexpected public sample or labels")
    mapping = np.full(15, -1, np.int64)
    mapping[list(RAW)] = np.arange(1, 6)
    return mapping[a]


def choose(groups, goal, ri):
    """Thin QCD uniformly to the public 7:5 ratio before filtering and subsampling."""
    rng = np.random.default_rng([p.SEED, ri, 33])
    nq = sum(len(y) for kind, y in groups if kind == "QCD")
    ns = sum(len(y) for kind, y in groups if kind == "Res2P")
    if nq*5 < ns*7 or not ns or ns % 5:
        raise ValueError("Incomplete source mix")
    y = np.concatenate([a for _, a in groups])
    possible = np.flatnonzero(y >= 0)
    qcd = np.flatnonzero(y == 0)
    if len(qcd) != nq:
        raise ValueError("QCD label mismatch")
    omit = rng.choice(qcd, nq-ns*7//5, replace=False)
    possible = np.setdiff1d(possible, omit, assume_unique=True)
    keep = np.zeros(len(y), bool)
    keep[rng.choice(possible, goal, replace=False)] = True
    return [np.flatnonzero(x) for x in np.split(keep, np.cumsum([len(a) for _, a in groups])[:-1])]


def select(root, rows, role):
    import pyarrow.parquet as pq
    groups = []
    for row in rows:
        if row["role"] != role:
            raise ValueError("Source split mismatch")
        path = p.verify(root/"parquet"/row["name"], row)
        a = pq.ParquetFile(path).read(columns=["jet_label"])["jet_label"].to_numpy()
        if len(a) != row["entries"]:
            raise ValueError("Unexpected source length")
        groups.append((row["kind"], labels(a, row["kind"])))
    indices = choose(groups, p.SIZES[role], list(p.SIZES).index(role))
    return [dict(source=row, mask=d.split_registry.pack_entries(ix, len(y)),
                 counts=np.bincount(y[ix], minlength=6).tolist())
            for row, (_, y), ix in zip(rows, groups, indices, strict=True)]


def unpack(row):
    return d.split_registry.unpack_entries(row["mask"], row["source"]["entries"])


def pack(args):
    root, i, row = args
    s = row["source"]
    if s["role"] not in d.ROLES:
        raise PermissionError("Only TRAIN and validation particles may be packed")
    import pyarrow.parquet as pq
    src = p.verify(root/"parquet"/s["name"], s)
    entries = unpack(row)
    fields = ["part_"+x for x in FIELDS] + ["part_deta", "jet_label", "jet_pt",
                                            "jet_eta", "jet_phi", "jet_nparticles"]
    a = ak.from_arrow(pq.ParquetFile(src).read(columns=fields, use_threads=False))
    if len(a) != s["entries"]:
        raise ValueError("Public row count changed")
    selected = ak.to_packed(a[entries])
    y = labels(ak.to_numpy(selected.jet_label), s["kind"])
    if np.bincount(y, minlength=6).tolist() != row["counts"]:
        raise ValueError("Label counts changed")
    pt, eta, phi = [ak.to_numpy(selected["jet_"+k]) for k in ("pt", "eta", "phi")]
    if not np.isfinite([pt, eta, phi]).all() or np.any(pt < 200):
        raise ValueError("Outside public pT support or nonfinite jet")
    script, _ = d.load_recipe(RECIPE)
    first = selected[:20000]
    particle_eta = np.arcsinh(first.part_pz / np.hypot(first.part_px, first.part_py))
    flip = bool(script["detect_deta_flip"](first, particle_eta))
    counts, values = d.pack(selected, "part_", selected.jet_nparticles)
    path = root/"bundle"/f"offline_{i:03d}.npz"
    ref = d._save(path, entries=entries, pt=pt, eta=eta, phi=phi, labels=y, values=values.T,
                  offsets=np.cumsum(np.r_[0, counts], dtype=np.int64))
    return dict(index=i, role=s["role"], payload=ref, flip=flip, maximum=int(counts.max()),
                particles=int(counts.sum()))


def build(root=p.ROOT, workers=2, wait=False):
    import time
    import pyarrow
    rows = p.inventory(root)
    bundle = root/"bundle"
    bundle.mkdir(exist_ok=True)
    groups, summary, shards = [], {}, []
    deadline = time.monotonic()+3600
    for role, n in p.SIZES.items():
        sources = [r for r in rows if r["role"] == role]
        while wait and not all((root/"parquet"/r["name"]).is_file() for r in sources):
            if time.monotonic() > deadline:
                raise TimeoutError("Waiting for verified downloads")
            time.sleep(5)
        selected = select(root, sources, role)
        counts = np.sum([r["counts"] for r in selected], axis=0).tolist()
        if min(counts) <= 0 or sum(counts) != n:
            raise ValueError("Incomplete split")
        summary[role] = counts
        print(role, counts, n, flush=True)
        start = len(groups)
        groups.extend(selected)
        if role in d.ROLES:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for item in pool.map(pack, [(root, start+i, r) for i,r in enumerate(selected)]):
                    shards.append(item)
                    print(item["index"], item["payload"]["name"], item["payload"]["bytes"], flush=True)
    parents = dict(inventory=p.INDEX_SHA, script=d.SCRIPT, model=d.MODEL,
                   **{m.stem: d.sha256_file(m) for m in map(Path, [__file__, p.__file__, d.__file__,
                       d.reader.__file__, d.schema.__file__, d.split_registry.__file__])})
    membership = d.record("PUBLIC_MEMBERSHIP", parents, dataset=p.DATASET, revision=p.REVISION,
                          files=groups, classes=list(d.NAMES), sizes=p.SIZES, counts=summary,
                          qcd_to_res2p_before_filter=[7, 5], seed=p.SEED, raw_signal=list(RAW),
                          raw_qcd=list(d.schema.QCD_IDS), pt_cut=None, final_test_labels_for_membership_only=True,
                          event_independence_verified=False)
    d.write_immutable_json(root/"membership.json", membership)
    manifest = d.record("PUBLIC_INPUTS", dict(membership=membership["content_hash"], **parents),
                        files=groups[:len(shards)], fields=list(FIELDS), classes=list(d.NAMES),
                        shards=shards, counts={k: summary[k] for k in d.ROLES}, revision=p.REVISION,
                        pyarrow=pyarrow.__version__, numpy=np.__version__, awkward=ak.__version__)
    d.write_immutable_json(bundle/"manifest.json", manifest)
    print("PUBLIC INPUTS VERIFIED", manifest["content_hash"], flush=True)


def registered(bundle, key):
    b = d.read(bundle/"manifest.json", d.PREFIX+"PUBLIC_INPUTS/v1", key)
    if (b["revision"] != p.REVISION or b["parents"]["inventory"] != p.INDEX_SHA
            or b["parents"]["model"] != d.MODEL or b["parents"]["script"] != d.SCRIPT
            or b["classes"] != list(d.NAMES) or b["fields"] != list(FIELDS) or b["final_test_accessed"]):
        raise ValueError("Unregistered public inputs")
    for i, (r, s) in enumerate(zip(b["files"], b["shards"], strict=True)):
        if (s["index"] != i or s["role"] not in d.ROLES or r["source"]["role"] != s["role"]
                or len(unpack(r)) != sum(r["counts"]) or s["payload"]["name"] != f"offline_{i:03d}.npz"):
            raise ValueError("Invalid development shard")
    for role in d.ROLES:
        counts = np.sum([r["counts"] for r in b["files"] if r["source"]["role"] == role], axis=0)
        if counts.tolist() != b["counts"][role] or sum(counts) != p.SIZES[role]:
            raise ValueError("Split inventory differs")
    return b
