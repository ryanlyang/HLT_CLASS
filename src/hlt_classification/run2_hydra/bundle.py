"""Lossless Run 2 development shards. Keep native fields for target construction."""
from __future__ import annotations

import io
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from ..data import cache_contracts as cache
from ..run2_campaign import data
from ..run2_inputs import contracts as inputs, membership
from . import development

CONTRACT = "RUN2_CMS_HYDRA_SHARDS/v1"
BLOCK = 32768
READ = 1024
AXES = ("hlt_jet_eta", "hlt_jet_phi", "jet_eta", "jet_phi", "jet_pt")
TRACK = inputs.P4 + (
    "deta", "dphi", "charge", "isElectron", "isMuon", "isChargedHadron",
    "d0val", "d0err", "dzval", "dzerr", "btagEtaRel", "btagPtRatio",
    "btagPParRatio", "normchi2", "quality", "lostInnerHits",
)
NEUTRAL = ("isNeutralHadron", "isPhoton")
EXTRA = ("vtxAss", "btagSip3dVal", "btagSip3dSig", "btagJetDistVal") + inputs.LAYERS
FIELDS = {
    "hlt_part": TRACK + NEUTRAL,
    "part": TRACK + NEUTRAL + EXTRA,
    "losttrack": TRACK + EXTRA,
    "sv": inputs.VERTEX[1:] + ("pt", "ptrel", "deltaR"),
}


def pack(a, entries, labels):
    """Store each jagged column unpadded, with one shared length vector per type."""
    out = {name: np.asarray(a[name]) for name in AXES}
    out.update(entry=np.asarray(entries, dtype="<u8"), labels=np.asarray(labels, dtype="i1"))
    for prefix, fields in FIELDS.items():
        for field in fields:
            name = prefix + "_" + field
            values = ak.Array(a[name])
            counts = ak.to_numpy(ak.num(values))
            if counts.shape != out["entry"].shape or np.any(counts > np.iinfo(np.uint32).max):
                raise ValueError("Invalid jagged range")
            length = out.setdefault("n_" + prefix, counts.astype("<u4"))
            if not np.array_equal(length, counts):
                raise ValueError("Misaligned " + name)
            out[name] = ak.to_numpy(ak.flatten(values), allow_missing=False)
    return out


def unpack(arrays, *, hlt_only=False):
    """Return only native physical columns. Never put identities or labels on this path."""
    out = {}
    for key in AXES[:2] if hlt_only else AXES:
        x = arrays[key]
        if x.ndim != 1 or (out and len(x) != len(out[AXES[0]])):
            raise ValueError("Jet axis length mismatch")
        out[key] = x
    for prefix in ("hlt_part",) if hlt_only else FIELDS:
        counts = arrays["n_" + prefix]
        if counts.dtype != np.dtype("<u4") or counts.shape != out[AXES[0]].shape:
            raise ValueError("Unexpected counts " + prefix)
        for field in FIELDS[prefix]:
            key = prefix + "_" + field
            x = arrays[key]
            if x.ndim != 1 or x.dtype.kind not in "fiub" or int(counts.sum()) != len(x):
                raise ValueError("Unexpected values " + key)
            out[key] = ak.unflatten(x, counts)
    return out


def encode(arrays):
    if any(x.dtype.hasobject for x in arrays.values()):
        raise ValueError("Object payloads forbidden")
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _pieces(tree, members, selected, start, stop):
    """Perform membership cuts inside Uproot, before handing rows to any builder."""
    for lo in range(start, stop, READ):
        hi = min(stop, lo + READ)
        both = np.zeros(hi - lo, bool)
        for indices in selected.values():
            ix = indices[(indices >= lo) & (indices < hi)]
            both[ix - lo] = True
        if not both.any():
            continue
        ix = np.flatnonzero(both) + lo
        a = data.selected_arrays(tree, lo, hi, both)
        if (not np.array_equal(ak.to_numpy(a["jet_label"]), members["jet_label"][ix])
                or not np.all(ak.to_numpy(a["hlt_matched"]))):
            raise ValueError("Membership and ROOT rows disagree")
        for role, indices in selected.items():
            use = np.isin(ix, indices, assume_unique=True)
            if use.any():
                rows = ix[use]
                yield role, pack({k: v[use] for k, v in a.items()}, rows, members["labels"][rows])


def blocks(path, ref, members, selected, *, starts=None):
    """Authenticate the file and all selected roles before reading any particle."""
    if set(selected) != set(development.ROLES):
        raise PermissionError("Only TRAIN and validation are allowed")
    for role, indices in selected.items():
        if (indices.dtype.kind not in "iu" or indices.ndim != 1 or np.any(indices < 0)
                or np.any(indices >= ref["rows"]) or np.any(indices[1:] <= indices[:-1])
                or np.any(members["roles"][indices] != membership.ROLES.index(role))):
            raise ValueError("Outside requested role")
    path = Path(path).absolute()
    if (path.resolve() != path or path.stat().st_size != ref["bytes"]
            or cache.sha256_file(path) != ref["sha256"]):
        raise ValueError("Unauthenticated ROOT file")
    with uproot.open(path, array_cache=None) as f:
        tree = f[ref["tree"]]
        if tree.num_entries != ref["rows"]:
            raise ValueError("Unexpected tree size")
        for start in range(0, ref["rows"], BLOCK) if starts is None else starts:
            if start < 0 or start >= ref["rows"] or start % BLOCK:
                raise ValueError("Block position")
            stop = min(start + BLOCK, ref["rows"])
            local = {r: ix[(ix >= start) & (ix < stop)].astype(np.int64) for r, ix in selected.items()}
            packets = {r: [] for r in selected}
            for role, piece in _pieces(tree, members, local, start, stop):
                packets[role].append(piece)
            for role, parts in packets.items():
                if not len(local[role]):
                    continue
                arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                if not np.array_equal(arrays["entry"], local[role]):
                    raise ValueError("Shard order differs")
                yield start, role, arrays
    if cache.sha256_file(path) != ref["sha256"]:
        raise ValueError("ROOT file changed while reading")


def prepare(metadata, selection, raw, destination):
    """One CPU pass. Each immutable shard has a source, role and membership parent."""
    index = development.prepare(metadata, selection, verify_only=True)
    manifest = data.foundation(metadata)
    roles = {role: cache.load_npz_arrays(membership.checked_path(selection, role + ".npz"))
             for role in development.ROLES}
    output = Path(destination).absolute()
    shards = []
    for ref in manifest["files"]:
        sha = ref["sha256"]
        path = membership.checked_path(raw, ref["path"])
        members = data.membership_arrays(metadata, ref)
        selected = {r: a[sha] for r, a in roles.items()}
        for start, role, arrays in blocks(path, ref, members, selected):
            name = f"{role}/{sha}_{start:09d}.npz"
            payload = encode(arrays)
            target = membership.checked_path(output, name)
            cache.atomic_publish_bytes(target, payload)
            digest = cache.sha256_bytes(payload)
            if cache.sha256_file(target) != digest:
                raise ValueError("Shard write failed")
            shards.append(dict(path=name, source=sha, role=role, rows=len(arrays["entry"]),
                               bytes=len(payload), sha256=digest, start=start))
        print("Verified and packed", sha, flush=True)
    counts = {r: sum(s["rows"] for s in shards if s["role"] == r) for r in roles}
    if counts != dict(train=development.TRAIN, validation=development.VALIDATION):
        raise ValueError("Incomplete bundle")
    doc = cache.with_content_hash(dict(
        contract=CONTRACT, schema_version=1,
        parents=dict(development=index["content_hash"], builder=cache.sha256_file(__file__),
                     membership=manifest["content_hash"], inputs=manifest["input_contract"]["content_hash"]),
        shards=shards, counts=counts, identity_sha256=index["identity_sha256"],
        final_test_inference_sealed=True,
    ))
    cache.write_immutable_json(membership.checked_path(output, "bundle.json"), doc)
    return doc
