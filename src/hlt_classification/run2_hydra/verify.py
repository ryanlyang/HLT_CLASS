"""Destination-side verification using a reviewed digest and the frozen identities."""
from pathlib import Path

import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import data
from ..run2_inputs import membership
from . import bundle, development


def _inventory(files, roles):
    for ref in files:
        sha = ref["sha256"]
        for start in range(0, ref["rows"], bundle.BLOCK):
            for role in development.ROLES:
                indices = roles[role][sha]
                lo, hi = np.searchsorted(indices, [start, start + bundle.BLOCK])
                if lo != hi:
                    key = f"{role}/{sha}_{start:09d}.npz"
                    yield dict(path=key, source=sha, start=start, role=role, rows=int(hi-lo)), indices[lo:hi]


def _check_arrays(a, entries, labels):
    names = {"entry", "labels", *bundle.AXES}
    for prefix, fields in bundle.FIELDS.items():
        names.add("n_" + prefix)
        names.update(prefix + "_" + k for k in fields)
    if set(a) != names:
        raise ValueError("Unexpected fields in shard")
    if (a["entry"].dtype != np.dtype("<u8") or a["labels"].dtype != np.dtype("i1")
            or not np.array_equal(a["entry"], entries) or not np.array_equal(a["labels"], labels)):
        raise ValueError("Shard identity or labels changed")
    for name in bundle.AXES:
        if a[name].shape != entries.shape or not np.isfinite(a[name]).all():
            raise ValueError("Invalid jet axis")
    bundle.unpack(a)


def verify(metadata, selection, destination, expected_hash):
    """Re-derive both roles. Verify every shard without access to any ROOT files."""
    index = development.prepare(metadata, selection, verify_only=True)
    source = data.foundation(metadata)
    root = Path(destination).absolute()
    doc = cache.load_json(membership.checked_path(root, "bundle.json"))
    cache.validate_content_hash(doc, expected_contract=bundle.CONTRACT)
    parents = dict(development=index["content_hash"], builder=cache.sha256_file(bundle.__file__),
                   membership=source["content_hash"], inputs=source["input_contract"]["content_hash"])
    if (doc["content_hash"] != expected_hash or doc["parents"] != parents
            or doc["identity_sha256"] != index["identity_sha256"] or doc["schema_version"] != 1
            or doc["final_test_inference_sealed"] is not True
            or doc["counts"] != dict(train=development.TRAIN, validation=development.VALIDATION)):
        raise ValueError("Wrong bundle, membership, input or source digest")
    roles = {r: cache.load_npz_arrays(membership.checked_path(selection, r + ".npz"))
             for r in development.ROLES}
    files = source["files"]
    refs = {r["sha256"]: r for r in files}
    current = None
    for record, (required, entries) in zip(doc["shards"], _inventory(files, roles), strict=True):
        if {k: record[k] for k in required} != required:
            raise ValueError("Unexpected development shard")
        sha = required["source"]
        if current != sha:
            members = data.membership_arrays(metadata, refs[sha])
            current = sha
        path = membership.checked_path(root, required["path"])
        if path.stat().st_size != record["bytes"] or cache.sha256_file(path) != record["sha256"]:
            raise ValueError("Shard checksum mismatch")
        _check_arrays(cache.load_npz_arrays(path), entries, members["labels"][entries])
    return doc
