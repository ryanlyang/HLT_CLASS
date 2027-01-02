"""Authenticated, canonical rows for the 3M Oscar-supervised study.

The data transfer and the Oscar package are independent trust roots. Derive
the identity/label join from membership, never from a prediction file.
"""
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old, data
from ..run2_inputs.membership import checked_path
from ..run3_hydra.population import Index
from . import bundle, development, oscar, verify

PARTICLES = "a577c9e8c6c3156dd8a96bb46608d680d615cd3ce21fc6c75779f1073d363523"
TEACHERS = "9dee94e2f716e3332abb789274ec611a9ce313f138232bd3dcfe4c2105ed4015"
INDEX = "bd12e75132edef1b0df17b910165f962a16710330ec31f6398bed747086a39b2"


@dataclass(frozen=True)
class Shard:
    record: dict
    offset: int
    entries: np.ndarray
    labels: np.ndarray

    def read(self, root):
        """Verify the same bytes we deserialize, with no reopen between checks."""
        ref = self.record
        if ref["role"] not in development.ROLES:
            raise PermissionError("Sealed role")
        raw = checked_path(root, ref["path"]).read_bytes()
        if len(raw) != ref["bytes"] or cache.sha256_bytes(raw) != ref["sha256"]:
            raise ValueError("Changed shard " + ref["path"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        verify._check_arrays(arrays, self.entries, self.labels)
        return arrays


@dataclass
class Study:
    particles: Path
    package: Path
    teachers: dict
    index: dict
    rows: dict
    shards: dict

    @classmethod
    def open(cls, metadata, particles, package):
        teachers = oscar.verify(package, TEACHERS)
        selected = checked_path(package, "index")
        index = development.prepare(metadata, selected, verify_only=True)
        doc = cache.load_json(checked_path(particles, "bundle.json"))
        cache.validate_content_hash(doc, expected_contract=bundle.CONTRACT)
        parents = dict(development=INDEX, builder=cache.sha256_file(bundle.__file__),
                       membership=old.MEMBERSHIP, inputs=index["parents"]["inputs"])
        if (index["content_hash"] != INDEX or teachers["parents"]["development"] != INDEX
                or doc["content_hash"] != PARTICLES or doc["parents"] != parents
                or doc["identity_sha256"] != index["identity_sha256"]
                or teachers["identities"] != index["identity_sha256"]
                or doc["counts"] != dict(train=development.TRAIN, validation=development.VALIDATION)
                or doc["final_test_inference_sealed"] is not True):
            raise ValueError("Development, teacher or particle lineage differs")
        roles = {r: cache.load_npz_arrays(checked_path(selected, r + ".npz"))
                 for r in development.ROLES}
        files = data.foundation(metadata)["files"]
        if [f["sha256"] for f in files] != sorted(roles["train"]):
            raise ValueError("Noncanonical source order")
        refs = {f["sha256"]: f for f in files}
        rows = {r: Index(r, np.empty(n, "S64"), np.empty(n, np.int64))
                for r, n in doc["counts"].items()}
        shards = {r: [] for r in rows}
        offsets = dict.fromkeys(rows, 0)
        active = None
        for record, (expected, entries) in zip(doc["shards"], verify._inventory(files, roles), strict=True):
            if {k: record[k] for k in expected} != expected:
                raise ValueError("Noncanonical shard order")
            role, sha = expected["role"], expected["source"]
            if active != sha:
                labels = data.membership_arrays(metadata, refs[sha])["labels"]
                active = sha
            start = offsets[role]
            stop = start + len(entries)
            rows[role].ids[start:stop] = data.identity_keys(sha, entries)
            rows[role].labels[start:stop] = labels[entries]
            shards[role].append(Shard(record, start, entries, labels[entries]))
            offsets[role] = stop
        if offsets != doc["counts"]:
            raise ValueError("Incomplete particle inventory")
        for role, population in rows.items():
            if population.proof()["counts"] != index["recipe"]["quotas"][role]:
                raise ValueError("Role coverage differs")
        return cls(Path(particles), Path(package), teachers, index, rows, shards)

    def parents(self, stage, source):
        if stage not in oscar.TEACHERS:
            raise ValueError("Unknown imported teacher")
        info = self.teachers["models"][stage]
        return dict(package=TEACHERS, development=INDEX, bundle=PARTICLES, source=source,
                    checkpoint=info["checkpoint"]["sha256"], fit=info["fit"],
                    selected=info["selected"], validation=info["predictions"]["sha256"],
                    inputs=self.index["parents"]["inputs"], identities=self.teachers["identities"])
