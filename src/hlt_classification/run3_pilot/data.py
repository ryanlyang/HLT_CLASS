"""Build a portable, lossless subset of the paired ScoutingAK8 sample."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import (
    load_json, sha256_file, validate_content_hash, with_content_hash, write_immutable_json,
)
from ..scouting import audit, labels, schema, splits, streaming
from ..scouting.contracts import require_role_access


SOURCE = "a3aa7f1008a2f0a6fa3429646b1185d7407903656e49f712bfe2386f78da7f28"
SPLIT = "d951fe9450d83433cf09bb6181a29065b9a7ae94732f8e4dff00b638f61b3465"
CONTRACT = "SCOUTING_RUN3_PILOT_DATA/v1"
NAMES = ("QCD", "X_bb", "X_cc", "X_ss", "X_qq", "X_gg")
IDS = tuple(schema.CLASS_TO_INDEX[name.replace("_", "")] for name in NAMES)
QUOTAS = {"train": (400_000,) + (40_000,) * 5, "validation": (75_000,) + (5_000,) * 5}
SEED = 12345
SCALARS = sorted(set(schema.BASELINE_BRANCHES + schema.LABEL_BRANCHES + schema.OBSERVER_BRANCHES))


def parents(root, work):
    """Use the canonical 15-way file allocation before projecting to six classes."""
    source_path, split_path = work / "source.json", work / "split.json"
    if not source_path.exists():
        src = audit.audit_source_inventory(root, streaming.discover_root_files(root))
        write_immutable_json(source_path, src)
    source = load_json(source_path)
    if validate_content_hash(source, expected_contract=audit.SOURCE_MANIFEST_CONTRACT,
                             expected_schema_version=audit.SOURCE_MANIFEST_VERSION) != SOURCE:
        raise ValueError("Unexpected ScoutingAK8 source inventory")
    records = [splits.source_file_record_from_manifest_row(r) for r in source["files"]]
    if not split_path.exists():
        split = splits.build_split_manifest(records, source_manifest_sha256=SOURCE)
        write_immutable_json(split_path, split)
    split = load_json(split_path)
    if splits.validate_split_manifest(split, source_manifest_sha256=SOURCE,
                                      expected_inventory=records) != SPLIT:
        raise ValueError("File allocation differs from the pilot lock")
    return split


def select(role, populations, quotas):
    """Draw once from each class across a whole role, preserving file/entry order."""
    require_role_access(role, branch_read=True)
    counts = list(map(len, populations))
    y = np.concatenate(populations)
    kept = np.full(len(y), -1, dtype=np.int8)
    for label, (old, target) in enumerate(zip(IDS, quotas, strict=True)):
        eligible = np.flatnonzero(y == old)
        if target > len(eligible):
            raise ValueError(f"Insufficient {role} rows for {NAMES[label]}")
        rng = np.random.Generator(np.random.PCG64([SEED, int(role == "validation"), old]))
        kept[rng.choice(eligible, size=target, replace=False)] = label
    return [(np.flatnonzero(a >= 0), a[a >= 0]) for a in np.split(kept, np.cumsum(counts)[:-1])]


def population(root, role, record):
    require_role_access(role, branch_read=True)
    path = root / record.path
    if path.resolve() != path or sha256_file(path) != record.sha256:
        raise ValueError(f"Source file differs: {path}")
    with uproot.open(path) as handle:
        a = handle[schema.TREE_NAME].arrays(schema.BASELINE_BRANCHES + schema.LABEL_BRANCHES,
                                           library="np", how=dict)
    y = np.where(labels.baseline_mask(a), labels.multiclass_labels(a), -1)
    if len(y) != record.raw_entries or tuple(np.bincount(y[y >= 0], minlength=15)) != record.class_counts:
        raise ValueError("Class inventory changed")
    return y


def flatten(a, entries, y):
    """Preserve native field values and multiplicities, including lost tracks."""
    result = {k: ak.to_numpy(a[k]) for k in SCALARS}
    result.update(source_entry=entries.astype(np.int64), class_id=y)
    if (not labels.baseline_mask(result).all()
            or not np.array_equal(labels.multiclass_labels(result), np.asarray(IDS)[y])):
        raise ValueError("Paired selection/label drift")
    if any(audit.collection_length_diagnostics(a).values()):
        raise ValueError("Jagged particle counts differ")
    for name in a.keys() - set(SCALARS):
        result[name] = ak.to_numpy(ak.flatten(a[name]))
    for k, arr in result.items():
        if arr.ndim != 1 or np.ma.is_masked(arr) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid native column {k}")
    return result


def write_shard(dest, columns):
    """Never replace existing bytes. Validate all decompressed columns before linking."""
    # Hard links keep the original file's Windows ACL. Create the file in the
    # destination directory so it inherits the bundle's access rules.
    fd, temp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream, ZipFile(
            stream, "w", compression=ZIP_DEFLATED, compresslevel=1
        ) as archive:
            for name, column in sorted(columns.items()):
                with archive.open(name + ".npy", "w") as handle:
                    np.lib.format.write_array(handle, column, allow_pickle=False)
        with np.load(temp, allow_pickle=False) as saved:
            if set(saved.files) != set(columns):
                raise ValueError("Missing pilot column")
            for name, arr in columns.items():
                copy = saved[name]
                if copy.dtype != arr.dtype or copy.shape != arr.shape or copy.tobytes() != arr.tobytes():
                    raise ValueError(f"Round trip differs for {name}")
        digest = sha256_file(temp)
        if dest.exists():
            if dest.is_symlink() or sha256_file(dest) != digest:
                raise FileExistsError(f"Conflicting pilot file {dest}")
        else:
            os.link(temp, dest)
        return digest
    finally:
        os.unlink(temp)


def pack_file(task):
    root, out, role, index, record, entries, y = task
    require_role_access(role, branch_read=True)
    path = root / record.path
    name = f"{role}_{index:02d}.npz"
    with uproot.open(path) as handle:
        tree = handle[schema.TREE_NAME]
        branches = sorted(k for k in tree.keys() if k.startswith(tuple(
            prefix + "_" for prefix in schema.COLLECTION_FIELDS)))
        if any(sum(k.startswith(prefix + "_") for k in branches) != n
               for prefix, n in schema.COLLECTION_FIELDS.items()):
            raise ValueError("Unexpected ScoutingAK8 collection inventory")
        chunks = []
        for a, report in tree.iterate(SCALARS + branches, how=dict, report=True, step_size=16384):
            start, stop = report.tree_entry_start, report.tree_entry_stop
            lo, hi = np.searchsorted(entries, [start, stop])
            if lo < hi:
                rows = entries[lo:hi] - start
                chunks.append(flatten({k: arr[rows] for k, arr in a.items()}, entries[lo:hi], y[lo:hi]))
    if sha256_file(path) != record.sha256:
        raise ValueError("Raw file changed while packing")
    columns = {k: np.concatenate([c.pop(k) for c in chunks]) for k in tuple(chunks[0])}
    if not np.array_equal(columns["source_entry"], entries):
        raise ValueError("Source entry coverage differs")
    digest = write_shard(out / name, columns)
    return dict(path=name, role=role, source=record.path, source_sha256=record.sha256,
                bytes=(out / name).stat().st_size, sha256=digest, rows=len(y),
                counts=np.bincount(y, minlength=len(NAMES)).tolist())


def prepare(root, work, workers=2):
    root, work = Path(root).resolve(strict=True), Path(work).resolve()
    if work.is_relative_to(root) or not 1 <= workers <= 4:
        raise ValueError("Use a separate output directory and 1 to 4 workers")
    split = parents(root, work)
    out = work / "bundle"
    out.mkdir(exist_ok=True)
    if out.resolve() != out:
        raise ValueError("Unexpected linked output")
    modules = (Path(__file__), *(Path(m.__file__) for m in (schema, labels, splits, audit, streaming)))
    source = {p.name: sha256_file(p) for p in modules}
    tasks = []
    for role, quotas in QUOTAS.items():
        files = splits.role_records(split, role)
        print(f"Checking {len(files)} {role} files...", flush=True)
        chosen = select(role, [population(root, role, r) for r in files], quotas)
        for index, (record, (entries, y)) in enumerate(zip(files, chosen, strict=True)):
            if len(entries):
                tasks.append((root, out, role, index, record, entries, y))
    shards = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(pack_file, tasks):
            shards.append(row)
            print(f"{len(shards)}/{len(tasks)} {row['path']} {row['rows']:,} pairs", flush=True)
    for role, quotas in QUOTAS.items():
        if tuple(np.sum([r["counts"] for r in shards if r["role"] == role], axis=0)) != quotas:
            raise ValueError(f"Incorrect {role} counts")
    if source != {p.name: sha256_file(p) for p in modules}:
        raise ValueError("Preparation source changed")
    report = with_content_hash(dict(
        contract=CONTRACT, schema_version=1, parents=dict(source=SOURCE, split=SPLIT),
        code_sha256=source, versions=dict(numpy=np.__version__, awkward=ak.__version__, uproot=uproot.__version__),
        tree=schema.TREE_NAME, seed=SEED, classes=NAMES, quotas=QUOTAS, shards=shards,
        selection="PCG64 without replacement per role/class, no pT weighting",
        final_test_included=False, event_independence_verified=False,
    ))
    write_immutable_json(out / "manifest.json", report)
    print(f"Verified {sum(r['rows'] for r in shards):,} pairs, "
          f"{sum(r['bytes'] for r in shards) / 2**30:.2f} GiB, {report['content_hash']}")
    return report
