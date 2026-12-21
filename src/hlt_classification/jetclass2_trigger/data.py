"""Build paired training/development inputs from the two frozen trigger presets."""
from __future__ import annotations

import hashlib
import io
import platform
from zipfile import ZIP_DEFLATED, ZipFile
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import (
    atomic_publish_bytes, sha256_file, validate_content_hash, with_content_hash,
    write_immutable_json,
)
from ..jetclass2_delphes import inventory, reader, schema, splits, split_registry

SCOPE = "eeb0b1a055212a071e1f5f95063112d96e4c533bbb54d311f6c969d8b1592ad2"
EXAMPLE = "ade3dd4d340e258959599fc12acace1bac7c6289cdd764b86b5934b68f1844c9"
SCRIPT = "a6e6fe026dafca66f37f6f01aa6472cf91492c5376728d0758fd96971a8b1ae3"
MODEL = "ee0c1e8bb8116a8000e1886d534e2adb5379e4a8351fdd95dbd99e08c6a8c6be"
CHECK = "195f1b6aa224478bc91a2456d1c89bd0cf3fd03788c6fe0df71ab24e6ad38f4e"
NAMES = schema.CLASS_NAMES[:6]
PRESETS = {"matched": "cms-jetclass", "direct": "cms-jetclass-direct"}
VIEWS = ("offline", *PRESETS)
ROLES = ("train", "validation")
SEED = 12345
TRAIN = 500_000
RANGE = (None, None)
PREFIX = "JETCLASS2_TRIGGER_"


def record(kind, parents, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+"/v1", schema_version=1,
                                  parents=parents, final_test_accessed=False, **fields))


def read(path, kind, expected=None):
    obj = json.loads(Path(path).read_bytes())
    digest = validate_content_hash(obj, expected_contract=kind)
    if expected is not None and digest != expected:
        raise ValueError(f"Unexpected identity for {path}")
    return obj


def sources(metadata, example):
    scope = read(metadata/"replay_scope.json", "JETCLASS2_EXAMPLE_TREE_REPLAY_SCOPE/v1", SCOPE)
    sample = read(example/"example_spec.json", "JETCLASS2_EXAMPLE_TREE_STRATIFIED_SPEC/v1", EXAMPLE)
    full = read(metadata/"replayed_inventory.json", "JETCLASS2_DELPHES_INVENTORY/v1", scope["parents"]["full"])
    partial = read(metadata/"replayed_partial_inventory.json", "JETCLASS2_DELPHES_INVENTORY/v1",
                   scope["parents"]["partial"])
    for key, inv in (("full_roles", full), ("partial_roles", partial)):
        replay = splits.build_splits(inv, seed=scope["seed"])
        if {g["path"]: g["role"] for g in replay["groups"]} != scope[key]:
            raise ValueError("Historical file roles differ")
    exclude = {r["source"]["path"] for r in sample["sources"]}
    allowed = [(scope["full_roles"][r["path"]], r) for r in full["files"]
               if r["path"] not in exclude and r["path"] not in scope["excluded_test_union"]
               and scope["full_roles"][r["path"]] in ROLES
               and scope["partial_roles"].get(r["path"]) == scope["full_roles"][r["path"]]]
    return full, allowed


def eligible(a, category):
    labels = schema.map_labels(a["jet_label"])
    keep = (labels < 6) & (a["jet_nparticles"] > 0)
    if category == "train_higgs2p":
        keep &= labels != 0
    elif category != "train_qcd":
        raise ValueError("Unknown source")
    pt = a["jet_pt"]
    if not np.isfinite(pt[keep]).all():
        raise ValueError("Invalid Offline jet pT")
    return keep, labels


def selection(raw, inv, allowed):
    """Use a seeded uniform sample per class from the entire common TRAIN pool."""
    rows = []
    train = []
    for role, ref in allowed:
        if role not in ROLES:
            raise PermissionError("Test is sealed")
        path = inventory.verify_file(raw, ref, inv)
        with uproot.open(path) as handle:
            a = handle[ref["tree_key"]].arrays(["jet_label", "jet_nparticles", "jet_pt"], library="np")
        keep, labels = eligible(a, ref["source"])
        rows.append((role, ref, np.flatnonzero(keep), labels[keep]))
        if role == "train":
            train.append(labels[keep])
    y = np.concatenate(train)
    quotas = split_registry._apportion(TRAIN, np.bincount(y, minlength=6).tolist())
    rng = np.random.default_rng(SEED)
    selected = np.zeros(len(y), bool)
    for i, n in enumerate(quotas):
        if not n:
            raise ValueError("Missing TRAIN class")
        selected[rng.choice(np.flatnonzero(y == i), n, replace=False)] = True
    offset = 0
    files = []
    for role, ref, entries, labels in rows:
        if role == "train":
            mask = selected[offset:offset+len(labels)]
            offset += len(labels)
            entries, labels = entries[mask], labels[mask]
        if len(entries):
            files.append(dict(role=role, source=ref, counts=np.bincount(labels, minlength=6).tolist(),
                              mask=split_registry.pack_entries(entries, ref["entries"])))
    return record("MEMBERSHIP", dict(scope=SCOPE, example=EXAMPLE, inventory=inv["content_hash"]),
                  classes=list(NAMES), files=files, offline_pt_gev=list(RANGE), seed=SEED,
                  train=TRAIN, selection="natural_class_quotas_without_replacement_all_validation",
                  native_hlt_used=False, source_sha256=sha256_file(Path(__file__)))


def load_recipe(folder):
    """Only execute the verified December 16 script bytes, in a separate namespace."""
    code = (folder/"make_trigger_view.py").read_bytes()
    weights = (folder/"trigger_track_model.npz").read_bytes()
    if hashlib.sha256(code).hexdigest() != SCRIPT or hashlib.sha256(weights).hexdigest() != MODEL:
        raise ValueError("Loukas recipe or track model changed")
    module = {"__name__": "loukas_trigger", "__file__": str(folder/"make_trigger_view.py")}
    exec(compile(code, module["__file__"], "exec"), module)
    with np.load(io.BytesIO(weights), allow_pickle=False) as f:
        model = {k: f[k] for k in f.files}
    return module, model


def pack(arrays, prefix, counts):
    """Require exact counts before conversion. Only the 14 constituent fields enter the cache."""
    cols = [arrays[prefix+key] for key in schema.PARTICLE_FIELDS]
    lengths = ak.to_numpy(ak.num(cols[0]))
    if (not np.array_equal(lengths, np.asarray(counts)) or np.any(lengths <= 0)
            or any(not np.array_equal(ak.to_numpy(ak.num(x)), lengths) for x in cols[1:])):
        raise ValueError("Empty view or inconsistent particle counts")
    values = np.column_stack([ak.to_numpy(ak.flatten(x)) for x in cols])
    return lengths, reader.Particles(values).values


def transform(arr, script, model, flip):
    out = {"offline": pack(arr, "part_", arr["jet_nparticles"])}
    for name, preset in PRESETS.items():
        params = dict(script["PARAMS"], **script["PRESETS"][preset])
        new, _ = script["transform"](arr, params, script["GROUPS"], 1., None, flip, model)
        if not np.all(new["hlt_matched"]):
            raise ValueError(f"Empty trigger view in {name}, inspect common population before training")
        out[name] = pack(new["hlt_part"], "", new["hlt_jet_nparticles"])
    return out


def _save(path, **arrays):
    # Column-major storage keeps zeros in the PID and tracking fields together.
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for key, array in arrays.items():
            with z.open(key+".npy", "w") as f:
                np.lib.format.write_array(f, np.ascontiguousarray(array), allow_pickle=False)
    digest = hashlib.sha256(buf.getbuffer()).hexdigest()
    atomic_publish_bytes(path, buf.getvalue())
    if sha256_file(path) != digest:
        raise ValueError("Published shard differs from generated bytes")
    return dict(name=path.name, sha256=digest, bytes=path.stat().st_size)


def _build(args):
    raw, folder, bundle, index, item, tree_schema, code_sha = args
    if item["role"] not in ROLES or sha256_file(Path(__file__)) != code_sha:
        raise ValueError("Unapproved role or preparation source changed")
    script, model = load_recipe(folder)
    ref = item["source"]
    entries = split_registry.unpack_entries(item["mask"], ref["entries"])
    source = inventory.verify_file(raw, ref, {"schema": tree_schema})
    branches = ["part_*", "jet_pt", "jet_eta", "jet_phi", "jet_label", "jet_nparticles"]
    with uproot.open(source) as f:
        data = f[ref["tree_key"]].arrays(filter_name=branches, library="ak")
    first = data[:20000]
    eta = np.arcsinh(first.part_pz / np.hypot(first.part_px, first.part_py))
    flip = bool(script["detect_deta_flip"](first, eta))
    take = ak.to_packed(data[entries])
    del data, first, eta
    pt = ak.to_numpy(take.jet_pt)
    keep, labels = eligible({k: ak.to_numpy(take[k]) for k in
                             ("jet_pt", "jet_label", "jet_nparticles")}, ref["source"])
    if not keep.all() or np.bincount(labels, minlength=6).tolist() != item["counts"]:
        raise ValueError("Population differs on particle replay")
    results = {v: [] for v in VIEWS}
    for j in range(0, len(take), 2048):
        try:
            views = transform(take[j:j+2048], script, model, flip)
        except Exception as exc:
            raise ValueError(f"Trigger build failed in {ref['path']} at selected offset {j}") from exc
        for view, pair in views.items():
            results[view].append(pair)
    if sha256_file(source) != ref["sha256"]:
        raise ValueError("Source changed during packing")
    shards, diagnostics = {}, {}
    for view in VIEWS:
        counts, chunks = zip(*results.pop(view))
        offsets = np.cumsum(np.r_[0, np.concatenate(counts)], dtype=np.int64)
        values = np.concatenate(chunks)
        if offsets[-1] != len(values):
            raise ValueError("Packed offsets do not cover the particles")
        diagnostics[view] = dict(particles=len(values), tracks=int(np.count_nonzero(values[:, 4])),
                                 max_particles=int(np.diff(offsets).max()))
        shards[view] = _save(bundle/f"{view}_{index:03d}.npz", entries=entries, pt=pt,
                             labels=labels, offsets=offsets, values=values.T)
    return dict(index=index, views=shards, role=item["role"], stats=diagnostics, flip=flip)


def prepare(raw, metadata, example, check, bundle, workers):
    if not 1 <= workers <= 8:
        raise ValueError("Choose 1 to 8 local workers")
    read(check/"report.json", PREFIX+"EXAMPLE_CHECK/v1", CHECK)
    load_recipe(check/"source")
    inv, allowed = sources(metadata, example)
    print(f"Checking {len(allowed)} source files for common TRAIN and validation roles", flush=True)
    member = selection(raw, inv, allowed)
    counts = {role: np.sum([x["counts"] for x in member["files"] if x["role"] == role],
                           axis=0).tolist() for role in ROLES}
    if sum(counts["train"]) != TRAIN or min(counts["validation"]) < 1:
        raise ValueError("Insufficient pilot coverage")
    write_immutable_json(bundle/"membership.json", member)
    print("Selected", counts, flush=True)
    jobs = [(raw, check/"source", bundle, i, item, inv["schema"], member["source_sha256"])
            for i, item in enumerate(member["files"])]
    shards = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_build, job) for job in jobs]
        try:
            for future in futures:
                shards.append(future.result())
                print(f"Verified views {len(shards)}/{len(jobs)}", flush=True)
        finally:
            for future in futures:
                future.cancel()
    manifest = record("BUNDLE", dict(membership=member["content_hash"], example_check=CHECK,
                                     script=SCRIPT, model=MODEL), presets=PRESETS, classes=list(NAMES),
                      fields=list(schema.PARTICLE_FIELDS), counts=counts, shards=shards,
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    awkward=ak.__version__, uproot=uproot.__version__))
    write_immutable_json(bundle/"manifest.json", manifest)
    print("Bundle", manifest["content_hash"], flush=True)
