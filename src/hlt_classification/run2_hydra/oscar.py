"""Freeze three selected Oscar teachers for the Run 2 3M Hydra comparison.

The immutable development index still describes the 60 *logical* rows. This
separate manifest resolves training dependencies and keeps the 3M OFFLINE
reference independent of the larger OFFLINE supervision model.
"""
from pathlib import Path

import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old, data, training
from ..run2_inputs.membership import checked_path
from ..run2_t02 import contracts as t02
from ..run3_hydra import artifacts, registry
from ..run3_pilot import model, reporting
from . import development

CONTRACT = "RUN2_CMS_HYDRA_OSCAR_TEACHERS/v1"
DESIGN = "RUN2_CMS_HYDRA_3M_OSCAR3/v1"
OSCAR_SPEC = "4fa7f4e166e96df79fd33e810bdfe465057bf77c9b9863c75073eb48439c99fc"
# The later T02 execution independently binds the full original FIT hashes,
# including the recovery used to complete DE050.
WITNESS_SPEC = "cd883901d6bdde841ab8d4c355e0d4d4536ab480d5caf83a94fb484b73804864"
TEACHERS = ("OFFLINE", "CONCAT", "DE050")


def execution(recipe):
    """Preserve loss names. Resolve every logical parent to one physical source."""
    imports = {k: "OSCAR_" + k for k in TEACHERS}
    fresh = {}
    for fit in recipe["fits"]:
        key = fit["name"]
        if key in ("CONCAT", "DE050"):
            continue
        routes = {p: imports.get(p, p) for p in fit["parents"]}
        fresh[key] = dict(gpu=fit["gpu"], parents=routes)
    if (len(fresh) != 58 or not {"OFFLINE", "M0HLT", "R00"} <= fresh.keys()
            or any(p not in fresh and p not in imports.values()
                   for job in fresh.values() for p in job["parents"].values())
            or any(any(fresh[f["name"]]["parents"].get(k) != imports[k] for k in imports)
                   for f in recipe["fits"] if f["role"] == "student")):
        raise ValueError("Incomplete three-teacher execution graph")
    return dict(design=DESIGN, supervision=imports, fresh=fresh,
                recovery=dict(hlt="M0HLT", offline="OFFLINE", reference="R00"),
                train_rows=development.TRAIN, epochs=recipe["epochs"],
                validation_rows=development.VALIDATION, final_test=False,
                bank_policy="reexport_raw_on_3M_train_recompute_fp64_moments")


def _evidence(snapshot):
    spec = old.read(checked_path(snapshot, "campaign_spec.json"), "SPEC")
    witness = t02.read(checked_path(snapshot, "t02_spec.json"), "SPEC")
    if (spec["content_hash"] != OSCAR_SPEC or witness["content_hash"] != WITNESS_SPEC
            or spec["recipe"] != old.recipe("full") or spec["source"]["commit"] != t02.BASE_DONOR
            or spec["final_test_accessed"] or witness["final_test_accessed"]):
        raise ValueError("Unexpected Oscar source, scope or recipe")
    proof = witness["parent_evidence"]
    cache.validate_content_hash(proof, expected_contract="RUN2_T02_PARENTS/v1")
    if (proof["parents"] != dict(spec=OSCAR_SPEC, population=witness["parents"]["population"])
            or proof["root"] != spec["root"] or proof["final_test_accessed"]):
        raise ValueError("Oscar parent evidence differs")
    return spec, proof


def _history(folder, stage, spec, proof):
    parents = dict(proof["parents"], **{k: proof["fits"][k] for k in old.TEACHERS[stage]})
    fit = old.read(folder / "training_report.json", "FIT", parents)
    if (fit["content_hash"] != proof["fits"][stage] or fit["stage"] != stage
            or fit["view"] != old.VIEWS[stage] or fit["native_replay_exact"] is not True):
        raise ValueError(f"{stage} original FIT binding differs")
    rows, _ = training._restore(folder, parents, spec["recipe"], stage)
    if len(rows) != fit["epochs"] or len(rows) != 20 or rows[-1]["content_hash"] != fit["last_epoch"]:
        raise ValueError(f"{stage} incomplete history")
    best = max(rows, key=reporting.selection)
    if (best["content_hash"] != fit["selected"] or best["epoch"] != fit["epoch"]
            or best["validation"] != fit["validation"]):
        raise ValueError(f"{stage} RAW selection changed")
    return fit


def _load_native(folder, stage, fit):
    import torch

    obj = old.load_state(folder, fit["checkpoint"], "selected.pt")
    if (set(obj) != {"state", "trim", "epoch", "stage", "parents"}
            or obj["parents"] != {"epoch": fit["selected"]}
            or obj["stage"] != stage or obj["epoch"] != fit["epoch"]):
        raise ValueError(f"{stage} wrong selected checkpoint")
    with torch.random.fork_rng(devices=[]):
        native = model.NativeTagger(full_offline=stage == "OFFLINE")
    for payload, expected in [(obj["state"], native.state_dict()), (obj["trim"], training._trim(native))]:
        if payload.keys() != expected.keys() or any(
                v.dtype != expected[k].dtype or v.shape != expected[k].shape or not torch.isfinite(v).all()
                for k, v in payload.items()):
            raise ValueError(f"{stage} invalid weights or trimmer buffers")
    native.load_state_dict(obj["state"], strict=True)
    training._trim(native, obj["trim"])
    return native.eval().requires_grad_(False)


def _validation(metadata, index):
    files = data.foundation(metadata)["files"]
    selected = cache.load_npz_arrays(checked_path(index, "validation.npz"))
    keys, labels = [], []
    for ref in sorted(files, key=lambda f: f["sha256"]):
        h = ref["sha256"]
        entries = selected[h]
        members = data.membership_arrays(metadata, ref)
        keys.append(data.identity_keys(h, entries))
        labels.append(members["labels"][entries])
    return np.concatenate(keys), np.concatenate(labels).astype(np.int64)


def _check_predictions(stage, fit, arrays, ids, labels):
    if (set(arrays) != {"identities", "labels", "logits"}
            or arrays["identities"].dtype != ids.dtype or arrays["labels"].dtype != labels.dtype
            or not np.array_equal(arrays["identities"], ids)
            or not np.array_equal(arrays["labels"], labels)):
        raise ValueError(f"{stage} validation identities or labels differ")
    z = arrays["logits"]
    if z.dtype != np.float32 or z.shape != (len(ids), 6) or not np.isfinite(z).all():
        raise ValueError(f"{stage} invalid validation logits")
    artifacts.check_metrics(stage, fit["validation"], reporting.metrics(labels, z), sealed=True)


def _files():
    yield "campaign_spec.json"
    yield "t02_spec.json"
    for k in TEACHERS:
        for f in ("training_report.json", "selected.pt", "validation.npz"):
            yield k + "/" + f
        for i in range(1, 21):
            yield f"{k}/epoch_{i:02d}.json"
    for f in ("development.json", "train.npz", "validation.npz"):
        yield "index/" + f


def _source():
    modules = (old, data, training, model, reporting, t02, development, artifacts, registry)
    folder = Path(__file__).resolve().parents[1]
    files = [Path(m.__file__).resolve() for m in modules] + [Path(__file__).resolve()]
    return {p.relative_to(folder).as_posix(): cache.sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in files}


def _inspect(metadata, root):
    """Derive the manifest only from the exact bytes destined for Hydra."""
    files = {name: old.ref(checked_path(root, name)) for name in _files()}
    index = checked_path(root, "index")
    dev = development.prepare(metadata, index, verify_only=True)
    spec, proof = _evidence(root)
    ids, labels = _validation(metadata, index)
    if len(ids) != development.VALIDATION:
        raise ValueError("Wrong validation population size")
    models = {}
    for k in TEACHERS:
        folder = checked_path(root, k)
        fit = _history(folder, k, spec, proof)
        _load_native(folder, k, fit)
        path = old.verified(folder, fit["predictions"], "validation.npz")
        _check_predictions(k, fit, cache.load_npz_arrays(path), ids, labels)
        models[k] = dict(fit=fit["content_hash"], selected=fit["selected"], epoch=fit["epoch"],
                         checkpoint=fit["checkpoint"], predictions=fit["predictions"],
                         validation_auc=fit["validation"]["macro_ovr_auc"])
    for name, item in files.items():
        path = checked_path(root, name)
        old.verified(path.parent, item, path.name)
    source = _source()
    return cache.with_content_hash(dict(
        contract=CONTRACT, schema_version=1, files=files, source=source,
        parents=dict(oscar=OSCAR_SPEC, witness=WITNESS_SPEC, evidence=proof["content_hash"],
                     development=dev["content_hash"], membership=old.MEMBERSHIP,
                     source=cache.canonical_sha256(source)),
        execution=execution(dev["recipe"]), models=models, identities=dev["identity_sha256"],
        imported=dict(commit=t02.BASE_DONOR, train_rows=sum(spec["recipe"]["quotas"]["train"]),
                      epochs=spec["recipe"]["epochs"], weights="RAW", banks_included=False),
        saved_validation_metrics_verified=True, final_test_accessed=False,
    ))


def verify(root, expected):
    """Check a transferred package against the separate source digest, without ROOT."""
    doc = cache.load_json(checked_path(root, "teachers.json"))
    cache.validate_content_hash(doc, expected_contract=CONTRACT)
    if (doc["content_hash"] != expected or doc["parents"]["oscar"] != OSCAR_SPEC
            or doc["parents"]["witness"] != WITNESS_SPEC or doc["source"] != _source()
            or set(doc["files"]) != set(_files())):
        raise ValueError("Unreviewed teacher manifest or verifier source")
    for name, item in doc["files"].items():
        path = checked_path(root, name)
        old.verified(path.parent, item, path.name)
    dev = cache.load_json(checked_path(root, "index/development.json"))
    cache.validate_content_hash(dev, expected_contract=development.CONTRACT)
    if (dev["content_hash"] != doc["parents"]["development"]
            or execution(dev["recipe"]) != doc["execution"]):
        raise ValueError("Teacher execution differs from the registered development index")
    return doc


def prepare(metadata, index, snapshot, destination):
    """Stage an allowlisted subset, authenticate it, then atomically publish its receipt."""
    for name in _files():
        src = (checked_path(index, name.split("/")[1]) if name.startswith("index/")
               else checked_path(snapshot, name))
        cache.atomic_publish_bytes(checked_path(destination, name), src.read_bytes())
    doc = _inspect(metadata, destination)
    cache.write_immutable_json(checked_path(destination, "teachers.json"), doc)
    return verify(destination, doc["content_hash"])


def load_teacher(root, expected, stage):
    """Load a frozen training-only native teacher after verifying its package."""
    if stage not in TEACHERS:
        raise ValueError("No Oscar import for this stage")
    verify(root, expected)
    spec, proof = _evidence(root)
    folder = checked_path(root, stage)
    return _load_native(folder, stage, _history(folder, stage, spec, proof))
