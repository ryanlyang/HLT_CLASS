"""Select development identities from the immutable Run 2 CMS membership.

This step needs scalar membership metadata only. It neither opens ROOT files
nor regenerates the Oscar split. A training seed cannot change the subset.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as base, data, sampling
from ..run2_inputs import membership
from ..run3_hydra import placement, registry

CONTRACT = "RUN2_CMS_HYDRA_DEVELOPMENT/v1"
DOMAIN = b"RUN2_CMS_HYDRA_TRAIN_SUBSET/v1\0"
TRAIN = 3_000_000
VALIDATION = 1_000_000
ROLES = ("train", "validation")
ORDER = ("QCD", "X_bb", "X_cc", "X_ss", "X_qq", "X_gg")
DONOR = "7712c601ae424c11f8009f82ff481529ca6c8e61"


def _priority(sha, entries):
    """Independent of paths, chunking, file order, pT and optimizer RNG."""
    prefix = DOMAIN + bytes.fromhex(sha)
    pack = struct.Struct("<Q").pack
    return np.fromiter(
        (hashlib.sha256(prefix + pack(int(e))).digest() for e in entries),
        dtype="V32", count=len(entries),
    )


def _select(files, arrays, quota):
    """Select the smallest per-class SHA-256 priorities with canonical tie order."""
    ordered = sorted(r["sha256"] for r in files)
    if len(set(ordered)) != len(files) or set(ordered) != set(arrays):
        raise ValueError("Invalid membership inventory")
    sizes = []
    priorities = []
    labels = []
    plan = {}
    for sha in ordered:
        m = arrays[sha]
        ix = membership.ordinary_indices(m, "train")
        plan[sha] = dict(train=ix, validation=membership.ordinary_indices(m, "validation"))
        labels.append(m["labels"][ix])
        priorities.append(_priority(sha, ix))
        sizes.append(len(ix))
    y = np.concatenate(labels)
    priority = np.concatenate(priorities)
    active = np.zeros(len(y), dtype=bool)
    for label, count in enumerate(quota):
        pool = np.flatnonzero(y == label)
        if count < 0 or count > len(pool):
            raise ValueError("Insufficient TRAIN candidates")
        if count:
            ranks = np.argsort(priority[pool], kind="stable")
            active[pool[ranks[:count]]] = True
    offset = 0
    for sha, size in zip(ordered, sizes, strict=True):
        plan[sha]["train"] = plan[sha]["train"][active[offset:offset + size]]
        offset += size
    return plan


def _membership(root):
    manifest = data.foundation(root)
    files = manifest["files"]
    if (len(files) != 30 or manifest["counts"] != dict(membership.COUNTS, unused=0)
            or tuple(manifest["policy"]["classes"]) != ORDER):
        raise ValueError("Wrong Run 2 population")
    arrays = {}
    for ref in files:
        item = data.membership_arrays(root, ref)
        if (set(item) != set(membership.DTYPES)
                or any(item[k].shape != (ref["rows"],) or item[k].dtype != t
                       for k, t in membership.DTYPES.items())):
            raise ValueError("Membership schema mismatch")
        arrays[ref["sha256"]] = item
    if membership.identity_hashes(files, arrays) != manifest["identity_sha256"]:
        raise ValueError("Frozen identity mismatch")
    for role in ROLES:
        counts = sum((np.bincount(x["labels"][membership.ordinary_indices(x, role)], minlength=6)
                      for x in arrays.values()), np.zeros(6, np.int64))
        if counts.tolist() != manifest["class_quotas"][role]:
            raise ValueError("Frozen class counts changed")
    return manifest, arrays


def _index(files, arrays, plan, role, quota):
    if role not in ROLES:
        raise PermissionError("Development roles only")
    result = {}
    counts = np.zeros(6, dtype=np.int64)
    h = hashlib.sha256((membership.PREFIX + "IDENTITY_SEQUENCE/v1\0" + role + "\0").encode())
    for ref in sorted(files, key=lambda f: f["sha256"]):
        sha = ref["sha256"]
        source = arrays[sha]
        ix = plan[sha][role]
        if (ix.ndim != 1 or ix.dtype.kind != "i" or np.any(ix < 0)
                or np.any(ix >= ref["rows"]) or np.any(ix[1:] <= ix[:-1])
                or np.any(source["roles"][ix] != membership.ROLES.index(role))):
            raise ValueError("Foreign, repeated or unordered development entry")
        y = source["labels"][ix]
        counts += np.bincount(y, minlength=6)
        packed = np.empty(len(ix), dtype=[("payload", "V32"), ("entry", "<u8")])
        packed["payload"] = np.void(bytes.fromhex(sha))
        packed["entry"] = ix
        h.update(packed.tobytes())
        result[sha] = ix.astype("<u8")
    if counts.tolist() != quota:
        raise ValueError("Wrong development class counts")
    return result, h.hexdigest()


def recipe(quotas):
    """Keep the registered model objectives. Labels here describe Run 2 inputs."""
    fits = registry.compile_registry()
    records = []
    for name, spec in fits.items():
        row = spec.record()
        row.update(gpu=placement.family(name), view="hlt" if spec.view == "scouting" else spec.view)
        records.append(row)
    donor = registry.recipe()
    common = {k: donor[k] for k in (
        "seed", "epochs", "batch", "precision", "devices", "optimizer", "betas",
        "weight_decay", "eps", "peak_lr", "floor_lr", "warmup_epochs", "decay_end_epoch",
        "embedding", "embedding_weight", "logit_weight", "kd_temperature", "ce_weight",
        "contrastive", "selection", "increment_ramp_epochs", "probes", "bootstrap",
        "strict_determinism", "activation_offload", "recovery",
    )}
    return dict(
        design="RUN2_CMS_HYDRA_60/v1", fits=records, classes=list(ORDER),
        quotas=quotas, draws_per_epoch=TRAIN, per_class=TRAIN // 6,
        sampler=base.SAMPLER, sampling_contract=base.SAMPLING, sampling_replacement=True,
        pt_sampling=None, loss_class_weights=None, last_batch=TRAIN % common["batch"],
        steps_per_epoch=(TRAIN + common["batch"] - 1) // common["batch"],
        final_test=False, **common,
    )


def _derive(root):
    manifest, arrays = _membership(root)
    files = manifest["files"]
    q = manifest["class_quotas"]
    quotas = dict(train=membership.apportion(TRAIN, q["train"]).tolist(), validation=q["validation"])
    plan = _select(files, arrays, quotas["train"])
    ids, payloads, refs = {}, {}, {}
    for role in ROLES:
        rows, ids[role] = _index(files, arrays, plan, role, quotas[role])
        blob = cache.deterministic_npz_bytes(rows)
        payloads[role] = blob
        refs[role] = dict(name=role+".npz", sha256=cache.sha256_bytes(blob), bytes=len(blob))
    if (ids["validation"] != manifest["identity_sha256"]["validation"]
            or sum(quotas["validation"]) != VALIDATION):
        raise ValueError("Validation is not identical to the frozen split")
    package = Path(__file__).resolve().parents[1]
    sources = [Path(m.__file__).resolve() for m in (
        data, membership, base, sampling, registry, placement, registry.sampling,
        registry.pilot, cache, base.inputs)]
    sources.extend([Path(__file__).resolve(), Path(registry.__file__).resolve().with_name("registry.json")])
    source = {p.relative_to(package).as_posix(): cache.sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
              for p in sources}
    doc = cache.with_content_hash(dict(
        contract=CONTRACT, schema_version=1,
        parents=dict(membership=manifest["content_hash"], inputs=manifest["input_contract"]["content_hash"],
                     objectives=registry.PIN, source=cache.canonical_sha256(source)),
        source=source, objective_donor=DONOR, identity_sha256=ids, payloads=refs,
        subset_domain=DOMAIN.rstrip(b"\0").decode(), recipe=recipe(quotas),
        particle_reads=False, final_test_inference_sealed=True, event_independence_verified=False,
    ))
    return doc, payloads


def prepare(root, destination, *, verify_only=False):
    """Replay both immutable member lists and check byte hashes on each reuse."""
    doc, payloads = _derive(root)
    dest = Path(destination).absolute()
    path = membership.checked_path(dest, "development.json")
    if not verify_only and not path.exists():
        for role, b in payloads.items():
            cache.atomic_publish_bytes(membership.checked_path(dest, role+".npz"), b)
        cache.write_immutable_json(path, doc)
    saved = cache.load_json(path)
    cache.validate_content_hash(saved, expected_contract=CONTRACT)
    if saved["content_hash"] != doc["content_hash"]:
        raise ValueError("Development source or recipe differs")
    for ref in doc["payloads"].values():
        p = membership.checked_path(dest, ref["name"])
        if p.stat().st_size != ref["bytes"] or cache.sha256_file(p) != ref["sha256"]:
            raise ValueError("Development payload differs")
    return saved
