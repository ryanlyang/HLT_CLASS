"""Reconstruct only requested extra TRAIN targets, without any file writer.

The calling fit verifies the parent selection/checkpoint and prepares its
native TRAIN input store. Only the small proof goes into the fit journal.
"""
import numpy as np
import torch

from ..data import cache_contracts as cache
from ..run3_hydra import banks, parallel, registry
from ..run3_hydra.contracts import require
from . import oscar


CONTRACT = "RUN2_CMS_HYDRA_TRANSIENT_TRAIN_TARGETS/v1"


def slots(fit):
    """Only these fresh producers require a forward pass for this consumer."""
    spec = registry.FITS[fit]
    if fit in ("CONCAT", "DE050"):
        raise ValueError("Imported selections are not fresh fits")
    out = {}
    for key, _ in spec.terms:
        if key not in registry.WIDTH or key == "OFFLINE.duplicate":
            continue
        if key == "OFFLINE_COMMON.Z":
            out["COMMON"] = {"logits": 6}
            continue
        parent, name = key.split(".")
        require(parent in spec.parents and parent not in oscar.TEACHERS, "Invalid training route")
        fields = out.setdefault(parent, {})
        if name == "Z":
            require(parent == "FROZEN", "Unknown correction")
            fields.update(logits=6, z0=6)
        else:
            fields[name] = registry.SLOTS[parent][name]
    return out


def working_bytes(fit, n):
    """Conservative target-buffer allowance, separate from models, inputs and CUDA."""
    widths = [width for fields in slots(fit).values() for width in fields.values()]
    require(n > 0, "Invalid row count")
    if not widths:
        return 0
    # One slot at a time needs FP64 reductions and an FP32 normalized copy.
    # The small logit residual also needs centering in FP64.
    return n * (4 * sum(widths) + 24 * max(widths) + 6 * 32) + 128 * 2**20


def batches(model, store, devices):
    """Read the frozen producer once in canonical order using the training topology."""
    require(store.role == "train" and not store.targets and not model.spec.student
            and model.spec.name not in registry.LADDER and len(devices) == 4,
            "Expected a fresh producer with target-free TRAIN inputs")
    model.eval()
    with torch.no_grad():
        copies = parallel.inference_copies(model, devices)
    for start in range(0, len(store.ids), 128):
        ix = np.arange(start, min(start + 128, len(store.ids)), dtype=np.int64)
        with torch.no_grad():
            outputs = parallel.forward(model, store, ix, devices, copies=copies)
            record = {k: v.detach().cpu().numpy() for k, v in outputs.items()
                      if not k.startswith("audit_")}
        yield store.ids[ix], store.labels[ix], record


def _collect(train, fields, stream):
    n = len(train.ids)
    result = {k: np.empty((n, width), np.float32) for k, width in fields.items()}
    pos = 0
    for ids, labels, outputs in stream:
        end = pos + len(ids)
        require(pos < end <= n and ids.dtype == train.ids.dtype and labels.dtype == train.labels.dtype
                and np.array_equal(ids, train.ids[pos:end]) and np.array_equal(labels, train.labels[pos:end]),
                "Transient targets lost TRAIN order")
        for k, width in fields.items():
            value = outputs[k]
            require(value.shape == (len(ids), width) and value.dtype == np.float32
                    and np.isfinite(value).all(), "Invalid producer slot " + k)
            result[k][pos:end] = value
        pos = end
    require(pos == n, "Incomplete TRAIN export")
    return result


def _normalize(raw):
    # Release each raw matrix as soon as its standardized replacement is available.
    result, moments = {}, {}
    if "z0" in raw:
        raw["Z"] = raw.pop("logits").astype(np.float64) - raw.pop("z0")
    for slot in list(raw):
        x = raw.pop(slot)
        if slot == "logits":  # COMMON. banks.attach forms the OFFLINE minus COMMON contrast.
            result[slot] = x
        else:
            target, mu, scale = banks.normalized(x, center=slot == "Z")
            require(np.isfinite(target).all(), "Nonfinite standardized targets")
            result[slot + "_targets"] = target
            moments[slot] = dict(mean=mu.tolist(), scale=scale.tolist())
        del x
    return result, moments


def prepare(fit, train, parents, forward, *, allowance, expected=None):
    """Use one bounded stream per needed producer. Verify the old proof on restart.

    parents maps fresh producer IDs to their authenticated selection digests.
    forward(parent, digest) supplies batches from the corresponding restored
    model. Never call it for the 3M OFFLINE anchor or an imported model.
    """
    if train.role != "train":
        raise PermissionError("TRAIN only")
    plan = slots(fit)
    require(set(parents) == set(plan), "Transient producer bindings differ")
    require(allowance >= working_bytes(fit, len(train.ids)), "Insufficient transient memory")
    info = {}
    output = {}
    for parent, fields in plan.items():
        selected = cache.require_sha256(parents[parent], name="selected")
        raw = _collect(train, fields, forward(parent, selected))
        hashes = banks.signature(raw)
        values, moments = _normalize(raw)
        info[parent] = dict(raw=hashes, moments=moments, arrays=banks.signature(values))
        output[parent] = values
    proof = cache.with_content_hash(dict(
        contract=CONTRACT, schema_version=1, design=oscar.DESIGN, fit=fit, parents=parents,
        train=train.proof(), slots=info, final_test_accessed=False))
    if expected is not None:
        cache.validate_content_hash(expected, expected_contract=CONTRACT)
        require(expected == proof, "Regenerated TRAIN targets or producer lineage differ")
    return output, proof
