"""Immutable supervision and compact development predictions. No test path."""
import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old, data
from ..run2_inputs.membership import checked_path
from ..run3_hydra import banks, registry
from ..run3_hydra.contracts import require
from . import oscar, views

BANK = "RUN2_CMS_HYDRA_OSCAR_TRAIN_BANK/v1"
PREDICTIONS = "RUN2_CMS_HYDRA_VALIDATION_LOGITS/v1"
# Fixed before the full replay. The local GPU probe used 2,048 real jets per stage.
# Allow rare outliers in FP32 summation, independently bound bulk drift.
REPLAY = dict(max_abs=0.01, rms=0.00005, p99_abs=0.0001)


def _matrix(array, rows, width):
    require(array.shape == (rows, width) and array.dtype == np.float32
            and np.isfinite(array).all(), f"Expected finite FP32 [{rows}, {width}]")


def compare_logits(actual, reference):
    n = len(reference)
    require(n > 0, "Empty validation replay")
    for a in (actual, reference):
        _matrix(a, n, 6)
    diff = np.abs(actual.astype(np.float64) - reference)
    return dict(rows=n, max_abs=float(diff.max()), rms=float(np.sqrt(np.square(diff).mean())),
                p99_abs=float(np.quantile(diff, .99)), worst_row=int(diff.argmax() // 6),
                changed_classes=int((actual.argmax(1) != reference.argmax(1)).sum()))


def check_replay(replay, n):
    require(replay["rows"] == n and 0 <= replay["worst_row"] < n
            and 0 <= replay["changed_classes"] <= n
            and all(0 <= replay[k] <= limit for k, limit in REPLAY.items()),
            f"Oscar validation replay outside FP32 envelope {replay}")


def _save(root, name, x):
    path = checked_path(root, name + ".npy")
    ref = data.save_npy(path, x)
    # Check the actual file against the producer's memory before publication.
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    require(x.dtype == value.dtype and np.array_equal(x, value), "Array write differs " + name)
    return ref


def _load(root, name, ref):
    path = checked_path(root, name + ".npy")
    old.verified(root, ref, path.name)
    # Copy-on-write permits torch.from_numpy while keeping persisted files immutable.
    return np.load(path, mmap_mode="c", allow_pickle=False)


def _rows(root, index, role, refs=None):
    if role not in ("train", "validation") or index.role != role:
        raise PermissionError("Population role mismatch")
    folder = checked_path(root, "rows/" + role)
    arrays = dict(identities=index.ids, labels=index.labels)
    if refs is None:
        return {k: _save(folder, k, a) for k, a in arrays.items()}
    require(refs.keys() == arrays.keys(), "Row table fields differ")
    for k, a in arrays.items():
        value = _load(folder, k, refs[k])
        require(value.dtype == a.dtype and np.array_equal(value, a), "Row table differs " + k)
    return arrays


def _manifest(path, contract, pin):
    doc = cache.load_json(path)
    cache.validate_content_hash(doc, expected_contract=contract)
    require(doc["content_hash"] == pin and doc["schema_version"] == 1
            and doc["final_test_accessed"] is False, "Unreviewed artifact")
    return doc


def _binding(study, stage, source):
    return dict(role="train", producer="OSCAR_" + stage, design=oscar.DESIGN,
                view=old.VIEWS[stage], adapter=views.CONTRACT, parents=study.parents(stage, source))


def publish_bank(study, root, source, stage, raw, replay, runtime):
    """One standardized TRAIN matrix per model. Never persist raw or auxiliary banks."""
    if stage not in oscar.TEACHERS:
        raise ValueError("No persistent bank for " + stage)
    train = study.rows["train"]
    if train.role != "train":
        raise PermissionError("TRAIN required")
    check_replay(replay, len(study.rows["validation"].ids))
    arrays, audit = banks.generate(stage, train, raw)
    path = checked_path(root, "OSCAR_" + stage)
    table = _rows(root, train, "train")
    files = {name: _save(path, name, arrays[name]) for name in ("targets", "logits")}
    doc = cache.with_content_hash(dict(
        contract=BANK, schema_version=1, **_binding(study, stage, source), rows=table, files=files,
        audit=audit, replay=replay, tolerances=REPLAY, runtime=runtime, final_test_accessed=False))
    _read_bank(study, root, stage, source, doc)
    cache.write_immutable_json(checked_path(path, "bank.json"), doc)
    return doc


def _read_bank(study, root, stage, source, doc):
    require(all(doc[k] == v for k, v in _binding(study, stage, source).items())
            and set(doc["files"]) == {"targets", "logits"} and doc["tolerances"] == REPLAY,
            "Wrong teacher or source lineage")
    check_replay(doc["replay"], len(study.rows["validation"].ids))
    train = study.rows["train"]
    arrays = _rows(root, train, "train", doc["rows"])
    path = checked_path(root, "OSCAR_" + stage)
    for name, width in (("targets", 128), ("logits", 6)):
        value = _load(path, name, doc["files"][name])
        _matrix(value, len(train.ids), width)
        arrays[name] = value
    for k in ("mean", "scale"):
        v = np.asarray(doc["audit"]["slots"]["E"][k], dtype=np.float64)
        require(v.shape == (128,) and np.isfinite(v).all()
                and (k != "scale" or (v >= .001).all()), "Bad TRAIN moments")
        arrays[k] = v
    return banks.verify(train, arrays, doc["audit"])


def load_bank(study, root, stage, source, pin):
    """The caller supplies independent source and bank pins from the execution lock."""
    if stage not in oscar.TEACHERS:
        raise ValueError("Unknown Oscar teacher")
    doc = _manifest(checked_path(root, "OSCAR_" + stage + "/bank.json"), BANK, pin)
    return _read_bank(study, root, stage, source, doc)


def imported_targets(study, root, fit, source, pins):
    """Return logical training keys for banks.attach, resolving only declared imports."""
    routes = study.teachers["execution"]["fresh"][fit]["parents"]
    result = {}
    for logical in oscar.TEACHERS:
        if logical in routes:
            physical = routes[logical]
            require(physical == "OSCAR_" + logical, "Anchor substituted as teacher")
            result[logical] = load_bank(study, root, logical, source, pins[physical])
    return result


def _prediction_binding(study, fit, parents):
    if fit not in study.teachers["execution"]["fresh"] or fit not in registry.FITS:
        raise ValueError("Only fresh fits publish here")
    require({"selected", "source", "spec"} <= parents.keys() and all(
        isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)
        for h in parents.values()), "Missing prediction lineage")
    return dict(role="validation", fit=fit, parents=parents, design=oscar.DESIGN,
                development=study.index["content_hash"],
                identities=study.index["identity_sha256"]["validation"])


def publish_predictions(study, root, fit, parents, predictions):
    """Persist just the selected logits, sharing the validation join across fresh fits."""
    binding = _prediction_binding(study, fit, parents)
    index = study.rows["validation"]
    require(set(predictions) == {"identities", "labels", "logits"} and all(
        predictions[k].dtype == v.dtype and np.array_equal(predictions[k], v)
        for k, v in (("identities", index.ids), ("labels", index.labels))), "Wrong validation join")
    logits = predictions["logits"]
    _matrix(logits, len(index.ids), 6)
    path = checked_path(root, "predictions/" + fit)
    doc = cache.with_content_hash(dict(
        contract=PREDICTIONS, schema_version=1, **binding, rows=_rows(root, index, "validation"),
        logits=_save(path, "logits", logits), final_test_accessed=False))
    cache.write_immutable_json(checked_path(path, "validation.json"), doc)
    return doc


def load_predictions(study, root, fit, parents, pin):
    binding = _prediction_binding(study, fit, parents)
    path = checked_path(root, "predictions/" + fit)
    doc = _manifest(checked_path(path, "validation.json"), PREDICTIONS, pin)
    require(all(doc[k] == v for k, v in binding.items()), "Wrong validation lineage")
    index = study.rows["validation"]
    rows = _rows(root, index, "validation", doc["rows"])
    z = _load(path, "logits", doc["logits"])
    _matrix(z, len(index.ids), 6)
    return dict(rows, logits=z)
