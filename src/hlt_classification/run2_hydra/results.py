"""Validation only. Shared stratified draws and exact tie handling at fixed checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io

import numpy as np

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old, sampling
from ..run3_hydra import (artifacts, contracts as c, metrics, paired, registry,
                          reporting as analysis, restart)
from ..run3_pilot.data import NAMES
from . import oscar, planning as p, storage, worker

COUNT = 2000
H, O, B = "M0HLT", "OFFLINE", "R00"
CAVEAT = ("Development validation only. One seed and fixed selected checkpoints. "
          "The intervals exclude checkpoint selection and seed variation. "
          "Event independence is unverified. GPU families can differ across fits.")


def weights(labels, count):
    """One shared count matrix in host memory. Never allocate a jet×replica×model tensor."""
    matrix = np.empty((count, len(labels)), dtype=np.uint16)
    for i in range(0, count, 8):
        block = metrics.multiplicities(labels, range(i, min(i+8, count)))
        c.require(block.max() <= np.iinfo(matrix.dtype).max, "Resampling count overflow")
        matrix[i:i+8] = block
    matrix.flags.writeable = False
    return matrix


def draw_scores(labels, logits, shared):
    # Ranked aggregates int32 counts, then uses int64 denominators and FP64 pairs.
    scorer = metrics.Scorer(labels, logits)
    chunks = [scorer.score(shared[i:i+4]) for i in range(0, len(shared), 4)]
    return {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def checkpoint(folder, key, parents, values, labels, z, shared):
    """Resume by verified model. Censored rejections use NaN only inside numeric arrays."""
    path = folder/key
    if not (path/"complete.json").exists():
        samples = draw_scores(labels, z, shared)
        ref = c.arrays(path/"replicates.npz", samples)
        c.publish(path/"complete.json", worker.record("REPLICATES", parents, fit=key,
                                                     count=len(shared), arrays=ref))
    doc = worker.read(path/"complete.json", "REPLICATES", parents)
    scores = c.load(path, doc["arrays"], "replicates.npz")
    c.require(doc["count"] == len(shared) and doc["fit"] == key and set(scores) == set(values)
              and all(a.dtype == np.float64 and a.shape == (len(shared),)
                      and not np.isinf(a).any() and (name.startswith(("R50/", "R30/"))
                      or np.isfinite(a).all()) for name, a in scores.items()), "Invalid bootstrap file")
    print("Verified bootstrap", key, len(shared), flush=True)
    return scores, doc["content_hash"]


def compare(values, samples, key, base):
    out = {}
    for m, x in values[key].items():
        center = metrics.compare(x, values[H][m], values[O][m], values[base][m])
        ci = metrics.uncertainty(*(samples[k][m] for k in (key, H, O, base)), center)
        out[m] = dict(**center, intervals=ci)
    return out


def summarize(fits, samples):
    values = {k: metrics.measures(v["metrics"]) for k, v in fits.items()}
    c.require(set(fits) == set(samples), "Missing bootstrap fit")
    comparisons = {k: compare(values, samples, k, B) for k in fits}
    graph = {k: compare(values, samples, k, "T02_W10") for k in ("M01", "M03")}
    interactions = {k: float(v) if np.isfinite(v) else None for k, v in analysis.interactions(values).items()}
    ranking = sorted((k for k in fits if registry.FITS[k].student and k not in analysis.CONTROLS),
                     key=lambda k: (-fits[k]["metrics"]["macro_ovr_auc"],
                                    fits[k]["metrics"]["cross_entropy"], k))
    return dict(against_R00=comparisons, against_T02_W10=graph, ranking=ranking,
                controls=sorted(analysis.CONTROLS), interactions=interactions,
                interaction_intervals={k: metrics.interval(v) for k, v in analysis.interactions(samples).items()})


def collect(run, ledger):
    """Reopen the worker's actual selections, full epoch chains and validation joins."""
    c.require(not run.technical and run.cfg["epochs"] == p.EPOCHS and run.cfg["bootstrap"] == COUNT
              and tuple(run.cfg["classes"]) == tuple(NAMES), "Unexpected report scope")
    fits, checked, histories, logits, imports = {}, {}, {}, {}, {}
    rows = run.pop.rows
    labels = rows["validation"].labels
    common = [sampling.evidence(rows["train"], run.cfg, i+1) for i in range(p.EPOCHS)]
    for key in run.routes:
        doc = run.verify(key, checked)
        c.require(ledger[key]["status"] == "done" and doc["content_hash"] == ledger[key]["output"],
                  "Unregistered fit "+key)
        log = restart.Journal(run.folder(key), "development_validation", run.source,
                              dict(spec=run.pin, inputs=doc["parents"]["inputs"]), run.cfg)
        chain = log.scan(rows["train"], common)
        histories[key] = [row["data"] for row in chain]
        c.require(len(chain) == p.EPOCHS and chain[-1]["content_hash"] == doc["parents"]["epoch"],
                  "Epoch mismatch")
        for d in histories[key]:
            diag = d["diagnostics"]
            c.require(diag["gradients_finite"] is True and diag["draws"] == 3_000_000, "Invalid epoch")
            if key == "C03" and d["epoch"] in run.cfg["probes"]:
                paired.detached(diag["probes"])
        arrays = storage.load_predictions(run.data, run.root, key, run.prediction_parents(doc),
                                          doc["predictions"])
        logits[key] = arrays["logits"]
        fits[key] = dict(epoch=doc["epoch"], role=registry.FITS[key].role, metrics=doc["validation"],
                         deployable=doc["deployable"], receipt=doc["content_hash"],
                         family=run.routes[key]["gpu"], job=doc["allocation"]["job"])
    c.require(len(fits) == 58 and sum(map(len, histories.values())) == 870, "Incomplete report")
    for k in oscar.TEACHERS:
        info = run.data.teachers["models"][k]
        path = old.verified(run.data.package/k, info["predictions"], "validation.npz")
        arrays = cache.load_npz_arrays(path)
        observed = artifacts.check_predictions("OSCAR_"+k, rows["validation"], arrays)
        c.require(observed["macro_ovr_auc"] == info["validation_auc"], "Oscar validation changed")
        imports["OSCAR_"+k] = dict(epoch=info["epoch"], selection=info["selected"], metrics=observed,
                                    bank=run.pins["OSCAR_"+k])
    return fits, histories, logits, labels, imports, common


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def tables(data, history):
    scores, rejection, intervals, epochs = [], [], [], []
    for key, fit in data["fits"].items():
        m = fit["metrics"]
        scores.append(dict(fit=key, role=fit["role"], family=fit["family"], epoch=fit["epoch"],
                           deployable=fit["deployable"], **{k: m[k] for k in (
                               "accuracy", "macro_ovr_auc", "cross_entropy", "brier", "ece15")}))
        for op in ("R50", "R30"):
            for name, v in m[op].items():
                result = data["against_R00"][key][op+"/"+name]
                rejection.append(dict(fit=key, op=op, signal=name, **v, recovery_pct=result["recovery"],
                                      reason=result["reason"], delta_R00=result["delta"],
                                      delta_pp=result["delta_pp"]))
        for d in history[key]:
            diag = d["diagnostics"]
            epochs.append(dict(fit=key, epoch=d["epoch"], selected=d["epoch"] == fit["epoch"],
                               best=d["best"], update=d["update"], draws=diag["draws"],
                               train_s=diag["train_seconds"], validation_s=diag["validation_seconds"],
                               auc=d["validation"]["macro_ovr_auc"], ce=d["validation"]["cross_entropy"],
                               sampling=d["sampling"]["content_hash"],
                               loss_means=c.encode(diag["means"]).decode(),
                               probes=c.encode(diag["probes"]).decode()))
    for base in ("R00", "T02_W10"):
        for key, row in data["against_"+base].items():
            for field, value in row.items():
                for kind, point in (("raw", "value"), ("gap", "gap"), ("delta", "delta"),
                                    ("recovery", "recovery"), ("delta_pp", "delta_pp")):
                    interval = value["intervals"][kind]
                    lo, hi = interval["bounds"] or (None, None)
                    intervals.append(dict(base=base, fit=key, metric=field, quantity=kind,
                                          point=value[point], p16=lo, p84=hi, valid=interval["valid"],
                                          reason=interval.get("reason") or value["reason"]))
    return {"fits.csv": csv_bytes(scores), "rejection.csv": csv_bytes(rejection),
            "intervals.csv": csv_bytes(intervals), "epochs.csv": csv_bytes(epochs)}


def display(data):
    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"

    lines = ["# Run 2 development validation", "", CAVEAT, "",
             "R50 recovery is the percentage of the fresh OFFLINE minus M0HLT gap. "
             "An unresolved or nonpositive gap gives n/a. Deltas use percentage points. "
             "See rejection.csv for cuts, counts and censoring, and intervals.csv for paired uncertainty.",
             "", "|Fit|Epoch|Macro AUC|X_bb R50 %|Δ vs R00|X_cc R50 %|Δ vs R00|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key in data["ranking"] + data["controls"]:
        m = data["fits"][key]
        cells = [key, str(m["epoch"]), f"{m['metrics']['macro_ovr_auc']:.8f}"]
        for sig in ("X_bb", "X_cc"):
            row = data["against_R00"][key]["R50/"+sig]
            cells.extend([fmt(row["recovery"]), fmt(row["delta_pp"])])
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## Imported Oscar supervision", "", "|Model|Epoch|Macro AUC|",
              "|---|---:|---:|"]
    for key, m in data["imported"].items():
        lines.append(f"|{key}|{m['epoch']}|{m['metrics']['macro_ovr_auc']:.8f}|")
    return ("\n".join(lines)+"\n").encode()


def publish(run, release, ledger, guard):
    fits, history, logits, y, imports, exposures = collect(run, ledger)
    folder = run.root/"report"
    parents = dict(spec=run.pin, release=release["content_hash"], **run.pins,
                   **{k: f["receipt"] for k, f in fits.items()})
    if (folder/"complete.json").exists():
        return verify(folder, parents)
    guard()
    shared = weights(y, COUNT)

    def compute(key):
        binding = dict(spec=run.pin, release=parents["release"], fit=parents[key])
        return checkpoint(folder/"draws", key, binding, metrics.measures(fits[key]["metrics"]),
                          y, logits[key], shared)

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = dict(zip(fits, pool.map(compute, fits), strict=True))
    data = dict(fits=fits, imported=imports, epochs=870, draws_per_epoch=exposures, caveat=CAVEAT,
                bootstrap=dict(count=COUNT, stratified=True, quantiles=[.16, .84], fixed_selection=True,
                               receipts={k: h for k, (_, h) in runs.items()}),
                **summarize(fits, {k: v for k, (v, _) in runs.items()}))
    guard()
    files = tables(data, history)
    files["results.md"] = display(data)
    files["results.json"] = c.encode(worker.record("REPORT", parents, **data))+b"\n"
    refs = {name: c.write(folder/name, lambda f: f.write(payload)) for name, payload in files.items()}
    c.publish(folder/"complete.json", worker.record("TABLES", parents, files=refs))
    return verify(folder, parents)


def verify(folder, parents):
    doc = worker.read(folder/"complete.json", "TABLES", parents)
    c.require(set(doc["files"]) == {"results.json", "results.md", "rejection.csv", "fits.csv",
                                    "intervals.csv", "epochs.csv"}, "Partial report")
    for k, ref in doc["files"].items():
        c.verify(folder, ref, k)
    worker.read(folder/"results.json", "REPORT", parents)
    return doc["content_hash"]
