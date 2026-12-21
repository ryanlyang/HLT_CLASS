"""Gap tables for fixed, AUC-selected classifiers, with a separate CMS reference."""
from __future__ import annotations

import numpy as np

from ..run3_pilot import reporting, contracts as files
from . import data as d, population as pop, training


def gaps(metrics):
    def delta(a, b):
        return None if a is None or b is None else a-b

    out = {}
    for view in d.PRESETS:
        a, b = metrics["offline"], metrics[view]
        pair = {k: delta(a[k], b[k]) for k in ("macro_ovr_auc", "accuracy")}
        pair["ovr_auc"] = {c: delta(a["ovr_auc"][c], b["ovr_auc"][c]) for c in d.NAMES}
        for k in ("R50", "R30"):
            pair[k] = {c: delta(a[k][c]["rejection"], b[k][c]["rejection"]) for c in d.NAMES[1:]}
        out[view] = pair
    return out


def _selected(root, spec, view):
    folder = root/view
    fit = d.read(folder/"training_report.json", d.PREFIX+"FIT/v1")
    rows = []
    parents = dict(spec=spec["content_hash"])
    for epoch in range(1, spec["recipe"]["epochs"]+1):
        row = d.read(folder/f"epoch_{epoch:02}.json", d.PREFIX+"EPOCH/v1")
        if row["epoch"] != epoch or row["view"] != view or row["parents"] != parents:
            raise ValueError("Epoch chain differs")
        rows.append(row)
        parents["previous"] = row["content_hash"]
    best = max(rows, key=reporting.selection)
    if (fit["view"] != view or fit["epoch"] != best["epoch"] or fit["validation"] != best["validation"]
            or fit["parents"] != dict(spec=spec["content_hash"], selected=best["content_hash"],
                                      last=rows[-1]["content_hash"])):
        raise ValueError("Fit binding or selection differs")
    files.verified(folder, fit["checkpoint"], "selected.pt")
    with np.load(files.verified(folder, fit["predictions"], "validation.npz"), allow_pickle=False) as src:
        a = dict(src)
    if reporting.metrics(a["labels"], a["logits"]) != best["validation"]:
        raise ValueError("Validation replay differs")
    return fit, a, [r["order_sha256"] for r in rows]


def display(report):
    def fmt(x, n=2):
        return f"{x:11.{n}f}" if x is not None else "        n/a"

    lines = [f"JetClass2 {report['mode']} | development validation | CE only | seed 12345",
             "Gaps are Offline minus the indicated trigger view. One fixed checkpoint per fit.",
             "Selected epochs " + "  ".join(f"{v} {report['epochs'][v]}" for v in d.VIEWS)]
    for name, section in report["regions"].items():
        m, g = section["metrics"], section["gaps"]
        lines.append(f"\nOffline pT {name} | {m['offline']['rows']:,} jets")
        lines.append("Metric          Offline    Matched     Direct    Gap (M)    Gap (D)")
        for key in ("accuracy", "macro_ovr_auc"):
            lines.append(f"{key:<13}"+"".join(fmt(x[key], 7) for x in [*(m[v] for v in d.VIEWS), *(g[v] for v in d.PRESETS)]))
        for key in ("ovr_auc", "R50", "R30"):
            lines.append(f"\n{key:<13}    Offline    Matched     Direct    Gap (M)    Gap (D)"
                         + ("    QCD pass O/M/D" if key != "ovr_auc" else ""))
            for cls in (d.NAMES if key == "ovr_auc" else d.NAMES[1:]):
                vals = [m[v][key][cls] for v in d.VIEWS]
                passes = ""
                if key != "ovr_auc":
                    passes = "    " + "/".join(str(t["background_passing"]) for t in vals)
                    vals = [t["rejection"] for t in vals]
                vals += [g[v][key][cls] for v in d.PRESETS]
                lines.append(f"{cls:<13}"+"".join(fmt(v, 7 if key == "ovr_auc" else 2) for v in vals)+passes)
    lines.append("n/a indicates zero QCD passes or a gap involving a censored value.")
    lines.append("1000+ GeV extrapolates beyond the two JetClass2 tuning bins.")
    return "\n".join(lines)+"\n"


def summarize(root, mini):
    spec = d.read(root/"spec.json", d.PREFIX+"SPEC/v1")
    if spec != training.specification(mini):
        raise ValueError("Run specification differs")
    fits, logits = {}, {}
    shared = None
    for view in d.VIEWS:
        fit, a, order = _selected(root, spec, view)
        if shared is None:
            shared = a
            draws = order
        elif draws != order or any(not np.array_equal(a[k], shared[k]) for k in ("labels", "ids", "pt")):
            raise ValueError("Training order or validation population differs")
        fits[view] = fit
        logits[view] = a["logits"]
    pt, y = shared["pt"], shared["labels"]
    if (np.bincount(y).tolist() != spec["recipe"]["quotas"]["validation"]
            or len(np.unique(shared["ids"], axis=0)) != len(pt)):
        raise ValueError("Unexpected validation identities or counts")
    regions = {}
    for name, (lo, hi) in {"inclusive": (200, np.inf), **pop.BINS}.items():
        mask = (pt >= lo) & (pt < hi)
        metrics = {k: reporting.metrics(y[mask], z[mask]) for k, z in logits.items()}
        regions[name] = dict(metrics=metrics, gaps=gaps(metrics))
    report = d.record("RESULTS", dict(spec=spec["content_hash"], **{v:f["content_hash"] for v,f in fits.items()}),
                      mode=spec["recipe"]["mode"], epochs={v:f["epoch"] for v,f in fits.items()},
                      regions=regions)
    d.write_immutable_json(root/"results.json", report)
    output = display(report)
    d.atomic_publish_bytes(root/"results.txt", output.encode())
    print(output, flush=True)
    return report


def cms(root, reference):
    """Compare the completed RAW CMS anchors with the inclusive Delphes results."""
    prefix = "RUN2_EXTRA_FEATURES_CAMPAIGN_"
    membership = "1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19"
    s = d.read(reference/"campaign_spec.json", prefix+"SPEC/v1")
    population = d.read(reference/"population.json", prefix+"POPULATION/v1")
    if (s["parents"]["membership"] != membership or s["recipe"]["mode"] != "full"
            or s["recipe"]["classes"] != list(d.NAMES) or s["recipe"]["epochs"] != 20
            or population["parents"] != {"spec": s["content_hash"]}):
        raise ValueError("Expected full six-class Run 2 reference")
    refs = {}
    for stage in ("OFFLINE", "M0HLT"):
        f = d.read(reference/stage/"training_report.json", prefix+"FIT/v1")
        if (f["parents"]["spec"] != s["content_hash"] or f["parents"]["population"] != population["content_hash"]
                or f["stage"] != stage or f["validation"]["rows"] != 1_000_000 or f["epochs"] != 20):
            raise ValueError("Unexpected CMS anchor report")
        refs[stage] = f
    r = d.read(root/"results.json", d.PREFIX+"RESULTS/v1")
    spec = d.read(root/"spec.json", d.PREFIX+"SPEC/v1", r["parents"]["spec"])
    if (r["mode"] != "pilot" or spec["parents"]["bundle"] != pop.BUNDLE
            or spec["recipe"] != training.recipe(False)):
        raise ValueError("Expected complete pilot results")
    x = r["regions"]["inclusive"]["gaps"]
    y = gaps(dict(offline=refs["OFFLINE"]["validation"], matched=refs["M0HLT"]["validation"],
                  direct=refs["M0HLT"]["validation"]))["matched"]
    print("Inclusive validation | Offline minus trigger | fixed RAW checkpoints")
    print("CMS and Delphes have different inputs, populations and training sizes.")
    print("CMS reference metadata", *[f["content_hash"] for f in refs.values()])
    print("JetClass2 report", r["content_hash"])
    for metric in ("ovr_auc", "R50", "R30"):
        print(f"{metric:<11}    CMS Run 2       Matched        Direct")
        for name in d.NAMES if metric == "ovr_auc" else d.NAMES[1:]:
            vals = [v[metric][name] for v in (y, x["matched"], x["direct"])]
            print(f"{name:<11}"+"".join(f"{v:14.7f}" if v is not None else f"{'n/a':>14}" for v in vals))
