"""Matched control gaps and linear recovery at fixed validation checkpoints."""
from __future__ import annotations

import numpy as np

from ..run3_pilot import reporting
from . import data as d, population as pop, recovery as fit


def region(y, scores):
    metrics = {k: reporting.metrics(y, z) for k, z in scores.items()}
    rows = {}

    def add(key, get):
        values = {name: get(metrics[name]) for name in ("M0HLT", "OFFLINE", *fit.STUDENTS)}
        rows[key] = dict(values=values, recovery_pct={
            student: reporting.recovery(values[student], values["M0HLT"], values["OFFLINE"])
            for student in fit.STUDENTS})

    for key in ("accuracy", "macro_ovr_auc"):
        add(key, lambda m: m[key])
    for name in d.NAMES:
        add("AUC/"+name, lambda m: m["ovr_auc"][name])
    for key in ("R50", "R30"):
        for name in d.NAMES[1:]:
            label = key+"/"+name
            add(label, lambda m: m[key][name]["rejection"])
            rows[label]["passing"] = [metrics[k][key][name]["background_passing"]
                                      for k in rows[label]["values"]]
    return dict(metrics=metrics, comparison=rows)


def display(result):
    def fmt(x, n):
        return f"{x:11.{n}f}" if x is not None else "        n/a"

    direct = result.get("contract") == d.PREFIX+"PUBLIC_DIRECT_RESULTS/v1"
    trigger = "Direct" if direct else "Matched"
    title = "Public JetClass-II Direct (M0HLT)" if direct else "JetClass2 Matched"
    lines = [f"{title} {result['mode']} | development validation | one seed",
             "Fixed AUC-selected epochs " + "  ".join(f"{k} {v}" for k,v in result["epochs"].items()),
             f"CONCAT and DE050 use privileged inputs. DirectKD and DE000 use {trigger} only."]
    for name, section in result["regions"].items():
        lines += [f"\nOffline pT {name} | {section['metrics']['M0HLT']['rows']:,} jets",
                  "Metric             M0HLT    OFFLINE   DirectKD      DE000    KD rec%    DE rec%   QCD pass H/O/K/D"]
        for key, row in section["comparison"].items():
            values = "".join(fmt(row["values"][k], 2 if "passing" in row else 7)
                             for k in ("M0HLT", "OFFLINE", *fit.STUDENTS))
            pct = "".join(fmt(row["recovery_pct"][k], 2) for k in fit.STUDENTS)
            passes = "/".join(map(str, row.get("passing", [])))
            lines.append(f"{key:<13}{values}{pct}   {passes}".rstrip())
    lines += ["Recovery (%) = 100 * (student - M0HLT) / (OFFLINE - M0HLT).",
              "n/a indicates zero QCD passes, unresolved values or a nonpositive reference gap.",
              "The 1000+ GeV bin extrapolates beyond the trigger tuning range."]
    return "\n".join(lines)+"\n"


def summarize(parent, root, spec):
    lineage = fit.Lineage(parent, root, spec)
    fits, scores = {}, {}
    ref = None
    for name in (*fit.ANCHORS, *fit.TEACHERS):
        f, a, order = lineage.selected(name)
        if ref is None:
            ref, expected = a, order
        elif order != expected or any(not np.array_equal(a[k], ref[k]) for k in ("ids", "pt", "labels")):
            raise ValueError("Training draws or validation rows differ")
        fits[name], scores[name] = f, a["logits"]
    pt, y = ref["pt"], ref["labels"]
    if (np.bincount(y).tolist() != spec["recipe"]["quotas"]["validation"]
            or len(np.unique(ref["ids"], axis=0)) != len(y) or not np.isfinite(pt).all()):
        raise ValueError("Validation population differs")
    sections = {"inclusive": region(y, scores)}
    for name, (lo, hi) in pop.BINS.items():
        ix = (pt >= lo) & (pt < hi)
        sections[name] = region(y[ix], {k: z[ix] for k, z in scores.items()})
    result = d.record("RECOVERY_RESULTS", dict(spec=spec["content_hash"],
                      **{k: f["content_hash"] for k,f in fits.items()}),
                      mode=spec["recipe"]["mode"], regions=sections,
                      epochs={k: f["epoch"] for k,f in fits.items()})
    d.write_immutable_json(root/"results.json", result)
    text = display(result)
    d.atomic_publish_bytes(root/"results.txt", text.encode())
    print(text, flush=True)
    return result
