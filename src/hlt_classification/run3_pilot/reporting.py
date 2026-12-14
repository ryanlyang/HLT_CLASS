"""Six-way validation and recovery, with one fixed selected epoch per fit."""
from __future__ import annotations

import math
import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import roc_auc_score

from . import contracts as c
from .data import NAMES


def metrics(labels, logits):
    y = np.asarray(labels)
    if (y.ndim != 1 or y.dtype.kind not in "iu" or not np.array_equal(np.unique(y), np.arange(6))
            or logits.shape != (len(y), 6) or not np.isfinite(logits).all()):
        raise ValueError("Invalid six-class validation predictions")
    logp = log_softmax(logits.astype(np.float64), axis=1)
    probs = np.exp(logp)
    pred = logits.argmax(axis=1)
    correct = y == pred
    confidence = probs.max(axis=1)
    bins = np.minimum((confidence*15).astype(int), 14)
    ovr = {name: float(roc_auc_score(y == k, probs[:, k])) for k, name in enumerate(NAMES)}
    result = dict(rows=len(y), accuracy=float(correct.mean()),
                  cross_entropy=float(-logp[np.arange(len(y)), y].mean()),
                  macro_ovr_auc=float(np.mean(list(ovr.values()))), ovr_auc=ovr,
                  brier=float(np.mean(np.square(probs - np.eye(6)[y]).sum(axis=1))),
                  ece15=float(np.abs(np.bincount(bins, weights=correct-confidence)).sum()/len(y)),
                  class_efficiency={name: float(correct[y == k].mean()) for k, name in enumerate(NAMES)})
    qcd = y == 0
    for pct in (50, 30):
        values = {}
        for k, name in enumerate(NAMES[1:], start=1):
            # Log-odds is monotone in p(k)/(p(k)+p(QCD)) and avoids softmax underflow.
            score = logits[:, k].astype(np.float64) - logits[:, 0]
            sig = np.sort(score[y == k])[::-1]
            cut = sig[math.ceil(len(sig)*pct/100)-1]
            passed = int((score[qcd] >= cut).sum())
            values[name] = dict(log_odds_cut=float(cut), signal_count=len(sig),
                                signal_passing=int((sig >= cut).sum()), background_count=int(qcd.sum()),
                                background_passing=passed, status="measured" if passed else "censored",
                                rejection=int(qcd.sum())/passed if passed else None)
        result[f"R{pct}"] = values
    return result


def selection(row):
    m = row["validation"]
    return m["macro_ovr_auc"], -m["cross_entropy"], -row["epoch"]


def recovery(value, hlt, offline):
    if any(v is None or not math.isfinite(v) for v in (value, hlt, offline)) or offline <= hlt:
        return None
    return 100 * (value-hlt) / (offline-hlt)


def comparison(results):
    selected = {k: results[k]["validation"] for k in c.STAGES}
    def gap(get):
        return recovery(*(get(selected[k]) for k in ("DE000", "M0HLT", "OFFLINE")))
    recovered = {key: gap(lambda m: m[key]) for key in ("accuracy", "macro_ovr_auc")}
    for key in ("class_efficiency", "ovr_auc"):
        recovered[key] = {name: gap(lambda m: m[key][name]) for name in NAMES}
    for key in ("R50", "R30"):
        recovered[key] = {name: gap(lambda m: m[key][name]["rejection"]) for name in NAMES[1:]}
    return dict(selected=selected, epochs={k: results[k]["epoch"] for k in c.STAGES},
                recovery_pct=recovered)


def display(summary):
    def fmt(value, decimals=2):
        return "n/a" if value is None else f"{value:.{decimals}f}"
    lines = ["Development validation | one seed | fixed AUC-selected checkpoints",
             "Model      Epoch      Accuracy       Macro AUC          CE"]
    for name, m in summary["selected"].items():
        lines.append(f"{name:<10} {summary['epochs'][name]:>5}    {m['accuracy']:>10.6f}    "
                     f"{m['macro_ovr_auc']:>12.8f}    {m['cross_entropy']:>8.5f}")
    r = summary["recovery_pct"]
    lines.append(f"DE000 recovery (%)    accuracy {fmt(r['accuracy'])}    AUC {fmt(r['macro_ovr_auc'])}")
    for key in ("R50", "R30"):
        lines.append(f"\n{key}        M0HLT     OFFLINE       DE000   Recovery (%)")
        for cls in NAMES[1:]:
            values = [summary["selected"][k][key][cls]["rejection"] for k in ("M0HLT","OFFLINE","DE000")]
            columns = " ".join(f"{fmt(v) if v is not None else 'censored':>11}" for v in values)
            lines.append(f"{cls:<5}{columns}   {fmt(r[key][cls]):>11}")
    lines.append("Censored means zero QCD passing. A nonpositive or unresolved gap gives n/a.")
    return "\n".join(lines) + "\n"
