"""Measured TRAIN targets in the Run 2 coordinate and unit convention."""
import numpy as np

from ..run2_inputs import contracts as c, inputs as native
from ..run3_hydra import registry, sets, targets, views

CONTRACT = "RUN2_CMS_HYDRA_PHYSICAL_TARGETS/v1"


def _particles(a, prefix, charged, audit):
    """Native v3 validates geometry. Keep unscaled fields for thresholds and histograms."""
    rows = native._particles(a, prefix, charged, charged, audit)
    names = c.FULL if charged else c.NEUTRAL
    derived = {"pt_log_nopuppi", "e_log_nopuppi", "etarel", "phirel", "abseta",
               "isLostTrack", "dxy", "dxysig", "dz", "dzsig"}
    needed = set(c.P4) | {"charge", "deta", "dphi"}
    needed.update(c.ALIASES.get(k, k) for k in names if k not in derived)
    if charged:
        needed.update(("d0val", "dzval", "d0err", "dzerr"))
    raw, lengths = native._read(a, prefix, sorted(needed), charged)
    pt = np.hypot(raw["px"], raw["py"])
    values = {k: raw[c.ALIASES.get(k, k)] for k in names if k not in derived}
    values.update(pt_log_nopuppi=np.log(pt), e_log_nopuppi=np.log(raw["energy"]),
                  etarel=raw["deta"], phirel=raw["dphi"], abseta=np.abs(np.arcsinh(raw["pz"]/pt)))
    if charged:
        values.update(dxy=-.1*raw["d0val"], dz=.1*raw["dzval"],
                      isLostTrack=np.full(len(pt), float(prefix == "losttrack_")))
        for field, key, sign in (("dxysig", "d0", -1), ("dzsig", "dz", 1)):
            err = raw[key+"err"]
            values[field] = np.divide(sign*raw[key+"val"], err, out=np.zeros_like(err),
                                      where=np.isfinite(err) & (err > 0))
        # Only nonfinite values have a replacement. +/-10 correspond to v3's
        # normalized saturation at +/-5. Finite |SIP| > 10 survives intact.
        values["btagSip3dSig"] = np.nan_to_num(values["btagSip3dSig"], nan=0., posinf=10., neginf=-10.)
    matrix = np.column_stack([values[k] for k in names]).astype(np.float32)
    for row, raw_fields in zip(rows, native._rows(matrix, lengths), strict=True):
        row[:, :-4] = raw_fields
    return rows


def _vertices(a, audit):
    rows = native._sv(a, audit)
    raw, lengths = native._read(a, "sv_", c.VERTEX[1:] + ("pt",))
    raw["pt_log"] = np.log(raw["pt"])
    matrix = np.column_stack([raw[k] for k in c.VERTEX]).astype(np.float32)
    for row, raw_fields in zip(rows, native._rows(matrix, lengths), strict=True):
        row[:, :-4] = raw_fields
    return rows


def _columns(dest, prefix, names, rows):
    for i, k in enumerate(names + c.P4):
        dest[prefix+"_"+k] = [row[:, i] for row in rows]


def records(a, kinds, audit):
    """Map native rows to the pre-cap field interface used by the target functions."""
    out = {}
    if "F" in kinds:
        pf = _particles(a, "part_", True, audit)
        lt = _particles(a, "losttrack_", True, audit)
        out["n_cpfcands"] = np.array(list(map(len, pf)))
        merged = [np.concatenate((p, l)) for p, l in zip(pf, lt, strict=True)]
        out["cpfcandlt_pt_nopuppi"] = [np.hypot(row[:, -4], row[:, -3]) for row in merged]
        _columns(out, "cpfcandlt", c.FULL, merged)
    if "N" in kinds:
        _columns(out, "npfcand", c.NEUTRAL, native._sort(_particles(a, "part_", False, audit)))
    if "V" in kinds:
        _columns(out, "sv", c.VERTEX, _vertices(a, audit))
    return out


def target(key, columns, hlt, audit):
    if key in registry.LOCAL:
        return targets.spatial(records(columns, "FV", audit), hlt, key)
    if key in registry.SUMMARY:
        kinds = "V" if key == "sv_summary" else "FV"
        return targets.summaries(records(columns, kinds, audit), key)
    if key in sets.SETS:
        return sets.build(records(columns, sets.SETS[key], audit), hlt, key)
    raise ValueError("Unknown physical target")
