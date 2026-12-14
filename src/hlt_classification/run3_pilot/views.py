"""Reference pilot view builders for native paired Run 3 rows."""
from __future__ import annotations

import numpy as np

from ..scouting import repair, schema
from ..scouting.hcwdl_fullcard_salience_contracts import SALIENCE_PT_LINEAR
from ..scouting.hcwdl_fullcard_salience_matcher import FullCardinalitySalienceMatcher
from ..scouting.highcov_matcher import from_scouting_particles
from ..scouting.inputs import ParticleInputs
from ..scouting.particles import decode_particle_sets


VIEW_CONTRACT = "SCOUTING_RUN3_PILOT_VIEWS/v1"
CHARGED = schema.TOFF_CHARGED_FEATURES
NEUTRAL = schema.TOFF_NEUTRAL_FEATURES
FULL = CHARGED[:9] + ("isLostTrack", "VTX_ass") + CHARGED[9:] + (
    "btagSip3dVal", "btagSip3dSig", "btagJetDistVal",
    "pixelBarrelLayersWithMeasurement", "pixelEndcapLayersWithMeasurement",
    "stripTECLayersWithMeasurement", "stripTIBLayersWithMeasurement",
    "stripTIDLayersWithMeasurement", "stripTOBLayersWithMeasurement",
)
VERTEX = ("pt_log", "mass", "etarel", "phirel", "abseta", "ntracks", "normchi2",
          "dxy", "dxysig", "d3d", "d3dsig")
PARTICLE_SCALE = {
    "pt_log_nopuppi": (1, .5), "e_log_nopuppi": (1.3, .5), "abseta": (.6, 1.6),
    "VTX_ass": (4, .3), "normchi2": (5, .2), "quality": (0, .2), "dz": (0, 180),
    "dzsig": (0, .9), "dxy": (0, 300), "dxysig": (0, 1), "btagEtaRel": (1.5, .5),
    "btagPtRatio": (0, 1), "btagPParRatio": (0, 1), "btagSip3dVal": (0, 100),
    "btagSip3dSig": (0, .5), "btagJetDistVal": (0, 40), **{k: (0, .1) for k in FULL[-6:]},
}
SV_SCALE = dict(pt_log=(4, .6), mass=(1.2, .3), abseta=(.5, 1.6), ntracks=(3, .3),
                normchi2=(.8, .6), dxy=(.4, .25), dxysig=(7, .02), d3d=(.5, .2), d3dsig=(7, .02))


def unpack(columns, rows):
    """Restore per-jet arrays from the flat, byte-verified pilot columns."""
    counts = {**schema.COLLECTION_COUNT_BRANCHES, "cpfcandlt": "n_cpfcands"}
    offsets = {}
    for prefix, key in counts.items():
        if key in columns:
            n = columns[key] + columns["n_lts"] if prefix == "cpfcandlt" else columns[key]
            offsets[prefix] = np.r_[0, np.cumsum(n)]
    result = {}
    for key, column in columns.items():
        prefix = key.partition("_")[0]
        if prefix not in schema.COLLECTION_FIELDS:
            result[key] = column[rows]
            continue
        ptr = offsets[prefix]
        if ptr[-1] != len(column):
            raise ValueError(f"Collection length mismatch for {key}")
        result[key] = [column[ptr[i]:ptr[i+1]] for i in rows]
    return result


def _pack(rows, limit):
    """Wrap features and four-vectors, keep padding invalid even for empty collections."""
    length = np.array([len(x) for x in rows], np.int32)
    buf = np.zeros((len(rows), limit, rows[0].shape[1]), np.float32)
    for i, x in enumerate(rows):
        if len(x):
            buf[i] = x[np.arange(limit) % len(x)]
    if not np.isfinite(buf).all():
        raise ValueError("Invalid pilot input")
    mask = np.arange(limit)[None, None, :] < length[:, None, None]
    return ParticleInputs(buf[:, :, :-4].transpose(0, 2, 1).copy(),
                          buf[:, :, -4:].transpose(0, 2, 1).copy(), mask, length)


def _native(a, prefix, fields):
    is_hlt = prefix == "scoutpfcand"
    scale = SV_SCALE if prefix == "sv" else PARTICLE_SCALE
    names = [prefix + "_" + (k.removesuffix("_nopuppi") if is_hlt else k)
             for k in fields + schema.TOFF_VECTOR_FIELDS]
    out = []
    for i, cols in enumerate(zip(*(a[k] for k in names), strict=True)):
        x = np.column_stack(cols).astype(np.float32, copy=False)
        if is_hlt:
            charged = a["scoutpfcand_charge"][i] != 0
            x = x[charged if fields == CHARGED else ~charged]
        if prefix == "cpfcandlt":
            x = x[np.argsort(-a["cpfcandlt_pt_nopuppi"][i], kind="stable")]
        for j, k in enumerate(fields):
            if k in scale:
                center, factor = scale[k]
                x[:, j] = np.clip((x[:, j] - center) * factor, -5, 5)
        out.append(x)
    return out


def scouting(a):
    """The only native input builder for both M0HLT and DE000."""
    return (_pack(_native(a, "scoutpfcand", CHARGED), 90),
            _pack(_native(a, "scoutpfcand", NEUTRAL), 60))


def offline(a):
    return (_pack(_native(a, "cpfcandlt", FULL), 90),
            _pack(_native(a, "npfcand", NEUTRAL), 60),
            _pack(_native(a, "sv", VERTEX), 10))


def concat(a):
    """Keep the union unmarked, sharing particle fields and one embedder per type."""
    result = []
    for kind, prefix, cap in ((CHARGED, "cpfcandlt", 90), (NEUTRAL, "npfcand", 60)):
        both = []
        for h, o in zip(_native(a, "scoutpfcand", kind), _native(a, prefix, kind), strict=True):
            x = np.concatenate((h[:cap], o[:cap]))
            both.append(x[np.argsort(-np.hypot(x[:, -4], x[:, -3]), kind="stable")])
        result.append(_pack(both, 2 * cap))
    return tuple(result)


def de050(a, identities):
    """Use the existing Run 3 midpoint and convert its normalized channels to 19/7."""
    # Select the same native scouting slots as DE000 before legacy 200-slot repair.
    slots = [np.sort(np.r_[np.flatnonzero(q != 0)[:90], np.flatnonzero(q == 0)[:60]])
             for q in a["scoutpfcand_charge"]]
    hlt = {k: [v[ix] for v, ix in zip(a[k], slots, strict=True)] for k in schema.hlt_required_branches()}
    hlt["n_scoutpfcands"] = np.array(list(map(len, slots)))
    pairs = {**a, **hlt}
    mapping = np.full((len(slots), schema.HLT_MAX_LENGTH), -1, np.int32)
    p4 = []
    matcher = FullCardinalitySalienceMatcher(SALIENCE_PT_LINEAR)
    for i, indices in enumerate(slots):
        h, o, _ = decode_particle_sets(pairs, i)
        match = matcher.match(from_scouting_particles(h, offline=False),
                              from_scouting_particles(o, offline=True))
        mapping[i, :len(indices)] = match.native_offline_index
        p4.append(o.p4)
    mid = repair.build_uniform_shell_exact_inputs(
        hlt, p4, mapping, offline_numerator=1, offline_denominator=2, offline_arrays=a,
        identity_keys=identities,
        matched_unclassified_hlt_policy=repair.PAIRING_VALIDITY_UNCLASSIFIED_HLT_POLICY,
        matched_unclassified_offline_policy=repair.PAIRING_VALIDITY_UNCLASSIFIED_OFFLINE_POLICY,
    )
    index = {s.branch: i for i, s in enumerate(schema.HLT_FEATURE_SPECS)}
    groups = []
    for fields, cap in ((CHARGED, 90), (NEUTRAL, 60)):
        cols = [index["scoutpfcand_" + k.removesuffix("_nopuppi")] for k in fields]
        rows = []
        for x, p, mask in zip(mid.features, mid.vectors, mid.mask, strict=True):
            charged = x[index["scoutpfcand_charge"]] != 0
            keep = mask[0] & (charged if fields == CHARGED else ~charged)
            rows.append(np.column_stack((x[cols].T[keep], p.T[keep])))
        groups.append(_pack(rows, cap))
    return tuple(groups)
