"""Native Run 2 input adapter for the registered 60 fits, one bounded tile at a time.

Only DE050 receives identity keys, as repair provenance. The classifier never
receives indices or labels. Extra targets are constructed separately on TRAIN.
"""
from collections import Counter

import numpy as np

from ..run2_campaign import views as midpoint
from ..run2_inputs import contracts as fields, inputs as native
from ..run2_t02.data import leaves
from ..run3_hydra import graphs, registry, views as donor

CONTRACT = "RUN2_CMS_HYDRA_VIEWS/v1"


def _common(a, audit):
    result = []
    for charged, width, cap in ((True, 19, 90), (False, 7, 60)):
        rows = native._particles(a, "part_", False, charged, audit)
        result.append(native._pack(native._sort(rows), width, cap))
    return tuple(result)


def _correction(a, common, audit):
    pf = native._particles(a, "part_", True, True, audit)
    lt = native._particles(a, "losttrack_", True, True, audit)
    rows = native._sort([np.concatenate((p, l)) for p, l in zip(pf, lt, strict=True)])
    f = native._pack(rows, 30, 90)
    v = native._pack(native._sv(a, audit), 11, 10)
    side = {}
    for k, g in (("F", f), ("V", v)):
        side[k] = np.concatenate([g.features, g.vectors], axis=1).transpose(0, 2, 1)
        side[k+"_valid"] = g.mask[:, 0]
    ordinary = f.mask[:, 0] & (f.features[:, fields.FULL.index("isLostTrack")] == 0)
    side["ordinary"] = ordinary
    if common:
        # A stable merge with lost tracks preserves the exact PF prefix, even at equal pT.
        join = np.where(ordinary, np.cumsum(ordinary, axis=1) - 1, -1)
        jet, slot = np.where(ordinary)
        rank = join[jet, slot]
        if (not common[0].mask[jet, 0, rank].all() or
                not np.array_equal(f.vectors[jet, :, slot], common[0].vectors[jet, :, rank])):
            raise ValueError("Ordinary PF identity lost in correction join")
        side["join"] = join
        side["changed"] = ordinary.sum(1) != common[0].mask[:, 0].sum(1)
    return side


def _matches(a, charged, audit):
    """Match on the capped midpoint endpoint, then restore stable native HLT pT order."""
    endpoint = midpoint.endpoint_records(a)
    pf = native._particles(a, "part_", True, True, audit)
    matcher = midpoint.FullCardinalitySalienceMatcher(midpoint.SALIENCE_PT_LINEAR)
    out = np.zeros((len(pf), 90, 12), np.float32)
    detail = np.zeros((len(pf), 90, 3), np.float64)
    for i, ordinary in enumerate(pf):
        h, o, _ = midpoint.decode_particle_sets(endpoint, i)
        mapping = matcher.match(midpoint.from_scouting_particles(h, offline=False),
                                midpoint.from_scouting_particles(o, offline=True)).native_offline_index
        ix = np.flatnonzero(h.charge)
        v = h.p4[ix].astype(np.float32)
        ix = ix[np.argsort(-np.hypot(v[:, 0], v[:, 1]), kind="stable")]
        if not np.array_equal(h.p4[ix].astype(np.float32), charged.vectors[i].T[charged.mask[i, 0]]):
            raise ValueError("Match and HLT encoder disagree on charged slots")
        target = mapping[ix]
        reason = detail[i, :len(ix), 0]
        reason[:] = 1
        good = (target >= 0) & (target < len(ordinary))
        if not good.any():
            continue
        safe = np.where(good, target, 0)
        reason[good] = 2
        good &= h.charge[ix] == o.charge[safe]
        reason[good] = 3
        pt, eta, phi = donor.geometry(h.p4[ix])
        pt0, eta0, phi0 = donor.geometry(o.p4[safe])
        d2 = (eta-eta0)**2 + donor.wrap(phi-phi0)**2
        good &= d2 < .05**2
        reason[good] = 4
        use = np.flatnonzero(good)
        detail[i, use, 1] = np.sqrt(d2[use])
        detail[i, use, 2] = pt0[use] / np.maximum(pt[use], 1.e-8)
        out[i, use, :11] = ordinary[target[use]][:, donor.EXTRA_IX]
        out[i, use, 11] = 1
    return dict(matched=out, audit_match=detail)


def build(key, columns, *, role, identities=None, audit=None):
    """Build model inputs and auxiliary TRAIN targets as separate dictionaries."""
    if role not in ("train", "validation"):
        raise PermissionError("Development roles only")
    if (fields.FULL, fields.NEUTRAL, fields.VERTEX, fields.P4) != (donor.F, donor.N, donor.V, donor.P4):
        raise ValueError("Feature layout drift")
    fit = registry.FITS[key]
    view = fit.view
    audit = Counter() if audit is None else audit
    side = {}
    if fit.student or key == "M0HLT":
        groups = native.hlt(columns, audit)
    elif view == "t02":
        return graphs.trees(leaves(columns)), {}
    elif view in ("offline", "t06", "q07"):
        groups = native.offline(columns, audit)
    elif view == "concat":
        groups = native.concat(columns, audit)
    elif view == "de050":
        if identities is None:
            raise ValueError("Missing midpoint identities")
        groups = midpoint.de050(columns, identities)
    elif view in ("common", "frozen", "joint", "multi", "context", "extra"):
        groups = () if view == "extra" else _common(columns, audit)
        if view not in ("common", "context"):
            side = _correction(columns, groups, audit)
    elif view in ("scout_sv", "scout_sv_match"):
        groups = native.hlt(columns, audit)
        v = native._pack(native._sv(columns, audit), 11, 10)
        eta, phi = donor.axis(groups)
        _, ev, pv = donor.geometry(v.vectors.transpose(0, 2, 1))
        for k, delta in (("etarel", ev-eta[:, None]), ("phirel", donor.wrap(pv-phi[:, None]))):
            v.features[:, fields.VERTEX.index(k)] = np.where(v.mask.any(2), delta, 0.)
        if view == "scout_sv_match":
            side = _matches(columns, groups[0], audit)
        groups += (v,)
    else:
        raise ValueError("Unmapped Run 2 view " + view)
    if groups and not np.logical_or.reduce([g.mask.any((1, 2)) for g in groups]).all():
        raise ValueError("Empty classifier input")
    for i, g in enumerate(groups):
        # Native sorted positions suffice for trimming. No source or construction ID.
        side["x"+str(i)] = g.features
        side["p"+str(i)] = g.vectors
        side["m"+str(i)] = g.mask
        side["slot"+str(i)] = np.where(g.mask[:, 0], np.arange(g.mask.shape[2]), -1)
    aux = {}
    if fit.physical and role == "train":
        from .physical import target
        aux = target(fit.physical, columns, groups, audit)
    return side, aux
