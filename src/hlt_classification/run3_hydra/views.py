"""Retain raw Offline slots through the common/extra join. All geometry is in the lab frame."""
import numpy as np

from ..run3_pilot import views as pilot
from .contracts import require

C, F, N, V = pilot.CHARGED, pilot.FULL, pilot.NEUTRAL, pilot.VERTEX
FIELDS = dict(F=F, N=N, V=V)
CAP = dict(F=90, N=60, V=10)
EXTRA = ('isLostTrack', 'VTX_ass', *F[-9:])
EXTRA_IX = [F.index(k) for k in EXTRA]
P4 = pilot.schema.TOFF_VECTOR_FIELDS


def geometry(p4):
    x, y, z, _ = np.moveaxis(np.asarray(p4, np.float64), -1, 0)
    pt = np.hypot(x, y)
    return pt, np.arcsinh(z / np.maximum(pt, 1.e-8)), np.arctan2(y, x)


def wrap(d):
    return np.arctan2(np.sin(d), np.cos(d))


def axis(groups):
    p = np.concatenate([g.vectors.transpose(0, 2, 1) * g.mask.transpose(0, 2, 1) for g in groups], 1)
    v = p.sum(1, dtype=np.float64)
    fallback = p[np.arange(len(p)), geometry(p)[0].argmax(1)]
    v = np.where((geometry(v)[0] < 1.e-8)[:, None], fallback, v)
    return geometry(v)[1:]


def order(a, common=False):
    return [np.argsort(-p[:int(n)] if common else -p, kind='stable')[:90]
            for p,n in zip(a['cpfcandlt_pt_nopuppi'], a['n_cpfcands'], strict=True)]


def slots(indices, cap):
    buf = np.full((len(indices),cap), -1, np.int64)
    for row, ix in zip(buf, indices):
        row[:len(ix)] = ix
    return buf


def raw(a, kind):
    prefix = dict(F='cpfcandlt', N='npfcand', V='sv')[kind]
    fields = FIELDS[kind] + P4
    cols = [a[prefix+'_'+k] for k in fields]
    indices = order(a) if kind == 'F' else [np.arange(min(len(x), CAP[kind])) for x in cols[0]]
    ix = slots(indices, CAP[kind])
    out = np.zeros((*ix.shape, len(fields)), np.float32)
    for i, row in enumerate(indices):
        out[i,:len(row)] = np.column_stack([col[i] for col in cols])[row]
    require(np.isfinite(out).all(), 'Invalid raw object')
    return out, ix


def common(a):
    ordinary = {k: [v[:int(n)] for v,n in zip(x,a['n_cpfcands'], strict=True)]
                if k.startswith('cpfcandlt_') else x for k,x in a.items()}
    return (pilot._pack(pilot._native(ordinary,'cpfcandlt',C),90),
            pilot._pack(pilot._native(a,'npfcand',N),60))


def corrections(a, view):
    if view == 'context':
        return {}
    extra = {}
    for name, i in [('F',0), ('V',2)]:
        prefix = ('cpfcandlt','sv')[i//2]
        g = pilot._pack(pilot._native(a,prefix,FIELDS[name]), CAP[name])
        extra[name] = np.concatenate([g.features,g.vectors],1).transpose(0,2,1)
        extra[name+'_valid'] = g.mask[:,0]
    ix = slots(order(a),90)
    ordinary = (ix >= 0) & (ix < np.asarray(a['n_cpfcands'])[:,None])
    extra['ordinary'] = ordinary
    if view != 'extra':
        common_ix = slots(order(a,True),90)
        same = (ix[:,:,None] == common_ix[:,None,:]) & ordinary[:,:,None]
        require(np.array_equal(same.sum(2),ordinary.astype(int)), 'Lost common track')
        extra['join'] = np.where(ordinary, same.argmax(2), -1)
        extra['changed'] = ordinary.sum(1) != (common_ix >= 0).sum(1)
    return extra


def scouting_slots(a):
    return [slots([np.flatnonzero((q != 0) == charged)[:cap] for q in a['scoutpfcand_charge']],cap)
            for charged, cap in [(True,90),(False,60)]]


def match(a):
    """Same native mapping as DE050, before repair. No appended-track eligibility."""
    cs, ns = scouting_slots(a)
    merged = [np.sort(x[x >= 0]) for x in np.column_stack((cs, ns))]
    pairs = dict(a, n_scoutpfcands=np.array(list(map(len,merged))))
    for k in pilot.schema.hlt_required_branches():
        pairs[k] = [x[ix] for x,ix in zip(a[k], merged, strict=True)]
    matcher = pilot.FullCardinalitySalienceMatcher(pilot.SALIENCE_PT_LINEAR)
    out = np.zeros((*cs.shape,12),np.float32)
    audit = np.zeros((*cs.shape,3),np.float64)
    for b, ix in enumerate(merged):
        h,o,_ = pilot.decode_particle_sets(pairs,b)
        mapping = matcher.match(pilot.from_scouting_particles(h, offline=False),
                                pilot.from_scouting_particles(o, offline=True)).native_offline_index
        rows = np.flatnonzero(h.charge)
        native = mapping[rows]
        good = (native >= 0) & (native < a['n_cpfcands'][b])
        reason = audit[b,:len(rows),0]
        reason[:] = 1
        if not good.any():
            continue
        safe = np.where(good,native,0)
        reason[good] = 2
        good &= o.charge[safe] == h.charge[rows]
        reason[good] = 3
        pt,eta,phi = geometry(h.p4[rows])
        pt0,eta0,phi0 = geometry(o.p4[safe])
        d2 = (eta-eta0)**2 + wrap(phi-phi0)**2
        good &= d2 < .05**2
        reason[good] = 4
        jj = np.flatnonzero(good)
        audit[b,jj,1] = np.sqrt(d2[jj])
        audit[b,jj,2] = pt0[jj]/np.maximum(pt[jj],1.e-8)
        for j,k in enumerate(EXTRA):
            x = a['cpfcandlt_'+k][b][native[jj]].astype(np.float32)
            center, factor = pilot.PARTICLE_SCALE.get(k,(0,1))
            out[b,jj,j] = np.clip((x-center)*factor,-5,5)
        out[b,jj,11] = 1
    return out, audit


def build(view, a, ids):
    """Return classifier tensors and separate sidecars. Never pass labels or observers."""
    side = {}
    if view in ('scouting','scout_sv','scout_sv_match'):
        groups = pilot.scouting(a)
        if view != 'scouting':
            v = pilot._pack(pilot._native(a,'sv',V),10)
            eta,phi = axis(groups)
            _,ev,pv = geometry(v.vectors.transpose(0,2,1))
            for k, delta in [('etarel',ev-eta[:,None]), ('phirel',wrap(pv-phi[:,None]))]:
                v.features[:,V.index(k)] = np.where(v.mask.any(2), delta, 0.)
            groups += (v,)
            if view == 'scout_sv_match':
                side['matched'], side['audit_match'] = match(a)
    elif view == 'offline' or view in ('t06','q07'):
        groups = pilot.offline(a)
    elif view == 'concat':
        groups = pilot.concat(a)
    elif view == 'de050':
        groups = pilot.de050(a,ids)
    elif view == 'extra':
        groups = ()
        side = corrections(a,view)
    else:
        require(view in ('common','joint','multi','context','frozen','t02'), 'Unknown input view')
        groups = common(a)
        if view not in ('common','t02'):
            side = corrections(a,view)
    if groups:
        require(np.logical_or.reduce([g.mask.any((1,2)) for g in groups]).all(), 'Empty jet')
    return groups, side
