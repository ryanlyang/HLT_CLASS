"""Build finite native ParT inputs with explicit units, masks and repair counts."""
from __future__ import annotations

from collections import Counter
import awkward as ak
import numpy as np

from ..scouting.inputs import ParticleInputs
from . import contracts as c


def wrap_phi(phi):
    return (phi+np.pi) % (2*np.pi) - np.pi


def _finite(x, name):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite required {name}")
    return x


def _scalar(a, key):
    x = np.asarray(a[key], dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Invalid scalar {key}")
    return _finite(x, key)


def _read(a, prefix, fields, charged=None):
    raw = {k:ak.Array(a[prefix+k]) for k in fields}
    first = next(iter(raw.values()))
    if first.ndim != 2:
        raise ValueError("Expected jagged particle or vertex arrays")
    n = np.asarray(ak.num(first), dtype=np.int64)
    for k,v in raw.items():
        if v.ndim != 2 or not np.array_equal(n, ak.to_numpy(ak.num(v))):
            raise ValueError(f"Inconsistent lengths in {prefix+k}")
    if charged is not None:
        q = _finite(ak.to_numpy(ak.flatten(raw["charge"])), prefix+"charge")
        if not np.array_equal(q, q.astype(np.int64)):
            raise ValueError("Noninteger charge")
        keep = raw["charge"] != 0 if charged else raw["charge"] == 0
        if prefix == "losttrack_" and not bool(ak.all(keep)):
            raise ValueError("Neutral lost track")
        raw = {k:v[keep] for k,v in raw.items()}
        n = ak.to_numpy(ak.sum(keep, axis=1)).astype(np.int64)
    return {k:ak.to_numpy(ak.flatten(v)).astype(np.float64) for k,v in raw.items()}, n


def _normalize(x, fields, scale, prefix, diagnostics):
    out = np.column_stack([x[k] for k in fields]).astype(np.float32)
    for j,k in enumerate(fields):
        v = out[:,j]
        if k == "btagSip3dSig":
            diagnostics[prefix+"nan_btagSip3dSig"] += int(np.isnan(v).sum())
            diagnostics[prefix+"inf_btagSip3dSig"] += int(np.isinf(v).sum())
        else:
            _finite(v, prefix+k)
        if k in scale:
            center,factor = scale[k]
            v = np.clip((v-np.float32(center))*np.float32(factor), -5., 5.)
        out[:,j] = np.where(np.isnan(v), 0., v)
    return _finite(out, "normalized features")


def _significance(value, error, key, diagnostics):
    _finite(value, key+" value")
    if np.any(np.isfinite(error)&(error<0)):
        raise ValueError("Negative uncertainty in "+key)
    good = np.isfinite(error)&(error>0)
    diagnostics[key+"invalid_uncertainty"] += int((~good).sum())
    return np.divide(value,error,out=np.zeros_like(value),where=good)


def _rows(matrix, lengths):
    offsets = np.r_[0, np.cumsum(lengths)]
    return [matrix[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:],strict=True)]


def _sort(rows):
    return [row[np.argsort(-np.hypot(row[:,-4],row[:,-3]),kind="stable")] for row in rows]


def _particles(a, prefix, full, charged, diagnostics):
    fields = c.FULL if full else c.CHARGED if charged else c.NEUTRAL
    derived = {"pt_log_nopuppi","e_log_nopuppi","etarel","phirel","abseta",
               "isLostTrack","dxy","dxysig","dz","dzsig"}
    required = set(c.P4)|{"charge","deta","dphi"}|{c.ALIASES.get(k,k) for k in fields if k not in derived}
    if charged:
        required.update(("d0val","d0err","dzval","dzerr"))
    raw,lengths = _read(a, prefix, sorted(required), charged)
    ref = "hlt_jet_" if prefix == "hlt_part_" else "jet_"
    eta0,phi0 = _scalar(a,ref+"eta"),_scalar(a,ref+"phi")
    if len(eta0) != len(lengths) or len(phi0) != len(lengths):
        raise ValueError("Axis row count differs")
    p4 = np.column_stack([raw[k] for k in c.P4])
    _finite(p4, prefix+"vectors")
    pt = np.hypot(raw["px"],raw["py"])
    if np.any(pt<=0) or np.any(raw["energy"]<=0):
        raise ValueError("Nonpositive native pT or energy")
    eta = np.arcsinh(raw["pz"]/pt)
    phi = np.arctan2(raw["py"],raw["px"])
    etasign = np.where(eta0>0,1.,-1.)
    expected = np.repeat(etasign,lengths)*(eta-np.repeat(eta0,lengths))
    dphi = wrap_phi(phi-np.repeat(phi0,lengths))
    if (not np.allclose(raw["deta"],expected,atol=c.TOLERANCE,rtol=0)
            or not np.allclose(wrap_phi(raw["dphi"]-dphi),0,atol=c.TOLERANCE,rtol=0)):
        raise ValueError("Native particle relative-angle convention differs")
    values = {k:raw[c.ALIASES.get(k,k)] for k in fields if k not in derived}
    values.update(pt_log_nopuppi=np.log(pt), e_log_nopuppi=np.log(raw["energy"]),
                  etarel=raw["deta"], phirel=raw["dphi"], abseta=np.abs(eta))
    if charged:
        values.update(dxy=-.1*raw["d0val"], dz=.1*raw["dzval"],
                      dxysig=-_significance(raw["d0val"],raw["d0err"],prefix+"d0_",diagnostics),
                      dzsig=_significance(raw["dzval"],raw["dzerr"],prefix+"dz_",diagnostics))
    if full:
        values["isLostTrack"] = np.full(len(pt), float(prefix=="losttrack_"))
    return _rows(np.column_stack((_normalize(values,fields,c.SCALE,prefix,diagnostics),p4)).astype(np.float32),lengths)


def _sv(a, diagnostics):
    raw,lengths = _read(a, "sv_", c.VERTEX[1:]+("pt","ptrel","deltaR"))
    jeteta,jetphi,jetpt = (_scalar(a,"jet_"+k) for k in ("eta","phi","pt"))
    if any(len(v)!=len(lengths) for v in (jeteta,jetphi,jetpt)):
        raise ValueError("SV axis row count differs")
    for k,v in raw.items():
        _finite(v,"sv_"+k)
    if np.any(raw["pt"]<=0):
        raise ValueError("Invalid SV pt")
    eta = np.repeat(jeteta,lengths)+np.repeat(np.where(jeteta>0,1.,-1.),lengths)*raw["etarel"]
    phi = wrap_phi(np.repeat(jetphi,lengths)+raw["phirel"])
    if (not np.allclose(np.abs(eta),raw["abseta"],atol=c.TOLERANCE,rtol=0)
            or not np.allclose(np.hypot(raw["etarel"],raw["phirel"]),raw["deltaR"],
                               atol=c.TOLERANCE,rtol=0)
            or not np.allclose(raw["pt"]/np.repeat(jetpt,lengths),raw["ptrel"],
                               atol=c.TOLERANCE,rtol=0)):
        raise ValueError("Stored SV geometry or pT ratio differs from the native axis")
    momentum = raw["pt"]*np.cosh(eta)
    energy = np.hypot(raw["mass"],momentum)
    negative = raw["mass"]<0
    if negative.any():
        energy2 = momentum[negative]**2 - raw["mass"][negative]**2
        if not np.isfinite(energy2).all() or np.any(energy2<=0):
            raise ValueError("Invalid signed SV energy squared")
        energy[negative] = np.sqrt(energy2)
        diagnostics["sv_signed_negative_mass_objects"] += int(negative.sum())
    p4 = np.column_stack((raw["pt"]*np.cos(phi),raw["pt"]*np.sin(phi),
                          raw["pt"]*np.sinh(eta),energy))
    values = dict(raw,pt_log=np.log(raw["pt"]))
    return _rows(np.column_stack((_normalize(values,c.VERTEX,c.SV_SCALE,"sv_",diagnostics),
                                 _finite(p4,"SV vectors"))).astype(np.float32),lengths)


def _pack(rows, width, cap):
    buf = np.zeros((len(rows),cap,width+4),np.float32)
    lengths = np.asarray([len(row) for row in rows], np.int32)
    for i,row in enumerate(rows):
        if len(row):
            buf[i] = row[np.arange(cap)%len(row)]
    return ParticleInputs(buf[:,:,:width].transpose(0,2,1).copy(),
                          buf[:,:,width:].transpose(0,2,1).copy(),
                          np.arange(cap)[None,None,:] < lengths[:,None,None],lengths)


def hlt(a, diagnostics=None):
    diagnostics = Counter() if diagnostics is None else diagnostics
    return (_pack(_sort(_particles(a,"hlt_part_",False,True,diagnostics)),19,90),
            _pack(_sort(_particles(a,"hlt_part_",False,False,diagnostics)),7,60))


def offline(a, diagnostics=None):
    diagnostics = Counter() if diagnostics is None else diagnostics
    pf = _particles(a,"part_",True,True,diagnostics)
    lost = _particles(a,"losttrack_",True,True,diagnostics)
    merged = _sort([np.concatenate((p,l)) for p,l in zip(pf,lost,strict=True)])
    return (_pack(merged,30,90),_pack(_sort(_particles(a,"part_",False,False,diagnostics)),7,60),
            _pack(_sv(a,diagnostics),11,10))


def concat(a, diagnostics=None):
    diagnostics = Counter() if diagnostics is None else diagnostics
    h,o = hlt(a,diagnostics),offline(a,diagnostics)
    result = []
    for i,fields,cap in ((0,c.CHARGED,90),(1,c.NEUTRAL,60)):
        project = [c.FULL.index(k) for k in fields] if i==0 else list(range(7))
        rows = []
        for j in range(len(h[i].features)):
            hf = h[i].features[j].T[h[i].mask[j,0]]
            hv = h[i].vectors[j].T[h[i].mask[j,0]]
            of = o[i].features[j,project].T[o[i].mask[j,0]]
            ov = o[i].vectors[j].T[o[i].mask[j,0]]
            rows.append(np.concatenate((np.column_stack((hf,hv)),np.column_stack((of,ov)))))
        result.append(_pack(_sort(rows),len(fields),cap*2))
    return tuple(result)
