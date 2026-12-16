"""Run 2 native views and an explicit raw-field bridge to the midpoint donor."""
from collections import Counter
import awkward as ak
import numpy as np

from ..run2_inputs import inputs as native, contracts as fields
from ..scouting import repair, schema
from ..scouting.hcwdl_fullcard_salience_matcher import FullCardinalitySalienceMatcher
from ..scouting.hcwdl_fullcard_salience_contracts import SALIENCE_PT_LINEAR
from ..scouting.highcov_matcher import from_scouting_particles
from ..scouting.particles import decode_particle_sets

CONTRACT = "RUN2_NATIVE_MIDPOINT_VIEWS/v1"


def concat_groups(hlt, offline):
    out=[]
    for i,names,cap in ((0,fields.CHARGED,90),(1,fields.NEUTRAL,60)):
        indices=[fields.FULL.index(k) for k in names] if i==0 else list(range(7))
        rows=[]
        for j in range(len(hlt[i].features)):
            h=hlt[i].mask[j,0];o=offline[i].mask[j,0]
            rows.append(np.concatenate((np.column_stack((hlt[i].features[j].T[h],hlt[i].vectors[j].T[h])),
                                        np.column_stack((offline[i].features[j,indices].T[o],offline[i].vectors[j].T[o])))))
        out.append(native._pack(native._sort(rows),len(names),cap*2))
    return tuple(out)


def endpoint_records(a):
    """Raw endpoint records, before clipping; lost tracks never enter this bridge."""
    out={}
    for source,destination,charged in (("hlt_part_","scoutpfcand",None),
                                        ("part_","cpfcandlt",True),("part_","npfcand",False)):
        charge=ak.Array(a[source+"charge"])
        mask=ak.ones_like(charge,dtype=bool) if charged is None else ((charge!=0) if charged else (charge==0))
        get=lambda k:ak.Array(a[source+k])[mask]
        p4={k:get(k) for k in fields.P4}
        pt=np.hypot(p4["px"],p4["py"])
        value=dict(p4,charge=get("charge"),pt_log=np.log(pt),pt_log_nopuppi=np.log(pt),
                   e_log=np.log(p4["energy"]),e_log_nopuppi=np.log(p4["energy"]),
                   abseta=np.abs(np.arcsinh(p4["pz"]/pt)),etarel=get("deta"),phirel=get("dphi"))
        for name in ("quality","lostInnerHits","normchi2","btagEtaRel","btagPtRatio","btagPParRatio",
                     "isEl","isMu","isChargedHad","isGamma","isNeutralHad"):
            value[name]=get(fields.ALIASES.get(name,name))
        def sig(v,e):
            x,y=get(v),get(e)
            return ak.where(np.isfinite(y)&(y>0),x/ak.where(np.isfinite(y)&(y>0),y,1),0)
        value.update(dxy=-.1*get("d0val"),dz=.1*get("dzval"),
                     dxysig=-sig("d0val","d0err"),dzsig=sig("dzval","dzerr"))
        # Native HLT caps are applied by pT within particle type, before matching.
        if charged is None:
            q=ak.to_list(value["charge"]);t=ak.to_list(pt)
            indices=[]
            for qi,ti in zip(q,t,strict=True):
                qi,ti=np.asarray(qi),np.asarray(ti)
                keep=np.r_[np.flatnonzero(qi!=0)[np.argsort(-ti[qi!=0],kind="stable")[:90]],
                           np.flatnonzero(qi==0)[np.argsort(-ti[qi==0],kind="stable")[:60]]]
                indices.append(np.sort(keep).tolist())
            ix=ak.Array(indices)
            value={k:v[ix] for k,v in value.items()}
        for name,x in value.items():
            out[destination+"_"+name]=x
        count=ak.to_numpy(ak.num(value["px"]))
        out[{"scoutpfcand":"n_scoutpfcands","cpfcandlt":"n_cpfcands","npfcand":"n_npfcands"}[destination]]=count
    out["n_lts"]=np.zeros(len(out["n_cpfcands"]),np.int64)
    return out


def de050(a, identities):
    pairs=endpoint_records(a)
    n=len(identities)
    if n!=len(pairs["n_scoutpfcands"]):
        raise ValueError("Midpoint identity count differs")
    assignment=np.full((n,schema.HLT_MAX_LENGTH),-1,np.int32)
    p4=[]
    matcher=FullCardinalitySalienceMatcher(SALIENCE_PT_LINEAR)
    for i in range(n):
        h,o,_=decode_particle_sets(pairs,i)
        match=matcher.match(from_scouting_particles(h,offline=False),from_scouting_particles(o,offline=True))
        assignment[i,:len(h.p4)]=match.native_offline_index
        p4.append(o.p4)
    midpoint=repair.build_uniform_shell_exact_inputs(
        pairs,p4,assignment,offline_numerator=1,offline_denominator=2,offline_arrays=pairs,
        identity_keys=identities,
        matched_unclassified_hlt_policy=repair.PAIRING_VALIDITY_UNCLASSIFIED_HLT_POLICY,
        matched_unclassified_offline_policy=repair.PAIRING_VALIDITY_UNCLASSIFIED_OFFLINE_POLICY)
    index={s.branch:i for i,s in enumerate(schema.HLT_FEATURE_SPECS)}
    result=[]
    for names,cap in ((fields.CHARGED,90),(fields.NEUTRAL,60)):
        columns=[index["scoutpfcand_"+k.removesuffix("_nopuppi")] for k in names]
        rows=[]
        for x,p,mask in zip(midpoint.features,midpoint.vectors,midpoint.mask,strict=True):
            charged=x[index["scoutpfcand_charge"]]!=0
            keep=mask[0] & (charged if names==fields.CHARGED else ~charged)
            rows.append(np.column_stack((x[columns].T[keep],p.T[keep])))
        result.append(native._pack(native._sort(rows),len(names),cap))
    return tuple(result)


def build(a, identities):
    diagnostics=Counter()
    h=native.hlt(a,diagnostics);o=native.offline(a,diagnostics)
    return dict(hlt=h,offline=o,concat=concat_groups(h,o),de050=de050(a,identities)),dict(diagnostics)
