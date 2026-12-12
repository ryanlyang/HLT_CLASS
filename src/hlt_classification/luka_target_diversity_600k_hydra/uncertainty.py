"""On-demand saved-prediction CPU report; no inference or scheduler side effects."""
from pathlib import Path
import time

from hlt_classification.data.cache_contracts import array_sha256
from . import artifacts as a,contracts as c,registry as r,execution,population,statistics,reporting,resources


def report(root,task,*,readout="RAW",rejections=False):
    root=Path(root); row=r.cell(task)
    if row["role"]!="student" or readout not in ("RAW","EMA05"): raise ValueError("Uncertainty needs a student and registered readout")
    spec,values=execution.load(root)
    pop=population.Population(root/"population",source_hash=values["source"]["content_hash"])
    meta=pop.arrays("validation")
    # Authenticate shared source/population/input/report lineage across all
    # retained outcomes before making any paired comparison.
    reporting.results(root)
    tasks=(task,f"B00_s{row['seed']}",f"teacher_OFFLINE_s{row['seed']}")
    frames=[]; parents=dict(spec=spec["content_hash"])
    for name in tasks:
        fit=c.validate(a.read(root/"fits"/name,"fit.json"),"FIT")
        if (fit["task"]!=name or fit["parents"].get("spec")!=spec["content_hash"]
                or fit["validation_ids_hash"]!=array_sha256("validation_identities",meta["identities"])
                or fit["validation_labels_hash"]!=array_sha256("validation_labels",meta["labels"])):
            raise ValueError("Paired prediction identity differs")
        if readout not in fit["readouts"]: raise ValueError("Required paired readout is missing")
        frames.append(a.load_array(root/"fits"/name,fit["readouts"][readout]["probabilities"]))
        parents[name]=fit["content_hash"]
    begun=time.perf_counter()
    influence={name:statistics.delta_interval(meta["labels"],*frames,name) for name in ("macro_ovr_auc","accuracy")}
    bootstrap=statistics.rejection_bootstrap(meta["labels"],*frames,parents=parents) if rejections else None
    return c.artifact("RESULTS",parents=parents,task=task,readout=readout,
        evidence_scope="authenticated_saved_paired_predictions_only",influence=influence,rejection_bootstrap=bootstrap,
        seconds=time.perf_counter()-begun,peak_host_bytes=resources.host_peak_bytes(),
        conditional_jet_sample_only=True,training_seed_uncertainty=False,selection_uncertainty_included=False,
        inference_performed=False,scheduler_queried=False)
