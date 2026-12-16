"""Fast saved-metadata results and epoch recovery; no model or test evaluation."""
from pathlib import Path
from . import contracts as c
from ..run3_pilot.reporting import recovery, display


def show(root, *, epochs=False):
    root=Path(root)
    spec=c.read(root/"campaign_spec.json","SPEC")
    if spec["parents"]["membership"]!=c.MEMBERSHIP or spec["recipe"]!=c.recipe(spec["recipe"]["mode"]):
        raise ValueError("Unexpected Run2 recipe/membership")
    if not (root/"population.json").exists():
        print("Particle preparation has not published its population yet; inspect the bound prepare log.")
        return
    population=c.read(root/"population.json","POPULATION",dict(spec=spec["content_hash"]))
    if not epochs and (root/"results.json").exists():
        result=c.read(root/"results.json","RESULTS")
        if (result["parents"].get("spec")!=spec["content_hash"]
                or result["parents"].get("population")!=population["content_hash"]):
            raise ValueError("Results belong to another source or population")
        ordered=dict(result,selected={k:result["selected"][k] for k in c.STAGES})
        print(display(ordered))
        return
    fits={stage:c.read(root/stage/"training_report.json","FIT") for stage in c.STAGES
          if (root/stage/"training_report.json").exists()}
    for stage,fit in fits.items():
        if (fit["stage"]!=stage or fit["parents"].get("spec")!=spec["content_hash"]
                or fit["parents"].get("population")!=population["content_hash"]):
            raise ValueError("Anchor report belongs to another source or population")
    h=fits.get("M0HLT");o=fits.get("OFFLINE")
    print("Frozen Run2 six-class development validation; equal-class TRAIN sampling.")
    print("Stage      Epoch       Val AUC   Accuracy  AUC rec.%")
    for stage in c.STAGES:
        for path in sorted((root/stage).glob("epoch_*.json")):
            row=c.read(path,"EPOCH")
            if (row["stage"]!=stage or row["parents"].get("spec")!=spec["content_hash"]
                    or row["parents"].get("population")!=population["content_hash"]):
                raise ValueError("Epoch stage differs")
            m=row["validation"]
            rec=recovery(m["macro_ovr_auc"],h["validation"]["macro_ovr_auc"],o["validation"]["macro_ovr_auc"]) if h and o else None
            value="n/a" if rec is None else f"{rec:.2f}"
            print(f"{stage:<10} {row['epoch']:>5}  {m['macro_ovr_auc']:>12.8f}  {m['accuracy']:>9.6f} {value:>10}")
    print("Recovery uses completed AUC-selected M0HLT/OFFLINE anchors when available.")
    print("Metadata hashes checked; payloads, full lineage and scheduler not reverified. No inference/test access.")
