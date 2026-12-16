"""Fast saved-metadata results and epoch recovery; no model or test evaluation."""
from pathlib import Path
from . import contracts as c, ema
from ..run3_pilot.reporting import recovery, display


def show(root, *, epochs=False,readout="both"):
    root=Path(root)
    spec=c.read(root/"campaign_spec.json","SPEC")
    if spec["parents"]["membership"]!=c.MEMBERSHIP or spec["recipe"]!=c.recipe(spec["recipe"]["mode"]):
        raise ValueError("Unexpected Run2 recipe/membership")
    if readout not in ("raw","ema","both"):
        raise ValueError("Expected raw, ema or both readouts")
    has_ema=ema.enabled(spec)
    if readout=="ema" and not has_ema:
        raise ValueError("This historical campaign has no EMA companion")
    readouts=[k for k in ("raw","ema") if (readout in (k,"both")) and (k=="raw" or has_ema)]
    if not (root/"population.json").exists():
        print("Particle preparation has not published its population yet; inspect the bound prepare log.")
        return
    population=c.read(root/"population.json","POPULATION",dict(spec=spec["content_hash"]))
    if not epochs and (root/"results.json").exists():
        for kind in readouts:
            path=root/("results.json" if kind=="raw" else "results_ema.json")
            if not path.exists():
                print(kind.upper()+" final publication is pending.")
                continue
            result=c.read(path,"RESULTS" if kind=="raw" else "EMA_RESULTS")
            if (result["parents"].get("spec")!=spec["content_hash"]
                    or result["parents"].get("population")!=population["content_hash"]):
                raise ValueError("Results belong to another source or population")
            ordered=dict(result,selected={k:result["selected"][k] for k in c.STAGES})
            print(kind.upper()+" readout | matching "+kind.upper()+" anchors")
            print(display(ordered))
        return
    fits={stage:c.read(root/stage/"training_report.json","FIT") for stage in c.STAGES
          if (root/stage/"training_report.json").exists()}
    for stage,fit in fits.items():
        if (fit["stage"]!=stage or fit["parents"].get("spec")!=spec["content_hash"]
                or fit["parents"].get("population")!=population["content_hash"]):
            raise ValueError("Anchor report belongs to another source or population")
    print("Frozen Run2 six-class development validation; equal-class TRAIN sampling.")
    print("Stage      Readout Epoch       Val AUC   Accuracy  AUC rec.%")
    for stage in c.STAGES:
        for path in sorted((root/stage).glob("epoch_*.json")):
            row=c.read(path,"EPOCH")
            if (row["stage"]!=stage or row["parents"].get("spec")!=spec["content_hash"]
                    or row["parents"].get("population")!=population["content_hash"]):
                raise ValueError("Epoch stage differs")
            for kind in readouts:
                h=fits.get("M0HLT");o=fits.get("OFFLINE")
                if kind=="ema":
                    if "ema" not in row:
                        raise ValueError("Missing EMA epoch observation")
                    ema.validate_epoch(row,spec["recipe"])
                    m=row["ema"]["validation"]
                    h=h["ema"] if h else None;o=o["ema"] if o else None
                else:
                    m=row["validation"]
                rec=recovery(m["macro_ovr_auc"],h["validation"]["macro_ovr_auc"],o["validation"]["macro_ovr_auc"]) if h and o else None
                value="n/a" if rec is None else f"{rec:.2f}"
                print(f"{stage:<10} {kind.upper():<7} {row['epoch']:>5}  {m['macro_ovr_auc']:>12.8f}  {m['accuracy']:>9.6f} {value:>10}")
    print("Recovery uses completed AUC-selected anchors of the same RAW/EMA readout when available.")
    print("Metadata hashes checked; payloads, full lineage and scheduler not reverified. No inference/test access.")
