"""Read-only point estimates from retained metadata, with fixed paired anchors."""
import math
from pathlib import Path
import numpy as np

from . import artifacts as a,contracts as c,registry as r,metrics,planning,submission


def quantities(measured):
    out = {k:measured["primary"][k] for k in ("macro_ovr_auc","accuracy","cross_entropy")}
    for tail in ("R50","R30"):
        values = []
        for name in c.CLASS_NAMES[1:]:
            value = measured[tail][name].get("rejection")
            out[tail+"_"+name] = value
            values.append(value)
        out[tail+"_geometric_mean"] = math.exp(float(np.log(values).mean())) if all(v is not None for v in values) else None
    return out


def results(root,*,technical=False):
    root = Path(root)
    registry = r.registry()
    saved = {}; lineage = None
    for task in r.fits():
        if not (root/"fits"/task/"fit.json").exists(): continue
        v = c.validate(a.read(root/"fits"/task,"fit.json"),"FIT",technical=technical)
        if v["task"] != task: raise ValueError("Result belongs to another task")
        current = {name:v["parents"][name] for name in ("source","inputs","population")}
        if "spec" in v["parents"]: current["spec"] = v["parents"]["spec"]
        if lineage is None: lineage = current
        if current != lineage: raise ValueError("Cannot combine different source, dataset, recipe execution or input populations")
        report_path = a.authenticate(root/"fits"/task,v["report"])
        report = c.validate(a.read(report_path.parent,report_path.name),"TRAINING_REPORT",technical=technical)
        if report["content_hash"] != v["parents"]["training_report"] or report["task"] != task:
            raise ValueError("Result/report lineage differs")
        saved[task] = (v,report)
    rows = []
    for task in r.fits():
        definition = r.cell(task)
        parents = r.dependencies()[task]
        row = dict(task=task,role=definition["role"],seed=definition["seed"],status="pending",
            accepted_job_id=None,producer_availability={p:p in saved for p in parents},
            supervision_producers=list(parents),readouts={},metadata_verified=False,payloads_verified=False)
        attempt = submission.latest(root,task)
        if attempt is not None:
            row["attempt"] = attempt[0]["attempt"]
            row["accepted_job_id"] = None if attempt[1] is None else attempt[1]["job_id"]
            row["status"] = "submission_ambiguous" if attempt[1] is None else "accepted_saved_observation"
        if task in saved:
            fit,report = saved[task]
            row.update(status="published_metadata_only",metadata_verified=True,completed_epochs=fit["epochs"],
                source_hash=fit["parents"]["source"],late16_20_auc=report["late16_20_auc"])
            for name,record in fit["readouts"].items():
                value = quantities(record["metrics"])
                item = dict(epoch=record["epoch"],update=record["update"],metrics=record["metrics"],quantities=value)
                if definition["role"] == "student":
                    seed = definition["seed"]
                    baseline,offline,comparator = f"B00_s{seed}",f"teacher_OFFLINE_s{seed}",f"B03_s{seed}"
                    def anchor(task_id):
                        return quantities(saved[task_id][0]["readouts"][name]["metrics"]) if task_id in saved and name in saved[task_id][0]["readouts"] else {}
                    b,o,comp = anchor(baseline),anchor(offline),anchor(comparator)
                    item.update(references=dict(baseline=baseline,offline=offline,readout=name,comparator=comparator,
                        supervision_teacher_seed=10,reference_seed=seed),
                        recovery={k:metrics.recovery(v,b.get(k),o.get(k)) for k,v in value.items() if k != "cross_entropy"},
                        delta_B03={k:v-comp[k] if v is not None and comp.get(k) is not None else None for k,v in value.items()})
                row["readouts"][name] = item
        else:
            epochs = root/"fits"/task/"epochs"
            commits = sorted(epochs.glob("*/epoch.json")) if epochs.exists() else []
            row["committed_epochs"] = len(commits)
            if commits:
                last = c.validate(a.read(commits[-1].parent,"epoch.json"),"EPOCH",technical=technical)
                if last["task"] != task or last["epoch"] != len(commits): raise ValueError("Provisional epoch identity differs")
                row.update(status="trained_unpublished" if len(commits)==20 else "incomplete_training",
                    last_durable_marker=last["content_hash"],provisional=last["row"]["readouts"])
        if definition["role"] == "student":
            row["objective"] = planning.describe(task)
        rows.append(row)
    aggregates = {}
    by_task = {v["task"]:v for v in rows}
    for template in r.design()["student_templates"]:
        cells = [by_task[f"{template['id']}_s{s}"] for s in c.SEEDS]
        result = {}
        for readout in ("RAW","EMA05"):
            observations = [cell["readouts"].get(readout) for cell in cells]
            result[readout] = {}
            for quantity in ("macro_ovr_auc","accuracy","R50_geometric_mean","R30_geometric_mean"):
                values = [x["quantities"][quantity] if x else None for x in observations]
                finite = [v for v in values if v is not None]
                result[readout][quantity] = dict(seeds=list(c.SEEDS),values=values,available_seeds=len(finite),
                    mean=float(np.mean(finite)) if len(finite)==2 else None,
                    minimum=min(finite) if len(finite)==2 else None,maximum=max(finite) if len(finite)==2 else None,
                    sample_sd=float(np.std(finite,ddof=1)) if len(finite)==2 else None)
        aggregates[template["id"]] = result
    return c.artifact("RESULTS",technical=technical,parents=dict(registry=registry["content_hash"],**(lineage or {})),
        rows=rows,seed_aggregates=aggregates,live_scheduler_queried=False,evidence_scope="retained_metadata_and_report_checksums",
        predictions_recomputed=False,jet_independence_verified=False,training_seed_inference=False,
        warning="Point estimates are development validation; missing seeds and anchors remain null")
