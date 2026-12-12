"""Read-only command descriptions; no scheduler access or training side effects."""
from pathlib import Path
from fractions import Fraction
import math

from . import contracts as c,registry as r,artifacts as a


def describe(task):
    row = r.cell(task)
    base=[] if row["role"]=="teacher" or row["base"]=="CE" else ["U"] if row["base"]=="W5" else ["U","C","F"]
    constant=Fraction(5) if row.get("base")=="W5" else Fraction(10,3)
    increment=Fraction(*row.get("existing_increment",[0,1]))/3
    def ratio(value): return [value.numerator,value.denominator]
    return dict(fit=row,banks=list(r.required_banks(task)),dependencies=list(r.dependencies()[task]),
        primary="RAW",bank_readout="RAW",deployable_view="D000" if row["role"] == "student" else None,
        slots={g["target"]:r.slots(g["target"]) for g in row.get("groups",[])},
        base_slots={name:r.slots(name) for name in base},
        coefficient_schedule=dict(ce=[1,1],base={name:dict(constant=ratio(constant),ramped_increment=ratio(increment)) for name in base},
            contrastive_ramped=[3,10] if row.get("base")=="MULTI3_C" else [0,1],
            new_targets_ramped={group["target"]:group["weight"] for group in row.get("groups",[])},
            ramp="min(1,completed_draws/(3*600000))") if row["role"]=="student" else None,
        plateau_new_budget=sum(float(Fraction(*g["weight"])) for g in row.get("groups",[])),
        final_test_accessed=False)


def dry_run():
    registry = r.registry(); recipe = c.recipe(); dependencies = r.dependencies()
    return c.artifact("COMMAND_PLAN",technical=True,
        parents=dict(registry=registry["content_hash"],recipe=recipe["content_hash"]),
        execution_admitted=False,source_bound=False,scientific_fits=122,
        missing_acceptance=["committed_pushed_source","runtime","population","storage","resources","Hydra_production_miniatures"],
        nodes=[dict(task=task,dependencies=list(dependencies[task]),dependency_type="afterok",
                    role=r.cell(task)["role"]) for task in r.fits()],
        report_dependency_type="afterany",no_scientific_submission=True)


def epoch_metadata(folder,task,*,technical=False):
    """Authenticate the metadata hash chain without opening restart payloads."""
    records=[]; base=None
    for index,path in enumerate(sorted((Path(folder)/"epochs").glob("*/epoch.json")),1):
        value=c.validate(a.read(path.parent,path.name),"EPOCH",technical=technical)
        if base is None: base={key:item for key,item in value["parents"].items() if key!="previous_epoch"}
        expected=dict(base)
        if records: expected["previous_epoch"]=records[-1]["content_hash"]
        draws=value["draws_per_epoch"]
        if (value["parents"]!=expected or value["task"]!=task or value["epoch"]!=index or index>20
                or type(draws) is not int or not 64<=draws<=c.DRAWS or draws%64
                or (not technical and draws!=c.DRAWS) or value["draws"]!=index*draws
                or value["updates"]!=index*((draws+127)//128)
                or (records and draws!=records[0]["draws_per_epoch"])):
            raise ValueError("Noncontiguous, foreign or inconsistent epoch metadata")
        records.append(value)
    return records


def epoch_summary(records):
    from . import metrics
    best={}; costs={}
    for record in records:
        for name,value in record["row"].get("readouts",{}).items():
            if name not in ("RAW","EMA05"): raise ValueError("Unregistered provisional readout")
            candidate=dict(epoch=record["epoch"],update=record["updates"],metrics=value)
            if name not in best or metrics.selection_key(value,record["updates"])<metrics.selection_key(best[name]["metrics"],best[name]["update"]):
                best[name]=candidate
    for name in ("train_seconds","evaluation_seconds","probe_seconds"):
        values=[record["row"].get(name) for record in records]
        if any(value is not None and (isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<0) for value in values):
            raise ValueError("Invalid saved epoch cost")
        costs[name]=sum(values) if values and all(value is not None for value in values) else None
    costs.update(committed_epochs=len(records),scope="saved_epoch_training_validation_and_diagnostics_only",
        full_allocation_wall_time_included=False)
    return best,costs


def progress(root,*,technical=False):
    """Saved metadata only; never implies live scheduler or payload authentication."""
    root = Path(root)
    from . import submission
    rows = []
    for task in r.fits():
        folder = root/"fits"/task
        row = dict(task=task,status="pending",committed_epochs=0,accepted_job_id=None,
                   metadata_verified=False,payloads_verified=False)
        attempt=submission.latest(root,task)
        row["producer_availability"]={name:(root/"fits"/name/"fit.json").exists() for name in r.dependencies()[task]}
        if attempt is not None:
            row["attempt"]=attempt[0]["attempt"]
            row["accepted_job_id"]=None if attempt[1] is None else attempt[1]["job_id"]
            row["status"]="submission_ambiguous" if attempt[1] is None else "accepted_saved_observation"
            stages=sorted((root/"attempts"/task/f"{attempt[0]['attempt']:04d}"/"stages").glob("*.json"))
            if stages:
                if attempt[1] is None: raise ValueError("Worker stages cannot precede unambiguous job acceptance")
                for path in stages:
                    marker=c.validate(a.read(path.parent,path.name),"TASK")
                    if (marker["task"]!=task or marker["attempt"]!=attempt[0]["attempt"]
                            or marker.get("accepted_job_id")!=attempt[1]["job_id"]
                            or marker["parents"].get("accepted")!=attempt[1]["content_hash"]
                            or ("spec" in marker["parents"] and marker["parents"]["spec"]!=attempt[1]["spec_hash"])):
                        raise ValueError("Durable stage identity/accepted lineage differs")
                    if marker["stage"]!="technical_failure": row["last_successful_stage"]=marker["stage"]
                row.update(stage=marker["stage"],last_durable_marker=marker["content_hash"])
                if marker["stage"]=="technical_failure":
                    row["technical_error"]={key:marker.get(key) for key in ("error_type","error")}
                elif marker["stage"]=="training_entered": row["status"]="running_provisional_saved_observation"
        manifest = folder/"fit.json"
        if manifest.exists():
            v = c.validate(a.read(folder,"fit.json"),"FIT",technical=technical)
            if v.get("task") != task: raise ValueError("Fit metadata belongs to a different registry row")
            row.update(status="published_metadata_only",metadata_verified=True,readouts=v.get("readouts"))
        records=epoch_metadata(folder,task,technical=technical)
        if manifest.exists():
            if (not records or v["epochs"]!=len(records) or v["draws"]!=records[-1]["draws"]
                    or v["updates"]!=records[-1]["updates"] or (not technical and len(records)!=20)):
                raise ValueError("Published fit and retained epoch counters differ")
            row.setdefault("last_durable_marker",v["content_hash"])
        row["committed_epochs"]=len(records)
        row["provisional_best"],row["epoch_costs"]=epoch_summary(records)
        if records:
            row["provisional_last_epoch"]=records[-1]["row"].get("readouts")
            if not manifest.exists():
                row.setdefault("last_durable_marker",records[-1]["content_hash"])
                row["status"]="incomplete_training" if len(records)<20 else "trained_unpublished"
        if row.get("stage")=="technical_failure" and not manifest.exists():
            row["status"]="export_failed" if row.get("last_successful_stage")=="export_entered" else "trained_unpublished" if len(records)==20 else "incomplete_training" if records else "failed_startup"
        rows.append(row)
    by_task={row["task"]:row for row in rows}
    changed=True
    while changed:
        changed=False
        for row in rows:
            failed=[name for name in r.dependencies()[row["task"]] if by_task[name]["status"] in
                ("failed_startup","incomplete_training","export_failed","blocked_by_technical_parent") and by_task[name].get("technical_error")]
            if (failed and row["status"] in ("pending","accepted_saved_observation") and not row.get("stage")):
                row.update(status="blocked_by_technical_parent",blocked_by=failed,
                    technical_error=dict(error_type="saved_technical_parent_failure",error="Actual producer completion is missing"))
                changed=True
    return c.artifact("PROGRESS",technical=technical,rows=rows,evidence_scope="retained_metadata_only",live_scheduler_queried=False,
        warning="Saved status is not scheduler telemetry, payload authentication, or validated scientific publication")


def resume_plan(root, task):
    r.cell(task)
    report = progress(root)
    row = next(x for x in report["rows"] if x["task"] == task)
    return c.artifact("RESUME_PLAN",parents=dict(progress=report["content_hash"]),task=task,
        admissible=False,observed=row,automatic_submission=False,
        required=["same_exact_source","terminal_exact_prior_job_ids","authenticated_epoch_payloads",
                  "exclusive_resume_claim","source_bound_scientific_spec"])
