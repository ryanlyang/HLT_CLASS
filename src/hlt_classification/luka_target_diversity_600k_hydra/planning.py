"""Read-only command descriptions; no scheduler access or training side effects."""
from pathlib import Path
from fractions import Fraction

from . import contracts as c,registry as r,artifacts as a


def describe(task):
    row = r.cell(task)
    return dict(fit=row,banks=list(r.required_banks(task)),dependencies=list(r.dependencies()[task]),
        primary="RAW",bank_readout="RAW",deployable_view="D000" if row["role"] == "student" else None,
        slots={g["target"]:r.slots(g["target"]) for g in row.get("groups",[])},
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


def progress(root):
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
                marker=c.validate(a.read(stages[-1].parent,stages[-1].name),"TASK")
                if marker["task"]!=task or marker["attempt"]!=attempt[0]["attempt"]: raise ValueError("Durable stage identity differs")
                row.update(stage=marker["stage"],last_durable_marker=marker["content_hash"])
        manifest = folder/"fit.json"
        if manifest.exists():
            v = c.validate(a.read(folder,"fit.json"),"FIT")
            if v.get("task") != task: raise ValueError("Fit metadata belongs to a different registry row")
            row.update(status="published_metadata_only",metadata_verified=True,readouts=v.get("readouts"))
        epochs = folder/"epochs"
        if epochs.exists():
            commits = sorted(epochs.glob("*/epoch.json"))
            for index,path in enumerate(commits,1):
                v = c.validate(a.read(path.parent,"epoch.json"),"EPOCH")
                if v.get("task") != task or v.get("epoch") != index:
                    raise ValueError("Noncontiguous or foreign epoch metadata")
            row["committed_epochs"] = len(commits)
            if commits and not manifest.exists(): row["status"] = "incomplete_training" if len(commits)<20 else "trained_unpublished"
            if commits: row["provisional_last_epoch"]=v["row"].get("readouts")
        if row.get("stage")=="technical_failure":
            row["status"]="export_failed" if (folder/"training_report.json").exists() else "incomplete_training" if row["committed_epochs"] else "failed_startup"
        rows.append(row)
    return c.artifact("PROGRESS",rows=rows,evidence_scope="retained_metadata_only",live_scheduler_queried=False,
        warning="Saved status is not scheduler telemetry, payload authentication, or validated scientific publication")


def resume_plan(root, task):
    r.cell(task)
    report = progress(root)
    row = next(x for x in report["rows"] if x["task"] == task)
    return c.artifact("RESUME_PLAN",parents=dict(progress=report["content_hash"]),task=task,
        admissible=False,observed=row,automatic_submission=False,
        required=["same_exact_source","terminal_exact_prior_job_ids","authenticated_epoch_payloads",
                  "exclusive_resume_claim","source_bound_scientific_spec"])
