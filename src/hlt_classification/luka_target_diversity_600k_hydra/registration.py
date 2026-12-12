"""Publish a complete reviewed execution only after all external admission evidence exists."""
from pathlib import Path

from . import artifacts as a,contracts as c,registry as r,execution,submission


def admit(root,project):
    root,project = Path(root).resolve(),Path(project).resolve()
    values = {name:execution.control(root,name,"POPULATION_BINDING" if name == "population" else None)
              for name in execution.CONTROL}
    env = values["environment"]
    spec = c.artifact("SPEC",parents=dict({name:v["content_hash"] for name,v in values.items()},
        registry=r.registry()["content_hash"],recipe=c.recipe()["content_hash"]),
        root=str(root),project_dir=str(project),python_executable=env["python"]["executable"],
        library_directory=env["library_directory"],scope_fits=122,registry=r.design(),fits=list(r.fits()),
        working_root=values["storage"]["working_root"],
        target_policy=values["storage"]["target_policy"],
        authorization_required=c.AUTH,final_test_reader=False)
    # Validate in a separate confined staging directory would change root identity.
    # Instead validate all prerequisites before making spec.json visible, then
    # immediately re-read through the same production guard.
    execution.validate_resources(values["resources"]); execution.validate_storage(values["storage"])
    expected = {k:values[k]["content_hash"] for k in ("source","environment","population","inputs","qualification_proof","resources","storage")}
    receipts = {name:a.read(root,f"control/receipts/{name}.json") for name in values["acceptance"]["receipts"]}
    execution.validate_acceptance(values["acceptance"],receipts,expected)
    from . import source,environment
    source.verify(project,values["source"])
    if not values["source"]["remote_containment"]: raise ValueError("Execution source has not been pushed")
    environment.verify(env,source_hash=values["source"]["content_hash"])
    plan = submission.command_plan(spec,values["resources"])
    a.publish(root,"spec.json",spec)
    execution.load(root,verify_runtime=True)
    return a.publish(root,"command_plan.json",plan)


def authorize_release(root,authorization):
    if authorization != c.AUTH: raise PermissionError("Explicit complete campaign authorization is required")
    spec,values = execution.load(root,verify_runtime=True)
    plan = submission.validate_plan(a.read(root,"command_plan.json"),spec,values["resources"])
    grant = c.artifact("SUBMISSION_CLAIM",
        parents=dict(spec=spec["content_hash"],command_plan=plan["content_hash"]),task="release_authorization",
        authorization=authorization,scientific_fits=122,helpers=["release","report"])
    a.publish(root,"control/authorization.json",grant)
    return submission.submit(root,"release",spec=spec,resources=values["resources"],plan=plan,authorization=authorization)


def resume(root,task,plan_file):
    from . import recovery
    spec,values=execution.load(root,verify_runtime=True)
    plan=submission.validate_plan(a.read(root,"command_plan.json"),spec,values["resources"])
    requested=c.validate(a.read(Path(plan_file).resolve().parent,Path(plan_file).name),"RESUME_PLAN")
    fresh=recovery.plan(root,task)
    for key in ("task","prior_job_id","next_attempt","committed_epochs","mode"):
        if requested.get(key)!=fresh.get(key): raise PermissionError("Reviewed resume plan is stale")
    if requested["parents"]!=fresh["parents"]: raise PermissionError("Reviewed resume source/epoch lineage is stale")
    grant=c.validate(a.read(root,"control/authorization.json"),"SUBMISSION_CLAIM",dict(spec=spec["content_hash"],command_plan=plan["content_hash"]))
    node=next(n for n in plan["nodes"] if n["task"]==task)
    ids=[]
    for producer in node["dependencies"]:
        accepted=submission.latest(root,producer)
        if accepted is None or accepted[1] is None: raise PermissionError("Resume producer has no unambiguous accepted ID")
        ids.append(accepted[1]["job_id"])
    return submission.submit(root,task,spec=spec,resources=values["resources"],plan=plan,
        authorization=grant["authorization"],dependency_ids=ids,resume=requested)


def reconcile(root,task,attempt,job_id):
    from . import recovery
    execution.load(root,verify_runtime=True)
    return submission.reconcile(root,task,attempt,recovery.accounting([job_id]))
