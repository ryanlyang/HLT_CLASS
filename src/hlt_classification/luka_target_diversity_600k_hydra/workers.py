"""Shared production workers; CLI and Slurm scripts contain no scientific semantics."""
import gc
import os
import subprocess
import sys
from pathlib import Path
import torch

from . import artifacts as a,contracts as c,registry as r,source,environment,population,data
from . import technical_population,execution,submission,qualification,loaders,training,publication,verification
from . import resources
from . import working_cache,ram_store,transport


def bind_source(root,project,*,development=False):
    value=source.snapshot(project,require_pushed=not development,development=development)
    return a.publish(root,"control/source.json",value)


def runtime_preflight(root,project,*,development=False):
    root = Path(root).resolve()
    if (root/"control/source.json").exists():
        src=c.validate(a.read(root,"control/source.json"),"SOURCE",technical=development)
        source.verify(project,src,development=development)
        if not development and not src["remote_containment"]: raise ValueError("Preparation requires authenticated pushed source")
    else: src=bind_source(root,project,development=development)
    if (root/"control/environment.json").exists():
        env=c.validate(a.read(root,"control/environment.json"),"ENVIRONMENT",dict(source=src["content_hash"]),technical=development)
    else:
        env = environment.capture(source_hash=src["content_hash"],technical=development)
        a.publish(root,"control/environment.json",env)
    print("TD600K runtime preflight: native/optimizer import boundary",flush=True)
    try:
        environment.preflight(env,source_hash=src["content_hash"],technical=development)
    except Exception as error:
        diagnostic = error.diagnostic() if isinstance(error,environment.RuntimeDriftError) else {}
        a.publish(root,"control/runtime_preflight_failure.json",c.artifact("TECHNICAL_RECEIPT",technical=True,
            parents=dict(source=src["content_hash"],environment=env["content_hash"]),passed=False,
            error_type=type(error).__name__,error=str(error),learning_updates=0,particle_reads=False,
            acceptance_eligible=False,**diagnostic))
        raise
    receipt = c.artifact("TECHNICAL_RECEIPT",technical=True,parents=dict(source=src["content_hash"],environment=env["content_hash"]),
        passed=True,check="native_and_AdamW_imports_preserve_installed_runtime",learning_updates=0,
        particle_reads=False,scientific_initializer=False,acceptance_eligible=False)
    a.publish(root,"control/runtime_preflight.json",receipt)
    print("TD600K runtime preflight passed; no particle data read",flush=True)
    return receipt


def setup(root,*,project,dataset,original_population,development=False,preparation_available_bytes=None,working_root=None):
    root = Path(root).resolve()
    runtime_preflight(root,project,development=development)
    src = a.read(root,"control/source.json"); env = a.read(root,"control/environment.json")
    if not (root/"population").exists():
        population.bind(dataset,original_population,root/"population",source_hash=src["content_hash"])
    pop = population.Population(root/"population",source_hash=src["content_hash"])
    a.publish(root,"control/population.json",pop.manifest)
    audit=technical_population.scalar_audit(pop)
    inventory=resources.preparation_inventory(pop,audit)
    a.publish(root,"control/preparation_inventory.json",inventory)
    working_base=None if working_root is None else Path(working_root).resolve()
    prepared=root/"inputs" if working_base is None else working_base/src["content_hash"]/pop.manifest["content_hash"]/"inputs"
    available=resources.probe_storage(prepared.parent)
    if preparation_available_bytes is None:
        return dict(stage="scalar_audit_only",source=src["content_hash"],population=pop.manifest["content_hash"],
            preparation=inventory,filesystem=available,execution_admitted=False,
            next_step="Confirm actual allocated quota before explicitly requesting physical preparation")
    if type(preparation_available_bytes) is not int or preparation_available_bytes <= 0:
        raise ValueError("Explicit available allocated preparation bytes required")
    if working_base is None or working_base==root:
        raise ValueError("Compact execution requires an explicit separate node-local working root")
    workspace=c.artifact("TECHNICAL_SPEC",technical=True,parents=dict(source=src["content_hash"],population=pop.manifest["content_hash"]),
        policy="node_local_rebuildable_inputs_and_technical_qualification/v1",working_root=str(working_base),
        backend="process_owned_ram/v1",lifetime="allocated_process")
    a.publish(root,"control/workspace.json",workspace)
    runtime=working_cache.allocate(working_base,src["content_hash"],pop.manifest["content_hash"],development=development)
    cap=ram_store.budget(runtime)
    if inventory["preparation_bytes"]>min(preparation_available_bytes,cap if cap is not None else preparation_available_bytes):
        raise MemoryError("Allocated working RAM cannot hold the scalar-audited preparation inventory")
    prepared=runtime/"inputs"
    print(f"TD600K full input preparation started; RAM payload inventory={inventory['preparation_bytes']} bytes",flush=True)
    inputs,preparation_measure=resources.measure(lambda:data.prepare(pop,prepared,source_hash=src["content_hash"]),device="cpu")
    print(f"TD600K full input preparation completed in {preparation_measure['seconds']:.1f}s",flush=True)
    if prepared.resolve()!=(root/"inputs").resolve(): working_cache.retain_metadata(prepared,root/"inputs")
    a.publish(root,"control/inputs.json",inputs)
    a.publish(root,"control/preparation_receipt.json",c.artifact("TECHNICAL_RECEIPT",technical=True,
        parents=dict(source=src["content_hash"],environment=env["content_hash"],population=pop.manifest["content_hash"],inputs=inputs["content_hash"]),
        full_scientific_population_preparation=True,learning_updates=0,measurement=preparation_measure,
        ram_payloads=ram_store.statistics(),allocated_slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        cpus=int(os.environ.get("SLURM_CPUS_PER_TASK","0")),backend="process_owned_ram/v1"))
    return dict(source=src["content_hash"],environment=env["content_hash"],population=pop.manifest["content_hash"],inputs=inputs["content_hash"],execution_admitted=False)


def technical_setup(root):
    root = Path(root).resolve()
    src = a.read(root,"control/source.json")
    pop = population.Population(root/"population",source_hash=src["content_hash"])
    target = working_cache.runtime(root)/"technical"
    if not (target/"population/population_binding.json").exists():
        technical_population.build(pop,target/"population",source_hash=src["content_hash"])
    subset = technical_population.Population(target/"population",pop,source_hash=src["content_hash"])
    for name,ref in subset.manifest["ordered_arrays"].items():
        copied=a.array(root/"technical/population",ref["path"],a.load_array(target/"population",ref))
        if copied!=ref: raise ValueError("Retained technical population array bytes differ")
    a.publish(root,"technical/population/population_binding.json",subset.manifest)
    value=data.prepare(subset,target/"inputs",source_hash=src["content_hash"],technical=True)
    working_cache.retain_metadata(target/"inputs",root/"technical/inputs",technical=True)
    return value


def qualify(root,task):
    root = Path(root).resolve()
    src = c.validate(a.read(root,"control/source.json"),"SOURCE")
    env = c.validate(a.read(root,"control/environment.json"),"ENVIRONMENT")
    # Technical evidence must be measured with the exact release source and runtime.
    if not src["committed_exactly"] or not src["remote_containment"]: raise ValueError("Qualification requires pushed source")
    source.verify(Path(__file__).resolve().parents[3],src)
    technical_root=working_cache.runtime(root)/"technical"
    try:
        environment.verify(env,source_hash=src["content_hash"])
        pop = population.Population(root/"population",source_hash=src["content_hash"])
        if not (technical_root/"population/population_binding.json").exists(): technical_setup(root)
        subset = technical_population.Population(technical_root/"population",pop,source_hash=src["content_hash"])
        if task=="helpers":
            receipt=qualification.helpers(technical_root,source_hash=src["content_hash"],environment_hash=env["content_hash"],
                project=Path(__file__).resolve().parents[3],python_executable=env["python"]["executable"],library_directory=env["library_directory"],campaign_root=root)
        else:
            operation=qualification.core if task=="core" else qualification.qualify_task
            args=(technical_root,subset) if task=="core" else (task,technical_root,subset)
            receipt=operation(*args,source_hash=src["content_hash"],environment_hash=env["content_hash"])
    except Exception as error:
        job=os.environ.get("SLURM_JOB_ID","local")
        path=technical_root/f"qualification/failures/{task}/{job}.json"
        failure=a.read(path.parent,path.name) if path.exists() else c.artifact("TECHNICAL_RECEIPT",technical=True,
            task=task,source_hash=src["content_hash"],environment_hash=env["content_hash"],passed=False,
            acceptance_eligible=False,error_type=type(error).__name__,error=str(error),
            **(error.diagnostic() if isinstance(error,environment.RuntimeDriftError) else {}))
        a.publish(root,f"technical/qualification/failures/{task}/{job}.json",failure)
        raise
    return a.publish(root,f"technical/qualification/{task}.json",receipt)


def qualify_all(root):
    from . import qualification_report
    root=Path(root)
    technical_setup(root)
    tasks=list(qualification_report.tasks()); completed={}; failed={}; pending=list(tasks)
    dependencies=r.dependencies()
    while pending:
        ready=[task for task in pending if all(parent in completed or parent in failed for parent in dependencies[task])]
        if not ready: raise ValueError("Technical qualification DAG cannot make progress")
        for task in ready:
            if any(parent in failed for parent in dependencies[task]):
                failed[task]=dict(status="blocked_by_technical_parent",parents=list(dependencies[task]))
            else:
                try:
                    path=root/"technical/qualification"/(task+".json")
                    if path.exists():
                        receipt=c.validate(a.read(path.parent,path.name),"TECHNICAL_RECEIPT",technical=True)
                        source_value=c.validate(a.read(root,"control/source.json"),"SOURCE")
                        environment_value=c.validate(a.read(root,"control/environment.json"),"ENVIRONMENT")
                        if receipt["source_hash"]!=source_value["content_hash"] or receipt["environment_hash"]!=environment_value["content_hash"]:
                            raise ValueError("Existing technical receipt has different source/runtime")
                        # Payloads are revalidated by every actual consumer;
                        # this metadata skip alone is not admission evidence.
                    else:
                        print(f"TD600K qualification started: {task}",flush=True)
                        receipt=qualify(root,task)
                    completed[task]=receipt["content_hash"]
                except Exception as error:
                    failed[task]=dict(status="technical_failure",error_type=type(error).__name__,error=str(error))
                    print(f"TD600K qualification failed: {task}: {type(error).__name__}: {error}",flush=True)
            pending.remove(task)
            # Exception tracebacks can own cycles containing entire models and
            # optimizer states. Release them before testing an unrelated path.
            gc.collect()
            if torch.cuda.is_initialized():
                for index in range(torch.cuda.device_count()):
                    with torch.cuda.device(index): torch.cuda.empty_cache()
    if not failed:
        for helper in ("core","helpers"):
            path=root/"technical/qualification"/(helper+".json")
            if not path.exists(): qualify(root,helper)
        src=c.validate(a.read(root,"control/source.json"),"SOURCE")
        env=c.validate(a.read(root,"control/environment.json"),"ENVIRONMENT")
        qualification_report.coverage(root,source_hash=src["content_hash"],environment_hash=env["content_hash"],seal=True)
    result=c.artifact("TECHNICAL_RECEIPT",technical=True,completed=completed,failed=failed,
        scientific_fits_executed=0,technical_fits=len(tasks),final_test_reader=False,scientific_quality_gate=False,
        passed=not failed,live_scheduler_queried=False)
    a.publish(root,"technical/qualification/all.json",result)
    if failed: raise RuntimeError("Technical qualification has failed or blocked paths; inspect retained per-task evidence")
    return result


def qualify_mechanics(root,*,project,task="all"):
    """Allocated synthetic transport/restart/storage/shape checks; no jet reads."""
    qualification.synthetic.selected(task) # Validate the diagnostic selection before CUDA.
    site=qualification.allocation() # Reject wrong/partial GPU allocations before particle preparation.
    resources.require_qualification_memory(site)
    runtime_preflight(root,project)
    src=a.read(root,"control/source.json"); env=a.read(root,"control/environment.json")
    return qualification.mechanics(root,source_hash=src["content_hash"],environment_hash=env["content_hash"],stress=True,stress_task=task,allocation=site)


def _mechanics_process(root,*,project,runner=None):
    """Release the synthetic guard's CPU/CUDA allocator caches before particles."""
    if torch.cuda.is_initialized():raise RuntimeError("Parent CUDA must remain uninitialized before the mechanics child")
    command=[sys.executable,"-I","-u","-B",str(Path(project)/"scripts/luka_target_diversity_600k_hydra.py"),
        "qualify-mechanics","--root",str(root),"--task","all"]
    (subprocess.run if runner is None else runner)(command,check=True)
    src=c.validate(a.read(root,"control/source.json"),"SOURCE")
    env=c.validate(a.read(root,"control/environment.json"),"ENVIRONMENT",dict(source=src["content_hash"]))
    parents=dict(source=src["content_hash"],environment=env["content_hash"])
    guard=c.validate(a.read(root,"technical/qualification/mechanics.json"),"TECHNICAL_RECEIPT",parents,technical=True)
    site=guard.get("allocation") or {}
    expected=os.environ.get("SLURM_JOB_ID","")
    probes=guard.get("conservative_support_stress",[])
    if (not expected.isdigit() or site.get("slurm_job_id")!=int(expected)
            or guard.get("passed") is not True or guard.get("stress_task")!="all" or guard.get("all_support_probes") is not True
            or guard.get("execution_profile")!=c.execution_profile()
            or [item.get("task") for item in probes]!=list(c.MECHANICS_TASKS[1:])
            or any(item.get("updates")!=2 or item.get("cpu_snapshot_restored") is not True for item in probes)):
        raise ValueError("Mechanics child lacks complete same-allocation/source/profile evidence")
    resources.require_qualification_memory(site)
    value=c.artifact("TECHNICAL_RECEIPT",technical=True,parents=dict(parents,mechanics=guard["content_hash"]),
        passed=True,boundary="TD600K_MECHANICS_PROCESS_BOUNDARY/v1",slurm_job_id=int(expected),
        allocation=site,child_returncode=0,separate_process=True,
        process_owned_allocator_state_released_by_child_exit=True,particle_reads=False,acceptance_eligible=False)
    return a.publish(root,"technical/qualification/mechanics_process.json",value)


def qualification_campaign(root,*,project,dataset,original_population,working_root,ram_bytes):
    """One allocation: isolated synthetic guard, full preparation, real chains and proof."""
    boundary=_mechanics_process(root,project=project)
    site=qualification.allocation()
    resources.require_qualification_memory(site)
    if any(site.get(key)!=boundary["allocation"].get(key) for key in (
            "slurm_job_id","hostname","cpus","allocated_memory_mib","gpu_identity","execution_profile")):
        raise PermissionError("Allocation changed across the mechanics process boundary")
    src=a.read(root,"control/source.json"); env=a.read(root,"control/environment.json")
    setup(root,project=project,dataset=dataset,original_population=original_population,
        working_root=working_root,preparation_available_bytes=ram_bytes)
    runtime=working_cache.runtime(root)
    # Complete durable scientific cache metadata precedes discarding these
    # rebuildable buffers. Technical inputs have their own typed population.
    ram_store.discard_working_subtree(runtime/"inputs")
    gc.collect()
    result=qualify_all(root)
    from . import admission
    measured=admission.candidate(root)
    a.publish(root,"technical/qualification/admission_candidate.json",measured)
    return dict(qualification=result,admission_candidate=measured,scientific_submission=False)


def fit(root,task,attempt):
    try: return _fit(root,task,attempt)
    except Exception as error:
        job=int(os.environ.get("SLURM_JOB_ID","0"))
        # Only an exact accepted campaign attempt may leave even a failure marker.
        accepted=submission.accepted_attempt(root,task,job)
        if accepted["attempt"]!=attempt: raise
        marker=c.artifact("TASK",parents=dict(accepted=accepted["content_hash"]),task=task,attempt=attempt,
            accepted_job_id=job,stage="technical_failure",error_type=type(error).__name__,error=str(error),scientific_quality_gate=False)
        a.publish(root,f"attempts/{task}/{attempt:04d}/stages/99_failure.json",marker)
        raise


def _fit(root,task,attempt):
    root = Path(root).resolve(); r.cell(task)
    spec,values = execution.load(root,verify_runtime=True)
    site = qualification.allocation()
    accepted = submission.accepted_attempt(root,task,site["slurm_job_id"])
    if accepted["attempt"] != attempt: raise PermissionError("Worker attempt differs from exact accepted journal")
    wire=transport.verify_known_values()
    def mark(number,stage):
        a.publish(root,f"attempts/{task}/{attempt:04d}/stages/{number:02d}_{stage}.json",c.artifact("TASK",
            parents=dict(spec=spec["content_hash"],accepted=accepted["content_hash"]),
            task=task,attempt=attempt,accepted_job_id=site["slurm_job_id"],stage=stage))
    mark(1,"authenticated_allocation")
    a.publish(root,f"attempts/{task}/{attempt:04d}/transport.json",c.artifact("TECHNICAL_RECEIPT",technical=True,
        parents=dict(spec=spec["content_hash"],accepted=accepted["content_hash"]),passed=True,
        transport_proof=wire,particle_reads=False,acceptance_eligible=False))
    profile = values["resources"]["profiles"][values["resources"]["task_profiles"][task]]
    if (site["cpus"] != profile["cpus"] or site["allocated_memory_mib"]!=profile["memory_mib"] or site["gpu_identity"]["memory_bytes"] < profile["gpu_memory_bytes"]
            or profile["gpu_type"] not in site["scontrol"] or site["gpu_identity"]!=profile["gpu_identity"]):
        raise PermissionError("Actual allocation differs from qualified profile")
    import torch
    torch.set_num_threads(profile["cpus"])
    pop = population.Population(root/"population",source_hash=values["source"]["content_hash"])
    workspace=working_cache.runtime(root)
    prepared=working_cache.ensure(root/"inputs",workspace/"inputs",pop,task,source_hash=values["source"]["content_hash"])
    train = data.TaskInputs(prepared,pop,task,"train",source_hash=values["source"]["content_hash"])
    val = data.TaskInputs(prepared,pop,task,"validation",source_hash=values["source"]["content_hash"])
    bank = loaders.targets(root,task,pop,source_hash=values["source"]["content_hash"],working_root=workspace)
    parents = execution.parents(spec,values,task,{name:value.manifest for name,value in bank.items()})
    probe = qualification.startup(task,train,bank,device="cuda:0",technical=True)
    receipt = c.artifact("TECHNICAL_RECEIPT",technical=True,task=task,source_hash=values["source"]["content_hash"],
        environment_hash=values["environment"]["content_hash"],actual_parents=parents,**site,
        passed=True,reset_weights_optimizer_rng=probe["reset_weights_optimizer_rng"],probe=probe)
    a.publish(root,f"attempts/{task}/{attempt:04d}/startup.json",receipt)
    mark(2,"training_entered")
    # This constructs a fresh canonical model and restores scientific state only
    # from a committed scientific epoch, never from the disposable startup probe.
    report,selected,kernel,store = training.fit(task,root/"fits"/task,train,val,bank,
        parents=parents,job_id=site["slurm_job_id"],device="cuda:0")
    del kernel; gc.collect(); torch.cuda.empty_cache()
    mark(3,"export_entered")
    result = publication.finalize(task,root/"fits"/task,train,val,report,selected,
        parents=parents,population_hash=pop.manifest["content_hash"],device="cuda:0",job_id=site["slurm_job_id"],
        raw_root=workspace/"raw_exports"/f"{task}_{site['slurm_job_id']}",compression=None,working_root=workspace/"targets",
        bank_mode="reconstructable",bank_working_root=workspace/"bank_exports"/f"{task}_{site['slurm_job_id']}")
    verification.fit(root/"fits"/task,task,train,val,parents=parents,population_hash=pop.manifest["content_hash"])
    mark(4,"published_and_verified")
    marker = c.artifact("TASK",parents=dict(spec=spec["content_hash"],fit=result["content_hash"],
        startup=receipt["content_hash"],accepted=accepted["content_hash"]),task=task,attempt=attempt,
        accepted_job_id=site["slurm_job_id"],stage="published_and_verified",scientific_quality_gate=False)
    a.publish(root,f"attempts/{task}/{attempt:04d}/task.json",marker)
    store.retire_completed(marker)
    return marker


def verify(root,task=None):
    root = Path(root).resolve()
    spec,values = execution.load(root,verify_runtime=False)
    src = values["source"]["content_hash"]
    pop = population.Population(root/"population",source_hash=src)
    rows = []
    for name in (r.fits() if task is None else (task,)):
        r.cell(name)
        if not (root/"fits"/name/"fit.json").exists():
            rows.append(dict(task=name,status="missing",payloads_verified=False)); continue
        train=verification.role_metadata(pop,name,"train")
        val=verification.role_metadata(pop,name,"validation")
        bank = loaders.targets(root,name,pop,source_hash=src,metadata_only=True)
        parents = execution.parents(spec,values,name,{k:v.manifest for k,v in bank.items()})
        fit = verification.fit(root/"fits"/name,name,train,val,parents=parents,population_hash=pop.manifest["content_hash"])
        rows.append(dict(task=name,status="published",payloads_verified=True,fit_hash=fit["content_hash"]))
    return c.artifact("PROGRESS",parents=dict(spec=spec["content_hash"]),rows=rows,evidence_scope="full_retained_payload_authentication",live_scheduler_queried=False)


def release(root,attempt,authorization):
    spec,values = execution.load(root,verify_runtime=True)
    job = int(os.environ.get("SLURM_JOB_ID","0"))
    accepted = submission.accepted_attempt(root,"release",job)
    if accepted["attempt"] != attempt: raise PermissionError("Release allocation identity differs")
    plan = c.validate(a.read(root,"command_plan.json"),"COMMAND_PLAN")
    return submission.release(root,spec=spec,resources=values["resources"],plan=plan,authorization=authorization)


def report(root,attempt):
    from . import reporting
    spec,values = execution.load(root,verify_runtime=True)
    accepted = submission.accepted_attempt(root,"report",int(os.environ.get("SLURM_JOB_ID","0")))
    if accepted["attempt"] != attempt: raise PermissionError("Report allocation identity differs")
    result = reporting.results(root)
    return a.publish(root,f"attempts/report/{attempt:04d}/results.json",result)
