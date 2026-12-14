"""Disposable real-data production paths; never science initializers or science banks."""
import gc
import os
from pathlib import Path
import platform
import subprocess
import time
import re
import traceback
import numpy as np
import torch

from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import artifacts as a,contracts as c,registry as r,training,publication,data,loaders
from . import resources,diagnostics,inference,readouts,native,contrastive,teacher_models,verification,bank_recipes,parallel,transport,mechanics as synthetic
from .checkpoints import load
from .students import Student
from .initialization import state_hash
from .kernel import Kernel
from .runtime_state import preserve


def allocation():
    transport.require_environment() # Must precede even CUDA availability/identity queries.
    job = os.environ.get("SLURM_JOB_ID","")
    if not job.isdigit() or int(job)<=0 or os.environ.get("SLURM_JOB_PARTITION") != "gpus":
        raise PermissionError("Real Hydra qualification requires an allocated gpus job")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise PermissionError("Qualification profile requires four visible GTX1080Ti GPUs")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8": raise PermissionError("Qualified CUDA workspace policy is missing")
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    result = subprocess.run(["scontrol","show","job","-o",job],capture_output=True,text=True,check=True)
    fields = dict(token.split("=",1) for token in result.stdout.split() if "=" in token)
    if fields.get("JobId") != job or fields.get("Partition") != "gpus":
        raise PermissionError("Scheduler allocation identity differs")
    allocated_memory=resources.allocated_host_memory_mib(fields)
    properties=[torch.cuda.get_device_properties(index) for index in range(4)]
    if any(not re.search(r"GTX\s*1080\s*Ti",value.name,re.I) or (value.major,value.minor)!=(6,1) for value in properties):
        raise PermissionError("All four visible devices must be GTX1080Ti Pascal GPUs")
    if "geforce_gtx_1080_ti" not in result.stdout:
        raise PermissionError("Scheduler must confirm the typed GTX1080Ti allocation")
    if len({(value.name,value.total_memory,value.major,value.minor) for value in properties})!=1:
        raise PermissionError("Mixed four-GPU hardware has not been qualified")
    props=properties[0]
    driver_result=subprocess.run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],capture_output=True,text=True,check=True)
    drivers=sorted(set(x.strip() for x in driver_result.stdout.splitlines() if x.strip()))
    if len(drivers)!=1: raise ValueError("GPU driver identity is missing or inconsistent")
    cpus=int(os.environ.get("SLURM_CPUS_PER_TASK","0"))
    if cpus<=0: raise PermissionError("Allocated CPU count is not explicit")
    torch.set_num_threads(cpus)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return dict(slurm_job_id=int(job),hostname=platform.node(),scontrol=result.stdout.strip(),
        gpu_identity=dict(name=props.name,memory_bytes=props.total_memory,capability=[props.major,props.minor],driver=drivers[0],gpu_count=4),
        execution_profile=parallel.profile(),
        cpus=cpus,allocated_memory_mib=allocated_memory)


def mechanics(root,*,source_hash,environment_hash,device="cuda:0",stress=False,stress_task="all",allocation=None):
    """Cheap synthetic transport guard before expensive real-particle preparation.

    This cannot satisfy real-role, resource, teacher or scientific acceptance.
    No synthetic weights, inputs or targets are published for later reuse.
    """
    parents=dict(source=source_hash,environment=environment_hash)
    print("TD600K synthetic four-GPU mechanics check started; no jet data",flush=True)
    try:
        wire=None
        if torch.device(device).type=="cuda": wire=transport.verify_known_values()
        parity=synthetic.storage_parity(device=device) if torch.device(device).type=="cuda" else None
        train=synthetic.Synthetic(); net=training.new_model(train.task).to(device)
        with preserve(net):
            def exercise():
                kernel=Kernel(train.task,net,train,{},device=device,technical=True,draws_per_epoch=192)
                parallel.seed_dropout(901,device=device)
                kernel.update(np.arange(128),epoch=1)
                full=getattr(net,"_td_parallel_layout",None)
                # Exercise actual CPU checkpoint restoration before expensive
                # particles, including Weaver's nonpersistent CUDA buffers.
                kernel.restore(kernel.snapshot())
                kernel.update(np.arange(128,192),epoch=1)
                tail=getattr(net,"_td_parallel_layout",None)
                return full,tail
            (full,tail),measurement=resources.measure(exercise,device=device)
        if torch.device(device).type=="cuda" and (full["local_rows"]!=[32]*4 or tail["local_rows"]!=[16]*4):
            raise ValueError("Synthetic mechanics did not exercise all four devices")
        maximum=synthetic.maximum_shapes(device=device,task=stress_task,root=root,parents=parents) if stress else None
        receipt=c.artifact("TECHNICAL_RECEIPT",technical=True,parents=parents,passed=True,
            check="four_gpu_synthetic_mechanics",execution_profile=parallel.profile(),
            transport_proof=wire,saved_activation_parity=parity,conservative_support_stress=maximum,
            stress_task=stress_task,all_support_probes=bool(stress and stress_task=="all"),
            allocation=allocation,
            full_layout=full,tail_layout=tail,measurement=measurement,mechanical_updates=2,
            scientific_updates=0,particle_reads=False,synthetic_inputs=True,real_original_roles=False,
            weights_retained=False,rng_restored=True,acceptance_eligible=False)
        receipt=c.with_content_hash(dict(receipt,cpu_snapshot_restore_before_tail=True))
    except Exception as error:
        a.publish(root,"technical/qualification/mechanics_failure.json",c.artifact("TECHNICAL_RECEIPT",technical=True,
            parents=parents,passed=False,check="four_gpu_synthetic_mechanics",error_type=type(error).__name__,
            error=str(error),particle_reads=False,synthetic_inputs=True,acceptance_eligible=False))
        raise
    del net; gc.collect()
    if torch.device(device).type=="cuda":
        for index in range(4):
            with torch.cuda.device(index): torch.cuda.empty_cache()
    print("TD600K synthetic four-GPU mechanics passed; real-data qualification still required",flush=True)
    return a.publish(root,"technical/qualification/mechanics.json",receipt)


def _max_indices(train,population):
    kind = r.cell(train.task).get("bank")
    view = "D000" if train.definition["role"] == "student" else "U100" if kind == "U" else "CONCAT" if kind == "C" else "OFFLINE"
    views=list(train.caches) if kind=="F" else [view]
    witnesses=[]; maximum=-1
    for view in views:
        cache=train.caches[view]
        # Use stored scalar support; the technical subset preserves the full allowed maxima.
        best=0; local_maximum=-1
        for shard in cache.manifest["shards"]:
            offsets=a.load_array(cache.folder,shard["payloads"]["offsets"])
            sizes=np.diff(offsets); local=int(sizes.argmax())
            if int(sizes[local])>local_maximum: best,local_maximum=shard["start"]+local,int(sizes[local])
        witnesses.append(best); maximum=max(maximum,local_maximum)
    # FUSION includes both endpoint witnesses in one batch, simultaneously
    # exercising the maximum padding of its two real paired streams.
    return np.resize(np.asarray(witnesses,np.int64),128),maximum


def startup(task,train,banks,*,device,technical):
    """Full update at maximum shape, plus actual 64-row tail; dispose all trajectory state."""
    table = training.seeds(r.cell(task)["seed"]) if r.cell(task)["role"] == "student" else training.teacher_seeds(task)
    order = BalancedSampler(train.labels,train.pt,seed=table["sampler"]).draw(1,draws=192)
    net = training.new_model(task).to(device)
    with preserve(net):
        kernel = Kernel(task,net,train,banks,device=device,technical=True,draws_per_epoch=192)
        parallel.seed_dropout(table["dropout"],device=device)
        kernel.update(order[:128],epoch=1); kernel.update(order[128:],epoch=1)
        # Distinct real TRAIN draws exercise exact exclusion/mining and all objectives.
        _,full = resources.measure(lambda:kernel.update(order[:128],epoch=2),device=device)
        full_layout=getattr(net,"_td_parallel_layout",None)
        _,tail = resources.measure(lambda:kernel.update(order[128:],epoch=2),device=device)
        tail_layout=getattr(net,"_td_parallel_layout",None)
    del kernel,net; gc.collect()
    if torch.device(device).type == "cuda": torch.cuda.empty_cache()
    return dict(full128=full,tail64=tail,draws=192,updates=2,all_components=True,
        full_layout=full_layout,tail_layout=tail_layout,
        warmup_updates=2,no_scientific_initializer=True,reset_weights_optimizer_rng=True)


def update_distribution(task,train,banks,*,device):
    """Thirty warmed real sampled full updates; maximum-shape stress is separate."""
    table=training.seeds(r.cell(task)["seed"]) if r.cell(task)["role"]=="student" else training.teacher_seeds(task)
    order=BalancedSampler(train.labels,train.pt,seed=table["sampler"]).draw(1,draws=4160)
    net=training.new_model(task).to(device); observations=[]
    with preserve(net):
        kernel=Kernel(task,net,train,banks,device=device,technical=True,draws_per_epoch=4160)
        parallel.seed_dropout(table["dropout"],device=device)
        for start in range(0,4096,128):
            if start<256: kernel.update(order[start:start+128],epoch=1)
            else:
                _,measure=resources.measure(lambda start=start:kernel.update(order[start:start+128],epoch=1),device=device)
                observations.append(measure)
        _,tail=resources.measure(lambda:kernel.update(order[4096:],epoch=1),device=device)
    del kernel,net; gc.collect()
    if torch.device(device).type=="cuda": torch.cuda.empty_cache()
    return dict(full128=observations,tail64=tail,warmup_updates=2,measured_updates=31,
        sampling="registered_balanced_replacement_120_cells_disposable_4160_draws",
        no_scientific_initializer=True,rng_restored=True)


def qualify_task(task,root,population,*,source_hash,environment_hash,device="cuda:0",require_hydra=True):
    try:
        return _qualify_task(task,root,population,source_hash=source_hash,environment_hash=environment_hash,device=device,require_hydra=require_hydra)
    except Exception as error:
        # Preserve technical evidence before resource or correctness rejection.
        # Finite poor metrics never enter this path as a reason to reject.
        job=os.environ.get("SLURM_JOB_ID","local")
        memory=dict(host_peak_bytes=resources.host_peak_bytes())
        if torch.cuda.is_initialized():
            memory.update(gpu_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_reserved_bytes=torch.cuda.max_memory_reserved())
            memory["per_gpu"]=[dict(index=index,peak_allocated_bytes=torch.cuda.max_memory_allocated(index),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(index)) for index in range(torch.cuda.device_count())]
        receipt=c.artifact("TECHNICAL_RECEIPT",technical=True,task=task,source_hash=source_hash,
            environment_hash=environment_hash,passed=False,technical_error_type=type(error).__name__,
            technical_error=str(error),technical_traceback=traceback.format_exc(),memory=memory,scientific_quality_gate=False)
        a.publish(root,f"qualification/failures/{task}/{job}.json",receipt)
        raise


def _qualify_task(task,root,population,*,source_hash,environment_hash,device="cuda:0",require_hydra=True):
    """One registered architecture/layout using real typed technical inputs and banks."""
    c.validate(population.manifest,"POPULATION_BINDING",technical=True)
    if require_hydra and min(population.manifest["scalar_audit"]["train"]["selected_class_counts"]) < 6000:
        raise ValueError("Real technical pool needs at least 6000 original TRAIN rows/class")
    site = allocation() if require_hydra else dict(slurm_job_id=0,hostname=platform.node(),gpu_identity=None)
    root = Path(root); fit_root = root/"fits"/task
    train = data.TaskInputs(root/"inputs",population,task,"train",source_hash=source_hash,technical=True)
    val = data.TaskInputs(root/"inputs",population,task,"validation",source_hash=source_hash,technical=True)
    bank = loaders.targets(root,task,population,source_hash=source_hash,technical=True,working_root=root)
    parents = dict(source=source_hash,inputs=train.manifest["content_hash"],
        **{"bank_"+name:value.manifest["content_hash"] for name,value in bank.items()})
    # Parent qualification is distinct from the disposable training trajectory.
    probe = startup(task,train,bank,device=device,technical=True)
    distribution=update_distribution(task,train,bank,device=device)
    max_ix,max_support = _max_indices(train,population)
    net = training.new_model(task).to(device)
    with preserve(net):
        kernel = Kernel(task,net,train,bank,device=device,technical=True,draws_per_epoch=192)
        # Repeated maximum witnesses are a conservative allocation stress only.
        _,max_measure = resources.measure(lambda:kernel.update(max_ix,epoch=1),device=device)
        val_ix,val_maximum = _max_indices(val,population)
        net.eval()
        with torch.no_grad():
            def val_forward():
                logits,_=parallel.forward(net,task,val,val_ix,device=device)
                if not torch.isfinite(logits).all(): raise ValueError("Nonfinite maximum validation forward")
            _,val_max_measure=resources.measure(val_forward,device=device)
    del kernel,net; gc.collect()
    if torch.device(device).type == "cuda": torch.cuda.empty_cache()
    begun = time.perf_counter()
    report,selected,kernel,store = training.fit(task,fit_root,train,val,bank,parents=parents,
        job_id=site["slurm_job_id"],device=device,budget=training.Budget(epochs=2,draws=320,technical=True))
    fit_seconds = time.perf_counter()-begun
    # A separate disposable trajectory is interrupted after epoch 1, restored
    # from disk, and must reproduce the remaining optimizer updates exactly.
    class InterruptedMiniature(RuntimeError): pass
    def interrupt(epoch):
        if epoch==1: raise InterruptedMiniature("controlled epoch-boundary interruption")
    restart_root=root/"restart_checks"/task
    try:
        training.fit(task,restart_root,train,val,bank,parents=parents,job_id=site["slurm_job_id"],device=device,
            budget=training.Budget(epochs=2,draws=320,technical=True),after_epoch=interrupt)
    except InterruptedMiniature: pass
    else: raise ValueError("Miniature did not exercise the registered interruption")
    resumed,resumed_selected,resumed_kernel,restart_store = training.fit(task,restart_root,train,val,bank,parents=parents,
        job_id=site["slurm_job_id"],device=device,budget=training.Budget(epochs=2,draws=320,technical=True))
    if resumed["selection"] != report["selection"] or resumed_kernel.draws != 640: raise ValueError("Miniature restart selection/clocks differ")
    for name,value in kernel.net.state_dict().items():
        if not torch.equal(value,resumed_kernel.net.state_dict()[name]): raise ValueError("Exact miniature reload differs")
    for one,two in zip(kernel.optimizer.state.values(),resumed_kernel.optimizer.state.values()):
        for key in one:
            if not torch.equal(one[key],two[key]): raise ValueError("Exact miniature optimizer restart differs")
    for name in selected:
        np.testing.assert_array_equal(selected[name]["probabilities"],resumed_selected[name]["probabilities"])
    # Completed-budget re-entry must perform zero additional optimizer updates.
    unchanged,_,reentered,_=training.fit(task,fit_root,train,val,bank,parents=parents,
        job_id=site["slurm_job_id"],device=device,budget=training.Budget(epochs=2,draws=320,technical=True))
    if unchanged!=report or reentered.updates!=6: raise ValueError("Export-only recovery changed the trajectory")
    del reentered
    del resumed_kernel
    published,export_measure = resources.measure(lambda:publication.finalize(task,fit_root,train,val,report,selected,
        parents=parents,population_hash=population.manifest["content_hash"],device=device,technical=True,
        raw_root=root/"raw_exports"/task,compression=None,working_root=root/"decoded_targets",
        bank_mode="reconstructable",bank_working_root=root/"bank_exports"/task),device=device)
    verification.fit(fit_root,task,train,val,parents=parents,population_hash=population.manifest["content_hash"],technical=True)
    row=r.cell(task); rebuild_measure=None
    if row["role"]=="teacher" and row["bank"] is not None:
        arch=c.validate(a.read(fit_root,"architecture.json"),"ARCHITECTURE",technical=True)
        bp=dict(source=source_hash,population=population.manifest["content_hash"],checkpoint=published["readouts"]["RAW"]["full_state"]["sha256"],
            selection=report["content_hash"],architecture=arch["content_hash"],inputs=parents["inputs"])
        recipe=bank_recipes.Recipe(fit_root/"bank",bank=row["bank"],identities=train.identities,labels=train.labels,parents=bp,technical=True)
        frozen=teacher_models.new(task).to(device)
        frozen.load_state_dict(load(fit_root,published["readouts"]["RAW"]["full_state"]),strict=True)
        def rebuild(output): inference.export_bank(output,frozen,task,train,parents=bp,technical=True)
        rebuilt,rebuild_measure=resources.measure(lambda:bank_recipes.materialize(recipe,root/"cold_rebuilds"/task,rebuild),device=device)
        if rebuilt.manifest!=recipe.manifest: raise ValueError("Cold RAM bank rebuild differs")
        del rebuilt,frozen
    restart_bytes=max(row["state"]["bytes"] for row in store.history())
    store.retire_completed(c.artifact("TASK",technical=True,parents=dict(fit=published["content_hash"]),
        task=task,stage="published_and_verified"))
    passed = ["actual_worker_chains","raw_export_reload","exact_epoch_restart"]
    if require_hydra:
        for key,rows in (("full_layout",[32]*4),("tail_layout",[16]*4)):
            if probe[key] is None or probe[key]["local_rows"]!=rows or probe[key]["profile"]!=parallel.profile()["contract"]:
                raise ValueError("Four-GPU startup did not exercise the full/tail replica layout")
        for measure in (probe["full128"],probe["tail64"]):
            if len(measure["per_gpu"])!=4 or any(value["peak_allocated_bytes"]<=0 for value in measure["per_gpu"]):
                raise ValueError("Every GPU must be exercised by a real production update")
        passed += ["four_gpu_forward_backward","four_gpu_rng_restart"]
    row = r.cell(task)
    if row["role"] == "teacher": passed.append("teacher_"+(row.get("bank") or "O"))
    elif row["base"] == "MULTI3_C": passed.append("contrastive_128_64_1025_4096")
    if rebuild_measure is not None: passed.append("exact_RAM_bank_rebuild")
    receipt = c.artifact("TECHNICAL_RECEIPT",parents=dict(population=population.manifest["content_hash"],fit=published["content_hash"]),
        technical=True,task=task,source_hash=source_hash,environment_hash=environment_hash,
        cluster="hydra" if require_hydra else "local",**site,
        real_original_roles=require_hydra,production_worker=True,final_test_reader=False,
        passed_checks=passed,production_updates=6,restart_trajectory_updates=6,miniature_draws=640,fit_seconds=fit_seconds,
        interrupted_epoch=1,resumed_epoch=2,weights_optimizer_predictions_exact=True,export_only_updates=0,
        outgoing_bank_cold_rebuild=rebuild_measure,outgoing_rebuild_manifest_exact=rebuild_measure is not None,
        startup=probe,maximum_support=max_support,maximum_shape_measure=max_measure,export_measure=export_measure,
        update_distribution=distribution,
        validation_maximum_support=val_maximum,validation_maximum_measure=val_max_measure,
        validation_rows=len(val),train_rows=len(train),
        epoch_measures=[dict(evaluation_seconds=x["row"]["evaluation_seconds"],
            diagnostic_seconds=x["row"]["probe_seconds"]) for x in store.history()],
        retained_bytes=resources.measured_tree_bytes(fit_root),
        serialized_restart_bytes=restart_bytes,
        serialized_selected_states={name:{key:record[key]["bytes"] for key in ("full_state","native_state") if key in record}
            for name,record in published["readouts"].items()},
        acceptance_eligible=require_hydra,scientific_quality_gate=False)
    return a.publish(root,f"qualification/{task}.json",receipt)


def core(root,population,*,source_hash,environment_hash,device="cuda:0",require_hydra=True):
    """Installed-runtime parity, all allowed support, full candidate reference and EMA/BN."""
    site = allocation() if require_hydra else dict(slurm_job_id=0,hostname=platform.node(),gpu_identity=None)
    wire,wire_measure=resources.measure(transport.verify_known_values,device=device) if require_hydra else (None,None)
    storage_proof=synthetic.storage_parity(device=device) if require_hydra else None
    root=Path(root)
    train=data.TaskInputs(root/"inputs",population,"Q10_W10_s10","train",source_hash=source_hash,technical=True)
    validation=data.TaskInputs(root/"inputs",population,"Q10_W10_s10","validation",source_hash=source_hash,technical=True)
    net=Student("Q10_W10",10).to(device).eval()
    direct=native.load_weaver_particle_transformer_class()(**native.config()).to(device).eval()
    direct.load_state_dict(net.mod.state_dict(),strict=True)
    evidence=[]
    for values in (train,validation):
        indices,maximum=_max_indices(values,population)
        for size in (128,64):
            # Authoritative installed-Weaver parity is per physical replica;
            # the production-chain checks separately exercise the global batch.
            local_size=size//4 if require_hydra else size
            batch=values.batch(indices[:local_size],device=device)
            left=batch["features"].clone().requires_grad_(); right=left.detach().clone().requires_grad_()
            net.zero_grad(set_to_none=True); direct.zero_grad(set_to_none=True)
            with torch.autocast(torch.device(device).type,enabled=False):
                one=net(left,batch["vectors"],batch["mask"])
                two=direct(right,v=batch["vectors"],mask=batch["mask"])
                torch.testing.assert_close(one,two,rtol=0,atol=0)
                one.square().mean().backward(); two.square().mean().backward()
            torch.testing.assert_close(left.grad,right.grad,rtol=0,atol=0)
            for p,q in zip(net.mod.parameters(),direct.parameters()):
                if (p.grad is None)!=(q.grad is None): raise ValueError("Installed native gradient inventory differs")
                if p.grad is not None: torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
            evidence.append(dict(role=values.role,batch=size,local_batch=local_size,maximum_support=maximum,logits_exact=True,gradients_exact=True))
    deployed,_=inference.verify_native(net,"Q10_W10_s10",validation,net.native_state(),device=device)
    bank=loaders.targets(root,"B03_s10",population,source_hash=source_hash,technical=True,working_root=root)["O"]
    keys=contrastive.keys_from_targets(bank.gather(np.arange(bank.rows,dtype=np.int64))["global"])
    sampler=contrastive.Sampler(keys,train.identities,train.labels,seed=10,device=device)
    candidate=[]
    for size in (128,64):
        anchors=BalancedSampler(train.labels,train.pt,seed=2026111921).draw(1,draws=size)
        accelerated=sampler.sample(anchors,1); reference=sampler.sample(anchors,1,reference=True)
        np.testing.assert_array_equal(accelerated,reference)
        q=torch.ones((size,128),device=device,requires_grad=True)
        value=contrastive.loss(q,sampler.candidate_keys(accelerated)); value.backward()
        if not torch.isfinite(value) or not torch.isfinite(q.grad).all(): raise ValueError("Nonfinite complete contrastive miniature")
        candidate.append(dict(batch=size,candidates=accelerated.shape[1],proposals=4096,reference_exact=True))
    before=state_hash(net)
    calibrated,bn=resources.measure(lambda:readouts.calibrated(net.native_state(),train,seed=10,device=device),device=device)
    if before!=state_hash(net): raise ValueError("EMA BN calibration changed its source model")
    # A disposable clock explicitly crosses the scientific EMA boundary without
    # claiming to have performed 1.8 million scientific draws.
    average=readouts.Averages(); average.update(net,1800000,128); average.update(net,1800064,64)
    if average.started_draws != 1800000 or average.state(net) is None: raise ValueError("EMA boundary probe failed")
    receipt=c.artifact("TECHNICAL_RECEIPT",technical=True,parents=dict(population=population.manifest["content_hash"]),
        source_hash=source_hash,environment_hash=environment_hash,cluster="hydra" if require_hydra else "local",**site,
        real_original_roles=require_hydra,production_worker=True,final_test_reader=False,
        passed_checks=["installed_weaver_parity","contrastive_128_64_1025_4096","ema_train_bn"]+(["known_gpu_transport","saved_activation_parity"] if require_hydra else []),
        transport_proof=wire,
        saved_activation_parity=storage_proof,
        transport_measure=wire_measure,
        native=evidence,deployment=deployed,contrastive=candidate,bn_measure=bn,
        ema_clock_probe="disposable_boundary_only_no_scientific_draw_claim",acceptance_eligible=require_hydra)
    return a.publish(root,"qualification/core.json",receipt)


def helpers(root,*,source_hash,environment_hash,project,python_executable,library_directory,campaign_root):
    """Measure CPU reporting/planning; scheduler checks use --test-only exclusively."""
    from .qualification_report import tasks
    root=Path(root); site=allocation()
    measurements={}
    # Check every miniature before making aggregate coverage claims.
    for task in tasks():
        value=c.validate(a.read(root,f"qualification/{task}.json"),"TECHNICAL_RECEIPT",technical=True)
        if (value.get("task")!=task or value.get("source_hash")!=source_hash or value.get("environment_hash")!=environment_hash
                or value.get("acceptance_eligible") is not True or value.get("maximum_support",0)<=0
                or value.get("validation_maximum_support",0)<=0):
            raise ValueError("Aggregate helper is missing a real full-shape miniature: "+task)
    for name in ("release","report"):
        measure=resources.measure_helper(root,project=project,python_executable=python_executable,name=name,control_root=campaign_root)
        if measure["affinity_cpus"]!=1: raise ValueError("CPU helper lacks one-core qualification affinity")
        if (measure["authentication"] is None or measure["authenticated_source_hash"]!=source_hash
                or measure["authenticated_environment_hash"]!=environment_hash):
            raise ValueError("CPU helper lacks actual source/runtime authentication evidence")
        worker=Path(project)/f"sbatch/luka_target_diversity_600k_hydra_{name}.sh"
        argv=["sbatch","--test-only","--parsable","--partition=gpus","--account=default","--qos=normal",
            "--cpus-per-task=1","--mem=4096M","--time=00:20:00",f"--chdir={Path(project).resolve()}",
            str(worker.resolve()),str(Path(campaign_root).resolve()),str(Path(project).resolve()),python_executable,name,"0",library_directory]
        begun=time.perf_counter(); response=subprocess.run(argv,capture_output=True,text=True,check=False)
        if response.returncode: raise RuntimeError("CPU helper scheduler test-only request rejected: "+response.stderr)
        measure.update(scheduler_test_only_seconds=time.perf_counter()-begun,test_only_stdout=response.stdout,
            test_only_stderr=response.stderr,no_job_accepted=True)
        measurements[name]=measure
    a.publish(campaign_root,"technical/qualification/helper_measurements.json",c.artifact("TECHNICAL_RECEIPT",technical=True,
        source_hash=source_hash,environment_hash=environment_hash,cluster="hydra",**site,
        measurements=measurements,acceptance_eligible=False,measurements_preserved_before_resource_admission=True,
        scheduler_jobs_accepted=0,scientific_quality_gate=False))
    profiles={}
    for name,measure in measurements.items():
        bound=resources.helper_time_bound(name,measure)
        maximum_epoch=max(path.stat().st_size for path in (root/"fits").glob("*/epochs/*/epoch.json"))
        maximum_arch=max(path.stat().st_size for path in (root/"fits").glob("*/architecture.json"))
        metadata_extra=(32*maximum_epoch+8*maximum_arch)*122 if name=="report" else 0
        profiles[name]=dict(partition="gpus",account="default",qos="normal",cpus=1,memory_mib=4096,
            **bound,peak_host_bytes=measure["peak_host_bytes"]+metadata_extra,qualified=True,
            metadata_host_upper_bound_bytes=metadata_extra,largest_epoch_metadata_bytes=maximum_epoch,
            largest_architecture_metadata_bytes=maximum_arch,
            equivalence_argument="fresh authenticated one-CPU process; full122-node planning or all73 technical fits; 20/2 epoch and two-readout scaling plus 4x time margin; 32x epoch/8x architecture Python-metadata bound across122 rows; no inference or parent RAM payloads",
            scheduler_checks="test_only_not_job_acceptance")
        if profiles[name]["peak_host_bytes"]>.85*4096*1024**2:
            raise ValueError("Measured CPU helper exceeds proposed resource envelope")
        if bound["time_seconds"]!=1200:
            worker=Path(project)/f"sbatch/luka_target_diversity_600k_hydra_{name}.sh"
            argv=["sbatch","--test-only","--parsable","--partition=gpus","--account=default","--qos=normal",
                "--cpus-per-task=1","--mem=4096M",f"--time={bound['time_seconds']//60}",f"--chdir={Path(project).resolve()}",
                str(worker.resolve()),str(Path(campaign_root).resolve()),str(Path(project).resolve()),python_executable,name,"0",library_directory]
            response=subprocess.run(argv,capture_output=True,text=True,check=False)
            if response.returncode: raise RuntimeError("Final CPU helper request rejected by scheduler test-only: "+response.stderr)
            measure["final_profile_test_only"]=dict(argv=argv,stdout=response.stdout,stderr=response.stderr,no_job_accepted=True)
    receipt=c.artifact("TECHNICAL_RECEIPT",technical=True,source_hash=source_hash,environment_hash=environment_hash,
        cluster="hydra",**site,real_original_roles=True,production_worker=True,final_test_reader=False,
        passed_checks=["report_resources","all_student_target_layouts","maximum_train_validation_support"],
        measurements=measurements,profiles=profiles,covered_tasks=list(tasks()),acceptance_eligible=True,
        site_inventory=resources.site_inventory(),
        scheduler_jobs_accepted=0,scientific_quality_gate=False)
    return a.publish(root,"qualification/helpers.json",receipt)
