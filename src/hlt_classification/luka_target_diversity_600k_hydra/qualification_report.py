"""Check measured coverage and construct admission objects; no inferred successful runs."""
import math
from pathlib import Path

from . import artifacts as a,contracts as c,registry as r,execution,resources,parallel


def tasks():
    return tuple(t for t in r.fits() if r.cell(t)["role"]=="teacher" or r.cell(t)["seed"]==10)


def progress(root):
    rows=[]; root=Path(root)/"technical/qualification"
    for name in (*tasks(),"core","helpers"):
        path=root/(name+".json")
        row=dict(task=name,status="pending",payloads_verified=False)
        if path.exists():
            value=c.validate(a.read(root,path.name),"TECHNICAL_RECEIPT",technical=True)
            row.update(status="completed_metadata_only",receipt_hash=value["content_hash"],
                slurm_job_id=value.get("slurm_job_id"),source_hash=value.get("source_hash"),
                acceptance_eligible=value.get("acceptance_eligible",False))
        elif (root/"failures"/name).exists(): row["status"]="technical_failure_saved_observation"
        rows.append(row)
    return c.artifact("PROGRESS",technical=True,rows=rows,evidence_scope="retained_technical_metadata_only",live_scheduler_queried=False)


def coverage(root,*,source_hash,environment_hash,seal=False):
    receipts={}
    for name in (*tasks(),"core","helpers"):
        receipt=c.validate(a.read(Path(root)/"technical",f"qualification/{name}.json"),"TECHNICAL_RECEIPT",technical=True)
        if (receipt.get("source_hash")!=source_hash or receipt.get("environment_hash")!=environment_hash
                or receipt.get("cluster")!="hydra" or receipt.get("acceptance_eligible") is not True
                or receipt.get("real_original_roles") is not True or receipt.get("production_worker") is not True
                or receipt.get("final_test_reader") is not False or type(receipt.get("slurm_job_id")) is not int
                or receipt["slurm_job_id"]<=0 or not receipt.get("gpu_identity")
                or receipt.get("execution_profile")!=parallel.profile() or receipt["gpu_identity"].get("gpu_count")!=4):
            raise ValueError("Missing or ineligible real Hydra qualification: "+name)
        if name not in ("core","helpers") and (receipt.get("task")!=name or receipt.get("production_updates")!=6 or receipt.get("miniature_draws")!=640):
            raise ValueError("Incomplete whole production miniature: "+name)
        if name=="core":
            proof=receipt.get("transport_proof",{})
            if (proof.get("passed") is not True or proof.get("environment")!={"NCCL_P2P_DISABLE":"1"}
                    or [value.get("device") for value in proof.get("devices",[])]!=[f"cuda:{index}" for index in range(4)]):
                raise ValueError("Missing actual four-GPU exact-value transport proof")
            storage=receipt.get("saved_activation_parity",{})
            if (storage.get("passed") is not True or storage.get("device")!="cuda:0" or storage.get("updates")!=3
                    or storage.get("logits_loss_feature_gradients_parameter_gradients_bn_rng_adamw_exact") is not True
                    or storage.get("policy")!=c.execution_profile()["saved_activations"]):
                raise ValueError("Missing installed-CUDA exact saved-activation parity")
        if name not in ("core","helpers") and (receipt.get("weights_optimizer_predictions_exact") is not True
                or receipt.get("restart_trajectory_updates")!=6 or receipt.get("export_only_updates")!=0):
            raise ValueError("Missing exact interrupted-update/restart evidence: "+name)
        if name not in ("core","helpers") and r.cell(name)["role"]=="teacher" and r.cell(name).get("bank") is not None:
            if receipt.get("outgoing_rebuild_manifest_exact") is not True or not receipt.get("outgoing_bank_cold_rebuild"):
                raise ValueError("Missing exact RAM bank rematerialization evidence: "+name)
        receipts[name]=receipt
    checks={}
    for name,value in receipts.items():
        for check in value["passed_checks"]:
            if check in execution.CHECKS: checks[check]=name
    # These are aggregate coverage claims, derived from every required row,
    # rather than asserted by one representative teacher or student.
    for check in ("all_student_target_layouts","maximum_train_validation_support"):
        if check not in receipts["helpers"]["passed_checks"]:
            raise ValueError("Coverage helper has not checked all target layouts and maximum shapes")
        checks[check]="helpers"
    if set(checks)!=execution.CHECKS: raise ValueError("Qualification check coverage is incomplete")
    proof_parents=dict(source=source_hash,environment=environment_hash,**{name:value["content_hash"] for name,value in receipts.items()})
    proof_path=Path(root)/"technical/qualification/verified_coverage.json"
    if proof_path.exists():
        proof=c.validate(a.read(proof_path.parent,proof_path.name),"TECHNICAL_RECEIPT",proof_parents,technical=True)
        if (proof.get("verified_before_process_ram_release") is not True or proof.get("fit_hashes")!={name:receipts[name]["parents"]["fit"] for name in tasks()}
                or proof.get("required_checks")!=sorted(execution.CHECKS) or proof.get("scientific_initializer") is not False):
            raise ValueError("Historical qualification verification receipt differs")
    else:
        if not seal: raise PermissionError("Qualification must seal full live prototype verification before the allocated process exits")
        from . import population,technical_population,data,verification,working_cache
        technical_root=working_cache.runtime(root)/"technical"
        original=population.Population(Path(root)/"population",source_hash=source_hash)
        subset=technical_population.Population(technical_root/"population",original,source_hash=source_hash)
        fit_hashes={}
        for name in tasks():
            folder=technical_root/"fits"/name
            fit=c.validate(a.read(folder,"fit.json"),"FIT",technical=True)
            parents={key:value for key,value in fit["parents"].items() if key not in ("population","training_report")}
            train=data.TaskInputs(technical_root/"inputs",subset,name,"train",source_hash=source_hash,technical=True)
            val=data.TaskInputs(technical_root/"inputs",subset,name,"validation",source_hash=source_hash,technical=True)
            verification.fit(folder,name,train,val,parents=parents,population_hash=subset.manifest["content_hash"],technical=True)
            if receipts[name]["parents"].get("fit")!=fit["content_hash"]:
                raise ValueError("Qualification receipt differs from its authenticated live miniature fit")
            fit_hashes[name]=fit["content_hash"]
        a.publish(root,"technical/qualification/verified_coverage.json",c.artifact("TECHNICAL_RECEIPT",parents=proof_parents,
            technical=True,verified_before_process_ram_release=True,fit_hashes=fit_hashes,required_checks=sorted(execution.CHECKS),
            scientific_initializer=False,evidence_scope="historical_same_source_real_Hydra_production_worker_qualification",
            technical_payload_lifetime="allocated_process",future_prototype_payload_reuse_permitted=False))
    proof=a.read(root,"technical/qualification/verified_coverage.json")
    if seal: a.publish(root,"control/qualification_proof.json",proof)
    elif a.read(root,"control/qualification_proof.json")!=proof: raise ValueError("Retained qualification proof copies differ")
    return receipts,checks


def _payload_bytes(root,entry):
    path=a.authenticate(root,entry["manifest"])
    value=a.read(path.parent,path.name)
    return sum(ref["bytes"] for shard in value["shards"] for ref in shard["payloads"].values())


def mapped_upper_bound(root,task,inputs):
    needed=set()
    def add(task,roles):
        row=r.cell(task); kind=row.get("bank")
        views=["D000"] if row["role"]=="student" else ["D000","OFFLINE"] if kind=="F" else ["U100"] if kind=="U" else ["CONCAT"] if kind=="C" else ["OFFLINE"]
        if any(view in ("U100","CONCAT") for view in views): views=list(set(views)|{"D000","OFFLINE"})
        needed.update(view+"_"+role for view in views for role in roles)
        if kind in {f"T{i:02d}" for i in range(1,6)}: needed.update("trees_"+role for role in roles)
    add(task,("train","validation"))
    # Parent target regeneration creates its declared TRAIN inputs in this
    # allocation; count those as well as the final student's HLT view.
    for producer in r.dependencies()[task]: add(producer,("train",))
    entries=[inputs["caches"][name] for name in sorted(needed)]
    values=sum(_payload_bytes(Path(root)/"inputs",entry) for entry in entries)
    # Count all mapped target bytes (a deliberately conservative 100% resident
    # upper bound), not merely the small bank batches touched by a miniature.
    values+=sum(c.COUNTS["train"]*r.design()["bank_coordinates"][name]*4+c.COUNTS["train"]*40 for name in r.required_banks(task))
    return values


def scientific_resources(root,*,source_hash,environment_hash,inputs_hash):
    root=Path(root)
    receipts,checks=coverage(root,source_hash=source_hash,environment_hash=environment_hash)
    inputs=c.validate(a.read(root,"control/inputs.json"),"INPUTS")
    if inputs["content_hash"]!=inputs_hash: raise ValueError("Resource inputs differ")
    boundary=c.validate(a.read(root,"technical/qualification/mechanics_process.json"),"TECHNICAL_RECEIPT",technical=True)
    if (boundary["parents"].get("source")!=source_hash or boundary["parents"].get("environment")!=environment_hash
            or boundary.get("separate_process") is not True or boundary.get("child_returncode")!=0
            or boundary.get("process_owned_allocator_state_released_by_child_exit") is not True):
        raise ValueError("Synthetic guard process isolation was not measured under this source/runtime")
    base=receipts["core"]; gpu=base["gpu_identity"]
    profiles={}; task_profiles={}
    by_profile={}
    for task in r.fits():
        measured_task=task if r.cell(task)["role"]=="teacher" else task.rsplit("_s",1)[0]+"_s10"
        receipt=receipts[measured_task]
        if receipt["gpu_identity"]!=gpu: raise ValueError("Mixed hardware has not been qualified as one profile")
        name="HLT_native" if r.cell(task)["role"]=="student" else task
        task_profiles[task]=name; by_profile.setdefault(name,[]).append((task,receipt))
    for name,rows in by_profile.items():
        wall=peak_gpu=peak_host=0; proof=[]; pins=set(); per_gpu_peak=[0]*4
        for task,receipt in rows:
            if "geforce_gtx_1080_ti" not in receipt["scontrol"] or receipt["cpus"]!=8 or receipt.get("execution_profile")!=parallel.profile():
                raise ValueError("Profile requires four measured GTX1080Ti GPUs / eight CPUs")
            measures=[receipt["startup"]["full128"],receipt["startup"]["tail64"],receipt["maximum_shape_measure"],receipt["validation_maximum_measure"],receipt["export_measure"]]
            distribution=receipt.get("update_distribution",{})
            if len(distribution.get("full128",[]))!=30 or distribution.get("measured_updates")!=31: raise ValueError("Warmed sampled-update distribution is incomplete")
            measures+=distribution["full128"]+[distribution["tail64"]]
            if receipt.get("outgoing_bank_cold_rebuild") is not None: measures.append(receipt["outgoing_bank_cold_rebuild"])
            actual_gpu=max(max(m["peak_gpu_allocated_bytes"],m["peak_gpu_reserved_bytes"]) for m in measures)
            for measure in measures:
                if len(measure.get("per_gpu",[]))!=4 or [value["index"] for value in measure["per_gpu"]]!=list(range(4)):
                    raise ValueError("Complete per-card VRAM measurements are required")
            actual_host=max(m["peak_host_bytes"] for m in measures)
            # The dense 600k key table adds a precisely bounded amount over the
            # technical pool. Mapped physical/bank pages are bounded by their
            # complete authenticated payload lengths, not a fitted scaling law.
            contrastive=r.cell(task)["role"]=="student" and r.cell(task)["base"]=="MULTI3_C"
            key_gpu=(c.COUNTS["train"]-receipt["train_rows"])*(128*4+8) if contrastive else 0
            mapped=mapped_upper_bound(root,task,inputs)
            extra_host=2*c.COUNTS["train"]*128*4+128*1025*128*4 if contrastive else 0
            # EMA copy + selected snapshots + serialization overlap, derived
            # from actual selected state bytes (never a tiny fixture network).
            selected=receipt["retained_bytes"].get("selected",0)
            extra_states=selected*6+c.COUNTS["validation"]*6*4*4
            for index in range(4):
                actual=max(max(m["per_gpu"][index]["peak_allocated_bytes"],m["per_gpu"][index]["peak_reserved_bytes"]) for m in measures)
                per_gpu_peak[index]=max(per_gpu_peak[index],actual+(key_gpu+selected*2 if index==0 else 0))
            peak_gpu=max(per_gpu_peak)
            peak_host=max(peak_host,actual_host+mapped+extra_host+extra_states)
            epochs=receipt["epoch_measures"]
            validation=max(m["evaluation_seconds"] for m in epochs)*c.COUNTS["validation"]/receipt["validation_rows"]
            diagnostic=max(m["diagnostic_seconds"] for m in epochs)
            bn=receipts["core"]["bn_measure"]["seconds"] if r.cell(task)["role"]=="student" or r.cell(task).get("bank") in ("O",None) else 0
            one_time=receipt["export_measure"]["seconds"]*max(1,c.COUNTS["train"]/receipt["train_rows"])
            preparation=c.validate(a.read(root,"control/preparation_receipt.json"),"TECHNICAL_RECEIPT",technical=True)
            if preparation["parents"]!=dict(source=source_hash,environment=environment_hash,population=inputs["parents"]["population"],inputs=inputs_hash) or preparation.get("cpus")!=8:
                raise ValueError("Full scientific input preparation was not measured under this source/eight-CPU profile")
            one_time+=preparation["measurement"]["seconds"]
            one_time+=2*base["transport_measure"]["seconds"]
            authentication=max(value["authentication"]["seconds"] for value in receipts["helpers"]["measurements"].values())
            one_time+=2*authentication
            for producer in r.dependencies()[task]:
                if r.cell(task)["role"]=="teacher" and r.cell(task).get("bank")=="U": continue
                measure=receipts[producer].get("outgoing_bank_cold_rebuild")
                if measure is None: raise ValueError("Required parent lacks measured cold bank rebuild")
                one_time+=2*measure["seconds"]*c.COUNTS["train"]/receipts[producer]["train_rows"]
            seconds=resources.conservative_seconds(update128=max(value["seconds"] for value in distribution["full128"]),
                update64=distribution["tail64"]["seconds"],validation=validation,ema_bn=bn,epoch_diagnostics=diagnostic,one_time=one_time)
            wall=max(wall,seconds); pins.add(receipt["content_hash"])
            proof.append(dict(task=task,measured_task=receipt["task"],full_mapped_payload_upper_bound=mapped,
                measured_authentication_seconds=authentication,authentication_upper_bound="2x fresh one-CPU exact source/runtime verification",
                extra_key_gpu_bytes=key_gpu,extra_key_host_bytes=extra_host,extra_readout_state_bytes=extra_states,
                conservative_seconds=seconds,largest_shape_measured=True))
        memory_mib=resources.host_request_mib(peak_host)
        placement=resources.placement_for_memory(receipts["helpers"]["site_inventory"],memory_mib)
        profiles[name]=dict(partition="gpus",account="default",qos="normal",gpu_type="geforce_gtx_1080_ti",gpu_count=4,
            cpus=8,memory_mib=memory_mib,time_seconds=172800,gpu_memory_bytes=gpu["memory_bytes"],
            precision="FP32_TF32_off",batch=128,full_support=True,qualified=True,
            host_memory_placement=placement,
            gpu_identity=gpu,execution_profile=parallel.profile(),per_gpu_peak_bytes=per_gpu_peak,
            peak_gpu_bytes=peak_gpu,peak_host_bytes=peak_host,conservative_seconds=wall,
            measurement_receipts=sorted(pins),upper_bound_proofs=proof)
    helpers={name:dict(value,measurement_receipts=[receipts["helpers"]["content_hash"]]) for name,value in receipts["helpers"]["profiles"].items()}
    return c.artifact("RESOURCES",parents=dict(source=source_hash,environment=environment_hash,inputs=inputs_hash,mechanics_process=boundary["content_hash"]),
        profiles=profiles,task_profiles=task_profiles,helper_profiles=helpers,
        host_ram_policy=resources.HOST_RAM_POLICY,
        site_inventory=receipts["helpers"]["site_inventory"],
        admission_policy="85_percent_memory_and_2x_full_twenty_epoch_cost_plus_900s")


def acceptance(root,values):
    receipts,checks=coverage(root,source_hash=values["source"]["content_hash"],environment_hash=values["environment"]["content_hash"])
    execution.validate_resources(values["resources"]); execution.validate_storage(values["storage"])
    for name,value in receipts.items(): a.publish(root,f"control/receipts/{name}.json",value)
    parents={name:values[name]["content_hash"] for name in ("source","environment","population","inputs","qualification_proof","resources","storage")}
    value=c.artifact("ACCEPTANCE",parents=parents,admitted=True,checks=checks,
        receipts={name:receipt["content_hash"] for name,receipt in receipts.items()})
    execution.validate_acceptance(value,receipts,parents)
    return a.publish(root,"control/acceptance.json",value)


def storage_forecast(root,*,source_hash,environment_hash,working_bytes):
    """Measured checkpoint layouts plus explicit scientific EMA/prediction growth."""
    from . import population
    receipts,_=coverage(root,source_hash=source_hash,environment_hash=environment_hash)
    original=population.Population(Path(root)/"population",source_hash=source_hash)
    selected={}; restarts={}; proofs={}
    for task in r.fits():
        row=r.cell(task)
        name=task if row["role"]=="teacher" else task.rsplit("_s",1)[0]+"_s10"
        measured=receipts[name]; raw=measured["serialized_selected_states"]["RAW"]
        native=raw.get("native_state",raw["full_state"] if row.get("bank") in ("O",None) else 0)
        has_ema=row["role"]=="student" or row.get("bank") in ("O",None)
        # Keep the full RAW wrapper and both native exports. No hard-link or
        # compression savings are assumed in the certified upper inventory.
        selected[task]=raw["full_state"]+(raw.get("native_state",0))+(2*native if row["role"]=="student" else native if has_ema else 0)
        restarts[task]=measured["serialized_restart_bytes"]+(2*native if has_ema else 0)
        restarts[task]+=(2 if has_ema else 1)*150000*6*4+1024**2
        proofs[task]=dict(measured_task=name,measurement=measured["content_hash"],
            selected_serialized_upper_bytes=selected[task],restart_serialized_upper_bytes=restarts[task],
            additional_restart_metadata_margin=1024**2,activation_tensors_stored=False,
            includes_EMA_buffers_and_full_validation_predictions=has_ema)
    forecast=resources.compact_storage_estimate(original,selected_bytes=selected,restart_bytes=restarts,
        inventory=receipts["helpers"]["site_inventory"],working_bytes=working_bytes)
    forecast["checkpoint_upper_bound_proofs"]=proofs
    return forecast
