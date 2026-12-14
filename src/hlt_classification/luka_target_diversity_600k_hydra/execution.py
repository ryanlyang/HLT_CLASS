"""Immutable execution admission and exact allocated-worker identity checks."""
import os
from pathlib import Path
import re
import math

from . import artifacts as a,contracts as c,registry as r,source,resources

CONTROL = ("source","environment","population","inputs","workspace","qualification_proof","resources","storage","acceptance")
CHECKS = frozenset(("installed_weaver_parity","contrastive_128_64_1025_4096",
    "all_student_target_layouts","maximum_train_validation_support","raw_export_reload",
    "exact_epoch_restart","exact_RAM_bank_rebuild","ema_train_bn","actual_worker_chains","report_resources",
    "four_gpu_forward_backward","four_gpu_rng_restart","known_gpu_transport","saved_activation_parity")+
    tuple(f"teacher_{name}" for name in ["O","U","C","F"]+[f"T{i:02d}" for i in range(1,12)]+[f"Q{i:02d}" for i in range(1,9)]))


def control(root, name, kind=None):
    if name=="workspace": return c.validate(a.read(root,"control/workspace.json"),"TECHNICAL_SPEC",technical=True)
    if name=="qualification_proof": return c.validate(a.read(root,"control/qualification_proof.json"),"TECHNICAL_RECEIPT",technical=True)
    return c.validate(a.read(root,f"control/{name}.json"),kind or name.upper())


def validate_resources(value):
    c.validate(value,"RESOURCES")
    if value.get("host_ram_policy")!=resources.HOST_RAM_POLICY:
        raise ValueError("Measured host-RAM request policy is missing or different")
    if set(value["task_profiles"]) != set(r.fits()): raise ValueError("Resources must cover all 122 fits")
    profiles = value["profiles"]
    if set(value["task_profiles"].values()) != set(profiles): raise ValueError("Unused or missing execution profile")
    students = {value["task_profiles"][task] for task in r.fits() if r.cell(task)["role"] == "student"}
    if len(students) != 1: raise ValueError("All HLT fits require the same qualified execution profile")
    for profile in profiles.values():
        if (profile["partition"] != "gpus" or profile["account"] != "default" or profile["qos"] != "normal"
                or profile["gpu_count"] != 4 or profile["gpu_type"]!="geforce_gtx_1080_ti"
                or profile.get("execution_profile")!=c.execution_profile()
                or profile["precision"] != "FP32_TF32_off" or profile["batch"] != 128
                or profile["full_support"] is not True or profile["qualified"] is not True):
            raise ValueError("Unqualified scientific execution profile")
        for key in ("cpus","memory_mib","time_seconds","gpu_memory_bytes"):
            if type(profile[key]) is not int or profile[key] <= 0: raise ValueError("Invalid resource request")
        if (profile["memory_mib"]!=resources.host_request_mib(profile["peak_host_bytes"])
                or profile.get("host_memory_placement")!=resources.placement_for_memory(value.get("site_inventory",{}),profile["memory_mib"])):
            raise ValueError("Host-RAM request or node eligibility differs from measured bound")
        identity=profile.get("gpu_identity",{})
        if identity.get("gpu_count")!=4 or identity.get("memory_bytes")!=profile["gpu_memory_bytes"]:
            raise ValueError("GPU memory capacity must be the measured per-card capacity, not pooled VRAM")
        if (profile["time_seconds"] > 172800 or profile["peak_gpu_bytes"] > .85*profile["gpu_memory_bytes"]
                or profile["peak_host_bytes"] > .85*profile["memory_mib"]*1024**2
                or profile["conservative_seconds"] > profile["time_seconds"]):
            raise ValueError("Measured resources exceed admission limits")
        if not profile.get("measurement_receipts"): raise ValueError("Resource profile lacks measured evidence")
        peaks=profile.get("per_gpu_peak_bytes",[])
        if (len(peaks)!=4 or any(type(value) is not int or value<0 or value>.85*profile["gpu_memory_bytes"] for value in peaks)
                or max(peaks)!=profile["peak_gpu_bytes"]):
            raise ValueError("Every allocated card requires separate qualified VRAM evidence")
        for key in ("peak_gpu_bytes","peak_host_bytes","conservative_seconds"):
            if not math.isfinite(profile[key]) or profile[key]<0: raise ValueError("Nonfinite resource measurement")
    helpers = value.get("helper_profiles",{})
    if set(helpers) != {"release","report"}: raise ValueError("Measured CPU helpers are required")
    for profile in helpers.values():
        if (not profile.get("measurement_receipts") or profile.get("qualified") is not True
                or any(type(profile.get(k)) is not int or profile[k]<=0 for k in ("cpus","memory_mib","time_seconds"))
                or not profile.get("partition") or profile.get("account") != "default" or profile.get("qos") != "normal"):
            raise ValueError("Unqualified helper profile")
        if (any(not isinstance(profile.get(key),(float,int)) or not math.isfinite(profile[key]) or profile[key]<0
                for key in ("peak_host_bytes","conservative_seconds"))
                or profile["peak_host_bytes"]>.85*profile["memory_mib"]*1024**2
                or profile["conservative_seconds"]>profile["time_seconds"] or profile["time_seconds"]>172800):
            raise ValueError("Measured CPU helper exceeds admission limits")
    return value


def validate_storage(value):
    c.validate(value,"STORAGE")
    if (not Path(value["root"]).is_absolute() or value["shared_persistent"] is not True
            or value["quota_verified"] is not True or value["writable_probe_verified"] is not True
            or not value.get("quota_evidence") or not value.get("inventory")):
        raise ValueError("Persistent storage allocation is not authenticated")
    if not Path(value.get("working_root","")).is_absolute() or Path(value["working_root"]).resolve()==Path(value["root"]).resolve():
        raise ValueError("Rebuildable working storage must have a separate qualified absolute root")
    for key in ("free_bytes","quota_available_bytes","estimated_peak_bytes"):
        if type(value[key]) is not int or value[key] <= 0: raise ValueError("Invalid storage admission quantity")
    available=min(value["free_bytes"],value["quota_available_bytes"])
    # GPU/RAM keep the plan's 85% rule. Persistent disk inventory already
    # includes publication overlap; require an additional explicit free margin.
    margin=max(1024**3,math.ceil(.05*available))
    if value.get("headroom_bytes",0)<margin or value["estimated_peak_bytes"]+value["headroom_bytes"]>available:
        raise ValueError("Insufficient measured persistent storage headroom")
    return value


def validate_acceptance(value, receipts, expected):
    c.validate(value,"ACCEPTANCE",expected)
    if value.get("admitted") is not True or set(value["checks"]) != CHECKS:
        raise ValueError("Incomplete Hydra acceptance")
    if set(receipts) != set(value["receipts"]): raise ValueError("Acceptance receipt inventory differs")
    for name,receipt in receipts.items():
        c.validate(receipt,"TECHNICAL_RECEIPT",technical=True)
        if (receipt["content_hash"] != value["receipts"][name] or receipt.get("source_hash") != expected["source"]
                or receipt.get("environment_hash") != expected["environment"]
                or receipt.get("cluster") != "hydra" or receipt.get("real_original_roles") is not True
                or receipt.get("production_worker") is not True or receipt.get("final_test_reader") is not False
                or type(receipt.get("slurm_job_id")) is not int or receipt["slurm_job_id"] <= 0
                or not receipt.get("hostname") or not receipt.get("gpu_identity")):
            raise ValueError("Receipt is not real Hydra production-worker evidence")
    for check,receipt_name in value["checks"].items():
        if receipt_name not in receipts or check not in receipts[receipt_name].get("passed_checks",[]):
            raise ValueError("Acceptance check is not covered by measured receipt")
    return value


def load(root, *, verify_source=True, verify_runtime=False):
    root = Path(root).resolve()
    spec = c.validate(a.read(root,"spec.json"),"SPEC")
    values = {name:control(root,name,"POPULATION_BINDING" if name == "population" else None) for name in CONTROL}
    expected = {name:value["content_hash"] for name,value in values.items()}
    expected.update(registry=r.registry()["content_hash"],recipe=c.recipe()["content_hash"])
    c.validate(spec,"SPEC",expected)
    if (spec["fits"] != list(r.fits()) or spec["registry"] != r.design()
            or spec["root"] != str(root) or not Path(spec["project_dir"]).is_absolute()
            or spec["scope_fits"] != 122 or spec["authorization_required"] != c.AUTH
            or spec["final_test_reader"] is not False
            or spec["python_executable"] != values["environment"]["python"]["executable"]
            or spec["library_directory"] != values["environment"]["library_directory"]
            or spec["working_root"]!=values["storage"]["working_root"]
            or spec["target_policy"]!=values["storage"]["target_policy"]
            or spec["target_policy"]!="reconstructable"):
        raise ValueError("Execution differs from frozen scientific campaign")
    workspace=values["workspace"]
    if (workspace["parents"]!=dict(source=expected["source"],population=expected["population"])
            or workspace.get("working_root")!=spec["working_root"]
            or workspace.get("policy")!="node_local_rebuildable_inputs_and_technical_qualification/v1"
            or workspace.get("backend")!="process_owned_ram/v1"):
        raise ValueError("Execution working storage differs from measured preparation/qualification")
    if (not values["source"]["committed_exactly"] or not values["source"]["remote_containment"]
            or values["source"]["uncommitted_consumed_files"]):
        raise ValueError("Execution source is not exact, committed and pushed")
    for name in ("environment","population","inputs"):
        if values[name]["parents"].get("source") != expected["source"]: raise ValueError("Execution source lineage differs")
    if values["population"]["parents"].get("original") != c.POPULATION_HASH:
        raise ValueError("Execution uses a different population")
    if values["inputs"]["parents"].get("population") != expected["population"]:
        raise ValueError("Execution inputs belong to another population")
    validate_resources(values["resources"]); validate_storage(values["storage"])
    if Path(values["storage"]["root"]).resolve() != root: raise ValueError("Storage admission belongs to another root")
    acceptance_parents = {k:expected[k] for k in ("source","environment","population","inputs","qualification_proof","resources","storage")}
    acceptance = values["acceptance"]
    receipts = {name:a.read(root,f"control/receipts/{name}.json") for name in acceptance["receipts"]}
    validate_acceptance(acceptance,receipts,acceptance_parents)
    proof=values["qualification_proof"]
    proof_expected=dict(source=expected["source"],environment=expected["environment"],**acceptance["receipts"])
    c.validate(proof,"TECHNICAL_RECEIPT",proof_expected,technical=True)
    if proof.get("verified_before_process_ram_release") is not True or proof.get("required_checks")!=sorted(CHECKS):
        raise ValueError("Qualification did not seal full live prototype verification")
    for profile in list(values["resources"]["profiles"].values())+list(values["resources"]["helper_profiles"].values()):
        if not set(profile["measurement_receipts"]) <= set(acceptance["receipts"].values()):
            raise ValueError("Resource measurements are not covered by authenticated Hydra acceptance")
    if verify_source: source.verify(spec["project_dir"],values["source"])
    if verify_runtime:
        from . import environment
        environment.verify(values["environment"],source_hash=expected["source"])
        from . import resources
        if resources.site_inventory()!=values["resources"].get("site_inventory"):
            raise ValueError("Typed scheduler capacity changed; storage/resource admission needs review")
    return spec,values


def parents(spec, values, task, bank_manifests):
    if set(bank_manifests) != set(r.required_banks(task)): raise ValueError("Fit parent bank inventory differs")
    return dict(spec=spec["content_hash"],source=values["source"]["content_hash"],
        inputs=values["inputs"]["content_hash"],**{"bank_"+k:v["content_hash"] for k,v in bank_manifests.items()})


def check_fit_entry(fit_root, task, job_id, actual_parents):
    """Repeated by training and publication; a shell environment alone cannot admit a fit."""
    r.cell(task)
    fit_root = Path(fit_root).resolve(); root = fit_root.parent.parent
    if fit_root != root/"fits"/task: raise ValueError("Fit escaped execution root")
    spec,values = load(root,verify_runtime=True)
    if type(job_id) is not int or job_id <= 0 or os.environ.get("SLURM_JOB_ID") != str(job_id):
        raise PermissionError("Scientific worker lacks its exact allocated Slurm ID")
    from . import submission
    accepted = submission.accepted_attempt(root,task,job_id)
    profile_name = values["resources"]["task_profiles"][task]
    profile = values["resources"]["profiles"][profile_name]
    if (accepted["spec_hash"] != spec["content_hash"] or accepted["profile"] != profile_name
            or os.environ.get("SLURM_JOB_PARTITION") != profile["partition"]
            or int(os.environ.get("SLURM_CPUS_PER_TASK","0")) != profile["cpus"]):
        raise PermissionError("Allocated task/source/profile differs from accepted journal")
    receipt = c.validate(a.read(root,f"attempts/{task}/{accepted['attempt']:04d}/startup.json"),"TECHNICAL_RECEIPT",technical=True)
    if (receipt.get("source_hash") != values["source"]["content_hash"] or receipt.get("task") != task
            or receipt.get("slurm_job_id") != job_id or receipt.get("actual_parents") != actual_parents
            or receipt.get("reset_weights_optimizer_rng") is not True or receipt.get("passed") is not True):
        raise PermissionError("Actual-parent miniature/reset receipt is missing or stale")
    if actual_parents.get("spec") != spec["content_hash"] or actual_parents.get("inputs") != values["inputs"]["content_hash"]:
        raise ValueError("Fit source-bound parents differ")
    return spec,values,accepted
