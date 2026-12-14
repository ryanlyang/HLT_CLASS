"""Measure complete production operations; estimates cannot masquerade as measurements."""
import os
from pathlib import Path
import shutil
import time
import re
import subprocess
import threading
import json
import math

from . import contracts as c,registry as r,ram_store

QUALIFICATION_MEMORY_MIB=196608 # 192 GiB; the earlier 125-GiB request was insufficient.
HOST_RAM_POLICY=dict(contract="TD600K_HOST_RAM_REQUEST/v1",minimum_mib=128000,
    above_minimum_rounding_mib=16384,maximum_measured_fraction=[85,100],
    basis="measured_role_peak_plus_authenticated_full_input_bank_and_state_bounds")


def host_request_mib(peak_bytes):
    if type(peak_bytes) is not int or peak_bytes<0:raise ValueError("Invalid measured host memory bound")
    required=(peak_bytes*100+85*1024**2-1)//(85*1024**2)
    if required<=HOST_RAM_POLICY["minimum_mib"]:return HOST_RAM_POLICY["minimum_mib"]
    quantum=HOST_RAM_POLICY["above_minimum_rounding_mib"]
    return ((required+quantum-1)//quantum)*quantum


def allocated_host_memory_mib(fields,*,environ=None):
    environ=os.environ if environ is None else environ
    if fields.get("NumNodes")!="1":raise PermissionError("Qualified host-memory budget requires exactly one node")
    value=environ.get("SLURM_MEM_PER_NODE")
    if value is None:
        per_cpu=environ.get("SLURM_MEM_PER_CPU","");cpus=environ.get("SLURM_CPUS_PER_TASK","")
        if not per_cpu.isdigit() or not cpus.isdigit():raise PermissionError("Explicit allocated host memory is missing")
        value=str(int(per_cpu)*int(cpus))
    if not value.isdigit() or int(value)<=0:raise PermissionError("Explicit positive allocated host memory is required")
    tres=dict(item.split("=",1) for item in fields.get("ReqTRES","").split(",") if "=" in item)
    match=re.fullmatch(r"([1-9][0-9]*)([MGT])",tres.get("mem",""))
    if not match:raise PermissionError("Scheduler host-memory request is missing or unsupported")
    requested=int(match.group(1))*dict(M=1,G=1024,T=1024**2)[match.group(2)]
    if requested!=int(value):raise PermissionError("Scheduler and environment host-memory budgets differ")
    return requested


def require_qualification_memory(site):
    value=site.get("allocated_memory_mib")
    if type(value) is not int or value<QUALIFICATION_MEMORY_MIB:
        raise PermissionError("Qualification requires at least 196608 MiB (192 GiB) host RAM")


def placement_for_memory(site,memory_mib):
    if type(memory_mib) is not int or memory_mib<=0:raise ValueError("Invalid placement memory request")
    nodes=[]
    for item in site.get("nodes",[]):
        memory=str(item.get("memory_mib",""));cards=item.get("typed_gpus")
        if not memory.isdigit() or type(cards) is not int:continue
        slots=min(cards//4,int(memory)//memory_mib)
        if slots>0:nodes.append(dict(node=item["node"],memory_mib=int(memory),maximum_simultaneous_fits=slots))
    if not nodes:raise ValueError(f"No inventoried four-GTX1080Ti node can satisfy {memory_mib} MiB host RAM")
    return dict(request_mib=memory_mib,nodes=sorted(nodes,key=lambda item:item["node"]),
        maximum_simultaneous_fits=sum(item["maximum_simultaneous_fits"] for item in nodes))


def host_peak_bytes():
    if os.name != "posix": return None
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def resident_bytes():
    if os.name!="posix": return None
    return int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")


def synchronize(device):
    import torch
    if torch.device(device).type == "cuda":
        for index in range(torch.cuda.device_count()): torch.cuda.synchronize(index)


def measure(operation,*,device):
    import torch
    gpu = torch.device(device).type == "cuda"
    synchronize(device)
    if gpu:
        for index in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(index)
    observed=[resident_bytes()]; stop=threading.Event()
    def sample():
        while not stop.wait(.02): observed.append(resident_bytes())
    monitor=threading.Thread(target=sample,daemon=True); monitor.start()
    begun = time.perf_counter()
    try:
        output = operation()
        synchronize(device)
    finally:
        observed.append(resident_bytes()); stop.set(); monitor.join()
    elapsed = time.perf_counter()-begun
    values=[value for value in observed if value is not None]
    per_gpu=[dict(index=index,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(index)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(index))) for index in range(torch.cuda.device_count())] if gpu else []
    return output,dict(seconds=elapsed,peak_host_bytes=max(values) if values else None,lifetime_host_peak_bytes=host_peak_bytes(),
        host_measurement="operation_RSS_sampled_20ms_including_endpoints; separate_lifetime_max; checked_state_bounds_added_at_admission",
        process_ram_payloads=ram_store.statistics(),
        per_gpu=per_gpu,
        peak_gpu_allocated_bytes=max(value["peak_allocated_bytes"] for value in per_gpu) if gpu else None,
        peak_gpu_reserved_bytes=max(value["peak_reserved_bytes"] for value in per_gpu) if gpu else None)


def conservative_seconds(*,update128,update64,validation,ema_bn,epoch_diagnostics,one_time):
    quantities = (update128,update64,validation,ema_bn,epoch_diagnostics,one_time)
    import math
    if any(not math.isfinite(v) or v < 0 for v in quantities): raise ValueError("Invalid measured duration")
    # 4687 full updates and one real 64-row tail per scientific epoch;
    # EMA starts at epoch 3, so 18 calibration and companion validation passes.
    return one_time+2*(20*(4687*update128+update64+validation)+18*(ema_bn+validation)+6*epoch_diagnostics)+900


def measure_helper(root,*,project,python_executable,name,technical=True,control_root=None):
    """Fresh CPU process: exclude the parent qualification's live RAM payloads."""
    if name not in ("release","report"): raise ValueError("Unknown CPU helper")
    code='''import json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"src"))
if hasattr(os,"sched_getaffinity"):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import torch
torch.set_num_threads(1)
from hlt_classification.luka_target_diversity_600k_hydra import resources,planning,reporting,artifacts,contracts,source,environment
authentication=None; authenticated_source_hash=None; authenticated_environment_hash=None
if sys.argv[5]:
    control=Path(sys.argv[5])
    src=contracts.validate(artifacts.read(control,"control/source.json"),"SOURCE")
    env=contracts.validate(artifacts.read(control,"control/environment.json"),"ENVIRONMENT")
    def authenticate():
        source.verify(sys.argv[1],src)
        environment.verify(env,source_hash=src["content_hash"])
    _,authentication=resources.measure(authenticate,device="cpu")
    authenticated_source_hash=src["content_hash"]; authenticated_environment_hash=env["content_hash"]
operation=planning.dry_run if sys.argv[3]=="release" else lambda:reporting.results(sys.argv[2],technical=sys.argv[4]=="true")
result,measurement=resources.measure(operation,device="cpu")
measurement.update(fresh_process=True,affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
    result_rows=len(result["nodes"] if sys.argv[3]=="release" else result["rows"]),result_contract=result["contract"],
    authentication=authentication,authenticated_source_hash=authenticated_source_hash,authenticated_environment_hash=authenticated_environment_hash)
if authentication is not None and authentication["peak_host_bytes"] is not None:
    measurement["peak_host_bytes"]=max(measurement["peak_host_bytes"],authentication["peak_host_bytes"])
print(json.dumps(measurement,sort_keys=True))
'''
    environment=dict(os.environ,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    begun=time.perf_counter()
    result=subprocess.run([python_executable,"-I","-B","-c",code,str(Path(project).resolve()),
        str(Path(root).resolve()),name,"true" if technical else "false",str(Path(control_root).resolve()) if control_root is not None else ""],
        env=environment,capture_output=True,text=True,check=True)
    measurement=json.loads(result.stdout)
    measurement["fresh_process_total_seconds"]=time.perf_counter()-begun
    if measurement["result_rows"]!=122 or measurement.get("fresh_process") is not True:
        raise ValueError("CPU helper did not measure the complete registered graph")
    return measurement


def helper_time_bound(name,measurement):
    if name not in ("release","report"): raise ValueError("Unknown helper profile")
    full=measurement["fresh_process_total_seconds"]; scheduler=measurement["scheduler_test_only_seconds"]
    if any(not math.isfinite(value) or value<0 for value in (full,scheduler)):
        raise ValueError("Invalid helper timing evidence")
    # Report now reads all epoch metadata: scale both row and epoch counts,
    # allow both readouts, then apply the independent 4x metadata margin.
    factor=4*(122/73)*(20/2)*2 if name=="report" else 4
    seconds=full*factor+(124*max(scheduler*2,1.) if name=="release" else 0)+60
    request=max(1200,math.ceil(seconds/60)*60)
    if request>172800: raise ValueError("Measured CPU helper exceeds the site execution ceiling")
    return dict(conservative_seconds=seconds,time_seconds=request,equivalence_multiplier=factor)


def measured_tree_bytes(root):
    root = Path(root).resolve()
    inventory = {}; seen=set()
    for path in root.rglob("*"):
        if path.is_symlink(): raise ValueError("Storage inventory refuses symbolic links")
        if path.is_file():
            stat=path.stat(); identity=(stat.st_dev,stat.st_ino)
            if stat.st_ino and identity in seen: continue
            if stat.st_ino: seen.add(identity)
            key = path.relative_to(root).parts[0]
            inventory[key] = inventory.get(key,0)+path.stat().st_size
    for key,value in ram_store.inventory(root).items(): inventory[key]=inventory.get(key,0)+value
    return inventory


def site_inventory(*,gpu_type="geforce_gtx_1080_ti",memory_mib=128000):
    if type(memory_mib) is not int or memory_mib<=0:raise ValueError("Invalid inventory host-memory request")
    result=subprocess.run(["sinfo","-N","-h","-p","gpus","-o","%N|%G|%m"],capture_output=True,text=True,check=True)
    nodes={}
    for line in result.stdout.splitlines():
        node,gres,memory=line.strip().split("|")
        match=re.search(r"(?:^|,)gpu:"+re.escape(gpu_type)+r":([0-9]+)(?:\(|,|$)",gres)
        if not match: continue
        count=int(match.group(1)); slots=min(count//4,int(memory)//memory_mib) if memory.isdigit() else 0
        value=dict(node=node,gres=gres,memory_mib=memory,typed_gpus=count,maximum_simultaneous_fits=slots)
        if node in nodes and nodes[node]!=value: raise ValueError("Inconsistent node-specific scheduler inventory")
        nodes[node]=value
    if not nodes or not sum(v["maximum_simultaneous_fits"] for v in nodes.values()): raise ValueError("No measured typed execution capacity")
    return dict(gpu_type=gpu_type,gpus_per_fit=4,per_fit_memory_mib=memory_mib,nodes=[nodes[k] for k in sorted(nodes)],
        maximum_simultaneous_fits=sum(v["maximum_simultaneous_fits"] for v in nodes.values()),
        evidence="fresh_sinfo_node_GRES_and_known_sufficient_memory",operational_cap_imposed=False)


def storage_estimate(population,*,checkpoint_bytes,prepared_bytes,tree_bytes,prediction_rows=150000):
    """Explicit components, including two rolling states and publication overlap."""
    if (set(checkpoint_bytes) != set(r.fits()) or any(type(v) is not int or v <= 0 for v in checkpoint_bytes.values())
            or type(prepared_bytes) is not int or prepared_bytes <= 0 or type(tree_bytes) is not int or tree_bytes <= 0):
        raise ValueError("Storage estimate needs measured full-support cache/state sizes")
    rows = population.manifest["counts"]["train"]
    if rows != c.COUNTS["train"]: raise ValueError("Storage estimate requires scientific population")
    inventory = dict(normalized_embeddings=rows*8064*4,offline_logits=rows*6*4,
        prepared_inputs=prepared_bytes,trees=tree_bytes,
        rolling_and_selected_states=sum(checkpoint_bytes.values())*4,
        prediction_arrays=(98*2+24)*prediction_rows*6*4,
        bank_witnesses=int(rows*8064*4*.02),
        metadata_and_logs=2*1024**3,publication_and_export_temporary=max(checkpoint_bytes.values())*2+rows*896*4)
    return dict(inventory=inventory,estimated_peak_bytes=sum(inventory.values()),
        estimate_scope="all122_retained_states_plus_two_rolling_generations_and_publication_overlap",
        measured_inputs=True,quota_verified=False)


def compact_storage_estimate(population,*,selected_bytes,restart_bytes,inventory,working_bytes,target_policy="reconstructable"):
    """Small durable recipes or an explicitly requested persistent-bank profile."""
    if target_policy not in ("reconstructable","persistent"): raise ValueError("Unrecognized target persistence policy")
    if (set(selected_bytes)!=set(r.fits()) or set(restart_bytes)!=set(r.fits())
            or any(type(v) is not int or v<=0 for values in (selected_bytes,restart_bytes) for v in values.values())
            or type(working_bytes) is not int or working_bytes<=0):
        raise ValueError("Compact storage requires measured serialized registered model sizes")
    if population.manifest["counts"]!=c.COUNTS: raise ValueError("Storage population differs")
    parallel=inventory["maximum_simultaneous_fits"]
    if type(parallel) is not int or parallel<=0: raise ValueError("Missing measured scheduler capacity bound")
    rows=c.COUNTS["train"]; coordinates=r.design()["bank_coordinates"]
    dense=rows*sum(coordinates.values())*4
    parts=dict(normalized_targets_uncompressed_upper_bound=dense if target_policy=="persistent" else 0,
        offline_logits=rows*6*4,bank_identity_label_arrays=len(coordinates)*rows*40,
        target_raw_and_normalized_witnesses=16*128*sum(coordinates.values())*8,
        bank_headers_moments_metadata_margin=32*1024**2,
        all_selected_states=sum(selected_bytes.values()),prediction_arrays=(98*2+24+2)*150000*6*4,
        active_restarts_including_third_publication_generation=3*parallel*max(restart_bytes.values()),
        population_source_reports_logs_and_journals_margin=512*1024**2)
    return dict(inventory=parts,estimated_peak_bytes=sum(parts.values()),working_estimated_peak_bytes=working_bytes,
        scheduler_capacity_bound=inventory,compression_savings_assumed=False,
        target_policy=target_policy,dense_target_bytes_in_working_memory=dense if target_policy=="reconstructable" else 0,
        completed_restarts_retired_after_verified_publication=True,
        estimate_scope="compact_persistent_outputs_and_active_three_generation_restart_peak",
        old_dataset_deletion=False,quota_verified=False)


def probe_storage(root):
    """Confined reversible write probe; filesystem free space is not a quota."""
    root = Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(prefix="td600k-storage-probe-",dir=root,delete=True) as handle:
        handle.write(b"TD600K storage probe\n"); handle.flush(); os.fsync(handle.fileno())
    usage = shutil.disk_usage(root)
    return dict(root=str(root),free_bytes=usage.free,filesystem_total_bytes=usage.total,
        writable_probe_verified=True,quota_verified=False,
        note="Free bytes do not establish the user's or group's allocated quota")


def preparation_inventory(population,scalar_audit):
    """Exact array-value counts before any physical cache is materialized."""
    physical=tree=rows=0
    for role,summary in scalar_audit.items():
        n=len(population.arrays(role)["labels"]); rows+=n
        h,o,_=summary["particles"]
        # Physical p4/charge/category/tracking/valid + native 17 features/p4.
        physical+=154*(3*h+2*o)+4*n*(32+8+8)
        # Leaves, all p4, children/parents/features/primary, four offset arrays,
        # and the complete uint8 relation and distance matrices.
        tree+=161*o-65*n+2*summary["offline_split_pairs"]
    inventory=dict(physical_native_array_values=physical,tree_array_values=tree,population_array_values=rows*56,
        metadata_headers_and_publication_margin=512*1024**2)
    return dict(inventory=inventory,preparation_bytes=sum(inventory.values()),
        normalized_banks_lower_bound=600000*8064*4,includes_checkpoints=False,includes_technical_caches=False,
        admission=False,method="scalar_exact_array_value_counts_plus_explicit_512MiB_margin/v1")
