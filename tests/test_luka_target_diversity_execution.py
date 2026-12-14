from types import SimpleNamespace
from pathlib import Path
import sys
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import contracts as c,registry as r,submission as s,execution,resources


@pytest.mark.parametrize("name",["release","report"])
def test_cpu_helper_measurement_uses_fresh_process_without_parent_working_payloads(tmp_path,name):
    from hlt_classification.luka_target_diversity_600k_hydra import ram_store
    root=ram_store.register(tmp_path/"parent_working")
    try:
        ram_store.put(root/"large_owned_payload",b"parent-only-payload"*10000)
        assert ram_store.statistics()["current_unique_payload_bytes"]>0
        value=resources.measure_helper(tmp_path,project=Path(__file__).resolve().parents[1],
            python_executable=sys.executable,name=name)
        assert value["fresh_process"] and value["result_rows"]==122
        assert value["process_ram_payloads"]["current_unique_payload_bytes"]==0
        assert value["fresh_process_total_seconds"]>=value["seconds"]>=0
        assert not (tmp_path/"attempts").exists()
    finally: ram_store.release(root)


def test_helper_bounds_cover_full_epoch_inventory_and_adapt_request_without_reducing_work():
    measured=dict(fresh_process_total_seconds=30.,scheduler_test_only_seconds=5.)
    report=resources.helper_time_bound("report",measured)
    assert report["equivalence_multiplier"]==pytest.approx(4*(122/73)*10*2)
    assert report["time_seconds"]>=report["conservative_seconds"]>1200
    release=resources.helper_time_bound("release",measured)
    assert release["time_seconds"]>=release["conservative_seconds"]==1420
    with pytest.raises(ValueError): resources.helper_time_bound("report",dict(measured,fresh_process_total_seconds=float("inf")))


def test_helper_requested_authentication_cannot_succeed_with_missing_controls(tmp_path):
    import subprocess
    with pytest.raises(subprocess.CalledProcessError):
        resources.measure_helper(tmp_path,project=Path(__file__).resolve().parents[1],
            python_executable=sys.executable,name="report",control_root=tmp_path/"missing")


def fixture(tmp_path):
    spec=c.artifact("SPEC",project_dir=str(tmp_path),root=str(tmp_path),python_executable="/qualified/python",library_directory="/qualified/lib")
    profile=dict(partition="gpus",account="default",qos="normal",cpus=8,memory_mib=128000,time_seconds=172800,
        gpu_type="geforce_gtx_1080_ti",gpu_count=4)
    cpu=dict(partition="batch",account="default",qos="normal",cpus=1,memory_mib=4000,time_seconds=600)
    resource=c.artifact("RESOURCES",profiles=dict(gpu=profile),task_profiles={t:"gpu" for t in r.fits()},helper_profiles=dict(release=cpu,report=cpu))
    return spec,resource,s.command_plan(spec,resource)


def test_release_exact_dag_claim_idempotence_and_afterany(tmp_path):
    spec,res,plan=fixture(tmp_path); calls=[]
    def runner(argv):
        calls.append(argv); return SimpleNamespace(returncode=0,stdout=str(1000+len(calls))+"\n",stderr="")
    accepted=s.release(tmp_path,spec=spec,resources=res,plan=plan,authorization=c.AUTH,runner=runner)
    assert len(calls)==123 and len(accepted)==123
    for task,parents in r.dependencies().items():
        intent,value=s.latest(tmp_path,task)
        assert intent["dependency_job_ids"]==[accepted[p]["job_id"] for p in parents]
        assert value==s.accepted_attempt(tmp_path,task,value["job_id"])
        if parents: assert "--dependency=afterok:"+":".join(str(accepted[p]["job_id"]) for p in parents) in intent["argv"]
        assert "--kill-on-invalid-dep=yes" in intent["argv"]
    intent,_=s.latest(tmp_path,"report")
    assert len(intent["dependency_job_ids"])==122 and any(x.startswith("--dependency=afterany:") for x in intent["argv"])
    assert s.release(tmp_path,spec=spec,resources=res,plan=plan,authorization=c.AUTH,runner=runner)==accepted
    assert len(calls)==123


def test_ambiguous_submission_keeps_exclusive_claim_until_exact_reconciliation(tmp_path):
    spec,res,plan=fixture(tmp_path)
    def ambiguous(argv): return SimpleNamespace(returncode=0,stdout="warning: queued job 42\n",stderr="")
    kwargs=dict(spec=spec,resources=res,plan=plan,authorization=c.AUTH,runner=ambiguous)
    with pytest.raises(RuntimeError): s.submit(tmp_path,"B00_s10",**kwargs)
    with pytest.raises(RuntimeError): s.submit(tmp_path,"B00_s10",**kwargs)
    intent,_=s.latest(tmp_path,"B00_s10")
    with pytest.raises(RuntimeError): s.reconcile(tmp_path,"B00_s10",0,[])
    with pytest.raises(RuntimeError): s.reconcile(tmp_path,"B00_s10",0,[dict(job_id=42,comment=intent["comment"])]*2)
    with pytest.raises(ValueError): s.reconcile(tmp_path,"B00_s10",0,[dict(job_id=42,comment=intent["comment"],workdir="wrong")])
    value=s.reconcile(tmp_path,"B00_s10",0,[dict(job_id=42,comment=intent["comment"],workdir=str(tmp_path))])
    assert value["job_id"]==42
    assert s.submit(tmp_path,"B00_s10",**kwargs)==value
    assert len(list((tmp_path/"attempts/B00_s10").iterdir()))==1


def test_resource_admission_requires_measurement_and_real_quota(tmp_path):
    spec,res,plan=fixture(tmp_path)
    with pytest.raises((ValueError,KeyError)): execution.validate_resources(res)
    storage=c.artifact("STORAGE",root=str(tmp_path),shared_persistent=True,quota_verified=False,
        writable_probe_verified=True,quota_evidence="not known",inventory=dict(banks=10),
        free_bytes=100,quota_available_bytes=100,estimated_peak_bytes=10)
    with pytest.raises(ValueError): execution.validate_storage(storage)
    seconds=resources.conservative_seconds(update128=1,update64=.5,validation=3,ema_bn=2,epoch_diagnostics=1,one_time=10)
    assert seconds==10+2*(20*(4687+.5+3)+18*(2+3)+6)+900
    with pytest.raises(PermissionError): s.submit(tmp_path,"B00_s10",spec=spec,resources=res,plan=plan,authorization="")


def test_complete_metadata_admission_binds_every_control_and_rejects_drift(tmp_path):
    """Contract fixture only: no source/runtime verification or scheduler calls."""
    from hlt_classification.luka_target_diversity_600k_hydra import artifacts as a
    src=c.artifact("SOURCE",commit="0"*40,files={},committed_exactly=True,remote_containment=["fixture_only"],uncommitted_consumed_files=[])
    env=c.artifact("ENVIRONMENT",parents=dict(source=src["content_hash"]),python=dict(executable="/fixture/python"),library_directory="/fixture/lib")
    pop=c.artifact("POPULATION_BINDING",parents=dict(source=src["content_hash"],original=c.POPULATION_HASH,parent=c.PARENT_POPULATION_HASH),counts=c.COUNTS)
    inp=c.artifact("INPUTS",parents=dict(source=src["content_hash"],population=pop["content_hash"]))
    ws=c.artifact("TECHNICAL_SPEC",technical=True,parents=dict(source=src["content_hash"],population=pop["content_hash"]),
        working_root=str(tmp_path/"working"),policy="node_local_rebuildable_inputs_and_technical_qualification/v1",backend="process_owned_ram/v1")
    rec=c.artifact("TECHNICAL_RECEIPT",technical=True,source_hash=src["content_hash"],environment_hash=env["content_hash"],
        cluster="hydra",real_original_roles=True,production_worker=True,final_test_reader=False,
        slurm_job_id=123,hostname="fixture_only",gpu_identity=dict(name="fixture_only"),passed_checks=sorted(execution.CHECKS))
    proof=c.artifact("TECHNICAL_RECEIPT",technical=True,parents=dict(source=src["content_hash"],environment=env["content_hash"],fixture=rec["content_hash"]),
        verified_before_process_ram_release=True,required_checks=sorted(execution.CHECKS))
    profile=dict(partition="gpus",account="default",qos="normal",gpu_count=4,gpu_type="geforce_gtx_1080_ti",precision="FP32_TF32_off",batch=128,
        full_support=True,qualified=True,cpus=8,memory_mib=128000,time_seconds=172800,gpu_memory_bytes=11*1024**3,
        gpu_identity=dict(gpu_count=4,memory_bytes=11*1024**3),
        peak_gpu_bytes=10,peak_host_bytes=10,conservative_seconds=10,measurement_receipts=[rec["content_hash"]],
        execution_profile=c.execution_profile(),per_gpu_peak_bytes=[10]*4)
    helper=dict(partition="gpus",account="default",qos="normal",cpus=1,memory_mib=4096,time_seconds=1200,
        qualified=True,measurement_receipts=[rec["content_hash"]],peak_host_bytes=10,conservative_seconds=10)
    site=dict(nodes=[dict(node='fixture_node',typed_gpus=8,memory_mib='524288')])
    profile['host_memory_placement']=resources.placement_for_memory(site,profile['memory_mib'])
    res=c.artifact("RESOURCES",profiles=dict(gpu=profile),task_profiles={t:"gpu" for t in r.fits()},helper_profiles=dict(release=helper,report=helper),
        site_inventory=site,host_ram_policy=resources.HOST_RAM_POLICY)
    storage=c.artifact("STORAGE",root=str(tmp_path.resolve()),working_root=ws["working_root"],target_policy="reconstructable",
        shared_persistent=True,quota_verified=True,writable_probe_verified=True,quota_evidence="fixture_only",inventory=dict(outputs=1024),
        free_bytes=20*1024**3,quota_available_bytes=20*1024**3,estimated_peak_bytes=1024,headroom_bytes=1024**3)
    values=dict(source=src,environment=env,population=pop,inputs=inp,workspace=ws,qualification_proof=proof,resources=res,storage=storage)
    acceptance=c.artifact("ACCEPTANCE",parents={k:values[k]["content_hash"] for k in ("source","environment","population","inputs","qualification_proof","resources","storage")},
        admitted=True,checks={check:"fixture" for check in execution.CHECKS},receipts=dict(fixture=rec["content_hash"]))
    values["acceptance"]=acceptance
    for name,value in values.items(): a.publish(tmp_path,"control/"+name+".json",value)
    a.publish(tmp_path,"control/receipts/fixture.json",rec)
    spec=c.artifact("SPEC",parents=dict({name:v["content_hash"] for name,v in values.items()},registry=r.registry()["content_hash"],recipe=c.recipe()["content_hash"]),
        fits=list(r.fits()),registry=r.design(),root=str(tmp_path.resolve()),project_dir=str(tmp_path.resolve()),scope_fits=122,
        authorization_required=c.AUTH,final_test_reader=False,python_executable=env["python"]["executable"],library_directory=env["library_directory"],
        working_root=ws["working_root"],target_policy="reconstructable")
    a.publish(tmp_path,"spec.json",spec)
    loaded,_=execution.load(tmp_path,verify_source=False,verify_runtime=False)
    assert loaded==spec
    path=tmp_path/"control/inputs.json"
    with path.open("r+b") as handle: handle.seek(-3,2); handle.write(b"X")
    with pytest.raises((ValueError,RuntimeError)): execution.load(tmp_path,verify_source=False)
