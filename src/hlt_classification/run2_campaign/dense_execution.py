"""Requalify completed miniature fits using an authenticated dense CPU benchmark.

This is an execution bridge, not a new scientific recipe. Old failed jobs remain
failed; a new, separately journalled GPU replay must complete before full release.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from ..data.cache_contracts import load_npz_arrays
from . import contracts as c, data, ema, oscar, prepared_reuse, training
from . import preparation_probe as probe, preparation_probe_oscar as site


def policy():
    return c.record("DENSE_POLICY",{},workers=8,prepare_cpus=12,prepare_memory_mib=64000,
                    prepare_hours=24,replay_hours=1,replay_memory_mib=64000,
                    qualification="completed_miniature_plus_dense_cpu_plus_fresh_gpu_replay",
                    scientific_recipe="unchanged",full_fits="fresh_initialization")


def check_estimate(value):
    numbers=[value["projected_prepare_seconds"],value["projected_scheduled_seconds"],
             *value["predicted_view_bytes"].values()]
    if (value["workers"]!=8 or value["ordinary_rows"]!=sum(sum(q) for q in c.QUOTAS.values())
            or value["batching_representative"] is not True or value["fits_24h"] is not True
            or value["qualification_granted"] is not False
            or set(value["predicted_view_bytes"])!=set(c.LAYOUTS)
            or not all(math.isfinite(x) and x>0 for x in numbers)
            or value["projected_scheduled_seconds"]!=1.3*value["projected_prepare_seconds"]+1200.
            or value["projected_scheduled_seconds"]>24*3600):
        raise ValueError("Dense eight-worker preparation evidence is not resource-qualified")


def _checkout(source):
    project=Path(source["project"])
    git=["git","-C",str(project)]
    if (project.resolve()!=project or oscar._run(git+["rev-parse","HEAD"])!=source["commit"]
            or oscar._run(git+["rev-parse","HEAD^{tree}"])!=source["tree"]
            or oscar._run(git+["status","--porcelain","--untracked-files=all"])
            or c.sha256_file(project/oscar.WORKER)!=source["worker_sha256"]):
        raise ValueError("Qualification source checkout changed")
    oscar._run(git+["merge-base","--is-ancestor",source["commit"],"origin/main"])
    return project


def scientific_source(project):
    result=prepared_reuse.producers(project)
    names=("run2_campaign/training.py","run2_campaign/ema.py","run2_campaign/reporting.py",
           "run2_campaign/sampling.py","models/scouting_particle_transformer.py","data/schema.py")
    # The loader was repaired before the completed EMA miniature. Include it in
    # full here; the older prepared-cache proof deliberately excludes only load.
    names+=("run2_campaign/data.py",)
    for name in names:
        relative="src/hlt_classification/"+name
        result[relative]=c.sha256_file(Path(project)/relative)
    result["sbatch/run2_campaign_environment.sh"]=c.sha256_file(Path(project)/"sbatch/run2_campaign_environment.sh")
    path=Path(project)/"src/hlt_classification/run2_campaign/oscar.py"
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="gpu_device")
    result["oscar.py:gpu_device"]=c.canonical_sha256(ast.dump(function))
    return result


def _reference(path,kind):
    path=Path(path)
    if not path.is_absolute() or path.resolve()!=path:
        raise ValueError("Expected a canonical absolute evidence path")
    obj=c.read(path,kind)
    return dict(path=str(path),file=c.ref(path),content_hash=obj["content_hash"])


def _miniature(env):
    root,cache=oscar.locations(probe.PARENT_COMMIT,"mini","r1")
    spec=c.read(root/"campaign_spec.json","SPEC")
    if (spec["source"]["commit"]!=probe.PARENT_COMMIT or spec["root"]!=str(root)
            or spec["cache"]!=str(cache) or spec["environment"]!=env or spec["recipe"]!=c.recipe("mini")
            or spec.get("ema")!=ema.policy() or spec["parents"]["membership"]!=c.MEMBERSHIP
            or spec["foundation"]!=str(oscar.FOUNDATION)):
        raise ValueError("Unexpected completed miniature recipe/runtime")
    old=_checkout(spec["source"])
    inventory=scientific_source(old)
    if inventory!=scientific_source(oscar.PROJECT):
        raise ValueError("Scientific implementation changed since the completed miniature")
    if "prepared_reuse" in spec:
        prepared_reuse.validate(spec)
    population=oscar._population(spec)
    fits={}
    for stage in c.STAGES:
        training.completed(spec,population,stage,fits)
    parents=training._parents(spec,population,fits)
    results=c.read(root/"results.json","RESULTS",parents)
    averaged=c.read(root/"results_ema.json","EMA_RESULTS",parents)
    restart=c.read(root/"restart_probe.json","RESTART",dict(spec=spec["content_hash"],population=population["content_hash"]))
    epoch=c.read(root/"M0HLT/epoch_01.json","EPOCH")
    training._checkpoint(root/"M0HLT",epoch)
    if (restart["epoch"]!=epoch["content_hash"] or restart["independent_process"] is not True
            or averaged["policy"]!=ema.policy()):
        raise ValueError("Completed miniature restart/EMA evidence differs")
    ledger=c.read(root/"submit_1/ledger.json","LEDGER",dict(spec=spec["content_hash"]))
    if (set(ledger["jobs"])!={"prepare","miniature"} or restart["job"]!=ledger["jobs"]["miniature"]
            or restart["attempt"]!=1):
        raise ValueError("Incomplete original miniature scheduler binding")
    for task,job in ledger["jobs"].items():
        oscar._accepted(spec,task,1,job)
        oscar._terminal(job,task,success=task=="prepare")
    parent=c.record("PREP_PROBE_PARENT",dict(spec=spec["content_hash"],population=population["content_hash"],
                    results=results["content_hash"],ema_results=averaged["content_hash"],restart=restart["content_hash"]),
                    root=str(root),raw=spec["raw"],foundation=spec["foundation"],source=spec["source"],jobs=ledger["jobs"],
                    fixed_seconds=max(600.,population["seconds"]-sum(sh["builder_seconds"] for sh in population["shards"])/4))
    return spec,population,fits,parent,inventory


def basis(report_path,env):
    """Authenticate immutable inputs and production payloads; read no ROOT particles."""
    mini,population,fits,parent,inventory=_miniature(env)
    ref=_reference(report_path,"PREP_PROBE_REPORT")
    root=Path(report_path).parent
    spec=c.read(root/"probe_spec.json","PREP_PROBE_SPEC")
    expected_root,expected_cache=site.locations(spec["source"]["commit"],spec["run"])
    owner=_checkout(spec["source"])
    if scientific_source(owner)!=inventory:
        raise ValueError("Dense benchmark scientific implementation differs")
    for relative in ("src/hlt_classification/run2_campaign/preparation_probe.py",
                     "src/hlt_classification/run2_campaign/preparation_probe_oscar.py",site.WORKER):
        if c.sha256_file(owner/relative)!=c.sha256_file(oscar.PROJECT/relative):
            raise ValueError("Dense benchmark implementation changed")
    if (root!=expected_root or spec["root"]!=str(root) or spec["cache"]!=str(expected_cache)
            or spec["environment"]!=env or spec["parent_miniature"]!=parent
            or spec["parents"]!=dict(membership=c.MEMBERSHIP,parent=parent["content_hash"])
            or spec["foundation"]!=mini["foundation"] or spec["raw"]!=mini["raw"]
            or spec["fixed_seconds"]!=parent["fixed_seconds"]
            or spec["policy"]!=dict(workers=8,windows_per_class=probe.WINDOWS_PER_CLASS,seed=12345,
                                    read_rows=data.READ_ROWS,build_rows=data.BUILD_ROWS,
                                    selection="source_and_class_stratified_dense_raw_windows")):
        raise ValueError("Dense preparation specification differs")
    for key in ("training_performed","inference_performed","final_test_accessed"):
        if spec[key] is not False:
            raise ValueError("Foreign dense preparation scope")
    report=c.read(report_path,"PREP_PROBE_REPORT",dict(spec=spec["content_hash"]))
    for key in ("training_performed","inference_performed","final_test_accessed"):
        if report[key] is not False:
            raise ValueError("Foreign dense preparation report scope")
    attempts=[]
    for path in root.glob("submit_*/job.json"):
        row=c.read(path,"PREP_PROBE_JOB")
        if row["job"]==report["job"]:
            attempts.append(row["attempt"])
    if len(attempts)!=1:
        raise ValueError("Missing or ambiguous dense benchmark job binding")
    site.accepted(spec,attempts[0],report["job"])
    oscar._terminal(report["job"],site.TASK,success=True)
    manifest=data.foundation(spec["foundation"])
    sources=report["sources"]
    if [s["source"] for s in sources]!=[r["sha256"] for r in manifest["files"]]:
        raise ValueError("Dense benchmark source coverage differs")
    selections={}
    for source,raw in zip(sources,manifest["files"],strict=True):
        plan=probe.describe(probe.window_plan(data.membership_arrays(spec["foundation"],raw),raw["sha256"]))
        selections[raw["sha256"]]=plan
        saved=c.read(root/"sources"/(raw["sha256"]+".json"),"PREP_PROBE_SOURCE",dict(spec=spec["content_hash"]))
        if (saved!=source or {k:source[k] for k in plan}!=plan
                or source["raw_path"]!=raw["path"] or source["raw_bytes"]!=raw["bytes"]):
            raise ValueError("Dense benchmark source/selection differs")
        for shard in source["shards"]:
            data.verify_shard(spec,shard)
    if (selections!=spec["selections"] or sum(sum(s["sample_counts"]) for s in sources)!=spec["planned_sample_rows"]
            or report["estimate"]!=probe.estimate(sources,fixed_seconds=spec["fixed_seconds"],workers=8)):
        raise ValueError("Dense preparation estimate/selection changed")
    check_estimate(report["estimate"])
    proof=c.record("DENSE_BASIS",dict(membership=c.MEMBERSHIP,miniature=parent["content_hash"],report=report["content_hash"]),
                   miniature=parent,report=ref,probe_spec=_reference(root/"probe_spec.json","PREP_PROBE_SPEC"),
                   scientific_source=inventory,policy=policy())
    return proof,mini,population,fits,report


def specification(commit,mode,run,*,preparation_report=None,recovery_root=None):
    if (mode not in ("recover","full") or mode=="recover" and (preparation_report is None or recovery_root is not None)
            or mode=="full" and (recovery_root is None or preparation_report is not None)):
        raise ValueError("Recover needs preparation-report; full needs recovery-root")
    src,env=oscar.source(commit),oscar.environment()
    root,cache=oscar.locations(commit,mode,run)
    q=None
    if mode=="recover":
        proof,mini,_,_,_=basis(preparation_report,env)
    else:
        expected,_=oscar.locations(commit,"recover",run)
        if Path(recovery_root)!=expected:
            raise ValueError("Use the matching committed recovery root")
        recovery=c.read(expected/"campaign_spec.json","SPEC")
        q=qualification(recovery)
        proof,mini,_,_,_=basis(recovery["recovery_basis"]["report"]["path"],env)
    parents=dict(membership=c.MEMBERSHIP,basis=proof["content_hash"])
    if q is not None:
        parents["qualification"]=q["content_hash"]
    return c.record("SPEC",parents,run=run,root=str(root),cache=str(cache),foundation=mini["foundation"],raw=mini["raw"],
                    source=src,environment=env,recipe=c.recipe("mini" if mode=="recover" else "full"),ema=ema.policy(),
                    dependencies=oscar.dependencies(mode),resource_proof=q,dense_policy=policy(),execution_phase=mode,
                    recovery_basis=proof,recovery_root=None if mode=="recover" else str(recovery_root),
                    evaluation_scope="development_validation",final_test_accessed=False,event_independence_verified=False)


def validate_spec(spec):
    mode=oscar.execution_mode(spec)
    expected=specification(spec["source"]["commit"],mode,spec["run"],
                           preparation_report=spec["recovery_basis"]["report"]["path"] if mode=="recover" else None,
                           recovery_root=spec["recovery_root"])
    if expected!=spec:
        raise ValueError("Dense execution registration changed")


def _bindings(fits):
    return {stage:{readout:dict(epoch=r["epoch"],checkpoint=r["checkpoint"],predictions=r["predictions"],
                               validation=r["validation"],exact=True)
                   for readout,r in (("raw",fit),("ema",fit["ema"]))} for stage,fit in fits.items()}


def replay(spec,population,stage,fit,device):
    """Replay both immutable native readouts, preserving Weaver parameter flags."""
    from ..run3_pilot.model import PilotFit
    folder=Path(spec["root"])/stage
    val=data.load(spec,population,stage,"validation")
    for readout,row in (("raw",fit),("ema",fit["ema"])):
        suffix="" if readout=="raw" else "_ema"
        payload=c.load_state(folder,row["checkpoint"],"selected"+suffix+".pt")
        epoch=c.read(folder/f"epoch_{row['epoch']:02d}.json","EPOCH")
        if (payload["stage"]!=stage or payload["epoch"]!=row["epoch"]
                or payload["parents"]!={"epoch":epoch["content_hash"]}
                or readout=="ema" and (payload["policy"]!=ema.policy() or payload["updates"]!=row["updates"])):
            raise ValueError("Native replay checkpoint binding differs")
        native=PilotFit(stage).native.to(device)
        native.load_state_dict(payload["state"])
        training._trim(native,payload["trim"])
        saved=load_npz_arrays(c.verified(folder,row["predictions"],"validation"+suffix+".npz"))
        predicted=training.predict(native,val,device,spec["recipe"]["batch"])
        if (saved.keys()!=predicted.keys() or any(not np.array_equal(saved[k],predicted[k]) for k in saved)
                or training.reporting.metrics(val.labels,predicted["logits"])!=row["validation"]):
            raise ValueError("Fresh native "+readout+" validation replay differs: "+stage)
        del native,predicted,saved
    return _bindings({stage:fit})[stage]


def restart_replay(spec,population,device):
    import torch
    from ..run3_pilot.model import PilotFit
    folder=Path(spec["root"])/"M0HLT"
    row=c.read(folder/"epoch_01.json","EPOCH")
    state=training._checkpoint(folder,row)
    net=PilotFit("M0HLT").to(device)
    net.load_state_dict(state["net"])
    training._trim(net,state["trim"])
    recipe=spec["recipe"]
    optimizer=torch.optim.AdamW(net.parameters(),lr=recipe["peak_lr"],betas=tuple(recipe["betas"]),
                                eps=recipe["eps"],weight_decay=recipe["weight_decay"])
    optimizer.load_state_dict(state["optimizer"])
    average=ema.Average(net.native)
    average.restore(state["ema"],ema.updates(recipe,1))
    val=data.load(spec,population,"M0HLT","validation")
    for native,expected in ((net.native,row["validation"]),(average.model,row["ema"]["validation"])):
        predicted=training.predict(native,val,device,recipe["batch"])
        if training.reporting.metrics(val.labels,predicted["logits"])!=expected:
            raise ValueError("Independent restart RAW/EMA replay differs")
    return dict(epoch=row["content_hash"],optimizer_restored=True,ema_updates=average.updates,
                raw_exact=True,ema_exact=True,optimizer_updates=0)


def requalify(spec,device,job,attempt):
    import torch
    proof,mini,population,fits,report=basis(spec["recovery_basis"]["report"]["path"],spec["environment"])
    if proof!=spec["recovery_basis"]:
        raise ValueError("Dense basis changed")
    results={}
    for stage in c.STAGES:
        results[stage]=replay(mini,population,stage,fits[stage],device)
        print("DENSE QUALIFICATION native RAW/EMA replay exact: "+stage,flush=True)
    restart=restart_replay(mini,population,device)
    resources=oscar.measurements(mini,population,fits,torch.cuda.get_device_properties(0).total_memory,preparation=report)
    q=c.publish(Path(spec["root"])/"qualification.json","DENSE_QUALIFICATION",
                dict(spec=spec["content_hash"],basis=proof["content_hash"]),job=job,attempt=attempt,
                gpu=torch.cuda.get_device_name(),resources=resources,replays=results,restart=restart,
                optimizer_updates=0,final_test_accessed=False)
    print("OSCAR DENSE QUALIFICATION PASSED",resources,flush=True)
    return q


def qualification(spec):
    if oscar.execution_mode(spec)!="recover":
        raise ValueError("Expected a dense recovery qualification")
    validate_spec(spec)
    proof,mini,population,fits,report=basis(spec["recovery_basis"]["report"]["path"],spec["environment"])
    q=c.read(Path(spec["root"])/"qualification.json","DENSE_QUALIFICATION",
             dict(spec=spec["content_hash"],basis=proof["content_hash"]))
    row=c.read(Path(mini["root"])/"M0HLT/epoch_01.json","EPOCH")
    expected_restart=dict(epoch=row["content_hash"],optimizer_restored=True,ema_updates=ema.updates(mini["recipe"],1),
                          raw_exact=True,ema_exact=True,optimizer_updates=0)
    if (q["replays"]!=_bindings(fits) or q["restart"]!=expected_restart or "L40S" not in q["gpu"].upper()
            or q["optimizer_updates"]!=0 or q["final_test_accessed"] is not False
            or q["resources"]!=oscar.measurements(mini,population,fits,q["resources"]["capacity"],preparation=report)):
        raise ValueError("Dense GPU qualification/replay evidence changed")
    oscar._accepted(spec,"requalify",q["attempt"],q["job"])
    oscar._terminal(q["job"],"requalify",success=True)
    return q
