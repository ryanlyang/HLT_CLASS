"""Uncapped six-stage worker, selected EMA teachers and dual readout validation."""
from decimal import Decimal
from contextlib import nullcontext
from pathlib import Path
import os
import re
import subprocess
import sys
import time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import (
    load_json,write_immutable_json,atomic_publish_bytes,deterministic_npz_bytes,with_content_hash)
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_new_fullstat_hydra import lineage
from hlt_classification.luka_fullstat_multiview.execution import allocation_minutes
from hlt_classification.luka_fullsim.preflight_v2 import PhaseLog,memory_snapshot
from . import contrastive
from . import contracts as c,campaign,population,banks,views,early_memory,startup,training,artifacts,reporting,execution



def allocation(spec,task):
    job=os.environ.get('SLURM_JOB_ID','');c.task_stage(task)
    if not re.fullmatch('[1-9][0-9]*',job):raise PermissionError('Registered Oscar job required')
    campaign.binding(spec,task,job)
    config=subprocess.run(['scontrol','show','config'],check=True,capture_output=True,text=True).stdout
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$',config):raise PermissionError('Wrong cluster')
    out=subprocess.run(['scontrol','show','job','-o',job],check=True,capture_output=True,text=True).stdout
    fields=dict(x.split('=',1) for x in out.split() if '=' in x)
    expected=dict(JobId=job,JobState='RUNNING',Account='default',QOS='norm-gpu',Partition='gpu',
        JobName='luka6ema_'+task,Comment=spec['content_hash']+':'+task,WorkDir=spec['project'])
    if any(fields.get(k)!=v for k,v in expected.items()):raise PermissionError('Scheduler identity differs')
    for key,want in [('NumCPUs',6),('NumNodes',1),('NumTasks',1),('CPUs/Task',6)]:
        if fields.get(key) not in (str(want),f'{want}-{want}'):raise PermissionError('Allocation differs: '+key)
    tres=dict(x.split('=',1) for x in fields.get('AllocTRES','').split(',') if '=' in x)
    mem=re.fullmatch(r'([0-9.]+)([KMGT]?)',tres.get('mem',''))
    if mem is None or Decimal(mem[1])*{'K':Decimal(1)/1024,'':1,'M':1,'G':1024,'T':1024**2}[mem[2]]!=spec['memory_mb']:
        raise PermissionError('Memory allocation differs')
    if allocation_minutes(fields.get('TimeLimit',''))!=spec['minutes'][task]:raise PermissionError('Walltime differs')
    if (os.environ.get('PYTHONNOUSERSITE')!='1' or Path(sys.prefix).resolve()!=Path(spec['environment_dir']).resolve()
            or campaign.runtime()!=spec['environment'] or campaign.backend()!=spec['backend']
            or os.environ.get('LD_LIBRARY_PATH','').split(os.pathsep)[0]!=str(Path(spec['environment_dir'])/'lib')):
        raise ValueError('Runtime/environment drift')
    if (not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_device_name(0)!=c.GPUS[spec['gpu']][1]):raise PermissionError('Expected one L40S')
    return job


def run(spec,task,*,device='cuda:0'):
    campaign.check(spec);job=allocation(spec,task);stage=c.task_stage(task);started=time.monotonic()
    root=Path(spec['root'])/('train_'+stage)
    if (root/'result.json').exists():raise FileExistsError('Already published '+stage)
    folder=root/'runs'/job;folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);phases=PhaseLog(folder,lambda:memory_snapshot(torch));device=torch.device(device)
    try:
        with phases.phase('authenticate_population_and_teachers'):
            campaign.storage(spec['root'],spec['storage']['declared_available_gib'],resume=True)
            if lineage.verify(spec['dataset'],spec['project'],c.PARENT_HASH)!=spec['foundation_producer']:
                raise ValueError('Foundation producer differs')
            loaded=population.load(spec['dataset'],spec['population_root'])
            p,_,_,_,arrays,sampler=loaded
            if p!=spec['population']:raise ValueError('Registered population differs')
            memo={};dependencies={t:artifacts.completed(spec,t,memo=memo) for t in c.TEACHERS[stage]}
            parents=artifacts.fit_parents(spec,stage,dependencies)
            write_immutable_json(folder/'fit_binding.json',c.artifact('FIT_BINDING',parents=parents,stage=stage,job_id=job))
        with phases.phase('early_memory_before_resident_inputs'):
            early_memory.run(spec,stage,loaded,device,folder)
        with phases.phase('resident_inputs'):
            caches,proof=views.load(spec,stage,loaded)
            tr,val,outside=(caches[k] for k in ('train','validation','outside_validation'))
            write_immutable_json(folder/'view_build.json',proof);del loaded
        with phases.phase('teacher_banks'):
            targets={t:banks.Bank(r['folder']/'bank',tr,t,r['refs'],r['spec']) for t,r in dependencies.items()}
            matching=contrastive.Sampler(targets['OFFLINE'].keys(),tr.identities,tr.labels,device=device) if stage=='DE000' else None
            training.join(tr,val,targets,sampler,stage)
            resume=artifacts.restore(spec,stage,parents,sampler);before=len(resume['history']) if resume else 0
        with phases.phase('integrated_acceptance'):
            proof=startup.run(spec,stage,tr,val,targets,sampler,matching,device,folder,started,
                              remaining_checks=c.CHECKS-before,outside=outside,**execution.model_options(spec,stage))
            proof=with_content_hash(dict(proof,early_memory=file_ref(folder/'early_memory.json'),
                committed_checks_before=before,training_batch_size=c.BATCH,evaluation_batch_size=c.EVAL_BATCH))
            write_immutable_json(folder/'startup.json',proof)
        with phases.phase('fit_or_finalize'):
            def save(epoch,row,state):artifacts.save_epoch(spec['root'],folder,stage,epoch,row,state,parents,job)
            with contrastive.CPUWorkers(matching,workers=spec['candidate_workers']) if matching is not None else nullcontext():
                net,report,best=training.train(tr,val,banks=targets,sampler=sampler,stage=stage,parents=parents,
                    device=device,save_epoch=save,matching=matching,resume=resume,outside=outside,**execution.model_options(spec,stage))
            training.validate_report(report,stage,parents,len(val),sampler)
            write_immutable_json(folder/'training_report.json',report)
            artifacts.save_state(folder/'selected_ema.pt',best['ema'])
            native=net.deployed().to(device).eval();del net,best,resume,targets,matching
            artifacts.save_state(folder/'selected.pt',{k:v.cpu() for k,v in native.state_dict().items()})
        with phases.phase('selected_validation'):
            native.load_state_dict(torch.load(folder/'selected.pt',map_location=device,weights_only=True),strict=True)
            prob=training.predict(native,val,device);out_prob=training.predict(native,outside,device)
            if reporting.evaluate_probabilities(val.labels,prob)!=report['validation']:
                raise ValueError('Selected checkpoint evaluation changed')
            for name,cache,values in [('validation',val,prob),('outside_validation',outside,out_prob)]:
                atomic_publish_bytes(folder/(name+'_predictions.npz'),deterministic_npz_bytes(dict(
                    identities=cache.identities,labels=cache.labels,probabilities=values,pt=arrays[name+'_pt'])))
            metric=reporting.metrics(val,prob,outside,out_prob,arrays,dict(report=report['content_hash']),readout='normal')
            write_immutable_json(folder/'validation_metrics.json',metric)
            native.load_state_dict(torch.load(folder/'selected_ema.pt',map_location=device,weights_only=True),strict=True)
            native.requires_grad_(False)
            prob=training.predict(native,val,device);out_prob=training.predict(native,outside,device)
            if reporting.evaluate_probabilities(val.labels,prob)!=report['ema_validation']:
                raise ValueError('Selected EMA checkpoint evaluation changed')
            for name,cache,values in [('validation',val,prob),('outside_validation',outside,out_prob)]:
                atomic_publish_bytes(folder/('ema_'+name+'_predictions.npz'),deterministic_npz_bytes(dict(
                    identities=cache.identities,labels=cache.labels,probabilities=values,pt=arrays[name+'_pt'])))
            metric=reporting.metrics(val,prob,outside,out_prob,arrays,dict(report=report['content_hash']),readout='ema')
            write_immutable_json(folder/'ema_validation_metrics.json',metric)
        with phases.phase('ema_teacher_export'):
            native.load_state_dict(torch.load(folder/'selected_ema.pt',map_location=device,weights_only=True),strict=True)
            native.requires_grad_(False)
            if stage!='DE000':
                refs={k:file_ref(folder/name) for k,name in dict(checkpoint='selected_ema.pt',report='training_report.json').items()}
                banks.export(folder/'bank',native,tr,stage,refs,spec,device)
        with phases.phase('publication'):
            if campaign.source(spec['project'],spec['commit'])!=spec['source']:raise ValueError('Source drift during fit')
            files={k:file_ref(folder/name) for k,name in dict(checkpoint='selected.pt',report='training_report.json',
                predictions='validation_predictions.npz',outside_predictions='outside_validation_predictions.npz',
                metrics='validation_metrics.json',startup='startup.json',view='view_build.json',
                ema_checkpoint='selected_ema.pt',ema_predictions='ema_validation_predictions.npz',
                ema_outside_predictions='ema_outside_validation_predictions.npz',ema_metrics='ema_validation_metrics.json').items()}
            if stage!='DE000':files['bank']=file_ref(folder/'bank/manifest.json')
            artifacts.startup_evidence(spec,stage,files['startup'])
            receipt=c.artifact('RESULT',parents=dict(spec=spec['content_hash'],report=report['content_hash']),
                stage=stage,job_id=job,fit_parents=parents,files=files,selected_epoch=report['selected_epoch'],
                ema_selected_epoch=report['ema_selected_epoch'])
            write_immutable_json(root/'result.json',receipt)
            print(f'EMA_LADDER PUBLISHED epoch={report["selected_epoch"]} AUC={report["validation"]["macro_ovr_auc"]:.8f} '
                  f'EMA epoch={report["ema_selected_epoch"]} AUC={report["ema_validation"]["macro_ovr_auc"]:.8f}',flush=True)
        return receipt
    except BaseException as exc:
        write_immutable_json(folder/'failure.json',c.artifact('FAILURE',parents=dict(spec=spec['content_hash']),
            stage=stage,job_id=job,error_type=type(exc).__name__,message=str(exc)))
        raise
