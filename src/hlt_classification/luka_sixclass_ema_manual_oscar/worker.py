"""Train EMA students, accepting durable manual finish requests at validation."""
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
import gc
import math
import os
import re
import subprocess
import sys
import time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import (
    write_immutable_json, atomic_publish_bytes, deterministic_npz_bytes, with_content_hash)
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_fullsim.preflight_v2 import PhaseLog, memory_snapshot
from hlt_classification.luka_fullstat_multiview.execution import allocation_minutes
from hlt_classification.luka_new_fullstat_hydra import lineage
from hlt_classification.jetclass2_delphes.dzfix_fusion_model import parity_backend
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    contracts as old, model, training, reporting, population, views, early_memory,
    startup, contrastive, execution, banks as parent_banks)
from . import contracts as c, campaign, submission, artifacts, banks, controls, completion


def allocation(spec, task, device):
    job = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch('[1-9][0-9]*', job):
        raise PermissionError('An accepted recovery Slurm allocation is required')
    submission.binding(spec, task, job)
    config = subprocess.check_output(['scontrol', 'show', 'config'], text=True)
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$', config):
        raise PermissionError('Oscar allocation required')
    fields = submission.scheduler(job)
    expected = dict(JobId=job, JobState='RUNNING', JobName='luka6mf_'+task,
        Account='default', QOS='norm-gpu', Partition='gpu', WorkDir=spec['project'],
        Comment=spec['content_hash']+':'+task)
    if any(fields.get(k) != v for k, v in expected.items()):
        raise PermissionError('Recovery allocation identity differs')
    for key, want in [('NumCPUs', 6), ('NumNodes', 1), ('NumTasks', 1), ('CPUs/Task', 6)]:
        if fields.get(key) not in (str(want), f'{want}-{want}'):
            raise PermissionError('Recovery CPU/node/task allocation differs')
    tres = dict(x.split('=', 1) for x in fields.get('AllocTRES', '').split(',') if '=' in x)
    mem = re.fullmatch(r'([0-9.]+)([KMGT]?)', tres.get('mem', ''))
    if (mem is None or Decimal(mem[1])*{'K': Decimal(1)/1024, '': 1, 'M': 1, 'G': 1024, 'T': 1024**2}[mem[2]] != spec['memory_mb']
            or allocation_minutes(fields.get('TimeLimit', '')) != spec['minutes'][task]):
        raise PermissionError('Recovery memory/walltime allocation differs')
    if (os.environ.get('PYTHONNOUSERSITE') != '1'
            or os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep)[0] != str(Path(spec['environment_dir'])/'lib')
            or Path(sys.prefix).resolve() != Path(spec['environment_dir']).resolve()
            or campaign.runtime() != spec['environment'] or campaign.backend() != spec['backend']):
        raise ValueError('Recovery runtime/backend differs')
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_name(0) != old.GPUS[spec['gpu']][1]):
        raise PermissionError('One registered L40S is required')
    return job


from hlt_classification.luka_sixclass_ema_early_oscar.worker import publish_predictions


def run(spec, task, *, device='cuda:0'):
    campaign.check(spec); job = allocation(spec, task, device); submission.validate_stop(spec)
    stage = c.task_stage(task); started = time.monotonic(); device = torch.device(device)
    root = Path(spec['root'])/('train_'+stage)
    if (root/'result.json').exists():
        raise FileExistsError('Recovery stage already published')
    folder = root/'runs'/job; folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    phases = PhaseLog(folder, lambda: memory_snapshot(torch))
    try:
        with phases.phase('authenticate_population_and_teachers'):
            if lineage.verify(spec['dataset'], spec['project'], old.PARENT_HASH) != spec['foundation_producer']:
                raise ValueError('Recovery foundation producer differs')
            loaded = population.load(spec['dataset'], spec['population_root'])
            if loaded[0] != spec['population']:
                raise ValueError('Recovery population differs')
            arrays, sampler = loaded[-2:]
            memo = {}; dependencies = {t: artifacts.completed(spec, t, memo) for t in c.TEACHERS[stage]}
            parents = artifacts.fit_parents(spec, stage, dependencies)
            write_immutable_json(folder/'fit_binding.json', c.artifact('FIT_BINDING', parents=parents, stage=stage, job_id=job))
        with phases.phase('early_memory_before_resident_inputs'):
            early_memory.run(spec, stage, loaded, device, folder)
        with phases.phase('resident_inputs'):
            caches, proof = views.load(spec, stage, loaded)
            tr, val, outside = (caches[k] for k in ('train', 'validation', 'outside_validation'))
            write_immutable_json(folder/'view_build.json', proof); del loaded
        with phases.phase('teacher_banks'):
            from hlt_classification.luka_sixclass_ema_early_oscar import banks as early_banks
            targets = {t: (parent_banks if t in ('OFFLINE', 'M0HLT') else early_banks if t == 'CONCAT' else banks).Bank(
                r['folder']/'bank', tr, t, r['refs'], r['spec']) for t, r in dependencies.items()}
            matching = contrastive.Sampler(targets['OFFLINE'].keys(), tr.identities, tr.labels, device=device) if stage == 'DE000' else None
            training.join(tr, val, targets, sampler, stage)
            resume = artifacts.restore(spec, stage, parents, sampler)
            before = len(resume['history']) if resume else 0
        with phases.phase('integrated_acceptance'):
            proof = startup.run(spec, stage, tr, val, targets, sampler, matching, device, folder, started,
                remaining_checks=old.CHECKS-before, outside=outside, **execution.model_options(spec, stage))
            proof = with_content_hash(dict(proof, early_memory=file_ref(folder/'early_memory.json'),
                committed_checks_before=before, training_batch_size=old.BATCH, evaluation_batch_size=old.EVAL_BATCH))
            write_immutable_json(folder/'startup.json', proof)
        with phases.phase('fit_or_finalize'):
            def save(check, row, state):
                with controls.lock(spec, stage):
                    artifacts.save_epoch(spec['root'], folder, stage, check, row, state, parents, job)
                    if controls.reconcile(spec, stage, parents, sampler, locked=True):
                        raise completion.FinishAtBoundary()
            if not controls.reconcile(spec, stage, parents, sampler):
                try:
                    with contrastive.CPUWorkers(matching, workers=spec['candidate_workers']) if matching is not None else nullcontext():
                        training.train(tr, val, banks=targets, sampler=sampler, stage=stage,
                            parents=parents, device=device, save_epoch=save, matching=matching, resume=resume,
                            outside=outside, **execution.model_options(spec, stage))
                except completion.FinishAtBoundary:
                    pass
            del resume, targets, matching; gc.collect()
            native, report = completion.restore_selected(spec, stage, parents, sampler, folder, device)
        write_immutable_json(folder/'training_report.json', report)
        with phases.phase('selected_validation'):
            publish_predictions(spec, stage, folder, native, report, val, outside, arrays, device)
        with phases.phase('selected_ema_teacher_export'):
            native.load_state_dict(torch.load(folder/'selected_ema.pt', map_location=device, weights_only=True), strict=True)
            native.requires_grad_(False)
            if stage != 'DE000':
                refs = dict(checkpoint=file_ref(folder/'selected_ema.pt'), report=file_ref(folder/'training_report.json'))
                banks.export(folder/'bank', native, tr, stage, refs, spec, device)
        with phases.phase('publication'):
            if campaign.source(spec['project'], spec['commit']) != spec['source']:
                raise ValueError('Recovery source drift during execution')
            names = dict(checkpoint='selected.pt', report='training_report.json', predictions='validation_predictions.npz',
                outside_predictions='outside_validation_predictions.npz', metrics='validation_metrics.json',
                startup='startup.json', view='view_build.json', ema_checkpoint='selected_ema.pt',
                ema_predictions='ema_validation_predictions.npz', ema_outside_predictions='ema_outside_validation_predictions.npz',
                ema_metrics='ema_validation_metrics.json')
            if stage != 'DE000':
                names['bank'] = 'bank/manifest.json'
            files = {k: file_ref(folder/v) for k, v in names.items()}
            artifacts.original.startup_evidence(spec, stage, files['startup'])
            receipt = c.artifact('RESULT', parents=dict(spec=spec['content_hash'], report=report['content_hash']),
                stage=stage, job_id=job, fit_parents=parents, files=files,
                selected_epoch=report['selected_epoch'], ema_selected_epoch=report['ema_selected_epoch'])
            write_immutable_json(root/'result.json', receipt)
            print('RECOVERY PUBLISHED', stage, 'raw epoch', report['selected_epoch'], 'EMA epoch', report['ema_selected_epoch'], flush=True)
        return receipt
    except BaseException as exc:
        write_immutable_json(folder/'failure.json', c.artifact('FAILURE', parents=dict(spec=spec['content_hash']),
            stage=stage, job_id=job, error_type=type(exc).__name__, message=str(exc)))
        raise
