"""Export the locked CONCAT states with zero updates; train the three fresh rungs."""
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
from . import contracts as c, campaign, submission, cut, artifacts, banks


def allocation(spec, task, device):
    job = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch('[1-9][0-9]*', job):
        raise PermissionError('An accepted recovery Slurm allocation is required')
    submission.binding(spec, task, job)
    config = subprocess.check_output(['scontrol', 'show', 'config'], text=True)
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$', config):
        raise PermissionError('Oscar allocation required')
    fields = submission.scheduler(job)
    expected = dict(JobId=job, JobState='RUNNING', JobName='luka6ef_'+task,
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


def export_estimate(elapsed, val_step, export_step):
    if any(not math.isfinite(x) or x <= 0 for x in (elapsed, val_step, export_step)):
        raise ValueError('Invalid export timing witness')
    batches = math.ceil(old.COUNTS['validation']/old.EVAL_BATCH)+math.ceil(old.OUTSIDE['validation']/old.EVAL_BATCH)
    seconds = elapsed+3600+1.3*(2*batches*val_step+math.ceil(old.ELIGIBLE/old.EXPORT_BATCH)*export_step)
    return dict(elapsed=elapsed, val_step=val_step, export_step=export_step,
        conservative_minutes=math.ceil(seconds/60), timing_factor=1.3, margin_minutes=60,
        scientific_optimizer_updates=0)


def export_acceptance(spec, tr, val, outside, native, device, started):
    with parity_backend(device):
        parity = model.installed_parity(tr, device=device)
    native.eval().requires_grad_(False)
    rng = np.random.default_rng(84639)
    with torch.inference_mode():
        for enabled in (True, False):
            native.requires_grad_(enabled)
            for cache in (val, outside):
                ix = np.full(old.EVAL_BATCH, int(np.argmax(views.lengths(cache))), np.int64)
                if not torch.isfinite(model.forward(native, cache.batch(ix), device, bf16=True)).all():
                    raise ValueError('Nonfinite maximum-support export validation')
        ix = np.full(old.EXPORT_BATCH, int(np.argmax(views.lengths(tr))), np.int64)
        _, embedding = model.forward(native, tr.batch(ix), device, bf16=False, capture=True)
        if not torch.isfinite(embedding).all():
            raise ValueError('Nonfinite full-support export embedding')
        del embedding
        val_times = []
        for enabled in (True, False):
            native.requires_grad_(enabled)
            for cache in (val, outside):
                startup.sync(device); begun = time.monotonic()
                for _ in range(16):
                    out = model.forward(native, cache.batch(rng.integers(0, len(cache), old.EVAL_BATCH)), device, bf16=True)
                    if not torch.isfinite(out).all():
                        raise ValueError('Nonfinite export validation benchmark')
                    out.float().softmax(-1).cpu().numpy()
                startup.sync(device); val_times.append((time.monotonic()-begun)/16)
        startup.sync(device); begun = time.monotonic()
        for _ in range(16):
            raw = tr.batch(rng.integers(0, len(tr), old.EXPORT_BATCH))
            _, embedding = model.forward(native, raw, device, bf16=False, capture=True)
            logits = model.forward(native, raw, device, bf16=True)
            if not torch.isfinite(embedding).all() or not torch.isfinite(logits).all():
                raise ValueError('Nonfinite teacher export benchmark')
            embedding.float().cpu().numpy(); (logits.float()/2).softmax(-1).cpu().numpy()
        startup.sync(device); export_step = (time.monotonic()-begun)/16
    memory = memory_snapshot(torch)
    timing = export_estimate(time.monotonic()-started, max(val_times), export_step)
    if memory['peak_rss_bytes']+12*2**30 > spec['memory_mb']*1024**2*.95:
        raise MemoryError('Export host-memory reserve exceeds allocation')
    gpu_total = torch.cuda.get_device_properties(device).total_memory if torch.device(device).type == 'cuda' else None
    if gpu_total is not None and memory['gpu_peak_bytes'] > gpu_total*.92:
        raise MemoryError('Full-support export CUDA peak lacks headroom')
    if timing['conservative_minutes'] > spec['minutes']['finalize_CONCAT']:
        raise RuntimeError('Measured export work exceeds allocation; original checkpoints preserved')
    return c.artifact('EXPORT_ACCEPTANCE', parents=dict(spec=spec['content_hash'], cut=spec['cut']['content_hash']),
        installed_weaver_parity=parity, full_support_verified=True, scientific_optimizer_updates=0,
        raw_state_sha256=spec['cut']['raw_state_sha256'], ema_state_sha256=spec['cut']['ema_state_sha256'],
        memory=memory, gpu_total_bytes=gpu_total, timing=timing)


def validate_export_acceptance(spec, proof):
    c.validate(proof, 'EXPORT_ACCEPTANCE', dict(spec=spec['content_hash'], cut=spec['cut']['content_hash']))
    timing = proof['timing']
    memory = proof['memory']; gpu_total = proof['gpu_total_bytes']
    if (not proof['installed_weaver_parity'] or proof['full_support_verified'] is not True
            or proof['scientific_optimizer_updates'] != 0
            or proof['raw_state_sha256'] != spec['cut']['raw_state_sha256']
            or proof['ema_state_sha256'] != spec['cut']['ema_state_sha256']
            or timing != export_estimate(timing['elapsed'], timing['val_step'], timing['export_step'])
            or timing['conservative_minutes'] > spec['minutes']['finalize_CONCAT']
            or any(type(memory[k]) is not int or memory[k] < 0 for k in ('peak_rss_bytes', 'gpu_peak_bytes'))
            or memory['peak_rss_bytes']+12*2**30 > spec['memory_mb']*1024**2*.95
            or (gpu_total is not None and (type(gpu_total) is not int or gpu_total <= 0
                                          or memory['gpu_peak_bytes'] > gpu_total*.92))):
        raise ValueError('Invalid export acceptance evidence')


def publish_predictions(spec, stage, folder, native, report, val, outside, arrays, device):
    for kind, checkpoint, prefix, selected in (
            ('normal', 'selected.pt', '', 'selected_pass'),
            ('ema', 'selected_ema.pt', 'ema_', 'ema_selected_pass')):
        native.load_state_dict(torch.load(folder/checkpoint, map_location=device, weights_only=True), strict=True)
        # Preserve the parent's raw/EMA execution flags as well as its tensors.
        native.requires_grad_(kind == 'normal')
        prob = training.predict(native, val, device); out = training.predict(native, outside, device)
        row = report['validation_history'][report[selected]-1]
        if kind == 'ema':
            row = row['ema']
        full = np.concatenate((prob, out)); labels = np.concatenate((val.labels, outside.labels))
        actual = dict(validation=reporting.evaluate_probabilities(val.labels, prob),
            full_validation=reporting.evaluate_probabilities(labels, full), full_hbb=reporting.binary_hbb(labels, full))
        differences = {key: dict(saved=row[key], reloaded=value) for key, value in actual.items() if value != row[key]}
        if differences:
            raise ValueError('Selected '+kind+' validation reload differs; no publication: '+str(differences))
        for name, cache, values in [('validation', val, prob), ('outside_validation', outside, out)]:
            atomic_publish_bytes(folder/(prefix+name+'_predictions.npz'), deterministic_npz_bytes(dict(
                identities=cache.identities, labels=cache.labels, probabilities=values, pt=arrays[name+'_pt'])))
        metrics = reporting.metrics(val, prob, outside, out, arrays, dict(report=report['content_hash']), readout=kind)
        write_immutable_json(folder/(prefix+'validation_metrics.json'), metrics)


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
            if stage == 'CONCAT':
                rows, receipts = cut.validate(spec['cut'], campaign.parent(spec), payloads=True)
        if stage != 'CONCAT':
            with phases.phase('early_memory_before_resident_inputs'):
                early_memory.run(spec, stage, loaded, device, folder)
        with phases.phase('resident_inputs'):
            caches, proof = views.load(spec, stage, loaded)
            tr, val, outside = (caches[k] for k in ('train', 'validation', 'outside_validation'))
            write_immutable_json(folder/'view_build.json', proof); del loaded
        if stage == 'CONCAT':
            with phases.phase('restore_locked_concat_no_training'):
                raw = cut.state(receipts[spec['cut']['selected_pass']-1])['student']
                ema = cut.state(receipts[spec['cut']['ema_selected_pass']-1])['ema']['model']
                net = model.new_model(stage, **execution.model_options(spec, stage)).to(device)
                net.load_state_dict(raw, strict=True)
                native = net.deployed().to(device).eval(); del net
                if training.state_hash(native.state_dict()) != spec['cut']['raw_state_sha256']:
                    raise ValueError('CONCAT native conversion changed selected weights')
                artifacts.save_state(folder/'selected.pt', raw)
                native.load_state_dict(ema, strict=True)
                artifacts.save_state(folder/'selected_ema.pt', ema)
                report = cut.make_report(spec['cut'], rows, parents)
                cut.validate_report(report, stage, parents, len(val), sampler)
                del raw, ema; gc.collect()
            with phases.phase('export_acceptance'):
                proof = export_acceptance(spec, tr, val, outside, native, device, started)
                validate_export_acceptance(spec, proof)
                write_immutable_json(folder/'startup.json', proof)
        else:
            with phases.phase('teacher_banks'):
                targets = {t: (parent_banks if t in c.ANCHORS else banks).Bank(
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
                    artifacts.save_epoch(spec['root'], folder, stage, check, row, state, parents, job)
                with contrastive.CPUWorkers(matching, workers=spec['candidate_workers']) if matching is not None else nullcontext():
                    net, report, best = training.train(tr, val, banks=targets, sampler=sampler, stage=stage,
                        parents=parents, device=device, save_epoch=save, matching=matching, resume=resume,
                        outside=outside, **execution.model_options(spec, stage))
                training.validate_report(report, stage, parents, len(val), sampler)
                artifacts.save_state(folder/'selected_ema.pt', best['ema'])
                native = net.deployed().to(device).eval(); del net, best, resume, targets, matching
                artifacts.save_state(folder/'selected.pt', {k: v.cpu() for k, v in native.state_dict().items()})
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
            if stage != 'CONCAT':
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
