"""CPU restoration and four fresh, resumable, HLT-only scientific fits."""
from pathlib import Path
import faulthandler
import gc
import time
import numpy as np
import torch
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (write_immutable_json, load_npz_arrays,
    atomic_publish_bytes, deterministic_npz_bytes)
from hlt_classification.context_fusion.worker import save_state
from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_fullstat_six_teacher.sampling import CPUWorkers
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from . import contracts as c, registration, cache, banks, training, model, startup, submission


def storage(spec):
    for path, key in ((spec['root'],'home_quota_bytes'), (spec['work_root'],'scratch_quota_bytes')):
        used = sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
        if used > spec[key]:
            raise OSError('Registered result allowance exceeded: '+path)


def validate_fit(spec, task):
    folder = Path(spec['root'])/task
    report = c.read(folder/'training_report.json', 'TRAINING_REPORT')
    rows = training.records(spec, task)
    for rec in rows:
        submission.accepted(spec, task, rec['job_id'])
    if (len(rows) != 20 or report['parents'] != training.parents(spec, task)
            or report['task_id'] != task or report['seed'] != c.FITS[task]['seed']
            or report['method'] != c.FITS[task]['kind'] or report['node'] != spec['nodes'][task]
            or report['streams'] != c.seed_streams(c.FITS[task]['seed'])
            or report['original_prepared'] != spec['prepared_hash']
            or report['selected_weights_restored'] is not True or report['deployed_graph'] != 'native_HLT'
            or report['passes'] != 20 or report['validation_history'] != [r['row'] for r in rows]):
        raise ValueError('Report/complete epoch history differs')
    best = max(report['validation_history'], key=lambda r:selection_key(r['validation'], r['update']))
    if (report['selected_pass'] != best['pass_number'] or report['validation'] != best['validation']
            or report['selected_state'] != rows[best['pass_number']-1]['state']):
        raise ValueError('AUC selection or selected state changed')
    state = torch.load(validate_file_ref(report['selected_state']), map_location='cpu', weights_only=True)
    native = torch.load(folder/'selected.pt', map_location='cpu', weights_only=True)
    expected = {k:v for k,v in state['student'].items() if k.startswith('mod.')}
    if (state['epoch'] != best['pass_number'] or state['update'] != best['update']
            or native.keys() != expected.keys() or any(not torch.equal(v,native[k]) for k,v in expected.items())):
        raise ValueError('Deployment differs from selected epoch')
    arrays = load_npz_arrays(folder/'validation_predictions.npz')
    original = load_npz_arrays(validate_file_ref(spec['references']['M0HLT']['refs']['predictions']))
    if (set(arrays) != {'identities','labels','probabilities'}
            or any(not np.array_equal(arrays[k],original[k]) for k in ('identities','labels'))
            or evaluate_probabilities(arrays['labels'], arrays['probabilities']) != report['validation']):
        raise ValueError('Selected validation rows/metrics differ')
    return report, arrays


def completed(spec, task):
    if task not in c.TASKS:
        raise ValueError('Unknown task')
    rec = c.read(Path(spec['root'])/task/'task_receipt.json', 'TASK')
    if rec['parents'] != dict(spec=spec['content_hash']) or rec['task_id'] != task:
        raise ValueError('Completion identity differs')
    submission.accepted(spec, task, rec['job_id'])
    if task == 'prepare':
        expected = [str(Path(spec['work_root'])/'hlt_cache/manifest.json')]
        for key, item in spec['banks'].items():
            m = c.read(validate_file_ref(item['manifest']))
            expected += [str(Path(spec['work_root'])/'banks'/key/m[k]['path']) for k in item['payloads']]
            expected.append(str(Path(spec['work_root'])/'banks'/key/'manifest.json'))
    else:
        expected = [str(Path(spec['root'])/task/n) for n in ('selected.pt','training_report.json','validation_predictions.npz')]
        expected.append(str(Path(spec['root'])/task/('startup-'+rec['job_id'])/'startup.json'))
    if [r['path'] for r in rec['outputs']] != expected:
        raise ValueError('Task output inventory differs')
    for ref in rec['outputs']:
        validate_file_ref(ref)
    if task != 'prepare':
        proof = c.read(expected[-1], 'STARTUP')
        if proof['parents'] != training.parents(spec, task):
            raise ValueError('Startup proof differs')
        if validate_fit(spec, task)[0]['content_hash'] != rec['report_hash']:
            raise ValueError('Task/report binding differs')
    return rec


def run(spec, task, *, device='cuda'):
    faulthandler.enable(all_threads=True); started = time.monotonic()
    job = submission.execution(spec, task)
    foundation, members = registration.check_inputs(spec, payloads=task == 'prepare')
    folder = Path(spec['root'])/task
    folder.mkdir(exist_ok=True)
    if (folder/'task_receipt.json').exists():
        raise FileExistsError('Already completed task')
    if task == 'prepare':
        banks.stage(spec)
        cache.prepare(spec, foundation, members)
        outputs = [file_ref(Path(spec['work_root'])/'hlt_cache/manifest.json')]
        for key, item in spec['banks'].items():
            m = c.read(item['manifest']['path'])
            d = Path(spec['work_root'])/'banks'/key
            outputs.extend(file_ref(d/m[k]['path']) for k in item['payloads'])
            outputs.append(file_ref(d/'manifest.json'))
        rec = c.artifact('TASK', parents=dict(spec=spec['content_hash']), task_id=task, job_id=job, outputs=outputs)
    else:
        completed(spec, 'prepare')
        tr, val, _ = cache.load(spec, foundation, members)
        targets, sampler = banks.load(spec, tr, **c.FITS[task], device=device)
        for rec in training.records(spec, task):
            submission.accepted(spec, task, rec['job_id'])
        proofdir = folder/('startup-'+job); proofdir.mkdir(exist_ok=False)
        def save_epoch(epoch, row, state):
            d = Path(spec['work_root'])/'states'/task/f'{epoch:02d}'
            d.mkdir(parents=True, exist_ok=True)
            save_state(d/'state.pt', state)
            write_immutable_json(d/'receipt.json', c.artifact('EPOCH', parents=training.parents(spec,task),
                job_id=job, row=row, state=file_ref(d/'state.pt')))
            storage(spec)
        with CPUWorkers(sampler) as cpu:
            proof = startup.run(spec, task, tr, val, targets, sampler, device, started, proofdir)
            write_immutable_json(proofdir/'startup.json', proof)
            gc.collect()
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
            net, report = training.train(spec, task, tr, val, targets, sampler, device, save_epoch)
            memory = memory_snapshot(torch); memory['peak_rss_bytes'] += cpu.memory()
            startup.memory_check(memory, device)
        del targets, sampler, tr; gc.collect()
        native = net.deployed().to(device)
        save_state(folder/'selected.pt', training.cpu_state(native.state_dict()))
        restored = DelphesParticleTransformer().to(device)
        restored.load_state_dict(torch.load(folder/'selected.pt',map_location=device,weights_only=True),strict=True)
        probabilities = training.predict(restored, val, device)
        if evaluate_probabilities(val.labels, probabilities) != report['validation']:
            raise ValueError('Selected native reload metrics differ')
        atomic_publish_bytes(folder/'validation_predictions.npz', deterministic_npz_bytes(dict(
            identities=val.identities,labels=val.labels,probabilities=probabilities)))
        write_immutable_json(folder/'training_report.json', report)
        validate_fit(spec, task)
        outputs = [file_ref(folder/n) for n in ('selected.pt','training_report.json','validation_predictions.npz')]
        outputs.append(file_ref(proofdir/'startup.json'))
        rec = c.artifact('TASK', parents=dict(spec=spec['content_hash']), task_id=task, job_id=job,
            report_hash=report['content_hash'], outputs=outputs)
    storage(spec)
    if submission.execution(spec, task) != job:
        raise PermissionError('Allocation changed')
    write_immutable_json(folder/'task_receipt.json', rec)
    completed(spec, task)
    return rec
