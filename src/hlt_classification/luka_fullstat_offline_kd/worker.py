"""One fresh paired student per Oscar allocation. Publish native weights only."""
import gc
import math
import time
from pathlib import Path

import numpy as np
import torch

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.context_fusion.worker import save_state
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, load_npz_arrays, write_immutable_json)
from hlt_classification.jetclass2_delphes.acceptance import installed_parity
from hlt_classification.jetclass2_delphes.dzfix_fusion_model import parity_backend
from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import predict, _forward
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from hlt_classification.luka_fullstat_ensemble_test.inference import exclusive
from hlt_classification.luka_fullstat_multiview.startup import stress_ids
from hlt_classification.luka_fullstat_multiview.views import lengths
from hlt_classification.luka_fullstat_retained.worker import sync
from hlt_classification.luka_fullstat_seed_repeats import cache
from hlt_classification.luka_fullstat_seed_repeats.startup import memory_check
from . import contracts as c, registration, submission, training

OUTPUTS = ('selected.pt', 'training_report.json', 'validation_predictions.npz', 'startup.json')


class Mini:
    def __init__(self, source):
        self.ids = np.concatenate([np.flatnonzero(source.labels == i)[:4] for i in range(11)])
        self.source = source
        self.role = source.role
        self.coordinate_name = source.coordinate_name
        self.foundation_sha256 = source.foundation_sha256
        self.labels = source.labels[self.ids]
        self.identities = source.identities[self.ids]

    def __len__(self):
        return len(self.ids)

    def batch(self, ids):
        return self.source.batch(self.ids[ids])


def native(path, device):
    net = DelphesParticleTransformer()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return net.eval().to(device)


def startup(spec, task, tr, val, targets, device, started, folder):
    with parity_backend(device):
        parity = installed_parity(tr, device=device)
    anchor = spec['parent']['references']['M0HLT']
    a = load_npz_arrays(validate_file_ref(anchor['refs']['predictions']))
    if any(not np.array_equal(a[k],getattr(val,k)) for k in ('labels','identities')):
        raise ValueError('HLT validation membership differs')
    baseline = native(validate_file_ref(anchor['refs']['checkpoint']),device)
    batch = anchor['batch_size']
    with torch.inference_mode():
        for ix in (0, len(val)//2, int(np.argmax(lengths(val)))):
            start = ix//batch*batch
            ids = np.arange(start, min(start+batch,len(val)))
            out = _forward(baseline,val.batch(ids),device,bf16=torch.device(device).type=='cuda')
            np.testing.assert_allclose(out.float().softmax(1).cpu().numpy(), a['probabilities'][ids],
                                       atol=2e-5, rtol=2e-5)
    del baseline, a
    tiny, v = Mini(tr), Mini(val)
    mini, weights = training.fit(spec,task,tiny,v,{k:x[tiny.ids] for k,x in targets.items()},
                                 device,miniature=True)
    probe = training.Student(task).to(device)
    probe.mod.load_state_dict({k[4:]:x for k,x in weights.items()},strict=True)
    restored = DelphesParticleTransformer().to(device)
    restored.load_state_dict(weights,strict=True)
    p = predict(restored,v,device=device,batch_size=128)
    if evaluate_probabilities(v.labels,p) != mini['validation']:
        raise ValueError('Discarded miniature native reload failed')
    del restored, weights
    opt = training.optimizer(probe, spec['recipe']['base'])
    probe.train()
    def update(ids):
        training.step(probe,opt,tr.batch(ids),targets['probabilities'][ids],device)
    for _ in range(3):
        update(stress_ids(tr))
    rng = np.random.default_rng(81701)
    sync(device)
    tick = time.monotonic()
    for _ in range(64):
        update(rng.integers(0,len(tr),128))
    sync(device)
    train_time = (time.monotonic()-tick)/64
    probe.eval()
    tick = time.monotonic()
    with torch.inference_mode():
        for _ in range(16):
            out = _forward(probe,val.batch(rng.integers(0,len(val),128)),device,
                           bf16=torch.device(device).type=='cuda')
            if not torch.isfinite(out).all():
                raise ValueError('Nonfinite validation probe')
            out.float().softmax(1).cpu().numpy()
    sync(device)
    val_time = (time.monotonic()-tick)/16
    minutes = math.ceil((time.monotonic()-started+1.3*(
        20*math.ceil(len(tr)/128)*train_time+22*math.ceil(len(val)/128)*val_time))/60+60)
    result = c.artifact('STARTUP',parents=dict(spec=spec['content_hash']),task_id=task,
        installed_parity=parity, miniature=mini, probe_discarded=True, historical_replay=True,
        memory=memory_snapshot(torch), measured_updates=64, train_step=train_time,
        validation_step=val_time, conservative_minutes=minutes)
    write_immutable_json(folder/'startup_measurements.json',result)
    memory_check(result['memory'], device)
    if minutes > 2880 or min(train_time,val_time) <= 0:
        raise ValueError('Invalid timing or insufficient 48h allocation')
    return result


def verify_probe(spec, task, proof):
    c.validate(proof, 'STARTUP')
    mini = c.validate(proof['miniature'], 'MINIATURE')
    if (proof['parents'] != dict(spec=spec['content_hash']) or proof['task_id'] != task
            or proof['probe_discarded'] is not True or proof['historical_replay'] is not True
            or proof['installed_parity']['passed'] is not True or proof['measured_updates'] != 64
            or not 0 < proof['conservative_minutes'] <= 2880
            or min(proof['train_step'], proof['validation_step']) <= 0
            or mini['scientific_fit'] is not False or mini['node'] != spec['nodes'][task]
            or mini['parents'] != dict(spec=spec['content_hash'], teacher=spec['inputs']['manifest']['sha256'])
            or [r['pass_number'] for r in mini['validation_history']] != [1, 2]):
        raise ValueError('Unverified miniature, parity or measurements')


def completed(spec, task, *, verify_metrics=True):
    if task in c.EVALUATIONS:
        from .evaluation import published
        return published(spec,task)
    if task not in c.TASKS:
        raise ValueError('Unknown KD fit')
    base = Path(spec['root'])/task
    receipt = c.read(base/'task_receipt.json','TASK')
    job = receipt['job_id']
    submission.accepted(spec,task,job)
    folder = base/'runs'/job
    if task == 'preflight':
        expected = {key:file_ref(folder/key/'startup_measurements.json') for key in spec['recipe']['preflight']}
        if (receipt['task_id'] != task or receipt['parents'] != dict(spec=spec['content_hash'])
                or receipt['outputs'] != expected):
            raise ValueError('Preflight evidence differs')
        for key, ref in expected.items():
            verify_probe(spec, key, c.read(ref['path'], 'STARTUP'))
        return receipt
    if (receipt['task_id'] != task or receipt['parents'] != dict(spec=spec['content_hash'])
            or receipt['outputs'] != {n:file_ref(folder/n) for n in OUTPUTS}):
        raise ValueError('KD publication binding differs')
    report = training.validate_report(spec,task,c.read(folder/'training_report.json','TRAINING_REPORT'))
    proof = c.read(folder/'startup.json','STARTUP')
    verify_probe(spec,task,proof)
    if receipt['report_hash'] != report['content_hash']:
        raise ValueError('KD acceptance or report changed')
    if verify_metrics:
        a = load_npz_arrays(folder/'validation_predictions.npz')
        ref = load_npz_arrays(validate_file_ref(spec['parent']['references']['M0HLT']['refs']['predictions']))
        if (any(not np.array_equal(ref[k],a[k]) for k in ('identities','labels'))
                or evaluate_probabilities(a['labels'],a['probabilities']) != report['validation']):
            raise ValueError('KD validation predictions differ')
    return receipt


def train(spec, task, job, device, started):
    f, members = registration.check_inputs(spec)
    base = Path(spec['root'])/task
    folder = base/'runs'/job
    folder.mkdir(parents=True,exist_ok=False)
    resident = sum(r['role_particles'][role]['hlt'] for r in f['files']
                   for role in ('train','validation'))*84
    if resident > .65*192000*2**20:
        raise MemoryError('Resident HLT inputs exceed allocation')
    tr, val, _ = cache.load(spec['parent'],f,members)
    targets = registration.targets(spec,tr)
    if task == 'preflight':
        outputs = {}
        for key in spec['recipe']['preflight']:
            proof = startup(spec,key,tr,val,targets,device,started,folder/key)
            verify_probe(spec,key,proof)
            outputs[key] = file_ref(folder/key/'startup_measurements.json')
            print(f'Preflight {key} projected minutes={proof["conservative_minutes"]}',flush=True)
        if submission.execution(spec,task) != job:
            raise PermissionError('Preflight allocation changed')
        rec = c.artifact('TASK',parents=dict(spec=spec['content_hash']),task_id=task,job_id=job,outputs=outputs)
        write_immutable_json(base/'task_receipt.json',rec)
        return completed(spec,task)
    proof = startup(spec,task,tr,val,targets,device,started,folder)
    verify_probe(spec,task,proof)
    write_immutable_json(folder/'startup.json',proof)
    gc.collect()
    if torch.device(device).type == 'cuda':
        torch.cuda.empty_cache()
    report,state = training.fit(spec,task,tr,val,targets,device)
    training.validate_report(spec,task,report)
    memory_check(memory_snapshot(torch),device)
    del tr,targets
    save_state(folder/'selected.pt',state)
    p = predict(native(folder/'selected.pt',device),val,device=device,batch_size=128)
    if evaluate_probabilities(val.labels,p) != report['validation']:
        raise ValueError('Selected native reload failed')
    atomic_publish_bytes(folder/'validation_predictions.npz',deterministic_npz_bytes(
        dict(identities=val.identities,labels=val.labels,probabilities=p)))
    write_immutable_json(folder/'training_report.json',report)
    rec = c.artifact('TASK',parents=dict(spec=spec['content_hash']),task_id=task,job_id=job,
                     report_hash=report['content_hash'],outputs={n:file_ref(folder/n) for n in OUTPUTS})
    if submission.execution(spec,task) != job:
        raise PermissionError('Allocation changed')
    write_immutable_json(base/'task_receipt.json',rec)
    completed(spec,task)
    return rec


def run(spec,task,device='cuda'):
    started = time.monotonic()
    job = submission.execution(spec,task)
    with exclusive(spec['root'],task):
        for previous in c.TASKS[:c.TASKS.index(task)]:
            if previous == 'direct_test':
                # execution() checks the receipt digest frozen after the launcher
                # verified the historical report. Fits never parse test results.
                continue
            completed(spec,previous,verify_metrics=False)
        if (Path(spec['root'])/task/'task_receipt.json').exists():
            raise FileExistsError('Task already published')
        if task in c.EVALUATIONS:
            from .evaluation import evaluate
            return evaluate(spec,job,device,task)
        return train(spec,task,job,device,started)
