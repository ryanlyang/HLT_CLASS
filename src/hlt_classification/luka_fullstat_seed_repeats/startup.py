"""Integrated scientific-worker parity, complete-update timing and memory checks."""
from copy import copy
from pathlib import Path
import math
import time
import numpy as np
import torch
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from hlt_classification.data.cache_contracts import load_npz_arrays, write_immutable_json
from hlt_classification.jetclass2_delphes.acceptance import installed_parity
from hlt_classification.jetclass2_delphes.dzfix_fusion_model import parity_backend
from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
from hlt_classification.luka_fullstat_multiview.startup import stress_ids
from hlt_classification.luka_fullstat_multiview.views import lengths
from hlt_classification.luka_fullstat_retained.worker import sync
from hlt_classification.luka_fullstat_six_teacher.sampling import Lookahead, ReferenceSampler, memory_policy
from hlt_classification.luka_fullstat_six_teacher.startup import timing
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from hlt_classification.luka_u100_multiview import teachers
from . import contracts as c, model, training


def memory_check(value, device):
    if value['peak_rss_bytes'] >= .85*192000*1024**2-8*2**30:
        raise MemoryError('Host allocation margin exceeded')
    if torch.device(device).type == 'cuda':
        if value['gpu_peak_bytes'] >= .9*torch.cuda.get_device_properties(device).total_memory:
            raise MemoryError('GPU allocation margin exceeded')


def historical_parity(spec, val, device):
    """Rebuilt inputs must replay saved probabilities on three canonical batches."""
    proofs = {}
    longest = int(np.argmax(lengths(val)))
    for name in ('M0HLT', 'MULTI3_C', 'SIX_TEACHER'):
        item = spec['references'][name]
        arrays = load_npz_arrays(validate_file_ref(item['refs']['predictions']))
        if any(not np.array_equal(arrays[k], getattr(val, k)) for k in ('identities', 'labels')):
            raise ValueError('Rebuilt HLT validation identities differ')
        net = DelphesParticleTransformer().to(device)
        net.load_state_dict(torch.load(validate_file_ref(item['refs']['checkpoint']), map_location=device,
                                       weights_only=True), strict=True)
        net.eval(); batch = item['batch_size']; error = 0.
        for start in sorted({0, (len(val)//2//batch)*batch, (longest//batch)*batch}):
            ids = np.arange(start, min(start+batch, len(val)))
            with torch.no_grad():
                p = teachers.forward(net, val.batch(ids), device, bf16=torch.device(device).type == 'cuda').float().softmax(1).cpu().numpy()
            np.testing.assert_allclose(p, arrays['probabilities'][ids], rtol=2e-5, atol=2e-5)
            error = max(error, float(np.max(np.abs(p-arrays['probabilities'][ids]))))
        proofs[name] = dict(max_abs_error=error, canonical_batch=batch)
        del net, arrays
    return proofs


def run(spec, task, tr, val, banks, sampler, device, started, folder):
    kind, seed = c.FITS[task]['kind'], c.FITS[task]['seed']
    with parity_backend(device):
        installed_parity(tr, device=device)
    replay = historical_parity(spec, val, device)
    anchors = np.r_[[rows[0] for rows in sampler.classes], np.random.default_rng(104).integers(0, len(tr), 17)]
    ref = copy(sampler); ref.__class__ = ReferenceSampler
    expected, proof = ref.sample(anchors, 1, 'mix')
    actual, actual_proof = sampler.sample(anchors, 1)
    if not np.array_equal(expected, actual) or proof != actual_proof:
        raise ValueError('Optimized candidate sampler parity failed')
    net = model.new_model(kind, seed).to(device); net.train()
    opt = training.optimizer(net, spec['recipe']['methods'][kind]['multi3']['base'])
    steps = math.ceil(len(tr)/128)
    def objective(ids, ci):
        return model.objective(kind, net, tr.batch(ids), ids, banks, sampler, ci, 3*steps, steps, device)
    ids = stress_ids(tr); ci, _ = sampler.sample(ids, 1, evidence=False)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, parts = objective(ids, ci)
        fc = list(net.mod.fc.parameters())
        grads = torch.autograd.grad(parts['ce'], fc, retain_graph=True)
        loss.backward(); training.finite_gradients(net)
        for p, g in zip(fc, grads):
            torch.testing.assert_close(p.grad, g, rtol=0, atol=0)
        opt.step(); net.clear()
    heads = [net.matching, *net.predictors.values()]
    if kind == 'six':
        heads += [net.subclass, *net.logit_heads.values()]
    if any(not any(p.grad is not None and torch.any(p.grad != 0) for p in h.parameters()) for h in heads):
        raise ValueError('Auxiliary gradient disconnected')
    opt.zero_grad(set_to_none=True); del loss, parts, grads
    net.eval(); net.capture = False; native = net.deployed().to(device)
    with parity_backend(device), torch.no_grad():
        raw = tr.batch(np.arange(11))
        torch.testing.assert_close(teachers.forward(net, raw, device, bf16=False),
            teachers.forward(native, raw, device, bf16=False), rtol=0, atol=0)
        out = teachers.forward(native, val.batch(stress_ids(val)), device, bf16=torch.device(device).type == 'cuda')
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite validation stress')
    del native, out
    order = np.random.default_rng(73012).integers(0, len(tr), 68*128)
    net.train(); net.capture = True
    for indices in (order[:4*128], order[4*128:]):
        sync(device); tick = time.monotonic()
        with Lookahead(sampler, indices, 2) as batches:
            for ids, ci in batches:
                opt.zero_grad(set_to_none=True); loss, parts = objective(ids, ci)
                loss.backward(); training.finite_gradients(net); opt.step()
                torch.stack([x.detach() for x in parts.values()]).cpu().numpy(); net.clear()
        sync(device); train_step = (time.monotonic()-tick)/(len(indices)/128)
    opt.zero_grad(set_to_none=True); del loss, parts
    net.eval(); net.capture = False; rng = np.random.default_rng(73013)
    sync(device); tick = time.monotonic()
    with torch.no_grad():
        for _ in range(16):
            out = teachers.forward(net, val.batch(rng.integers(0, len(val), 128)), device,
                                    bf16=torch.device(device).type == 'cuda')
            if not torch.isfinite(out).all():
                raise ValueError('Nonfinite validation timing')
            out.float().softmax(1).cpu().numpy()
    sync(device); val_step = (time.monotonic()-tick)/16
    cpu = sampler._parallel_cpu; memory = memory_snapshot(torch)
    cpu.memory()
    memory['peak_rss_bytes'] += sum(cpu.peaks.values())
    memory['rss_bytes'] += sum(cpu.peaks.values())
    result = c.artifact('STARTUP', parents=training.parents(spec, task), task_id=task,
        installed_weaver_parity=True, historical_validation_replay=replay, exact_sampler_parity=True,
        classifier_ce_only=True, native_deployment_parity=True, connected_gradients=True,
        probe_discarded=True, batch=128, candidates=1025, measured_steps=64,
        worker_memory_policy=memory_policy(), worker_peaks={str(k):v for k,v in cpu.peaks.items()},
        memory=memory, timing=timing(spec, train_step, val_step, time.monotonic()-started))
    write_immutable_json(Path(folder)/'startup_measurements.json', result)
    memory_check(memory, device)
    if result['timing']['conservative_minutes'] > 2880:
        raise ValueError('Measured conservative duration exceeds 48h; measurements retained')
    if len(cpu.peaks) != 3 or any(v <= 0 for v in cpu.peaks.values()):
        raise ValueError('Three CPU worker memory measurements required')
    return result
