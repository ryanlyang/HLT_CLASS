"""Donor update order/schedule, with explicit seed identity and durable states."""
import math
import time
from pathlib import Path
import numpy as np
import torch
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.luka_fullstat.recipe import learning_rate
from hlt_classification.luka_fullstat_readout.training import optimizer, finite_gradients, cpu_state
from hlt_classification.luka_u100_multiview.training import predict, gradient_diagnostic
from hlt_classification.luka_fullstat_six_teacher import training as old_six
from hlt_classification.luka_fullstat_multi3_contrastive import training as old_multi
from hlt_classification.luka_fullstat_six_teacher.sampling import Lookahead
from . import contracts as c, model


def parents(spec, task):
    return dict(spec=spec['content_hash'], recipe=spec['recipe']['content_hash'], task=task)


def records(spec, task):
    if task not in c.FITS:
        raise ValueError('Unregistered task')
    folder = Path(spec['work_root'])/'states'/task
    result = []
    checker = old_six if c.FITS[task]['kind'] == 'six' else old_multi
    for epoch in range(1, 21):
        path = folder/f'{epoch:02d}'/'receipt.json'
        if not path.exists():
            if any((folder/f'{e:02d}'/'receipt.json').exists() for e in range(epoch+1, 21)):
                raise ValueError('Noncontiguous saved epochs')
            break
        rec = c.read(path, 'EPOCH')
        if rec['parents'] != parents(spec, task) or Path(rec['state']['path']) != path.parent/'state.pt':
            raise ValueError('Epoch/state binding differs')
        checker.check_row(rec['row'], epoch, spec['counts'])
        validate_file_ref(rec['state'])
        result.append(rec)
    return result


def train(spec, task, tr, val, banks, sampler, device, save_epoch):
    kind, seed = c.FITS[task]['kind'], c.FITS[task]['seed']
    if (tr.role != 'train' or val.role != 'validation' or tr.coordinate_name != 'D000'
            or val.coordinate_name != 'D000' or tr.foundation_sha256 != spec['prepared_hash']
            or val.foundation_sha256 != spec['prepared_hash'] or len(tr) != spec['counts']['train']
            or len(val) != spec['counts']['validation']
            or not np.array_equal(tr.identities, sampler.identities) or not np.array_equal(tr.labels, sampler.labels)):
        raise PermissionError('Wrong original HLT population')
    expected = c.six.TEACHERS if kind == 'six' else c.multi.TEACHERS
    if set(banks) != set(expected):
        raise ValueError('Teacher inventory differs')
    for bank in [*banks.values(), *([sampler.subclass_bank] if kind == 'six' else [])]:
        if not np.array_equal(bank.identities, tr.identities) or not np.array_equal(bank.labels, tr.labels):
            raise ValueError('TRAIN target row join differs')
    net = model.new_model(kind, seed).to(device)
    config = spec['recipe']['methods'][kind]['multi3']['base']
    opt = optimizer(net, config)
    saved = records(spec, task)
    history = [r['row'] for r in saved]
    steps = math.ceil(len(tr)/128)
    update = len(history)*steps
    if saved:
        state = torch.load(validate_file_ref(saved[-1]['state']), map_location='cpu', weights_only=True)
        if state['epoch'] != len(history) or state['update'] != update:
            raise ValueError('Resume cursor differs')
        net.load_state_dict(state['student'], strict=True)
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if torch.device(device).type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        elif state['cuda_rng']:
            raise ValueError('Cannot move CUDA fit to CPU')
        del state
    for epoch in range(len(history)+1, 21):
        net.train(); net.capture = True
        order = np.random.default_rng(np.random.SeedSequence([spec['nodes'][task]['sampler_seed'], epoch])).permutation(len(tr))
        begun = time.monotonic(); sums = None; diagnostic = None
        with Lookahead(sampler, order, epoch) as batches:
            for done, (ids, candidates) in enumerate(batches, 1):
                update += 1
                lr = learning_rate(update/steps)
                for group in opt.param_groups:
                    group['lr'] = lr
                opt.zero_grad(set_to_none=True)
                loss, parts = model.objective(kind, net, tr.batch(ids), ids, banks, sampler, candidates, update, steps, device)
                if done == 1 and epoch in (1, 3, 10, 20):
                    diagnostic = (old_six.diagnostics(parts, net, update, steps) if kind == 'six' else
                        gradient_diagnostic({k:v for k,v in parts.items() if k not in ('total', 'weighted_matching')}, net))
                loss.backward(); finite_gradients(net); opt.step()
                values = torch.stack([v.detach() for v in parts.values()]).cpu().numpy().astype(np.float64)
                if sums is None:
                    sums = np.zeros_like(values); names = list(parts)
                sums += values*len(ids); net.clear()
                if done % 128 == 0:
                    elapsed = time.monotonic()-begun
                    print(f'SEED REPEAT task={task} epoch={epoch}/20 batch={done}/{steps} '
                          f'elapsed_seconds={elapsed:.1f} epoch_remaining_seconds={elapsed*(steps-done)/done:.1f}', flush=True)
        train_seconds = time.monotonic()-begun; begun = time.monotonic()
        metrics = evaluate_probabilities(val.labels, predict(net, val, device))
        row = dict(pass_number=epoch, update=update, learning_rate=lr, validation=metrics,
            losses=dict(zip(names, (sums/len(tr)).tolist())), matching_coefficient=c.multi.coefficient(update, steps),
            train_seconds=train_seconds, validation_seconds=time.monotonic()-begun, gradient_diagnostic=diagnostic)
        if kind == 'six':
            row.update(subclass_coefficient=c.six.subclass_coefficient(update, steps), auxiliary_ramp=c.six.auxiliary_ramp(update, steps))
        (old_six if kind == 'six' else old_multi).check_row(row, epoch, spec['counts'])
        state = dict(student=cpu_state(net.state_dict()), optimizer=cpu_state(opt.state_dict()), epoch=epoch, update=update,
            cpu_rng=torch.get_rng_state().clone(), cuda_rng=[x.cpu() for x in torch.cuda.get_rng_state_all()]
            if torch.device(device).type == 'cuda' else [])
        save_epoch(epoch, row, state); del state
        history.append(row)
        best = max(history, key=lambda r:selection_key(r['validation'], r['update']))
        print(f'SEED REPEAT task={task} epoch={epoch}/20 auc={metrics["macro_ovr_auc"]:.8f} '
              f'best_auc={best["validation"]["macro_ovr_auc"]:.8f} best_epoch={best["pass_number"]}', flush=True)
    best = max(history, key=lambda r:selection_key(r['validation'], r['update']))
    path = Path(spec['work_root'])/'states'/task/f'{best["pass_number"]:02d}'/'receipt.json'
    chosen = c.read(path, 'EPOCH')
    state = torch.load(validate_file_ref(chosen['state']), map_location='cpu', weights_only=True)
    if state['epoch'] != best['pass_number'] or state['update'] != best['update']:
        raise ValueError('Selected epoch state differs')
    net.load_state_dict(state['student'], strict=True); del state
    net.eval(); net.capture = False; net.clear()
    report = c.artifact('TRAINING_REPORT', parents=parents(spec, task), task_id=task,
        method=kind, seed=seed, streams=c.seed_streams(seed), node=spec['nodes'][task], scientific_fit=True,
        passes=20, selected_pass=best['pass_number'], selected_state=chosen['state'],
        validation=best['validation'], validation_history=history, selected_weights_restored=True,
        deployed_graph='native_HLT', original_prepared=spec['prepared_hash'])
    return net, report
