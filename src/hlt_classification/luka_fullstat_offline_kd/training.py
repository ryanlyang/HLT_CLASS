"""One common FullStat20 loop. Only the recipient of teacher KL changes."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import _forward, predict, selection_key
from hlt_classification.luka_embedding_aux.model import head_input
from hlt_classification.luka_fullstat.recipe import learning_rate
from hlt_classification.luka_fullstat_fine_tail.kd_banks import validate_probabilities
from hlt_classification.luka_fullstat_readout.training import optimizer, finite_gradients
from hlt_classification.luka_fullstat_six_teacher.model import isolated
from . import contracts as c


class Student(DelphesParticleTransformer):
    def __init__(self, task):
        node = c.node(task)
        torch.manual_seed(node['initialization_seed'])
        super().__init__()
        self.aux = None
        if node['kd_head'] == 'aux':
            self.aux = isolated(node['auxiliary_seed'], lambda: nn.Linear(128, 11))

    def forward(self, features, vectors, mask):
        if not self.training:
            return super().forward(features, vectors, mask)
        if self.aux is None:
            z = super().forward(features, vectors, mask)
            return z, z
        z, features = head_input(self, features, vectors, mask)
        return z, self.aux(features)

    def native_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if k.startswith('mod.')}


def losses(net, raw, target, device):
    labels = torch.from_numpy(raw['labels']).to(device)
    main, recipient = _forward(net, raw, device, bf16=torch.device(device).type == 'cuda')
    ce = F.cross_entropy(main.float(), labels.long())
    q = torch.from_numpy(target).to(device)
    kd = 4 * F.kl_div(F.log_softmax(recipient.float()/2, dim=-1), q, reduction='batchmean')
    return .25*ce + .75*kd, ce, kd


def step(net, opt, raw, target, device, *, verify_route=False):
    opt.zero_grad(set_to_none=True)
    total, ce, kd = losses(net, raw, target, device)
    if not torch.isfinite(total):
        raise ValueError('Nonfinite KD objective')
    if verify_route:
        w = net.mod.fc[0].weight
        grad = torch.autograd.grad(kd, w, retain_graph=True, allow_unused=True)[0]
        if (grad is None) != (net.aux is not None):
            raise ValueError('Wrong deployed classifier KD path')
        if net.aux is not None:
            if torch.autograd.grad(ce, net.aux.weight, retain_graph=True, allow_unused=True)[0] is not None:
                raise ValueError('Label CE entered the auxiliary head')
            torch.autograd.grad(kd, (net.aux.weight, net.mod.cls_token), retain_graph=True)
    total.backward()
    finite_gradients(net)
    opt.step()
    return torch.stack((total.detach(), ce.detach(), kd.detach()))


def fit(spec, task, train, val, targets, device, *, miniature=False):
    node = spec['nodes'][task]
    if node != c.node(task) or spec['recipe'] != c.recipe():
        raise ValueError('Unregistered placement or training schedule')
    config = spec['recipe']['base']
    for cache, role in ((train,'train'), (val,'validation')):
        if (cache.coordinate_name != 'D000' or cache.role != role
                or cache.foundation_sha256 != spec['prepared_hash']
                or len(cache) != (44 if miniature else spec['counts'][role])):
            raise PermissionError('Only the registered HLT development population is eligible')
    if any(not np.array_equal(targets[k], getattr(train,k)) for k in ('identities','labels')):
        raise ValueError('OFFLINE probability join differs')
    q = targets['probabilities']
    validate_probabilities(q, len(train))
    net = Student(task).to(device)
    opt = optimizer(net, config)
    steps = math.ceil(len(train)/128)
    epochs = 2 if miniature else 20
    history = []
    best = None
    for epoch in range(1, epochs+1):
        net.train()
        order = np.random.default_rng(np.random.SeedSequence([node['sampler_seed'],epoch])).permutation(len(train))
        started = time.monotonic()
        sums = torch.zeros(3, dtype=torch.float64, device=device)
        for batch, start in enumerate(range(0,len(train),128),1):
            ids = order[start:start+128]
            update = (epoch-1)*steps+batch
            lr = learning_rate(update/steps)
            for group in opt.param_groups:
                group['lr'] = lr
            sums += step(net, opt, train.batch(ids), q[ids], device,
                         verify_route=miniature and update == 1).double() * len(ids)
            if batch % 256 == 0:
                print(f'KD task={task} epoch={epoch}/{epochs} batch={batch}/{steps}', flush=True)
        train_seconds = time.monotonic()-started
        started = time.monotonic()
        metrics = evaluate_probabilities(val.labels, predict(net,val,device=device,batch_size=128))
        row = dict(pass_number=epoch, update=update, learning_rate=lr, validation=metrics,
                   train_seconds=train_seconds, validation_seconds=time.monotonic()-started,
                   losses=dict(zip(('total','ce','kd_t2'), (sums/len(train)).tolist())))
        history.append(row)
        if best is None or selection_key(metrics,update) > selection_key(best['validation'],best['update']):
            best = row
            state = net.native_state()
        print(f'KD validation task={task} epoch={epoch}/{epochs} auc={metrics["macro_ovr_auc"]:.8f} '
              f'best_epoch={best["pass_number"]} miniature={miniature}', flush=True)
    report = c.artifact('MINIATURE' if miniature else 'TRAINING_REPORT',
        parents=dict(spec=spec['content_hash'], teacher=spec['inputs']['manifest']['sha256']),
        task_id=task, node=node, validation_history=history, scientific_fit=not miniature,
        selected_pass=best['pass_number'], validation=best['validation'], deployment='native_HLT')
    return report, state


def validate_report(spec, task, report):
    c.validate(report,'TRAINING_REPORT')
    history = report['validation_history']
    steps = math.ceil(spec['counts']['train']/128)
    if (report['task_id'] != task or report['node'] != c.node(task)
            or report['scientific_fit'] is not True or report['deployment'] != 'native_HLT'
            or report['parents'] != dict(spec=spec['content_hash'], teacher=spec['inputs']['manifest']['sha256'])
            or [r['pass_number'] for r in history] != list(range(1,21))):
        raise ValueError('Incomplete or mismatched KD report')
    for epoch, r in enumerate(history,1):
        loss = r['losses']
        if (r['update'] != steps*epoch or r['learning_rate'] != learning_rate(epoch)
                or r['validation']['rows'] != spec['counts']['validation']
                or not math.isclose(loss['total'], .25*loss['ce']+.75*loss['kd_t2'], abs_tol=2e-7, rel_tol=2e-6)):
            raise ValueError('KD epoch schedule, population or objective differs')
    best = max(history, key=lambda r:selection_key(r['validation'],r['update']))
    if report['selected_pass'] != best['pass_number'] or report['validation'] != best['validation']:
        raise ValueError('Changed validation selection')
    return report
