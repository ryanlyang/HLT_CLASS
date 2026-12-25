"""Original native fit first; removable graph projection on the same forward."""
import torch
from torch import nn
from torch.nn import functional as F

from ..run3_hydra.graphs import GraphTeacher
from ..run3_hydra.native import initialization


def teacher():
    seeds = {}
    with initialization(seeds, 'graph', 'T02', 128):
        net = GraphTeacher(tree=True)
    net.t02_initialization = seeds
    return net


def student():
    # Delayed import permits graph preparation without installed Weaver.
    from ..run3_pilot.model import PilotFit
    net = PilotFit('DE000')
    seeds = {}
    with initialization(seeds, 'student', 'T02.E', 128):
        net.graph_projection = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
    net.t02_initialization = seeds
    return net


def graph_term(net, outputs, target, coefficient):
    with torch.autocast(outputs[1].device.type, enabled=False):
        estimate = net.graph_projection(outputs[1].float())
        raw = F.smooth_l1_loss(estimate, target.float(), beta=1., reduction='mean')
        loss = coefficient*raw
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite graph supervision')
    return loss, raw
