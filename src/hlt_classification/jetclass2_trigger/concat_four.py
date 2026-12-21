"""Four-rank Matched CONCAT teacher and the two fits that consume its bank."""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import data as d, four_students as four, recovery as one


STAGES = ("CONCAT", "DE050", "DE000")
DIRECT_SOURCE = "99d56a7d00b44f02d716f8e794d174751144aa51b83e6c6faaa41548c9dc2e5b"
DIRECT_MINI = "a343e7a0d38f02019d661d575df65da3f0df8e2818de7685ccaae5d9efc136de"
# Largest sum of squared lengths in any scheduled group of 32, also
# containing the longest TRAIN jet. Only the shape is used for the probe.
TRAIN_LENGTHS = (63, 471, 48, 27, 216, 100, 50, 51, 94, 148, 134, 87, 199, 59, 84, 122,
                 65, 117, 158, 88, 184, 81, 183, 122, 25, 170, 89, 99, 140, 162, 34, 124)
# Upper bound on validation width and number of real pairs, using no validation values.
EVAL_LENGTHS = (588,) + (127,)*31


def capacity_batch(train, lengths, device):
    if train.role != "train" or len(lengths) != four.MICRO:
        raise ValueError("Expected one TRAIN microbatch")
    x, v, mask = train.batch(np.arange(four.MICRO), device)
    slots = torch.arange(max(lengths), device=device)[None, None, :]
    visible = slots < torch.tensor(lengths, device=device)[:, None, None]
    indices = slots % mask.long().sum(-1, keepdim=True)
    features = x.gather(2, indices.expand(-1, x.size(1), -1)).masked_fill(~visible, 0)
    features[:, 17:18].masked_fill_(~visible, -1)
    vectors = v.gather(2, indices.expand(-1, 4, -1)).masked_fill(~visible, 0)
    return features, vectors, visible


def _capacity(rank, device, train, recipe):
    # Separate optimizer and network. Never used to initialize the scientific fit.
    net = DistributedDataParallel(one.model("CONCAT", recipe).to(device), device_ids=[rank],
                                  broadcast_buffers=False, gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(net.parameters(), lr=recipe["peak_lr"])
    x, v, mask = capacity_batch(train, TRAIN_LENGTHS, device)
    loss = net(x, v=v, mask=mask).square().mean()
    if not torch.isfinite(loss):
        raise ValueError("Invalid training capacity check")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.eval()
    with torch.no_grad():
        x, v, mask = capacity_batch(train, EVAL_LENGTHS, device)
        if not torch.isfinite(net.module(x, v=v, mask=mask)).all():
            raise ValueError("Invalid evaluation capacity check")


def check_capacity(rank, device, scratch, refs, spec):
    train, _, _ = four.mapped(scratch, refs, "CONCAT", device)
    torch.cuda.reset_peak_memory_stats(device)
    _capacity(rank, device, train, spec["recipe"])
    peak = torch.tensor(torch.cuda.max_memory_reserved(device), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"CONCAT width 471 train / 588 eval peak {peak.item()/2**30:.3f} GiB per card", flush=True)
    if peak.item() >= .9*torch.cuda.get_device_properties(device).total_memory:
        raise RuntimeError("Insufficient CONCAT memory margin")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


class Lineage(four.Lineage):
    stages = STAGES
    inherited = ("M0HLT", "OFFLINE")

    def __init__(self, phase1, previous, root, spec, old, direct, prior_spec):
        super().__init__(phase1, previous, root, spec, old)
        self.direct = four.Lineage(phase1, previous, direct, prior_spec, old)

    def selected(self, name):
        if name != "DirectKD":
            return super().selected(name)
        prior = self.direct
        if d.read(prior.root/"spec.json", d.PREFIX+"FOUR_SPEC/v1") != prior.spec:
            raise ValueError("Different DirectKD campaign")
        fit = prior.selected(name)
        expected = "367875" if self.spec["recipe"]["mode"] == "mini" else "367881"
        if one._job() != "local" and fit[0]["job"] != expected:
            raise ValueError("Unexpected DirectKD checkpoint producer")
        return fit


def registration(previous, direct, root, mini, source):
    old = four.original_spec(previous, mini, source)
    local = one._job() == "local"
    if local and not mini:
        raise PermissionError("Local miniature only")
    previous_source = source if local else DIRECT_SOURCE
    prior = four.student_spec(old, previous_source, None if mini else DIRECT_MINI)
    parents = dict(source=source, original=old["content_hash"], direct=prior["content_hash"],
                   bundle=four.pop.BUNDLE, baseline=old["parents"]["baseline"])
    if not mini:
        technical, _, _ = registration(previous.parent/"mini", direct.parent/"mini",
                                         root.parent/"mini", True, source)
        result = d.read(root.parent/"mini/results.json", d.PREFIX+"FOUR_RESULTS/v1")
        if (result["parents"]["spec"] != technical["content_hash"]
                or result["job"] != one._bound_job(root.parent/"mini", technical, "mini")):
            raise ValueError("Incorrect four-card CONCAT acceptance")
        parents["acceptance"] = result["content_hash"]
    spec = d.record("FOUR_CONCAT_SPEC", parents, recipe=old["recipe"], stages=list(STAGES),
                    ranks=4, profile=prior["profile"], rng=prior["rng"],
                    inherited=["OFFLINE", "M0HLT", "DirectKD"], scope="development_validation")
    return spec, old, prior


def run(task, bundle, phase1, previous, out, source, direct, *, backend="nccl"):
    if task not in ("mini", *STAGES, "report"):
        raise ValueError("Unregistered CONCAT task")
    mini = task == "mini"
    mode = "mini" if mini else "pilot"
    if backend == "nccl" and (not one._job().isdigit() or os.environ["SLURM_JOB_NODELIST"] == "gpu1904"):
        raise PermissionError("Unexpected CONCAT allocation")
    root = out/mode
    spec, old, prior = registration(previous/mode, direct/mode, root, mini, source)
    one.check_worker(root, spec, task)
    lineage = Lineage(phase1/mode, previous/mode, root, spec, old, direct/mode, prior)
    for stage in STAGES:
        if mini or task == stage:
            four.fit_stage(bundle, lineage, stage, backend)
    if mini or task == "report":
        four.summarize(lineage)
