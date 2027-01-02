"""One global AdamW update per four replicas. Shared by qualification and science."""
import time

import numpy as np
import torch

from ..run2_campaign import sampling
from ..run3_hydra import banks, contracts as c, native, paired, restart, training
from ..run3_pilot import objectives, reporting


class HostTarget:
    """Only the normalized retrieval table needs to remain on CUDA."""
    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        return self.tensor.index_select(0, index.cpu()).to(index.device)


def attach(net, train, loaded, cfg, device):
    host = banks.attach(net.spec, train, loaded, torch.device("cpu"))
    match = None
    if net.spec.student:
        match = objectives.OfflineMatching(train, host["OFFLINE"][0], cfg["contrastive"])
        match.keys = match.keys.to(device)
    return {k: tuple(HostTarget(t) for t in pair) for k, pair in host.items()}, match


def journal(path, source, parents, cfg, miniature, train):
    # The binary restart/epoch envelope is shared. Its ancestry starts at
    # the Run 2 spec, authenticated inputs and physical teacher resolutions.
    scope = "technical" if miniature else "development_validation"
    log = restart.Journal(path, scope, source, parents, cfg)
    size = len(list(log.epochs.glob("*.json")))
    c.require(size <= cfg["epochs"] and log.steps == cfg["steps_per_epoch"], "Bad update clock")
    log.scan(train, [sampling.evidence(train, cfg, i+1) for i in range(size)])
    return log


def epoch(net, opt, train, val, base, match, cfg, i, devices, winner, trace=False):
    steps = cfg["steps_per_epoch"]
    net.train()
    restart.seed(cfg["seed"] + i)
    order = sampling.order(train, cfg, i)
    proof = sampling.evidence(train, cfg, i, order)
    sampling.validate_evidence(proof, cfg, i)
    rng = np.random.default_rng([cfg["seed"], i, 1])
    sums, timings, history = {}, [], []
    begin = time.monotonic()
    for j, start in enumerate(range(0, len(order), 128), 1):
        ix = order[start:start+128]
        c.require(len(ix) == (64 if j == steps else 128), "Incorrect final batch or update count")
        before = time.monotonic()
        stats, diagnostics = training.update(
            net, opt, train, ix, base, match, rng, cfg, (i-1)*steps+j, steps, devices,
            diagnose=j == 1 and i in cfg["probes"])
        if j == 1:
            probes = diagnostics
            if net.spec.name == "C03" and i in cfg["probes"]:
                paired.detached(probes)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.) + v.double()*len(ix)
        timings.append(time.monotonic()-before)
        if trace:
            history.append(paired.trace(net, opt, rng))
        if j % 512 == 0 or j == steps:
            print(f"{net.spec.name} epoch={i} step={j}/{steps} loss={stats['total'].item():.6g} "
                  f"elapsed={time.monotonic()-begin:.1f}s", flush=True)
    train_s = time.monotonic() - begin
    metrics, logits, audit = training.validation(net, val, devices)
    elapsed = time.monotonic()-begin-train_s
    row = dict(epoch=i, validation=metrics)
    if winner is None or reporting.selection(row) > reporting.selection(winner):
        winner = dict(**row, selected=native.snapshot(net.selected), logits=torch.from_numpy(logits))
    means = {k: (v/len(order)).cpu().tolist() for k, v in sums.items()}
    summary = dict(means=means, probes=probes, audit=audit, gradients_finite=True,
                   cosine_nonzero={k: means[k][0]/means[k][1] if means[k][1] else None
                                   for k, _ in net.spec.terms if isinstance(means.get(k), list)},
                   loss_sums={k: v.item() for k, v in sums.items() if k.startswith("weighted_") or k == "total"},
                   draws=len(order), train_seconds=train_s, validation_seconds=elapsed, trace=history,
                   step_seconds=dict(first=timings[0], tail=timings[-1],
                                     steady_median=float(np.median(timings[1:-1])),
                                     steady_max=max(timings[1:-1])))
    return winner, rng, proof, metrics, summary


def fit(create, train, val, loaded, log, devices, *, miniature, guard):
    net = create().to(devices[0])
    cfg = log.cfg
    opt = training.optimizer(net, cfg)
    winner = log.recover(net, opt, np.random.default_rng())
    base, match = attach(net, train, loaded, cfg, devices[0])
    trace = miniature and net.spec.name in paired.PAIR
    for i in range(len(log.chain)+1, cfg["epochs"]+1):
        result = epoch(net, opt, train, val, base, match, cfg, i, devices, winner, trace)
        if trace and i == 2:
            # Compare the uninterrupted trajectory to a newly constructed
            # model and optimizer restored only from committed epoch one.
            ref = result[4]["trace"]
            original = c.digest(paired.fingerprint(result[0]))
            net = create().to(devices[0])
            opt = training.optimizer(net, cfg)
            prev = log.recover(net, opt, np.random.default_rng())
            result = epoch(net, opt, train, val, base, match, cfg, i, devices, prev, True)
            paired.compare(ref, result[4]["trace"])
            c.require(c.digest(paired.fingerprint(result[0])) == original,
                      "Winner changed across restart")
            result[4]["restart_exact"] = True
        winner, rng, proof, metrics, summary = result
        guard()
        log.commit(net, opt, rng, winner, proof, metrics, summary)
        print("Committed", net.spec.name, i, "best", winner["epoch"],
              "AUC", metrics["macro_ovr_auc"], flush=True)
    return winner
