"""Three independent CE-only baselines on a fixed development population."""
from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from ..jetclass2_delphes.model import model_config, load_weaver_particle_transformer_class
from ..run3_pilot import contracts as files, reporting, sampling
from ..run3_pilot.training import lr
from . import data as d, population as pop


def recipe(mini):
    base = sampling.recipe("pilot")
    keys = ("seed", "batch", "optimizer", "betas", "weight_decay", "eps", "peak_lr", "floor_lr",
            "warmup_epochs", "sampler", "sampling_contract", "sampling_replacement",
            "selection", "pt_sampling", "loss_class_weights")
    return dict({k: base[k] for k in keys}, mode="mini" if mini else "pilot",
                epochs=1 if mini else 20, decay_end_epoch=20, draws_per_epoch=768 if mini else 499968,
                classes=list(d.NAMES), objective="cross_entropy", config=dict(model_config(), num_classes=6),
                precision="fp32", microbatch=32,
                quotas=dict(train=[64]*6 if mini else [398983, 20116, 20106, 19948, 20188, 20659],
                            validation=[48]*6 if mini else [333633, 12503, 12480, 12456, 12720, 13111]))


def _runtime():
    import sys
    import weaver.nn.model.ParticleTransformer as module
    import pkgutil
    factory = pkgutil.get_data("weaver.nn.model", "ParticleTransformer.py")
    if not factory or module.ParticleTransformer is not load_weaver_particle_transformer_class():
        raise ValueError("Cannot identify Weaver factory")
    return dict(weaver_sha256=hashlib.sha256(factory).hexdigest(), python=sys.version,
                packages={k: importlib.metadata.version(k) for k in
                          ("numpy", "scikit-learn", "torch", "scipy", "awkward", "uproot", "weaver-core")},
                cuda=torch.version.cuda)


def sources():
    base = Path(__file__).resolve().parents[1]
    paths = ("jetclass2_trigger/data.py", "jetclass2_trigger/population.py",
             "jetclass2_trigger/training.py", "jetclass2_trigger/report.py",
             "run3_pilot/contracts.py", "run3_pilot/sampling.py", "run3_pilot/reporting.py",
             "run3_pilot/training.py", "run3_pilot/data.py", "jetclass2_delphes/model.py",
             "jetclass2_delphes/schema.py", "jetclass2_delphes/inputs.py", "jetclass2_delphes/reader.py",
             "jetclass2_delphes/split_registry.py", "data/cache_contracts.py", "models/particle_transformer.py")
    return {key: hashlib.sha256((base/key).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for key in paths}


def specification(mini):
    return d.record("SPEC", dict(bundle=pop.BUNDLE), recipe=recipe(mini), sources=sources(),
                    environment=_runtime(), views=list(d.VIEWS), inference="single_view_only")


def logits(net, data, ix, device):
    features, vectors, mask = data.batch(ix, device)
    return net(features, v=vectors, mask=mask).float()


@torch.no_grad()
def predict(net, data, device, batch):
    if data.role != "validation":
        raise PermissionError("Development validation only")
    net.eval()
    out = np.empty((len(data.labels), 6), np.float32)
    for j in range(0, len(out), batch):
        ix = np.arange(j, min(j+batch, len(out)))
        out[ix] = logits(net, data, ix, device).cpu().numpy()
    return out


def _train(net, train, order, opt, r, epoch, device):
    net.train()
    batch = r["batch"]
    steps = len(order)//batch
    total = torch.zeros((), device=device, dtype=torch.float64)
    start = perf_counter()
    for j in range(steps):
        ix = order[j*batch:(j+1)*batch]
        y = torch.from_numpy(train.labels[ix]).to(device)
        opt.param_groups[0]["lr"] = lr(r, (epoch-1)*steps+j+1, steps)
        opt.zero_grad(set_to_none=True)
        for off in range(0, batch, r["microbatch"]):
            sl = slice(off, off+r["microbatch"])
            z = logits(net, train, ix[sl], device)
            loss = F.cross_entropy(z, y[sl], reduction="sum") / batch
            loss.backward()
            total += loss.detach().double()
        torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        opt.step()
        if (j+1) % 500 == 0:
            print(f"Epoch {epoch}, batch {j+1}/{steps}, {perf_counter()-start:.1f}s", flush=True)
    return float(total.item()/steps)


def fit(bundle, root, view, *, mini, device):
    if view not in d.VIEWS or (device.type != "cuda" and not mini):
        raise ValueError("Choose a registered view and use CUDA for pilot fits")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    spec = specification(mini)
    d.write_immutable_json(root/"spec.json", spec)
    folder = root/view
    folder.mkdir(exist_ok=False)
    r = spec["recipe"]
    seed = r["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, val = [pop.load(bundle, role, view, mini) for role in d.ROLES]
    for sample in (train, val):
        if np.bincount(sample.labels, minlength=6).tolist() != r["quotas"][sample.role]:
            raise ValueError("Registered class counts differ")
    net = load_weaver_particle_transformer_class()(**r["config"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=r["peak_lr"], betas=tuple(r["betas"]),
                            weight_decay=r["weight_decay"], eps=r["eps"])
    job = os.environ.get("SLURM_JOB_ID", "local")
    print(f"{view} {r['mode']} | {len(train.ids):,} training, {len(val.ids):,} validation", flush=True)
    rows = []
    best = None
    parents = dict(spec=spec["content_hash"])
    for epoch in range(1, r["epochs"]+1):
        t0 = perf_counter()
        ix = sampling.order(train, r, epoch)
        if len(ix) % r["batch"] or np.bincount(train.labels[ix]).tolist() != [len(ix)//6]*6:
            raise ValueError("Unequal TRAIN draws")
        loss = _train(net, train, ix, opt, r, epoch, device)
        t1 = perf_counter()
        z = predict(net, val, device, r["microbatch"])
        metrics = reporting.metrics(val.labels, z)
        row = d.record("EPOCH", parents.copy(), view=view, epoch=epoch, job=job,
                       train_ce=loss, validation=metrics, train_seconds=t1-t0,
                       validation_seconds=perf_counter()-t1,
                       order_sha256=hashlib.sha256(train.ids[ix].tobytes()).hexdigest(),
                       unique_jets=len(np.unique(ix)))
        d.write_immutable_json(folder/f"epoch_{epoch:02}.json", row)
        rows.append(row)
        parents["previous"] = row["content_hash"]
        if best is None or reporting.selection(row) > reporting.selection(best):
            best = row
            selected = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            selected_z = z.copy()
        print(f"{view} epoch {epoch} CE {loss:.5f} | validation AUC {metrics['macro_ovr_auc']:.8f}"
              f" accuracy {metrics['accuracy']:.6f}", flush=True)
    checkpoint = files.save_state(folder/"selected.pt", dict(view=view, epoch=best["epoch"],
                                  spec=spec["content_hash"], model=selected))
    state = files.load_state(folder, checkpoint, "selected.pt")
    net.load_state_dict(state["model"], strict=True)
    if not np.array_equal(predict(net, val, device, r["microbatch"]), selected_z):
        raise ValueError("Selected checkpoint replay differs")
    predictions = files.save_arrays(folder/"validation.npz", dict(ids=val.ids, logits=selected_z,
                                     pt=val.pt, labels=val.labels))
    gpu = device.type == "cuda"
    result = d.record("FIT", dict(spec=spec["content_hash"], selected=best["content_hash"],
                                  last=rows[-1]["content_hash"]), view=view, epoch=best["epoch"],
                      job=job, checkpoint=checkpoint, predictions=predictions,
                      validation=best["validation"], seconds=perf_counter()-start,
                      gpu=torch.cuda.get_device_name() if gpu else None,
                      peak_bytes=torch.cuda.max_memory_reserved() if gpu else 0)
    d.write_immutable_json(folder/"training_report.json", result)
    return result


def accept(root):
    """Require finished technical fits with measured memory and replay, irrespective of metric values."""
    from . import report
    spec = specification(True)
    results = d.read(root/"results.json", d.PREFIX+"RESULTS/v1")
    if results["mode"] != "mini" or results["parents"]["spec"] != spec["content_hash"]:
        raise ValueError("Unrelated technical run")
    for view in d.VIEWS:
        f, _, _ = report._selected(root, spec, view)
        if results["parents"][view] != f["content_hash"]:
            raise ValueError("Mismatched technical fit")
        if os.environ.get("SLURM_JOB_ID") and (not torch.cuda.is_available() or
                f["gpu"] != torch.cuda.get_device_name() or f["job"] == "local" or
                not 0 < f["peak_bytes"] < torch.cuda.get_device_properties(0).total_memory * .90):
            raise RuntimeError("Review technical GPU allocation and memory before pilot fits")
        print(f"{view} check {f['seconds']:.1f}s, peak reserved {f['peak_bytes']/2**30:.2f} GiB",
              flush=True)
    print("Technical miniature passed", flush=True)
