"""Full Run2 fits with epoch restart, scratch teacher banks and native-only exports.

Adapted from run3_pilot/training.py; donor lineage is in LEGACY_SOURCE_MAP.md.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch

from ..data.cache_contracts import atomic_publish_bytes, load_npz_arrays
from . import contracts as c, data as population, sampling, ema
from ..run3_pilot import objectives, reporting
from ..run3_pilot.model import PilotFit


def lr(recipe, update, steps):
    warmup = recipe["warmup_epochs"] * steps
    peak, floor = recipe["peak_lr"], recipe["floor_lr"]
    if update <= warmup:
        return peak * update / warmup
    t = (update - warmup) / (recipe["decay_end_epoch"] * steps - warmup)
    return floor + .5 * (peak-floor) * (1 + math.cos(math.pi*t))


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _trim(net, values=None):
    # Weaver's warmup counters are nonpersistent buffers.
    counters = {k: v for k, v in net.named_buffers() if k.endswith("._counter")}
    if values is not None:
        if counters.keys() != values.keys():
            raise ValueError("Sequence trimmer state differs")
        for key, buf in counters.items():
            buf.copy_(values[key])
    return {k: v.detach().cpu().clone() for k, v in counters.items()}


@torch.no_grad()
def predict(native, dataset, device, batch, *, export=False):
    if dataset.role != ("train" if export else "validation"):
        raise PermissionError("Only TRAIN teacher exports and validation predictions are allowed")
    native.eval()
    n = len(dataset.ids)
    outputs = np.empty((n, 6), np.float32)
    if export:
        features = np.empty((n, 128), np.float32)
    for j in range(0, n, batch):
        ix = slice(j, j+batch)
        x = dataset.batch(ix, device)
        if export:
            z = native.encode(*x)
            features[ix] = z.cpu().numpy()
            values = native.classifier(z)
        else:
            values = native(*x)
        outputs[ix] = values.cpu().numpy()
    if not np.isfinite(outputs).all():
        raise ValueError("Nonfinite pilot predictions")
    arrays = dict(identities=dataset.ids, labels=dataset.labels, logits=outputs)
    if export:
        targets, mean, scale = objectives.standardize(features)
        arrays.update(targets=targets, mean=mean, scale=scale)
    return arrays


def _epoch(net, optimizer, stage, train, banks, matching, recipe, epoch, device, average=None):
    start = monotonic()
    net.train()
    _seed(recipe["seed"] + epoch)
    order = sampling.order(train, recipe, epoch)
    neg_rng = np.random.default_rng([recipe["seed"], epoch, 1])
    batch = recipe["batch"]
    steps = math.ceil(len(order) / batch)
    summed = {}
    for step, offset in enumerate(range(0, len(order), batch), start=1):
        ix = order[offset:offset+batch]
        update = (epoch-1)*steps+step
        for group in optimizer.param_groups:
            group["lr"] = lr(recipe, update, steps)
        optimizer.zero_grad(set_to_none=True)
        groups = train.batch(ix, device)
        y = torch.as_tensor(train.labels[ix], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = net(*groups)
        total, terms = objectives.objective(stage, outputs, y, banks, ix, recipe, update/steps,
                                            matching=matching, rng=neg_rng)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        optimizer.step()
        if average is not None:
            average.update(net.native)
        for key, val in dict(terms, total=total).items():
            summed[key] = summed.get(key, 0.) + len(ix)*val.detach().double()
        if step % 256 == 0 or step == steps:
            print(f"{stage} epoch {epoch} step {step}/{steps} elapsed {monotonic()-start:.1f}s", flush=True)
    return {k: float(v/len(order)) for k, v in summed.items()}


def _parents(spec, cache, teachers):
    return dict(spec=spec["content_hash"], population=cache["content_hash"],
                **{k: v["content_hash"] for k, v in teachers.items()})


def completed(spec, cache, stage, seen=None):
    """Check the dependency chain, including the selected native prediction and bank refs."""
    if seen is None:
        seen = {}
    if stage in seen:
        return seen[stage]
    teachers = {k: completed(spec, cache, k, seen) for k in c.TEACHERS[stage]}
    folder = Path(spec["root"]) / stage
    result = c.read(folder / "training_report.json", "FIT", _parents(spec, cache, teachers))
    if (result["stage"] != stage or result["epochs"] != spec["recipe"]["epochs"]
            or result["view"] != c.VIEWS[stage] or not 1 <= result["epoch"] <= result["epochs"]):
        raise ValueError("Incorrect fit binding")
    rows, _ = _restore(folder, result["parents"], spec["recipe"], stage)
    if len(rows) != result["epochs"] or result["last_epoch"] != rows[-1]["content_hash"]:
        raise ValueError("Incomplete epoch history")
    selected = max(rows, key=reporting.selection)
    if (result["selected"] != selected["content_hash"] or result["epoch"] != selected["epoch"]
            or result["validation"] != selected["validation"]):
        raise ValueError("Selection differs from the registered validation rule")
    for key, name in (("checkpoint", "selected.pt"), ("predictions", "validation.npz")):
        c.verified(folder, result[key], name)
    if (result["bank"] is None) != (stage == "DE000"):
        raise ValueError("Unexpected teacher bank")
    if result["bank"] is not None:
        c.verified(Path(spec["cache"])/"targets"/stage, result["bank"], "train_targets.npz")
    if ema.enabled(spec):
        for row in rows:
            _ema_epoch(row,spec["recipe"])
        selected_ema=max(rows,key=lambda row:reporting.selection(dict(epoch=row["epoch"],validation=row["ema"]["validation"])))
        companion=result["ema"]
        c.validate_content_hash(companion,expected_contract=c.PREFIX+"EMA_FIT/v1")
        if (companion["parents"]!=dict(result["parents"],epoch=selected_ema["content_hash"])
                or companion["policy"]!=ema.policy() or companion["epoch"]!=selected_ema["epoch"]
                or companion["stage"]!=stage or companion["updates"]!=selected_ema["ema"]["updates"]
                or companion["validation"]!=selected_ema["ema"]["validation"]
                or companion["native_replay_exact"] is not True):
            raise ValueError("Native EMA selected fit differs")
        c.verified(folder,companion["checkpoint"],"selected_ema.pt")
        c.verified(folder,companion["predictions"],"validation_ema.npz")
    seen[stage] = result
    return result


def _ema_epoch(row,recipe):
    return ema.validate_epoch(row,recipe)


def _restore(folder, parents, recipe, stage):
    rows = []
    previous = dict(parents)
    for i in range(1, recipe["epochs"] + 1):
        path = folder / f"epoch_{i:02d}.json"
        if not path.exists():
            break
        row = c.read(path, "EPOCH", previous)
        if row["epoch"] != i or row["stage"] != stage:
            raise ValueError("Invalid epoch history")
        if recipe["sampler"] == sampling.SAMPLER:
            sampling.validate_evidence(row["sampling"], recipe, i)
        rows.append(row)
        previous = dict(parents, previous=row["content_hash"])
    return rows, previous


def _checkpoint(folder, row):
    state = c.load_state(folder, row["checkpoint"], f"epoch_{row['epoch']:02d}.pt")
    if (state["parents"] != row["parents"] or state["epoch"] != row["epoch"]
            or state["stage"] != row["stage"]):
        raise ValueError("Unexpected checkpoint binding")
    return state


def fit(spec, cache, stage, device, job, *, stop_after_epoch=None):
    start = monotonic()
    root = Path(spec["root"])
    folder = root / stage
    if (folder / "training_report.json").exists():
        return completed(spec, cache, stage)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    recipe = spec["recipe"]
    if stop_after_epoch is not None:
        allowed=(recipe["mode"]=="mini" and stop_after_epoch==1 and stage=="M0HLT") or (
            recipe["mode"]=="full" and stop_after_epoch in (5,10,15) and stage in c.STAGES)
        if not allowed:
            raise ValueError("Unregistered epoch-boundary job chunk")
    seen = {}
    teachers = {name: completed(spec, cache, name, seen) for name in c.TEACHERS[stage]}
    parents = _parents(spec, cache, teachers)
    train = population.load(spec, cache, stage, "train")
    val = population.load(spec, cache, stage, "validation")
    if np.intersect1d(train.ids, val.ids, assume_unique=True).size:
        raise ValueError("TRAIN/validation overlap")
    banks = {}
    for name, teacher in teachers.items():
        path = Path(spec["cache"])/"targets"/name/teacher["bank"]["name"]
        banks[name] = objectives.teacher_bank(train, load_npz_arrays(path), device)
    matching = None
    if stage == "DE000":
        matching = objectives.OfflineMatching(train, banks["OFFLINE"][0], recipe["contrastive"])
    _seed(recipe["seed"])
    net = PilotFit(stage).to(device)
    average=ema.Average(net.native) if ema.enabled(spec) else None
    optimizer = torch.optim.AdamW(net.parameters(), lr=recipe["peak_lr"], betas=tuple(recipe["betas"]),
                                  eps=recipe["eps"], weight_decay=recipe["weight_decay"])
    rows, previous = _restore(folder, parents, recipe, stage)
    if recipe["sampler"] == sampling.SAMPLER:
        for row in rows:
            if row["sampling"] != sampling.evidence(train, recipe, row["epoch"]):
                raise ValueError("Balanced epoch identity order changed")
    if rows:
        state = _checkpoint(folder, rows[-1])
        net.load_state_dict(state["net"])
        _trim(net, state["trim"])
        optimizer.load_state_dict(state["optimizer"])
        if average is not None:
            for row in rows:
                _ema_epoch(row,recipe)
            average.restore(state["ema"],ema.updates(recipe,rows[-1]["epoch"]))
        del state
    if stop_after_epoch is not None and len(rows)>=stop_after_epoch:
        return None
    for epoch in range(len(rows)+1, recipe["epochs"]+1):
        begin = monotonic()
        losses = _epoch(net, optimizer, stage, train, banks, matching, recipe, epoch, device,average)
        trained = monotonic()
        pred = predict(net.native, val, device, recipe["batch"])
        metrics = reporting.metrics(val.labels, pred["logits"])
        recovered = {}
        if stage == "DE000":
            for key in ("accuracy", "macro_ovr_auc"):
                recovered[key] = reporting.recovery(metrics[key], seen["M0HLT"]["validation"][key],
                                                    seen["OFFLINE"]["validation"][key])
        raw_elapsed=monotonic()
        ema_metrics=None;ema_recovered={}
        if average is not None:
            if average.updates!=ema.updates(recipe,epoch):
                raise ValueError("Native EMA update count differs")
            ema_pred=predict(average.model,val,device,recipe["batch"])
            ema_metrics=reporting.metrics(val.labels,ema_pred["logits"])
            del ema_pred
            if stage=="DE000":
                for key in ("accuracy","macro_ovr_auc"):
                    ema_recovered[key]=reporting.recovery(ema_metrics[key],seen["M0HLT"]["ema"]["validation"][key],
                                                          seen["OFFLINE"]["ema"]["validation"][key])
        elapsed = monotonic()
        state = dict(net=net.state_dict(), trim=_trim(net), optimizer=optimizer.state_dict(),
                     parents=previous, stage=stage, epoch=epoch)
        if average is not None:
            state["ema"]=average.state()
        checkpoint = c.save_state(folder / f"epoch_{epoch:02d}.pt", state)
        checkpoint_seconds=monotonic()-elapsed
        exposure = {}
        if average is not None:
            exposure["ema"]=c.record("EMA_EPOCH",previous,policy=ema.policy(),stage=stage,epoch=epoch,
                                      updates=average.updates,checkpoint=checkpoint,validation=ema_metrics,
                                      recovery_pct=ema_recovered,validation_seconds=elapsed-raw_elapsed)
        if recipe["sampler"] == sampling.SAMPLER:
            exposure["sampling"] = sampling.evidence(train, recipe, epoch)
            print(f"{stage} epoch {epoch} class exposures {exposure['sampling']['class_exposures']} "
                  f"unique jets {exposure['sampling']['unique_jets']}", flush=True)
        row = c.publish(folder / f"epoch_{epoch:02d}.json", "EPOCH", previous,
                        stage=stage, epoch=epoch, job=job, losses=losses, validation=metrics,
                        recovery_pct=recovered,
                        checkpoint=checkpoint, train_seconds=trained-begin, validation_seconds=elapsed-trained,
                        checkpoint_seconds=checkpoint_seconds,
                        **exposure)
        rows.append(row)
        previous = dict(parents, previous=row["content_hash"])
        detail = ""
        if recovered:
            auc = recovered["macro_ovr_auc"]
            detail = " AUC recovery " + ("n/a" if auc is None else f"{auc:.2f}%")
        print(f"{stage} epoch {epoch} validation AUC {metrics['macro_ovr_auc']:.8f} "
              f"accuracy {metrics['accuracy']:.6f} CE {metrics['cross_entropy']:.6f}{detail}", flush=True)
        if ema_metrics is not None:
            print(f"{stage} epoch {epoch} EMA validation AUC {ema_metrics['macro_ovr_auc']:.8f} "
                  f"accuracy {ema_metrics['accuracy']:.6f} CE {ema_metrics['cross_entropy']:.6f}",flush=True)
        if stop_after_epoch==epoch:
            return None
    selected_begin=monotonic()
    selected = max(rows, key=reporting.selection)
    state = _checkpoint(folder, selected)
    net.load_state_dict(state["net"])
    _trim(net, state["trim"])
    del optimizer, state
    # Reload the exact standalone native payload, including trimming state, before export.
    selected_ref = c.save_state(folder / "selected.pt", dict(
        state=net.native.state_dict(), trim=_trim(net.native), epoch=selected["epoch"], stage=stage,
        parents=dict(epoch=selected["content_hash"])))
    reference = predict(net.native, val, device, recipe["batch"])
    native = PilotFit(stage).native.to(device)
    payload = c.load_state(folder, selected_ref, "selected.pt")
    native.load_state_dict(payload["state"])
    _trim(native, payload["trim"])
    predictions = predict(native, val, device, recipe["batch"])
    if (not np.array_equal(reference["logits"], predictions["logits"])
            or reporting.metrics(val.labels, predictions["logits"]) != selected["validation"]):
        raise ValueError("Selected native validation replay differs")
    pred_ref = c.save_arrays(folder / "validation.npz", predictions)
    selected_replay_seconds=monotonic()-selected_begin
    bank_ref = None
    begin = monotonic()
    if stage != "DE000":
        bank = predict(native, train, device, recipe["batch"], export=True)
        bank_ref = c.save_arrays(Path(spec["cache"])/"targets"/stage/"train_targets.npz", bank)
    export_seconds=monotonic()-begin
    extra={}
    if average is not None:
        begin=monotonic()
        selected_ema=max(rows,key=lambda row:reporting.selection(dict(epoch=row["epoch"],validation=row["ema"]["validation"])))
        state=_checkpoint(folder,selected_ema)
        average.restore(state["ema"],ema.updates(recipe,selected_ema["epoch"]))
        del state
        ema_ref=c.save_state(folder/"selected_ema.pt",dict(state=average.model.state_dict(),trim=_trim(average.model),
                            epoch=selected_ema["epoch"],stage=stage,readout="ema",policy=ema.policy(),updates=average.updates,
                            parents=dict(epoch=selected_ema["content_hash"])))
        reference=predict(average.model,val,device,recipe["batch"])
        payload=c.load_state(folder,ema_ref,"selected_ema.pt")
        native.load_state_dict(payload["state"])
        _trim(native,payload["trim"])
        predictions=predict(native,val,device,recipe["batch"])
        if (not np.array_equal(reference["logits"],predictions["logits"])
                or reporting.metrics(val.labels,predictions["logits"])!=selected_ema["ema"]["validation"]):
            raise ValueError("Selected EMA native validation replay differs")
        ema_pred_ref=c.save_arrays(folder/"validation_ema.npz",predictions)
        selected_replay_seconds+=monotonic()-begin
        extra["ema"]=c.record("EMA_FIT",dict(parents,epoch=selected_ema["content_hash"]),
                              policy=ema.policy(),stage=stage,epoch=selected_ema["epoch"],updates=average.updates,
                              checkpoint=ema_ref,predictions=ema_pred_ref,validation=selected_ema["ema"]["validation"],
                              native_replay_exact=True)
    peak = torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
    return c.publish(folder / "training_report.json", "FIT", parents,
                     stage=stage, view=c.VIEWS[stage], job=job, epoch=selected["epoch"], epochs=len(rows),
                     selected=selected["content_hash"], last_epoch=rows[-1]["content_hash"],
                     checkpoint=selected_ref, predictions=pred_ref, bank=bank_ref,
                     validation=selected["validation"], gpu_reserved_bytes=peak,
                     native_replay_exact=True,
                     selected_replay_seconds=selected_replay_seconds,
                     gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                     host_array_bytes=sum(a.nbytes for ds in (train,val) for a in ds.arrays.values()),
                     train_seconds=sum(r["train_seconds"] for r in rows),
                     validation_seconds=sum(r["validation_seconds"] for r in rows),
                     checkpoint_seconds=sum(r.get("checkpoint_seconds",0.) for r in rows),
                     export_seconds=export_seconds, seconds=monotonic()-start,
                     epoch_checkpoint_bytes=max(r["checkpoint"]["bytes"] for r in rows),
                     native_checkpoint_bytes=selected_ref["bytes"],validation_prediction_bytes=pred_ref["bytes"],**extra)


def summarize(spec, cache):
    root = Path(spec["root"])
    results = {}
    for stage in c.STAGES:
        completed(spec, cache, stage, results)
    ids = labels = None
    for stage, r in results.items():
        a = load_npz_arrays(root / stage / "validation.npz")
        if ids is not None and (not np.array_equal(ids, a["identities"])
                                or not np.array_equal(labels, a["labels"])):
            raise ValueError("Paired validation identities or labels differ")
        ids, labels = a["identities"], a["labels"]
        if reporting.metrics(labels, a["logits"]) != r["validation"]:
            raise ValueError("Saved validation metrics differ")
    summary = reporting.comparison(results)
    text = reporting.display(summary)
    if spec["recipe"]["sampler"] == sampling.SAMPLER:
        text = ("Equal-class TRAIN sampling with replacement | "
                f"{sampling.draws(spec['recipe']):,} exposures per epoch | validation unchanged\n" + text)
    atomic_publish_bytes(root / "results.txt", text.encode())
    print(text, flush=True)
    if ema.enabled(spec):
        for stage,r in results.items():
            a=load_npz_arrays(c.verified(root/stage,r["ema"]["predictions"],"validation_ema.npz"))
            if (not np.array_equal(ids,a["identities"]) or not np.array_equal(labels,a["labels"])
                    or reporting.metrics(labels,a["logits"])!=r["ema"]["validation"]):
                raise ValueError("Paired EMA validation predictions differ")
        ema_summary=reporting.comparison({stage:r["ema"] for stage,r in results.items()})
        ema_text="EMA readout | recovery uses matching EMA anchors\n"+reporting.display(ema_summary)
        c.publish(root/"results_ema.json","EMA_RESULTS",_parents(spec,cache,results),
                  mode=spec["recipe"]["mode"],policy=ema.policy(),validation_rows=len(ids),**ema_summary)
        atomic_publish_bytes(root/"results_ema.txt",ema_text.encode())
        print(ema_text,flush=True)
    return c.publish(root / "results.json", "RESULTS", _parents(spec, cache, results),
                     mode=spec["recipe"]["mode"], validation_rows=len(ids), **summary)
