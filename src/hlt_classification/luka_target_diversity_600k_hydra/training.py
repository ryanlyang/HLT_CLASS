"""Whole-fit epoch loop, independent RAW/EMA selection and exact committed resume."""
from dataclasses import dataclass
from pathlib import Path
import random
import time
import numpy as np
import torch

from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import artifacts as a,contracts as c,registry as r,teacher_models,native,architecture
from . import metrics,readouts,inference,diagnostics,parallel
from .students import Student
from .kernel import Kernel,cpu
from .checkpoints import Store
from .initialization import seeds,teacher_seeds,state_hash,isolated


@dataclass(frozen=True)
class Budget:
    epochs: int = 20
    draws: int = c.DRAWS
    technical: bool = False

    def validate(self):
        if (type(self.epochs) is not int or not 1 <= self.epochs <= 20
                or type(self.draws) is not int or not 64 <= self.draws <= c.DRAWS or self.draws%64
                or type(self.technical) is not bool
                or (not self.technical and (self.epochs != 20 or self.draws != c.DRAWS))):
            raise ValueError("Scientific budgets are fixed; miniature budgets must be disposable")


def new_model(task):
    row = r.cell(task)
    return Student(row["configuration"],row["seed"]) if row["role"] == "student" else teacher_models.new(task)


def _select(selected, name, epoch, updates, measured, probabilities, state):
    old = selected.get(name)
    if old is None or metrics.selection_key(measured,updates) < metrics.selection_key(old["metrics"],old["update"]):
        selected[name] = dict(epoch=epoch,update=updates,metrics=measured,
            probabilities=probabilities.copy(),state=cpu(state))


def fit(task, root, train, validation, banks, *, parents, job_id, device, budget=Budget(), after_epoch=None):
    budget.validate()
    if after_epoch is not None and not budget.technical:
        raise PermissionError("Scientific training has no callback or quality-based early stop")
    if train.role != "train" or validation.role != "validation" or train.task != task or validation.task != task:
        raise PermissionError("Whole-fit role/task capability differs")
    if not budget.technical:
        from .execution import check_fit_entry
        check_fit_entry(root,task,job_id,parents)
    root = Path(root)
    row = r.cell(task)
    net = new_model(task).to(device)
    arch = architecture.bind(task,net,source_hash=parents["source"],technical=budget.technical)
    table = seeds(row["seed"]) if row["role"] == "student" else teacher_seeds(task)
    sampler = BalancedSampler(train.labels,train.pt,seed=table["sampler"])
    first = sampler.draw(1,draws=budget.draws)
    initialization = c.artifact("INITIALIZATION",parents=dict(source=parents["source"],architecture=arch["content_hash"]),
        technical=budget.technical,task=task,seed_table=table,state_hash=state_hash(net),
        auxiliary_seed_table=getattr(net,"auxiliary_seed_table",{}),
        native_hash=state_hash(net.mod) if hasattr(net,"mod") else None,
        tensor_copy_keys=getattr(net,"initialization_copy_keys",[]),
        tensor_copy_source_hash=getattr(net,"initialization_copy_source_hash",None),
        tensor_copies=getattr(net,"tensor_copies",{}),
        first_draws=sampler.evidence(first),
        first_identity_order=[bytes(train.identities[i]).hex() for i in first[:128]])
    root.mkdir(parents=True,exist_ok=True)
    a.publish(root,"architecture.json",arch)
    a.publish(root,"initialization.json",initialization)
    bound = dict(parents,architecture=arch["content_hash"],initialization=initialization["content_hash"])
    store = Store(root,task,parents=bound,technical=budget.technical,draws_per_epoch=budget.draws)
    kernel = Kernel(task,net,train,banks,device=device,technical=budget.technical,draws_per_epoch=budget.draws)
    restored = store.restore()
    if restored is None:
        seed = table["dropout"]
        random.seed(seed); np.random.seed(seed); parallel.seed_dropout(seed,device=device)
        selected = {}; completed = 0
    else:
        kernel.restore(restored["kernel"]); selected = restored["selected"]
        completed = len(store.history())
    for epoch in range(completed+1,budget.epochs+1):
        begun = time.monotonic(); losses = {}; exposures = 0
        order = sampler.draw(epoch,draws=budget.draws)
        for start in range(0,len(order),128):
            indices = order[start:start+128]
            update = kernel.update(indices,epoch=epoch)
            for name,value in update["losses"].items(): losses[name] = losses.get(name,0.)+value*len(indices)
            exposures += len(indices)
        train_seconds = time.monotonic()-begun
        if exposures != budget.draws or kernel.draws != epoch*budget.draws:
            raise ValueError("Incomplete scientific epoch")
        evaluation_started = time.monotonic()
        raw,probabilities = inference.evaluate(net,task,validation,device=device)
        _select(selected,"RAW",epoch,kernel.updates,raw,probabilities,net.state_dict())
        measured = dict(RAW=raw)
        if kernel.averages is not None:
            state = kernel.averages.state(net)
            if state is not None:
                state = readouts.calibrated(state,train,seed=row["seed"],device=device)
                with isolated(seeds(row["seed"])["native"]): companion = native.Native().to(device)
                companion.load_state_dict(state,strict=True)
                # OFFLINE references and students share the native factory;
                # task-specific inputs retain the declared physical view.
                ema,p = inference.evaluate(companion,task,validation,device=device)
                _select(selected,"EMA05",epoch,kernel.updates,ema,p,state)
                measured["EMA05"] = ema
                del companion
        row_data = dict(epoch=epoch,draws=exposures,updates=kernel.updates,
            losses={name:value/exposures for name,value in losses.items()},readouts=measured,
            draw_order=sampler.evidence(order),train_seconds=train_seconds,
            evaluation_seconds=time.monotonic()-evaluation_started)
        probe_start = time.monotonic()
        row_data["diagnostics"] = diagnostics.gradients(kernel,epoch)
        row_data["probe_seconds"] = time.monotonic()-probe_start
        state = dict(kernel=kernel.snapshot(),selected=selected)
        store.commit(epoch,state,row_data,job_id=job_id)
        print(f"TD600K task={task} epoch={epoch}/{budget.epochs} committed draws={kernel.draws} RAW_AUC={raw['primary']['macro_ovr_auc']:.8f}",flush=True)
        if after_epoch is not None: after_epoch(epoch)
    history = store.history()
    if len(history) != budget.epochs: raise ValueError("Whole-fit history is incomplete")
    report_parents = dict(bound,**{f"epoch_{v['epoch']:02d}":v["content_hash"] for v in history})
    selections = {name:{k:v for k,v in value.items() if k not in ("state","probabilities")} for name,value in selected.items()}
    late = {}
    for name in selected:
        values = [v["row"]["readouts"][name]["primary"]["macro_ovr_auc"] for v in history
                  if 16 <= v["epoch"] <= 20 and name in v["row"]["readouts"]]
        late[name] = float(np.mean(values)) if len(values) == 5 else None
    report = c.artifact("TRAINING_REPORT",parents=report_parents,technical=budget.technical,task=task,
        epochs=budget.epochs,draws_per_epoch=budget.draws,completed_draws=kernel.draws,updates=kernel.updates,
        selection=selections,late16_20_auc=late,metric_protocol=metrics.PROTOCOL_HASH,
        scientific_quality_gate=False,primary="RAW",teacher_bank_readout="RAW")
    a.publish(root,"training_report.json",report)
    return report,selected,kernel,store
