"""Final selected states/predictions/banks; publication succeeds for poor metrics."""
from pathlib import Path
import numpy as np
import torch

from hlt_classification.data.cache_contracts import array_sha256
from . import contracts as c,artifacts as a,registry as r,banks,inference
from . import teacher_models,training,metrics,diagnostics,bank_recipes
from .checkpoints import save,load,Store


def finalize(task, root, train, validation, report, selected, *, parents, population_hash, device, technical=False,job_id=None,raw_root=None,compression=None,working_root=None,bank_mode="persistent",bank_working_root=None):
    if bank_mode not in ("persistent","reconstructable"): raise ValueError("Undeclared target-bank storage policy")
    c.validate(report,"TRAINING_REPORT",technical=technical)
    if (report["task"] != task or report["primary"] != "RAW" or report["teacher_bank_readout"] != "RAW"
            or (not technical and (report["epochs"] != 20 or report["completed_draws"] != 12000000 or report["updates"] != 93760))):
        raise ValueError("Publication requires the complete registered training budget")
    if train.task != task or train.role != "train" or validation.task != task or validation.role != "validation":
        raise PermissionError("Publication role/task capability differs")
    if not technical:
        from .execution import check_fit_entry
        check_fit_entry(root,task,job_id,parents)
    root = Path(root); row = r.cell(task)
    base = {k:v for k,v in report["parents"].items() if not k.startswith("epoch_")}
    store = Store(root,task,parents=base,technical=technical,draws_per_epoch=report["draws_per_epoch"])
    history = store.history()
    if len(history) != report["epochs"] or report["parents"] != dict(base,**{f"epoch_{v['epoch']:02d}":v["content_hash"] for v in history}):
        raise ValueError("Training report epoch lineage differs")
    committed = store.restore()
    if committed is None or committed["kernel"]["recipe_hash"] != c.recipe()["content_hash"]:
        raise ValueError("Selected weights lack the committed registered recipe")
    def metadata(frames): return {name:{k:v for k,v in frame.items() if k not in ("state","probabilities")} for name,frame in frames.items()}
    if metadata(selected) != report["selection"] or metadata(committed["selected"]) != report["selection"]:
        raise ValueError("Selected checkpoint metadata differs from committed history")
    selected = committed["selected"]  # publish authenticated durable weights, never an unbound memory copy
    del committed
    report_path = a.reference(root,"training_report.json")
    if a.read(root,"training_report.json") != report: raise ValueError("Published training report differs")
    arch = c.validate(a.read(root,"architecture.json"),"ARCHITECTURE",technical=technical)
    records = {}; full_refs = {}
    for name,frame in selected.items():
        if name not in ("RAW","EMA05"): raise ValueError("Unregistered selected readout")
        net = training.new_model(task).to(device)
        if name == "EMA05" and row["role"] == "student":
            net.load_state_dict(selected["RAW"]["state"],strict=True)
            net.mod.load_state_dict({k.removeprefix("mod."):v for k,v in frame["state"].items()},strict=True)
        else:
            net.load_state_dict(frame["state"],strict=True)
        full_refs[name] = save(root,f"selected/{name}_full.pt",frame["state"])
        # Validate the on-disk weights by strict reload before inference.
        reloaded = load(root,full_refs[name])
        if name == "EMA05" and row["role"] == "student":
            net.mod.load_state_dict({k.removeprefix("mod."):v for k,v in reloaded.items()},strict=True)
        else:
            net.load_state_dict(reloaded,strict=True)
        measured,probabilities = inference.evaluate(net,task,validation,device=device)
        if measured != frame["metrics"] or not np.array_equal(probabilities,frame["probabilities"]):
            raise ValueError("Selected prediction/metric reproduction differs")
        record = dict(epoch=frame["epoch"],update=frame["update"],metrics=measured,
            full_state=full_refs[name],probabilities=a.array(root,f"predictions/{name}.npy",probabilities))
        if row["role"] == "student":
            state = net.native_state()
            evidence,actual = inference.verify_native(net,task,validation,state,device=device)
            if not np.array_equal(actual,probabilities): raise ValueError("Native export prediction differs")
            record["native_state"] = save(root,f"selected/{name}_native.pt",state,equivalent=full_refs[name])
            record["deployment"] = evidence
        else:
            record["deployment"] = None
        records[name] = record
        del net
    expected = {"RAW","EMA05"} if not technical and (row["role"] == "student" or row.get("bank") in ("O",None)) else {"RAW"}
    if (not technical and set(records) != expected) or "RAW" not in records:
        raise ValueError("Required independent readouts missing")
    bank_ref = None; alias_refs = {}; teacher_diagnostics = None
    if row["role"] == "teacher" and row["bank"] is not None:
        net = teacher_models.new(task).to(device)
        net.load_state_dict(load(root,full_refs["RAW"]),strict=True)
        bp = dict(source=parents["source"],population=population_hash,checkpoint=full_refs["RAW"]["sha256"],
                  selection=report["content_hash"],architecture=arch["content_hash"],inputs=parents["inputs"])
        if bank_mode=="reconstructable" and bank_working_root is None: raise ValueError("RAM bank publication requires an explicit working root")
        bank_root=root/"bank" if bank_mode=="persistent" else Path(bank_working_root)
        if not bank_root.exists():
            inference.export_bank(bank_root,net,task,train,parents=bp,technical=technical,raw_root=raw_root,compression=compression)
        bank = banks.Bank(bank_root,bank=row["bank"],identities=train.identities,labels=train.labels,parents=bp,technical=technical,working_root=working_root)
        teacher_diagnostics = dict(bank=diagnostics.bank_summary(bank),classification=diagnostics.teacher_scores(net,task,train))
        if bank_mode=="reconstructable":
            if not (root/"bank").exists(): bank_recipes.archive(bank,root/"bank")
            recipe=bank_recipes.Recipe(root/"bank",bank=row["bank"],identities=train.identities,labels=train.labels,parents=bp,technical=technical)
            if recipe.manifest!=bank.manifest: raise ValueError("Durable recipe differs from the verified working bank")
            bank_ref=a.reference(root,"bank/bank_recipe.json")
        else: bank_ref = a.reference(root,"bank/bank.json")
        for alias_name,producer in r.design()["bank_aliases"].items():
            if producer == row["bank"]:
                alias = banks.alias(alias_name,bank.manifest,technical=technical)
                name = f"aliases/{alias_name}.json"
                a.publish(root,name,alias); alias_refs[alias_name] = a.reference(root,name)
        del net
    value = c.artifact("FIT",parents=dict(parents,population=population_hash,training_report=report["content_hash"]),
        technical=technical,task=task,epochs=report["epochs"],draws=report["completed_draws"],updates=report["updates"],
        report=report_path,architecture=a.reference(root,"architecture.json"),
        initialization=a.reference(root,"initialization.json"),
        validation_ids_hash=array_sha256("validation_identities",validation.identities),
        validation_labels_hash=array_sha256("validation_labels",validation.labels),
        readouts=records,bank=bank_ref,aliases=alias_refs,
        bank_storage=bank_mode if bank_ref is not None else None,
        teacher_diagnostics=teacher_diagnostics,
        deployable_hlt_only=row["role"] == "student",scientific_quality_gate=False,
        scientific_publication=not technical,metric_protocol=metrics.PROTOCOL_HASH)
    return a.publish(root,"fit.json",value)
