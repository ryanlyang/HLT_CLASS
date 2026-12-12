"""Read-only retained-payload verification with explicit scientific/technical scope."""
import numpy as np
import torch

from hlt_classification.data.cache_contracts import array_sha256
from . import artifacts as a,contracts as c,registry as r,banks,metrics,bank_recipes
from .checkpoints import Store


class _RoleMetadata:
    def __len__(self): return len(self.labels)


def role_metadata(population,task,role):
    """No model forward capability: verify saved predictions and retained lineage."""
    c.role(role); r.cell(task)
    result=_RoleMetadata(); result.role,result.task=role,task
    for name in ("identities","labels","pt"): setattr(result,name,population.arrays(role)[name])
    return result


def fit(root, task, train, validation, *, parents, population_hash, technical=False):
    expected = dict(parents,population=population_hash)
    if train.role != "train" or validation.role != "validation" or train.task != task or validation.task != task:
        raise PermissionError("Fit verification role/task capability differs")
    v = c.validate(a.read(root,"fit.json"),"FIT",technical=technical)
    if v["task"] != task or v["scientific_publication"] is not (not technical):
        raise ValueError("Fit identity/publication scope differs")
    a.authenticate(root,v["report"])
    report = c.validate(a.read(root,v["report"]["path"]),"TRAINING_REPORT",technical=technical)
    expected["training_report"] = report["content_hash"]
    c.validate(v,"FIT",expected,technical=technical)
    if (v["metric_protocol"] != metrics.PROTOCOL_HASH or v["scientific_quality_gate"] is not False
            or v["epochs"] != report["epochs"] or v["draws"] != report["completed_draws"] or v["updates"] != report["updates"]
            or (not technical and (v["epochs"] != 20 or v["draws"] != 12000000 or v["updates"] != 93760))):
        raise ValueError("Fit/report completed budget differs")
    if (v["validation_ids_hash"] != array_sha256("validation_identities",validation.identities)
            or v["validation_labels_hash"] != array_sha256("validation_labels",validation.labels)):
        raise ValueError("Fit validation population differs")
    a.authenticate(root,v["architecture"]); a.authenticate(root,v["initialization"])
    arch = c.validate(a.read(root,v["architecture"]["path"]),"ARCHITECTURE",dict(source=parents["source"]),technical=technical)
    init = c.validate(a.read(root,v["initialization"]["path"]),"INITIALIZATION",technical=technical)
    if init["task"] != task or init["parents"] != dict(source=parents["source"],architecture=arch["content_hash"]):
        raise ValueError("Fit initialization lineage differs")
    base = dict(parents,architecture=arch["content_hash"],initialization=init["content_hash"])
    store = Store(root,task,parents=base,technical=technical,draws_per_epoch=report["draws_per_epoch"])
    history = store.history()
    if len(history) != v["epochs"] or report["parents"] != dict(base,**{f"epoch_{e['epoch']:02d}":e["content_hash"] for e in history}):
        raise ValueError("Fit epoch lineage differs")
    row = r.cell(task)
    if v["deployable_hlt_only"] is not (row["role"] == "student") or "RAW" not in v["readouts"]:
        raise ValueError("Deployment role/readout differs")
    required = {"RAW","EMA05"} if row["role"] == "student" or row.get("bank") in ("O",None) else {"RAW"}
    if (not technical and set(v["readouts"]) != required) or set(v["readouts"]) != set(report["selection"]):
        raise ValueError("Required independent readouts missing")
    for name,record in v["readouts"].items():
        if name not in report["selection"]: raise ValueError("Unregistered selected readout")
        selected = report["selection"][name]
        if record["epoch"] != selected["epoch"] or record["update"] != selected["update"] or record["metrics"] != selected["metrics"]:
            raise ValueError("Fit checkpoint selection differs")
        a.authenticate(root,record["full_state"])
        p = a.load_array(root,record["probabilities"])
        measured = metrics.evaluate(validation.labels,p,pt=validation.pt)
        # Sigmoid-based Q06 scores are saved report-only diagnostics; their
        # softmax selecting metrics must still recompute from retained predictions.
        expected_metrics = {k:value for k,value in record["metrics"].items() if k != "sigmoid_diagnostic"}
        if measured != expected_metrics: raise ValueError("Retained prediction metrics differ")
        if row["role"] == "student":
            a.authenticate(root,record["native_state"])
            evidence = record["deployment"]
            if evidence != dict(rows=len(validation),native_only=True,strict_load=True,probabilities_exact=True,logits_exact=True):
                raise ValueError("Incomplete native deployment receipt")
    if row["role"] == "teacher" and row["bank"] is not None:
        manifest_path = a.authenticate(root,v["bank"])
        bp = dict(source=parents["source"],population=population_hash,
            checkpoint=v["readouts"]["RAW"]["full_state"]["sha256"],selection=report["content_hash"],
            architecture=arch["content_hash"],inputs=parents["inputs"])
        storage=v.get("bank_storage")
        if storage not in ("persistent","reconstructable"): raise ValueError("Missing or unrecognized bank storage contract")
        factory=bank_recipes.Recipe if storage=="reconstructable" else banks.Bank
        bank = factory(manifest_path.parent,bank=row["bank"],identities=train.identities,labels=train.labels,parents=bp,technical=technical)
        aliases = {alias for alias,producer in r.design()["bank_aliases"].items() if producer == row["bank"]}
        if set(v["aliases"]) != aliases: raise ValueError("Producer alias inventory differs")
        for name,ref in v["aliases"].items():
            path = a.authenticate(root,ref)
            alias = c.validate(a.read(root,ref["path"]),"BANK_ALIAS",dict(bank=bank.manifest["content_hash"]),technical=technical)
            expected_alias = banks.alias(name,bank.manifest,technical=technical)
            if alias != expected_alias: raise ValueError("Typed bank alias differs")
    elif v["bank"] is not None or v["aliases"] or v.get("bank_storage") is not None:
        raise PermissionError("Fit published undeclared teacher supervision")
    return v
