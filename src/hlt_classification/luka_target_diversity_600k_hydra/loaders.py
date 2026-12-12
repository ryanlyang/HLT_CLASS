"""Authenticate true producers before opening precisely the declared TRAIN banks."""
from pathlib import Path
from . import artifacts as a,contracts as c,registry as r,banks,verification,data,bank_recipes,working_cache,teacher_models,inference
from .checkpoints import load


def targets(root,task,population,*,source_hash,technical=False,verify_producer=True,working_root=None,metadata_only=False):
    result = {}
    expected_inputs=c.validate(a.read(Path(root)/"inputs","inputs.json"),"INPUTS",technical=technical)
    if expected_inputs["parents"].get("source")!=source_hash or expected_inputs["parents"].get("population")!=population.manifest["content_hash"]:
        raise ValueError("Target loader shared inputs/source/population differs")
    producers = {x["bank"]:x["id"] for x in r.design()["teachers"] if x["bank"] is not None}
    for name in r.required_banks(task):
        producer = producers[name]
        folder = Path(root)/"fits"/producer
        value = c.validate(a.read(folder,"fit.json"),"FIT",technical=technical)
        if (value["task"] != producer or value["parents"]["source"] != source_hash
                or value["parents"].get("inputs")!=expected_inputs["content_hash"]
                or value["parents"].get("population")!=population.manifest["content_hash"]):
            raise ValueError("Target producer/source identity differs")
        parents = {k:v for k,v in value["parents"].items() if k not in ("population","training_report")}
        if verify_producer:
            # Read-only producer verification consumes retained metadata and
            # predictions, not the producer's rebuildable physical inputs.
            from .verification import role_metadata
            train=role_metadata(population,producer,"train")
            validation=role_metadata(population,producer,"validation")
            verification.fit(folder,producer,train,validation,parents=parents,
                population_hash=population.manifest["content_hash"],technical=technical)
        report = c.validate(a.read(folder,"training_report.json"),"TRAINING_REPORT",technical=technical)
        arch = c.validate(a.read(folder,"architecture.json"),"ARCHITECTURE",technical=technical)
        bp = dict(source=source_hash,population=population.manifest["content_hash"],
            checkpoint=value["readouts"]["RAW"]["full_state"]["sha256"],selection=report["content_hash"],
            architecture=arch["content_hash"],inputs=parents["inputs"])
        path = a.authenticate(folder,value["bank"])
        meta = population.arrays("train")
        kwargs=dict(bank=name,identities=meta["identities"],labels=meta["labels"],parents=bp,technical=technical)
        if value.get("bank_storage")=="reconstructable":
            recipe=bank_recipes.Recipe(path.parent,**kwargs)
            # U100 consumes the small retained temperature-one logits directly.
            # It has no capability to substitute a recipe for embedding targets.
            if metadata_only or (r.cell(task)["role"]=="teacher" and r.cell(task).get("bank")=="U"):
                result[name]=recipe
                continue
            if working_root is None: raise PermissionError("Embedding targets require an explicit qualified RAM working root")
            def rebuild(output,producer=producer,folder=folder,bp=bp,recipe=recipe):
                prepared=working_cache.ensure(Path(root)/"inputs",Path(working_root)/"inputs",population,producer,
                    source_hash=source_hash,technical=technical,roles=("train",))
                train=data.TaskInputs(prepared,population,producer,"train",source_hash=source_hash,technical=technical)
                import torch
                device="cuda:0" if torch.cuda.is_available() else "cpu"
                if not technical and device=="cpu": raise PermissionError("Scientific bank reconstruction requires the qualified CUDA profile")
                net=teacher_models.new(producer).to(device)
                net.load_state_dict(load(folder,value["readouts"]["RAW"]["full_state"]),strict=True)
                compressed=any("encoding" in ref for shard in recipe.manifest["shards"] for ref in shard["slots"].values())
                inference.export_bank(output,net,producer,train,parents=bp,technical=technical,compression="zlib" if compressed else None)
            result[name]=bank_recipes.materialize(recipe,working_root,rebuild)
        elif value.get("bank_storage")=="persistent":
            result[name] = banks.Bank(path.parent,**kwargs,working_root=Path(working_root)/"decoded_targets" if working_root is not None else None)
        else: raise ValueError("Unrecognized producer bank storage policy")
    return result
