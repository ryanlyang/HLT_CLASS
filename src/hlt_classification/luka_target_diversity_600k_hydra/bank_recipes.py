"""Durable small bank recipes; full frozen targets are authenticated RAM caches.

The recipe retains selected-checkpoint lineage, full expected payload hashes,
TRAIN normalization and direct witnesses. It is not itself a readable embedding
bank. Training receives a Bank only after every reconstructed shard matches.
"""
from pathlib import Path
import uuid
import numpy as np

from hlt_classification.data.cache_contracts import atomic_publish_bytes,array_sha256,require_sha256
from . import artifacts as a,contracts as c,registry as r,banks,working_cache
from .normalization import normalize


def retained(manifest):
    result={}
    def add(ref):
        if ref["path"] in result and result[ref["path"]]!=ref: raise ValueError("Conflicting retained bank references")
        result[ref["path"]]=ref
    add(manifest["identities"]); add(manifest["labels"])
    for norm in manifest["normalization"].values(): add(norm["mean"]); add(norm["scale"])
    for witness in manifest["witnesses"]:
        for slot in witness["slots"].values(): add(slot["raw"]); add(slot["normalized"])
        if "raw_logits" in witness: add(witness["raw_logits"])
    # RAW OFFLINE logits cost only 14.4 MB and remain directly available to U100.
    for shard in manifest["shards"]:
        if "raw_logits" in shard: add(shard["raw_logits"])
    return result


def archive(full_bank,output):
    """Input is an already fully authenticated Bank, never an unchecked manifest."""
    if not isinstance(full_bank,banks.Bank): raise TypeError("A verified full bank is required")
    output=Path(output)
    if output.exists(): raise FileExistsError("Existing recipe publication is immutable")
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=a.confined(output.parent,".pending_"+output.name+"_"+uuid.uuid4().hex)
    staging.mkdir()
    manifest=full_bank.manifest
    c.validate(manifest,"BANK",technical=manifest["scope"]=="technical_disposable")
    refs=retained(manifest)
    for ref in refs.values():
        source=a.authenticate(full_bank.folder,ref); destination=a.confined(staging,ref["path"])
        destination.parent.mkdir(parents=True,exist_ok=True)
        a.write_bytes(destination,source.read_bytes())
        a.sync_directory(destination.parent)
        a.authenticate(staging,ref)
    value=c.artifact("BANK_RECIPE",parents=dict(manifest["parents"],full_bank=manifest["content_hash"]),
        technical=manifest["scope"]=="technical_disposable",bank=manifest["bank"],role="train",
        full_bank_manifest=manifest,retained_payloads=refs,initial_full_bank_verified=True,
        embedding_payload_policy="rebuildable_working_only",rebuild_acceptance="exact_full_manifest_and_every_payload_SHA256",
        initial_working_path=str(full_bank.folder.resolve()),
        approximate_targets_permitted=False,normalization_refit_to_new_population=False)
    a.publish(staging,"bank_recipe.json",value)
    a.rename_directory(staging,output)
    a.sync_directory(output.parent)
    return value


class Recipe:
    def __init__(self,folder,*,bank,identities,labels,parents,technical=False):
        self.folder=Path(folder)
        value=c.validate(a.read(folder,"bank_recipe.json"),"BANK_RECIPE",technical=technical)
        manifest=c.validate(value["full_bank_manifest"],"BANK",parents,technical=technical)
        c.validate(value,"BANK_RECIPE",dict(parents,full_bank=manifest["content_hash"]),technical=technical)
        if (value["bank"]!=r.resolve_bank(bank) or value["role"]!="train" or value["initial_full_bank_verified"] is not True
                or value["embedding_payload_policy"]!="rebuildable_working_only"
                or value["rebuild_acceptance"]!="exact_full_manifest_and_every_payload_SHA256"
                or value["approximate_targets_permitted"] is not False or value["normalization_refit_to_new_population"] is not False
                or manifest["bank"]!=r.resolve_bank(bank) or manifest["readout"]!="RAW" or manifest["mode"]!="eval"
                or manifest["role"]!="train" or manifest["dtype"]!="float32" or manifest["export_batch"]!=128
                or manifest["shard_rows"]!=banks.SHARD_ROWS or manifest["std_floor"]!=.001
                or manifest["slots"]!=[list(v) for v in r.slots(bank)]):
            raise ValueError("Reconstructable bank semantics differ")
        ids,y=banks._rows(identities,labels,technical=technical)
        if (manifest["rows"]!=len(y) or manifest["ordered_ids_hash"]!=array_sha256("train_identities",ids)
                or manifest["labels_hash"]!=array_sha256("train_labels",y)
                or not np.array_equal(a.load_array(folder,manifest["identities"]),ids)
                or not np.array_equal(a.load_array(folder,manifest["labels"]),y)):
            raise ValueError("Bank recipe ordered population differs")
        if value["retained_payloads"]!=retained(manifest): raise ValueError("Recipe retained payload inventory differs")
        for ref in value["retained_payloads"].values(): a.authenticate(folder,ref)
        self.slots=r.slots(bank); self.rows=len(y); self.logits_shards=[]
        cursor=0
        for shard in manifest["shards"]:
            if shard["start"]!=cursor or shard["stop"]!=min(cursor+banks.SHARD_ROWS,len(y)) or set(shard["slots"])!={name for name,_ in self.slots}:
                raise ValueError("Bank recipe shard coverage differs")
            for name,width in self.slots:
                ref=shard["slots"][name]
                a.confined(folder,ref["path"]); require_sha256(ref["sha256"],name="expected target shard")
                if type(ref["bytes"]) is not int or ref["bytes"]<=0: raise ValueError("Invalid expected shard bytes")
            if manifest["has_raw_logits"]:
                x=a.load_array(folder,shard["raw_logits"])
                if x.dtype!=np.float32 or x.shape!=(shard["stop"]-cursor,6) or not np.isfinite(x).all():
                    raise ValueError("Invalid retained RAW logits")
                self.logits_shards.append(x)
            cursor=shard["stop"]
        if cursor!=len(y) or (manifest["has_raw_logits"] and manifest["bank"]!="O") or (not technical and manifest["bank"]=="O" and not manifest["has_raw_logits"]):
            raise ValueError("Recipe coverage/logit capability differs")
        if manifest["logit_temperature"]!=(1 if manifest["has_raw_logits"] else None): raise ValueError("Recipe logit temperature differs")
        for name,width in self.slots:
            norm=manifest["normalization"][name]
            mean,scale=(a.load_array(folder,norm[k]) for k in ("mean","scale"))
            if (mean.dtype!=np.float64 or scale.dtype!=np.float64 or mean.shape!=(width,) or scale.shape!=mean.shape
                    or norm["rows"]!=len(y) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<.001)):
                raise ValueError("Recipe frozen TRAIN normalization differs")
        if [w["start"] for w in manifest["witnesses"]]!=banks.witness_starts(len(y)): raise ValueError("Recipe direct witness membership differs")
        for witness in manifest["witnesses"]:
            if witness["stop"]!=witness["start"]+128: raise ValueError("Recipe witness batch differs")
            for name,width in self.slots:
                norm=manifest["normalization"][name]
                raw=a.load_array(folder,witness["slots"][name]["raw"])
                expected=a.load_array(folder,witness["slots"][name]["normalized"])
                if raw.dtype!=np.float32 or raw.shape!=(128,width) or not np.isfinite(raw).all(): raise ValueError("Invalid raw recipe witness")
                actual=normalize(raw,a.load_array(folder,norm["mean"]),a.load_array(folder,norm["scale"]))
                if not np.array_equal(actual,expected): raise ValueError("Recipe normalization witness differs")
            if manifest["has_raw_logits"]:
                actual=a.load_array(folder,witness["raw_logits"])
                wanted=self.logits_shards[witness["start"]//banks.SHARD_ROWS][witness["start"]%banks.SHARD_ROWS:witness["start"]%banks.SHARD_ROWS+128]
                if not np.array_equal(actual,wanted): raise ValueError("Recipe RAW logit witness differs")
        self.value,self.manifest,self.identities,self.labels,self.parents,self.technical=value,manifest,ids,y,dict(parents),technical

    def gather(self,indices): raise PermissionError("A recipe is not a materialized embedding bank")

    def gather_logits(self,indices):
        if not self.manifest["has_raw_logits"]: raise PermissionError("Recipe has no RAW-logit capability")
        ix=np.asarray(indices)
        if ix.ndim!=1 or ix.dtype.kind not in "iu" or np.any(ix<0) or np.any(ix>=self.rows): raise ValueError("Invalid logit indices")
        out=np.empty((len(ix),6),np.float32)
        for shard in np.unique(ix//banks.SHARD_ROWS):
            mask=ix//banks.SHARD_ROWS==shard; out[mask]=self.logits_shards[int(shard)][ix[mask]%banks.SHARD_ROWS]
        return out


def materialize(recipe,cache_root,rebuild):
    """Every reconstructed value/moment/witness must reproduce the original bank."""
    if not isinstance(recipe,Recipe): raise TypeError("Authenticated bank recipe required")
    cache_root=Path(cache_root); name=recipe.manifest["content_hash"]
    destination=a.confined(cache_root,"banks/"+name)
    kwargs=dict(bank=recipe.manifest["bank"],identities=recipe.identities,labels=recipe.labels,parents=recipe.parents,technical=recipe.technical)
    with working_cache.claim(cache_root,"bank_"+name):
        hint=Path(recipe.value["initial_working_path"]).resolve()
        # A hint is never trusted by existence. It must be inside the qualified
        # working root and pass the same complete BANK and payload validation.
        if cache_root.resolve() in hint.parents and hint.exists():
            current=banks.Bank(hint,**kwargs)
            if current.manifest!=recipe.manifest: raise ValueError("Initial RAM bank differs from its frozen recipe")
            return current
        if not destination.exists():
            staging=a.confined(cache_root,"pending/"+name+"_"+uuid.uuid4().hex)
            staging.parent.mkdir(parents=True,exist_ok=True)
            rebuild(staging)
            current=banks.Bank(staging,**kwargs)
            if current.manifest!=recipe.manifest: raise ValueError("Rebuilt bank differs in target bytes, normalization, witnesses or lineage")
            del current
            destination.parent.mkdir(parents=True,exist_ok=True)
            a.rename_directory(staging,destination)
        current=banks.Bank(destination,**kwargs)
        if current.manifest!=recipe.manifest: raise ValueError("Cached bank does not match the complete frozen recipe")
    return current
