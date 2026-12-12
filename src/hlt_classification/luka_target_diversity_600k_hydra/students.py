"""Native deployment, independent target heads, and training-only query branches."""
import torch
from torch import nn

from . import native, registry as r
from .initialization import isolated, auxiliary_seed, seeds,seed_entry,state_hash


def predictor(seed, width, slot, geometry="pooled"):
    semantic = [int(slot.split("_")[0][5:]),int(slot.split("_")[1][4:]),width] if slot.startswith("class") else slot
    entry = seed_entry(seed,[geometry,128,128,width,"GELU"],semantic,"predictor")
    with isolated(entry["value"]):
        module = nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,width))
    module.initialization_seed_entry = entry
    return module


class Student(native.Native):
    def __init__(self, configuration, seed):
        with isolated(seeds(seed)["native"]):
            super().__init__()
        self.configuration,self.seed = configuration,seed
        self.definition = r.template(configuration)
        self.capture = True
        self.predictors = nn.ModuleDict()
        self.predictions = {}
        base = self.definition["base"]
        base_targets = [] if base == "CE" else ["U"] if base == "W5" else ["U","C","F"]
        for name in base_targets:
            self.predictors[name] = nn.ModuleDict({"global":predictor(seed,128,"global")})
        for group in self.definition["groups"]:
            name = group["target"]
            query = name in ("Q10","O_REPEAT_QUERY")
            self.predictors[name] = nn.ModuleDict({slot:predictor(seed,width,slot,"query" if query else "pooled") for slot,width in r.slots(name)})
        self.matching = None
        self.auxiliary_seed_table = {name+"/"+slot:head.initialization_seed_entry for name,heads in self.predictors.items() for slot,head in heads.items()}
        if base == "MULTI3_C":
            entry = seed_entry(seed,"matching","global","predictor")
            self.auxiliary_seed_table["matching"] = entry
            with isolated(entry["value"]):
                self.matching = nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,128))
        query = any(g["target"] in ("Q10","O_REPEAT_QUERY") for g in self.definition["groups"])
        self.auxiliary_pool = native.QueryPool(self.mod.cls_blocks,self.mod.norm) if query else None
        self.tensor_copies = {}
        if query:
            for target,source in (("blocks",self.mod.cls_blocks),("norm",self.mod.norm)):
                copied = getattr(self.auxiliary_pool,target)
                self.tensor_copies["auxiliary_pool."+target] = dict(
                    source="mod.cls_blocks" if target == "blocks" else "mod.norm",
                    source_hash=state_hash(source),post_copy_hash=state_hash(copied),
                    keys=list(copied.state_dict()))
            entry = seed_entry(seed,"query","class_queries","vectors")
            self.auxiliary_seed_table["queries"] = entry
            with isolated(entry["value"]):
                self.queries = nn.Parameter(torch.empty(6,128))
                nn.init.trunc_normal_(self.queries,std=.02)
        else:
            self.register_parameter("queries",None)
        self.query = None

    def no_weight_decay(self):
        return super().no_weight_decay() | ({"queries"} if self.queries is not None else set())

    def forward(self, features, vectors, mask):
        self.predictions = {}; self.query = None
        if not self.capture:
            return super().forward(features,vectors,mask)
        logits,h,tokens = native.tapped(self,features,vectors,mask,particles=self.auxiliary_pool is not None)
        pooled = self.auxiliary_pool(tokens,~mask[:,0],self.queries) if self.auxiliary_pool is not None else None
        for name,heads in self.predictors.items():
            self.predictions[name] = {}
            for slot,head in heads.items():
                source = pooled[:,int(slot.split("_")[0][5:])] if name in ("Q10","O_REPEAT_QUERY") else h
                self.predictions[name][slot] = head(source.float())
        if self.matching is not None: self.query = self.matching(h.float())
        return logits

    def native_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if k.startswith("mod.")}

    def deployed(self):
        with isolated(seeds(self.seed)["native"]):
            result = native.Native()
        result.load_state_dict(self.native_state(),strict=True)
        return result.eval()
