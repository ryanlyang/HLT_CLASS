"""From-scratch class queries, each exported slot on its scalar-classifier path."""
import torch
from torch import nn

from . import native, registry as r
from .initialization import isolated, auxiliary_seed,seed_entry,state_hash


class ClassQueries(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in {f"Q{i:02d}" for i in range(1,9)}:
            raise ValueError("Only Q01-Q08 are query teacher fits")
        self.name = name
        canonical = native.fresh(10)
        self.initialization_copy_source_hash = state_hash(canonical)
        self.encoder = canonical.mod
        self.pool = native.QueryPool(self.encoder.cls_blocks,self.encoder.norm)
        # Do not retain a second, unused native classifier or duplicated pools.
        self.encoder.cls_blocks = None
        self.encoder.norm = nn.Identity()
        self.encoder.fc = None
        self.encoder.register_parameter("cls_token",None)
        self.initialization_copy_keys = {"encoder."+name:"mod."+name for name in self.encoder.state_dict()}
        self.initialization_copy_keys.update({"pool.blocks."+name:"mod.cls_blocks."+name for name in self.pool.blocks.state_dict()})
        self.initialization_copy_keys.update({"pool.norm."+name:"mod.norm."+name for name in self.pool.norm.state_dict()})
        self.slots = r.slots(name)
        query_entry = seed_entry(10,["teacher",name],"queries","vectors")
        self.auxiliary_seed_table = dict(queries=query_entry)
        with isolated(query_entry["value"]):
            self.queries = nn.Parameter(torch.empty(len(self.slots),128))
            nn.init.trunc_normal_(self.queries,std=.02)
        self.projections = nn.ModuleDict()
        for slot,width in self.slots:
            entry = seed_entry(10,["teacher",name],slot,"projection")
            if width != 128: self.auxiliary_seed_table["projection/"+slot] = entry
            with isolated(entry["value"]):
                self.projections[slot] = nn.Identity() if width == 128 else nn.Sequential(nn.Linear(128,width),nn.LayerNorm(width))
        entry = seed_entry(10,["teacher",name],"readouts","classifier")
        self.auxiliary_seed_table["readouts_and_communication"] = entry
        with isolated(entry["value"]):
            per_class = sum(d for slot,d in self.slots if slot.startswith("class0_"))
            self.readouts = nn.ModuleList([nn.Linear(per_class+(128 if name == "Q05" else 0),1) for _ in range(6)])
            self.communication = nn.TransformerEncoderLayer(128,8,512,.1,"gelu",batch_first=True,norm_first=True) if name == "Q08" else None
            self.communication_norm = nn.LayerNorm(128) if name == "Q08" else None

    def no_weight_decay(self):
        return {"queries"}

    def forward(self, features, vectors, mask):
        if mask.dtype != torch.bool or not mask.any(-1).all():
            raise ValueError("Invalid offline query support")
        tokens,padding = self.encoder._forward_encoder(features,v=vectors,mask=mask)
        values = self.pool(tokens,padding,self.queries)
        if self.communication is not None:
            values = self.communication_norm(self.communication(values))
        exports = {slot:self.projections[slot](values[:,i]) for i,(slot,_) in enumerate(self.slots)}
        logits = []
        for cls,readout in enumerate(self.readouts):
            pieces = [value for slot,value in exports.items() if slot.startswith(f"class{cls}_")]
            if self.name == "Q05": pieces.insert(0,exports["global"])
            logits.append(readout(torch.cat(pieces,dim=-1)))
        return torch.cat(logits,dim=-1),exports
