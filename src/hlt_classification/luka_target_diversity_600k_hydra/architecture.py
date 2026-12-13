"""Source-bound actual module/parameter inventories, not inferred model names."""
from . import contracts as c,registry as r


def bind(task, net, *, source_hash, technical=False):
    row = r.cell(task)
    parameters = {name:dict(shape=list(p.shape),dtype=str(p.dtype),trainable=p.requires_grad)
                  for name,p in net.named_parameters()}
    modules = {}
    attributes = ("p","eps","momentum","in_features","out_features","num_heads","embed_dim",
                  "normalized_shape","fixed","k","chunk","checkpoint_chunks","energy_flow","use_sdpa")
    for name,module in net.named_modules():
        fields = dict(type=type(module).__module__+"."+type(module).__qualname__)
        for attribute in attributes:
            if hasattr(module,attribute):
                value = getattr(module,attribute)
                if value is None or isinstance(value,(str,int,float,bool,tuple,list)):
                    fields[attribute] = value
        modules[name] = fields
    native_count = sum(p.numel() for name,p in net.named_parameters() if name.startswith("mod."))
    total = sum(p.numel() for p in net.parameters())
    slots = {g["target"]:r.slots(g["target"]) for g in row.get("groups",[])} if row["role"] == "student" else r.slots(row["bank"]) if row["bank"] else []
    return c.artifact("ARCHITECTURE",parents=dict(source=source_hash),technical=technical,
        role=row["role"],input_view=row["view"],parameters=parameters,modules=modules,slots=slots,
        total_parameters=total,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        native_parameters=native_count if row["role"] == "student" else None,
        auxiliary_parameters=total-native_count if row["role"] == "student" else None,
        output_classes=6,deployed_inputs=["features","vectors","mask"] if row["role"] == "student" else None)
