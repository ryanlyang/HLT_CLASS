"""Deterministic disposable subsets of the registered TRAIN/validation roles."""
import hashlib
import numpy as np

from hlt_classification.luka_balanced_reconstruction_hydra.population import selections
from . import artifacts as a,contracts as c


def scalar_audit(population):
    """Scalar counts only; include exact HLT, OFFLINE and CONCAT maximum witnesses."""
    support = {role:[] for role in ("train","validation")}
    for _,_,scalars,codes,keep in population.selections():
        for code,role in enumerate(support):
            selected = keep & (codes == code)
            support[role].append(np.column_stack((scalars["hlt_jet_nparticles"][selected],scalars["jet_nparticles"][selected])).astype(np.int64))
    result = {}
    for role,values in support.items():
        x = np.concatenate(values)
        meta = population.arrays(role)
        if x.shape != (len(meta["labels"]),2) or np.any(x <= 0): raise ValueError("Scalar support inventory differs")
        x = np.column_stack((x,x.sum(1)))
        cells = meta["labels"]*20+np.searchsorted(c.EDGES,meta["pt"],side="right")-1
        result[role] = dict(counts=np.bincount(cells,minlength=120).reshape(6,20).tolist(),
            support=x,maxima=x.max(0).tolist(),maximum_indices=x.argmax(0).tolist(),particles=x.sum(0).tolist(),
            offline_split_pairs=int(np.sum((x[:,1]-1)**2)))
    return result


def choose(metadata,role,audit,*,per_class=6000,validation_per_cell=4):
    c.role(role)
    labels,pt,ids = (metadata[k] for k in ("labels","pt","identities"))
    cells = labels*20+np.searchsorted(c.EDGES,pt,side="right")-1
    selected = set(audit["maximum_indices"])
    def ranking(i): return hashlib.sha256(b"TD600K_TECHNICAL_SUBSET/v1\0"+role.encode()+b"\0"+bytes(ids[i])).digest(),bytes(ids[i])
    for cell in range(120):
        ix = np.flatnonzero(cells == cell)
        if role == "train" and not len(ix): raise ValueError("Technical candidate pool needs all 120 TRAIN cells")
        selected.update(sorted(ix,key=ranking)[:1 if role == "train" else validation_per_cell])
    if role == "train":
        for cls in range(6):
            ix = np.flatnonzero(labels == cls)
            if len(ix) < per_class: raise ValueError("Insufficient original TRAIN candidate capacity")
            needed = per_class-sum(labels[i] == cls for i in selected)
            selected.update([i for i in sorted(ix,key=ranking) if i not in selected][:needed])
    return np.asarray(sorted(selected),dtype=np.int64)


def build(original,root,*,source_hash):
    audit = scalar_audit(original)
    refs = {}; summaries = {}
    for role in ("train","validation"):
        metadata = original.arrays(role)
        selected = choose(metadata,role,audit[role])
        for name,value in metadata.items(): refs[role+"_"+name] = a.array(root,role+"_"+name+".npy",value[selected])
        refs[role+"_original_indices"] = a.array(root,role+"_original_indices.npy",selected)
        summaries[role] = {k:v for k,v in audit[role].items() if k != "support"}
        summaries[role]["selected_rows"] = len(selected)
        summaries[role]["selected_class_counts"] = np.bincount(metadata["labels"][selected],minlength=6).tolist()
        if not np.array_equal(audit[role]["support"][selected].max(0),audit[role]["maxima"]):
            raise ValueError("Technical subset omitted allowed maximum support")
    value = c.artifact("POPULATION_BINDING",technical=True,
        parents=dict(source=source_hash,scientific_population=original.manifest["content_hash"]),
        ordered_arrays=refs,conventions=original.manifest["conventions"],
        original_roles_only=True,counts={role:summaries[role]["selected_rows"] for role in summaries},
        scalar_audit=summaries,subset_protocol="identity_hash_minimum_6000_per_class_all_TRAIN_cells_plus_support_witnesses/v1")
    return a.publish(root,"population_binding.json",value)


class Population:
    def __init__(self,root,original,*,source_hash):
        self.manifest = c.validate(a.read(root,"population_binding.json"),"POPULATION_BINDING",
            dict(source=source_hash,scientific_population=original.manifest["content_hash"]),technical=True)
        self.rows = {name:a.load_array(root,ref) for name,ref in self.manifest["ordered_arrays"].items()}
        self.parent,self.dataset = original.parent,original.dataset
        audit = scalar_audit(original)
        for role in ("train","validation"):
            original_meta = original.arrays(role)
            selected = choose(original_meta,role,audit[role])
            if not np.array_equal(selected,self.rows[role+"_original_indices"]): raise ValueError("Technical subset selection replay differs")
            for name,value in original_meta.items():
                saved = self.rows[role+"_"+name]
                if saved.dtype != value.dtype or not np.array_equal(saved,value[selected]): raise ValueError("Technical population payload differs")
        expected_names = {role+"_"+name for role in ("train","validation") for name in ("identities","labels","pt","parent_indices","original_indices")}
        if set(self.rows) != expected_names: raise ValueError("Technical population inventory differs")

    def arrays(self,role):
        c.role(role)
        return {name:self.rows[role+"_"+name] for name in ("identities","labels","pt","parent_indices")}

    def selections(self): return selections(self.parent,self.rows)
