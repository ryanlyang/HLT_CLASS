"""Bind and replay the original 600k identity selection, without reseeding it."""
from pathlib import Path
import numpy as np

from hlt_classification.data.cache_contracts import array_sha256
from hlt_classification.luka_balanced_reconstruction_hydra import population as donor
from hlt_classification.luka_fullstat.cache import conventions
from . import artifacts as a,contracts as c


def bind(dataset, original_root, output, *, source_hash):
    original,parent,arrays = donor.load(dataset,original_root)
    folder = Path(output); folder.mkdir(parents=True,exist_ok=False)
    refs = {}
    hashes = {}
    for role in ("train","validation"):
        for name in ("identities","labels","pt","parent_indices"):
            key = role+"_"+name
            refs[key] = a.array(folder,key+".npy",arrays[key])
            hashes[key] = array_sha256(key,arrays[key])
    value = c.artifact("POPULATION_BINDING",parents=dict(source=source_hash,original=original["content_hash"],parent=parent[0]["content_hash"]),
        original_root=str(Path(original_root).resolve()),dataset=str(Path(dataset).resolve()),
        original_manifest=a.reference(original_root,"population.json"),
        counts=dict(c.COUNTS),classes=list(c.CLASS_NAMES),edges=list(c.EDGES),
        ordered_arrays=refs,array_hashes=hashes,conventions=conventions(parent[0]["content_hash"]),
        maximum_support=original["maximum_support"],particles=original["particles"])
    return a.publish(folder,"population_binding.json",value)


class Population:
    def __init__(self, folder, *, source_hash):
        self.folder = Path(folder)
        value = a.read(folder,"population_binding.json")
        c.validate(value,"POPULATION_BINDING",dict(source=source_hash,original=c.POPULATION_HASH,parent=c.PARENT_POPULATION_HASH))
        if (value["counts"] != c.COUNTS or value["classes"] != list(c.CLASS_NAMES)
                or value["edges"] != list(c.EDGES)):
            raise ValueError("Population scientific semantics differ")
        a.authenticate(value["original_root"],value["original_manifest"])
        original,parent,arrays = donor.load(value["dataset"],value["original_root"])
        self.rows = {}
        for name,ref in value["ordered_arrays"].items():
            saved = a.load_array(folder,ref)
            expected = arrays[name]
            if saved.dtype != expected.dtype or not np.array_equal(saved,expected) or value["array_hashes"][name] != array_sha256(name,expected):
                raise ValueError("Exact original population replay differs")
            self.rows[name] = saved
        if set(self.rows) != {role+"_"+name for role in ("train","validation") for name in ("identities","labels","pt","parent_indices")}:
            raise ValueError("Population role/array inventory differs")
        if value["conventions"] != conventions(parent[0]["content_hash"]):
            raise ValueError("Physical units/validity conventions differ")
        self.manifest,self.parent = value,parent
        self.dataset = value["dataset"]

    def arrays(self, role):
        c.role(role)
        return {name:self.rows[role+"_"+name] for name in ("identities","labels","pt","parent_indices")}

    def selections(self):
        return donor.selections(self.parent,self.rows)
