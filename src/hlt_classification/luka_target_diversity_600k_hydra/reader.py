"""Bounded ROOT particle reads wholly inside original authorized role spans."""
import numpy as np

from hlt_classification.data.cache_contracts import sha256_file
from hlt_classification.luka_fullsim.particles import FIELDS,_ranges
from hlt_classification.luka_new_fullstat_hydra.population import identity
from hlt_classification.luka_balanced_reconstruction_hydra.basket_reader import reader,close_reader
from . import contracts as c,artifacts as a
from .physics import physical


def selected(population, role, *, sides):
    c.role(role)
    if tuple(sides) not in (("hlt",),("offline",),("hlt","offline")):
        raise PermissionError("Undeclared physical reader capability")
    metadata = population.arrays(role)
    wanted_code = ("train","validation").index(role)
    cursor = 0
    try:
        for _,record,scalars,codes,keep in population.selections():
            path = a.confined(population.dataset,record["path"])
            if sha256_file(path) != record["sha256"]: raise ValueError("ROOT source checksum differs")
            entries = np.flatnonzero(codes == wanted_code)
            if not len(entries): continue
            branches = []
            for side in sides:
                prefix = "hlt_" if side == "hlt" else ""
                branches += [prefix+"jet_nparticles"]+[prefix+"part_"+field for field in FIELDS]
            with reader(path,record["tree_key"],retain=True) as tree:
                if tree.num_entries != record["entries"]: raise ValueError("ROOT row count changed")
                for lo,hi in _ranges(entries.tolist(),128):
                    if np.any(codes[lo:hi] != wanted_code): raise PermissionError("ROOT span crosses an unauthorized role")
                    selected_rows = np.flatnonzero(keep[lo:hi])
                    if not len(selected_rows): continue
                    arrays = tree.arrays(branches,entry_start=lo,entry_stop=hi,library="np",how=dict)
                    for offset in selected_rows:
                        rid = bytes.fromhex(identity(record,lo+int(offset)))
                        if cursor >= len(metadata["labels"]) or rid != bytes(metadata["identities"][cursor]):
                            raise ValueError("ROOT/selected identity ordering differs")
                        values = {}
                        for side in sides:
                            prefix = "hlt_" if side == "hlt" else ""
                            n = int(arrays[prefix+"jet_nparticles"][offset])
                            if n != scalars[prefix+"jet_nparticles"][lo+offset] or n <= 0:
                                raise ValueError("Source scalar/particle support differs")
                            columns = [np.asarray(arrays[prefix+"part_"+field][offset]) for field in FIELDS]
                            if any(x.ndim != 1 or len(x) != n for x in columns): raise ValueError("Incomplete source particle columns")
                            values[side] = physical(np.column_stack(columns).astype(np.float64),population.manifest["conventions"],side)
                        yield rid,int(metadata["labels"][cursor]),values
                        cursor += 1
            if sha256_file(path) != record["sha256"]: raise ValueError("ROOT source changed during read")
    finally:
        close_reader()
    if cursor != len(metadata["labels"]): raise ValueError("Selected ROOT coverage incomplete")
