"""Declared physical endpoint: legacy units/validity with zero-pT support.

The legacy shared Particles class prohibits zero transverse momentum. TD600K
explicitly retains those constituents. This separate class changes that input
validation rule only; no old campaign class or conversion is modified.
"""
from dataclasses import dataclass
import numpy as np

from hlt_classification.luka_fullsim.particles import FIELDS,identity_categories
from hlt_classification.luka_fullsim.stage2 import validate_conventions
from .trees import physical_p4


@dataclass(frozen=True)
class Physical:
    p4: np.ndarray
    charge: np.ndarray
    category: np.ndarray
    tracking: np.ndarray
    valid: np.ndarray
    keys: tuple[str,...]

    def __post_init__(self):
        n = len(self.keys)
        if not n or len(set(self.keys)) != n or any(not isinstance(k,str) or not k for k in self.keys):
            raise ValueError("Physical source constituents require unique metadata keys")
        for name,dtype,shape in (("p4",np.float64,(n,4)),("charge",np.int8,(n,)),("category",np.int8,(n,)),
                                 ("tracking",np.float64,(n,4)),("valid",np.bool_,(n,4))):
            original = np.asarray(getattr(self,name)); x = np.array(original,dtype=dtype,copy=True)
            if original.shape != shape or not np.isfinite(original).all() or not np.array_equal(original,x):
                raise ValueError("Malformed physical endpoint field: "+name)
            x.flags.writeable = False; object.__setattr__(self,name,x)
        physical_p4(self.p4)
        if not np.isin(self.category,range(6)).all() or not np.isin(self.charge,(-1,0,1)).all():
            raise ValueError("Invalid physical charge/category")
        known,charged = self.category != 5,self.charge != 0
        if np.any(known & (charged != np.isin(self.category,(0,3,4)))):
            raise ValueError("Charge/category applicability differs")
        if (np.any(self.valid[~charged]) or np.any(self.tracking[~self.valid] != 0)
                or np.any(self.valid[:,2:] & ~self.valid[:,:2])
                or np.any((self.tracking[:,2:] <= 0) & self.valid[:,2:])):
            raise ValueError("Invalid tracking applicability or placeholder")

    def __len__(self): return len(self.keys)

    @property
    def pt(self): return np.hypot(self.p4[:,0],self.p4[:,1])

    @property
    def eta(self): return np.arcsinh(self.p4[:,2]/np.maximum(self.pt,1e-8))

    @property
    def phi(self): return np.arctan2(self.p4[:,1],self.p4[:,0])

    @property
    def mass(self): return np.sqrt(np.maximum(0.,self.p4[:,3]**2-(self.p4[:,:3]**2).sum(-1)))

    def take(self, indices):
        ix = np.asarray(indices,np.int64)
        return Physical(*(getattr(self,k)[ix] for k in ("p4","charge","category","tracking","valid")),tuple(self.keys[i] for i in ix))


def physical(raw, conventions, side):
    validate_conventions(conventions)
    x = np.asarray(raw)
    if side not in ("hlt","offline") or x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid stored Luka physical source")
    if np.any(x[:,12:14] < 0): raise ValueError("Negative source uncertainty")
    category = identity_categories(x)
    tracking = x[:,10:14].copy()
    valid = np.broadcast_to(x[:,4:5] != 0,tracking.shape).copy()
    valid[:,2:] &= tracking[:,2:] > 0
    if conventions["zero_error"] == "value_and_error_unavailable": valid[:,:2] &= valid[:,2:]
    tracking[~valid] = 0
    tracking *= {"mm":1.,"cm":10.}[conventions["length_units"][side]]
    return Physical(x[:,:4],x[:,4],category,tracking,valid,tuple(map(str,range(len(x)))))


def union(hlt, offline):
    columns = [np.concatenate((getattr(hlt,k),getattr(offline,k))) for k in ("p4","charge","category","tracking","valid")]
    tie = np.column_stack(columns)
    order = np.lexsort(tuple(tie[:,j] for j in reversed(range(tie.shape[1])))+(-np.hypot(columns[0][:,0],columns[0][:,1]),))
    return Physical(*(v[order] for v in columns),tuple(map(str,range(len(order)))))


def hybrid(hlt, offline, mapping):
    from hlt_classification.scouting.hcwdl_fullcard_salience_matcher import validate_pairing
    mapping = np.asarray(mapping,np.int32)
    validate_pairing(mapping,nh=len(hlt),no=len(offline))
    matched = np.flatnonzero(mapping >= 0)
    values = []
    for key in ("p4","charge","category","tracking","valid"):
        x = getattr(hlt,key).copy(); x[matched] = getattr(offline,key)[mapping[matched]]; values.append(x)
    return Physical(*values,tuple("proxy:"+key for key in hlt.keys))
