"""Exact equal-class TRAIN exposures, independent of model/task/readout."""
import hashlib
import numpy as np
from . import contracts as c

SAMPLER=c.SAMPLER


def draws(recipe):
    if recipe["sampler"]!=SAMPLER:
        raise ValueError("Unknown Run2 sampler")
    return recipe["draws_per_epoch"]


def order(train, recipe, epoch):
    if train.role!="train":
        raise PermissionError("Only TRAIN can be resampled")
    if (type(epoch) is not int or epoch<1 or recipe["sampler"]!=c.SAMPLER
            or recipe["sampling_contract"]!=c.SAMPLING or not recipe["sampling_replacement"]
            or type(recipe["draws_per_epoch"]) is not int or recipe["draws_per_epoch"]<=0
            or recipe["draws_per_epoch"]%6 or train.labels.dtype!=np.int64
            or np.bincount(train.labels,minlength=6).tolist()!=recipe["quotas"]["train"]):
        raise ValueError("Invalid TRAIN inventory or sampling recipe")
    rng = np.random.Generator(np.random.PCG64([recipe["seed"],epoch,2]))
    ix = np.concatenate([rng.choice(np.flatnonzero(train.labels==k),recipe["draws_per_epoch"]//6,
                                    replace=True) for k in range(6)])
    rng.shuffle(ix)
    return ix


def evidence(train, recipe, epoch, ix=None):
    ix = order(train,recipe,epoch) if ix is None else ix
    unique,count = np.unique(ix,return_counts=True)
    return c.record("SAMPLING",{},sampling_contract=c.SAMPLING,epoch=epoch,draws=len(ix),
                    class_exposures=np.bincount(train.labels[ix],minlength=6).tolist(),
                    class_unique=np.bincount(train.labels[unique],minlength=6).tolist(),
                    unique_jets=len(unique),maximum_jet_exposures=int(count.max()),
                    identity_order_sha256=hashlib.sha256(train.ids[ix].tobytes()).hexdigest())


def validate_evidence(obj, recipe, epoch):
    c.validate_content_hash(obj,expected_contract=c.PREFIX+"SAMPLING/v1")
    if (obj["parents"]!={} or obj["sampling_contract"]!=c.SAMPLING or obj["epoch"]!=epoch
            or obj["draws"]!=recipe["draws_per_epoch"]
            or obj["class_exposures"]!=[recipe["draws_per_epoch"]//6]*6
            or sum(obj["class_unique"])!=obj["unique_jets"]
            or any(not 0<n<=min(q,recipe["draws_per_epoch"]//6)
                   for n,q in zip(obj["class_unique"],recipe["quotas"]["train"],strict=True))
            or obj["maximum_jet_exposures"]<1 or len(obj["identity_order_sha256"])!=64):
        raise ValueError("Sampling evidence differs")
