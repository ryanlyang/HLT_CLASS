"""Restartable native EMA observations, isolated from optimization and teacher targets.

The update rule follows luka_sixclass_ema_ladder_oscar/ema.py; see the source map.
"""
from copy import deepcopy
import math

import torch

from . import contracts as c

DECAY=.999

def policy():
    return c.record("EMA_POLICY",{},decay=DECAY,clock="post_optimizer_step",
                    start="copy_first_post_optimizer_state",scope="native_only",
                    floating_buffers="average",integer_buffers="copy_latest",
                    recalibrate_batchnorm=False,validation="every_completed_epoch",
                    inference="native_eval_no_grad_preserve_parameter_flags",
                    selection="independent_max_auc_min_ce_earliest_epoch",
                    teacher_readout="raw",recovery_anchors="matched_ema")


def enabled(spec):
    if "ema" not in spec:
        return False
    if spec["ema"]!=policy():
        raise ValueError("Unexpected native EMA policy")
    return True


def updates(recipe,epoch):
    return epoch*math.ceil(recipe["draws_per_epoch"]/recipe["batch"])


def validate_epoch(row,recipe):
    item=row["ema"]
    c.validate_content_hash(item,expected_contract=c.PREFIX+"EMA_EPOCH/v1")
    if (item["parents"]!=row["parents"] or item["policy"]!=policy()
            or item["epoch"]!=row["epoch"] or item["stage"]!=row["stage"]
            or item["updates"]!=updates(recipe,row["epoch"])
            or item["checkpoint"]!=row["checkpoint"]):
        raise ValueError("Native EMA epoch binding differs")
    return item


class Average:
    def __init__(self,native):
        # deepcopy consumes no RNG and keeps RAW parameters, buffers and modes intact.
        # Preserve parameter flags as well as weights: Weaver can choose a
        # different floating-point inference path for requires_grad=False.
        # This model is outside the optimizer; all forwards use predict/no_grad.
        self.model=deepcopy(native).eval()
        self.updates=0
        self.source=native
        source=dict(native.named_parameters())|dict(native.named_buffers())
        target=dict(self.model.named_parameters())|dict(self.model.named_buffers())
        if source.keys()!=target.keys():
            raise ValueError("Native EMA tensor inventory differs")
        self.floating=[];self.other=[]
        for key,value in target.items():
            current=source[key].detach()
            if value.shape!=current.shape or value.dtype!=current.dtype:
                raise ValueError("Native EMA tensor differs: "+key)
            (self.floating if value.is_floating_point() else self.other).append((value,current))

    @torch.no_grad()
    def update(self,native):
        if native is not self.source:
            raise ValueError("EMA source model changed")
        if self.updates==0:
            for value,current in self.floating:
                value.copy_(current)
        elif self.floating:
            torch._foreach_lerp_([p[0] for p in self.floating],[p[1] for p in self.floating],1-DECAY)
        for value,current in self.other:
            value.copy_(current)
        self.updates+=1

    def state(self):
        # Include nonpersistent SequenceTrimmer counters in the restart snapshot.
        return dict(policy=policy(),updates=self.updates,
                    tensors={k:v.detach().cpu().clone() for k,v in (
                        dict(self.model.named_parameters())|dict(self.model.named_buffers())).items()})

    @torch.no_grad()
    def restore(self,state,expected_updates):
        tensors=dict(self.model.named_parameters())|dict(self.model.named_buffers())
        if (state["policy"]!=policy() or type(state["updates"]) is not int
                or state["updates"]!=expected_updates or tensors.keys()!=state["tensors"].keys()):
            raise ValueError("Native EMA continuation policy/update/tensors differ")
        for key,value in tensors.items():
            current=state["tensors"][key]
            if (value.shape!=current.shape or value.dtype!=current.dtype or not torch.isfinite(current).all()):
                raise ValueError("Invalid native EMA continuation: "+key)
            value.copy_(current)
        self.updates=state["updates"]
