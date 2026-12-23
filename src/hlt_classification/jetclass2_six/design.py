"""Frozen scientific choices and task graph. Importable on a login node."""
from __future__ import annotations

BUNDLE = "8501680ca0bb83e36f8378034b15fd17bef16af1cf22ce30da7f0a38c9790200"
BASELINE = "d0aeb9e1a79d6fef1a459499d8e1d1c66502788808270bf2e4c9f87d30837d06"
PREFIX = "JETCLASS2_TRIGGER_SIX_"
MEMBERSHIP = "9653af03ee34e6ba5c8938eba58e36b35823af16cbd80172270da26672653f72"
BASE = "/cs/home/rlyang/hlt_u100_pairs/jetclass2_trigger"
SEED = 12345
IP_LAYOUTS = ("ipsafemini", "ipsafe")
IP_AUTH = "AUTHORIZE_PUBLIC_JC2_IPSAFE_LADDERS_V4"
IP_SCRIPT = "f1f11eece32c4da321899de0ac153a676ec9deb9501ed246fb0d19902ae1311f"
IP_CUTS = {"IPSafe945": .945, "IPSafe955": .955, "IPSafe969": .969}
IP_ORDER = ("M0HLT", "DirectKD", "CONCAT", "DE050", "DE000")


DIRECTW = ("directwmini", "directw")
DIRECTW_AUTH = "AUTHORIZE_PUBLIC_JC2_DIRECTW_RETRY_V6"


def reuse_offline(layout):
    return layout in ("weaker", "ipsafe", "directw")


def bundled(layout):
    return is_mini(layout) or layout == "ipsafe"

SIZE = {"train": 500_000, "validation": 200_000}
RETRY = ("soft3retrymini", "soft3retry")
RETRY_AUTH = "AUTHORIZE_PUBLIC_JC2_SOFTW_RETRY_V5"
SCALE = ("soft3mini", "soft3", *RETRY)
SCALE_SIZE = {"train": 3_000_000, "validation": 1_000_000}
SCALE_DRAWS = 2_999_808  # 5,859 complete updates, 499,968 draws per class
SCALE_MEMBERSHIP = "1f2bc81bd6e9c7884fabab16a4cd89f13a5ad85a4e89af447762f70e69c6fe5c"
SCALE_AUTH = "AUTHORIZE_PUBLIC_JC2_SOFTW_3M_V3"
# Loukas's Direct preset is untouched. Only the following settings differ.
SOFT = dict(P_KEEP=.55, P_KEEP_HI=.35)
CROWD = dict(DR_MIN=.005)
CELLS = dict(CELL_HAD=.174, CELL_EM=.035)
IP = [.04, .10]
CHANGES = {"Direct": {}, "Soft": SOFT, "Crowd": {**SOFT, **CROWD},
           "IP": SOFT, "Cells": {**SOFT, **CELLS}, "Combined": {**SOFT, **CROWD, **CELLS}}
VIEWS = tuple(CHANGES)
STAGES = ("M0HLT", "CONCAT", "DirectKD", "DE050", "DE000")
TEACHERS = {"OFFLINE": (), "M0HLT": (), "CONCAT": (), "DirectKD": ("OFFLINE",),
            "DE050": ("OFFLINE", "CONCAT", "M0HLT"), "DE000": ("OFFLINE", "CONCAT", "DE050")}
EXPORT = ("OFFLINE", "M0HLT", "CONCAT", "DE050")
CARDS = {"pro6000": ("nvidia_rtxpro6k_blkwell", 1, "RTX PRO 6000"),
         "a6000": ("nvidia_rtx_a6000", 2, "RTX A6000"),
         "2080": ("geforce_gtx_2080_ti", 4, "2080 Ti"),
         "1080": ("geforce_gtx_1080_ti", 4, "1080 Ti")}
LAYOUTS = {
    "preferred": ("pro6000","a6000","a6000","2080","2080","2080"),
    "alternate": ("pro6000","a6000","1080","2080","2080","2080"),
    "mini": ("pro6000","a6000","1080","2080","a6000","2080"),
}
# Replacement views use new names even when reported beside the original controls.
WEAK = ("DirectW", "SoftW", "IPW", "CellsW")
WEAK_LAYOUTS = {"weakmini": ("pro6000","1080","2080","2080"),
                "weaker": ("pro6000","1080","2080","2080")}
RETAINED = {"Crowd": "370797", "Combined": "370821"}
WEAK_SOFT = dict(P_KEEP=.45, P_KEEP_HI=.25)
WEAK_CHANGES = {"DirectW": dict(P_KEEP=.50, P_KEEP_HI=.30),
                "SoftW": WEAK_SOFT, "IPW": WEAK_SOFT,
                "CellsW": {**WEAK_SOFT, "CELL_HAD": .1305, "CELL_EM": .02625}}
READOUTS = ("raw","ema")
STOP = 3
BATCH = 512
DRAWS = 499_200
EMA = .999
SELECTION = "macro_ovr_auc_desc_cross_entropy_asc_earliest"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def is_mini(layout):
    return layout in ("mini", "weakmini", "soft3mini", "soft3retrymini", "ipsafemini", "directwmini")


def strategies(layout):
    if layout in DIRECTW:
        return ("DirectW",)
    if layout in IP_LAYOUTS:
        return tuple(IP_CUTS)
    if layout in SCALE:
        return ("SoftW",)
    require(layout in LAYOUTS or layout in WEAK_LAYOUTS, "Invalid study layout")
    return WEAK if layout in WEAK_LAYOUTS else VIEWS


def rules(view):
    if view in IP_CUTS:
        return dict(preset="cms-jetclass-ipsafe", overrides={"P_EXTRA": IP_CUTS[view]},
                    ip_steps_mm=None)
    if view in WEAK:
        return dict(preset="cms-jetclass-direct", overrides=WEAK_CHANGES[view],
                    ip_steps_mm=[.02,.05] if view=="IPW" else None)
    return dict(preset="cms-jetclass-direct", overrides=CHANGES[view],
                ip_steps_mm=IP if view in ("IP","Combined") else None)


def micro(stage):
    require(stage in TEACHERS, "Unknown model")
    return 16 if stage == "CONCAT" else 64


def cap(stage, mini):
    return 2 if mini else 7 if stage in ("CONCAT", "DE050") else 15


def task(view, stage):
    require(view in VIEWS+WEAK+tuple(IP_CUTS) and stage in TEACHERS, "Unregistered task")
    return "OFFLINE" if stage == "OFFLINE" else view+"_"+stage


def plan(layout):
    """DAG insertion order is topological. Each tuple is (GPU profile, parents)."""
    mini = is_mini(layout)
    nodes = {"prepare": (None, ())}
    if layout in DIRECTW:
        if mini:
            nodes["OFFLINE"] = ("1080", ("prepare",))
            nodes["DirectW"] = ("1080", ("OFFLINE",))
            nodes["summary"] = (None, ("DirectW",))
        else:
            nodes["DirectW_views"] = (None, ("prepare",))
            nodes["DirectW_half"] = (None, ("DirectW_views",))
            nodes["DirectW_M0HLT"] = ("1080", ("DirectW_views",))
            nodes["DirectW_CONCAT"] = ("1080", ("DirectW_views",))
            nodes["DirectW_DE050"] = ("1080", ("DirectW_half","DirectW_M0HLT","DirectW_CONCAT"))
            nodes["DirectW_DE000"] = ("1080", ("DirectW_DE050",))
            nodes["DirectW_report"] = (None, ("DirectW_DE000",))
            nodes["summary"] = (None, ("DirectW_report",))
        return nodes
    if layout == "soft3retry":
        # Only the failed job and its descendants need new outputs.
        nodes["SoftW_DE050"] = ("1080", ("prepare",))
        nodes["SoftW_DE000"] = ("1080", ("SoftW_DE050",))
        nodes["SoftW_report"] = (None, ("SoftW_DE000",))
        nodes["summary"] = (None, ("SoftW_report",))
        return nodes
    if layout in IP_LAYOUTS:
        if mini:
            nodes["OFFLINE"] = ("1080", ("prepare",))
        for view in IP_CUTS:
            nodes[view] = ("1080", ("OFFLINE" if mini else "prepare",))
        nodes["summary"] = (None, tuple(IP_CUTS))
        return nodes
    reuse = reuse_offline(layout)
    if not reuse:
        nodes["OFFLINE"] = ("1080" if layout=="weakmini" or layout in SCALE else "a6000", ("prepare",))
    cards = ("1080",) if layout in SCALE else (WEAK_LAYOUTS if layout in WEAK_LAYOUTS else LAYOUTS)[layout]
    for view, card in zip(strategies(layout), cards, strict=True):
        if mini:
            nodes[view] = (card, ("OFFLINE",))
            continue
        trigger = view+"_views"
        half = view+"_half"
        nodes[trigger] = (None, ("prepare",))
        nodes[half] = (None, (trigger,))
        for stage in STAGES:
            deps = [half if stage == "DE050" else trigger]
            deps.extend(task(view, name) for name in TEACHERS[stage] if not (reuse and name=="OFFLINE"))
            nodes[task(view, stage)] = (card, tuple(deps))
        nodes[view+"_report"] = (None, tuple(task(view,n) for n in (STAGES if reuse else (*STAGES,"OFFLINE"))))
    nodes["summary"] = (None, tuple(v if mini else v+"_report" for v in strategies(layout)))
    return nodes


def design(layout):
    mini = is_mini(layout)
    return dict(layout=layout, graph={k:dict(card=c, parents=list(p)) for k,(c,p) in plan(layout).items()},
                counts={"train":5760,"validation":576} if mini else (SCALE_SIZE if layout in SCALE else SIZE),
                recipes={v:rules(v) for v in strategies(layout)}, caps={s:cap(s,mini) for s in TEACHERS},
                teachers={k:list(v) for k,v in TEACHERS.items()}, seed=SEED,
                batch=BATCH, group={s:micro(s) for s in TEACHERS}, ema_decay=EMA,
                draws=1536 if mini else (SCALE_DRAWS if layout in SCALE else DRAWS), patience=STOP, selector=SELECTION,
                teacher_readout="raw", early_stop_readout="raw", precision="fp32",
                pt_sampling=None, equal_class_train=True, final_test_sealed=True,
                **(dict(trigger_script=IP_SCRIPT, fit_order=list(IP_ORDER),
                        node_local=["hlt", "half", "student_train_banks"])
                   if layout in IP_LAYOUTS else {}))
