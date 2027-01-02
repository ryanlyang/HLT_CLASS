"""Run 2 physical DAG, admission arithmetic and exact Slurm request templates."""
from collections import Counter
import math
import os
import shutil

from ..run3_hydra import contracts as c, placement, registry
from . import development, miniature, oscar, transient

SOURCE = "9ed0c081e5d5e8c43edeab7af88141ca257662863e5e9c4fd44c19c83847fe08"
BASE = "/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1"
BLOCKED = ("gpu1701", "gpu1902")
GIB = 1 << 30
CAP = 3
EPOCHS = 15
STEPS = 23_438
REPORT = "report"
# Early anchors and the two longest dependency chains. No metric enters this order.
FIRST = ("M0HLT", "OFFLINE", "R00", "COMMON", "T02", "Q07", "FROZEN", "T02_W10",
         "M01", "M03", "SCOUT_SV_MATCH", "T06", "MULTI")


def graph():
    cfg = development.recipe({})
    fresh = oscar.execution(cfg)["fresh"]
    c.require(Counter(row["gpu"] for row in fresh.values()) == {"1080ti": 28, "2080ti": 30}
              and cfg["epochs"] == EPOCHS and cfg["steps_per_epoch"] == STEPS
              and cfg["bootstrap"] == 2000, "Unregistered design")
    tasks = {}
    for key, row in fresh.items():
        physical = list(row["parents"].values())
        parents = [p for p in physical if not p.startswith("OSCAR_")]
        c.require(set(parents) <= tasks.keys() and row["gpu"] == placement.family(key),
                  "Unresolved dependency "+key)
        tasks[key] = dict(family=row["gpu"], requires=parents, inputs=physical)
    tasks[REPORT] = dict(family=None, requires=list(tasks), inputs=[])
    return tasks


def priority(tasks):
    # Canonical JSON sorts object keys. Preserve the compiled registry's order.
    return list(dict.fromkeys(k for k in (*FIRST, *registry.FITS, REPORT) if k in tasks))


def ready(tasks, done, running, failed):
    """Fill holes independently. Only successful physical parents unlock children."""
    active = Counter(tasks[k]["family"] for k in running)
    c.require(all(n <= CAP for n in active.values()), "Overcommitted family")
    chosen = []
    for key in priority(tasks):
        if key in done or key in running or key in failed:
            continue
        row = tasks[key]
        family = row["family"]
        if set(row["requires"]) <= done and active[family] < CAP:
            chosen.append(key)
            active[family] += 1
    return chosen


def proxies(key):
    if key in miniature.KEYS:
        return [key]
    spec = registry.FITS[key]
    if spec.student:
        if spec.physical and spec.physical.startswith("S."):
            return ["R08", "M03"]
        return ["R00", "M03", "M15"] if transient.slots(key) or spec.physical else ["R00"]
    return ["FROZEN", "SCOUT_SV_MATCH", "OFFLINE", "T02", "Q07"]


def positive(x):
    c.require(type(x) in (float, int) and math.isfinite(x) and x > 0, "Missing resource measurement")
    return x


def profile(row):
    histories = [r["diagnostics"] for r in row["history"]]
    mem = row["memory"]
    c.require(len(mem["cuda"]) == 4 and histories and mem["max_child_kib"] >= 0,
              "Missing memory or epoch evidence")
    return dict(step=max(max(positive(h["step_seconds"]["steady_max"]),
                             positive(h["train_seconds"])/8) for h in histories),
                validation=max(positive(h["validation_seconds"]) for h in histories),
                build=positive(row["build_s"]), replay=positive(row["replay_s"]),
                export=positive(row["export_s"]),
                process=positive(mem["process_peak_kib"])*1024,
                child=mem["max_child_kib"]*1024,
                gpu=max(positive(v["reserved"]) for v in mem["cuda"]))


def estimate(key, measurements, bank_times):
    """Extrapolate the actual measured family. Keep components for human review."""
    rows = measurements[placement.family(key)]
    source = proxies(key)
    peak = {k: max(rows[p][k] for p in source) for k in rows[source[0]]}
    # The mini reads both roles. Charge cold setup per row, without three-reader
    # speedup. Validation includes scoring. Replay includes rebuilding its store.
    cost = dict(train=peak["step"] * STEPS * EPOCHS,
                validation=peak["validation"] * EPOCHS * 1_000_000/192,
                build=peak["build"] * 4_000_000/5952,
                replay=peak["replay"] * 1_000_000/192,
                verification=3600)
    parents = transient.slots(key)
    if parents:
        # M03/M15 include two exports. Use a full measured envelope even for one.
        cost["targets"] = max(rows[p]["export"] for p in ("M03", "M15")) * 3_000_000/5760
    elif registry.FITS[key].student:
        cost["targets"] = 900
    # The larger of the measured validation pass and the projected miniature
    # serves as a floor for the native OFFLINE teacher.
    if key == "OFFLINE":
        cost["validation"] = max(cost["validation"], positive(bank_times["OFFLINE"])*EPOCHS)
    minutes = 60 * math.ceil(1.35*sum(cost.values())/3600)
    target = transient.working_bytes(key, development.TRAIN)
    # 33 GiB largest measured packed-store estimate, 6 GiB mapped imports,
    # 12 GiB staging and runtime, plus worker high watermarks and transient targets.
    host = 51*GIB + target + max(r["process"] for r in rows.values()) + 3*max(
        r["child"] for r in rows.values())
    # Normalized full TRAIN contrastive keys live on card zero only.
    gpu = peak["gpu"] + (development.TRAIN*128*4 if registry.FITS[key].student else 0)
    ram = max(96, 16*math.ceil(1.12*host/(16*GIB)))
    c.require(ram <= 192 and gpu <= 10*GIB and target <= 32*GIB,
              "Resource fit needs review for "+key)
    return dict(proxies=source, cost_seconds=cost, minutes=minutes, ram_gib=ram,
                host_bytes=host, gpu_bytes=gpu, transient_bytes=target)


def resources(measurements, bank_times):
    c.require(set(measurements) == set(placement.DEVICES)
              and all(set(rows) == set(miniature.KEYS) for rows in measurements.values()),
              "Incomplete hardware coverage")
    sizes = {k: estimate(k, measurements, bank_times) for k in graph() if k != REPORT}
    sizes[REPORT] = dict(minutes=7*1440, ram_gib=32)
    sizes["wake"] = dict(minutes=60, ram_gib=8)
    return sizes


def space(path, other_gib, completed=0):
    """Count staged bundle and bank bytes only through current filesystem free space."""
    c.require(type(other_gib) is int and other_gib >= 0 and 0 <= completed <= 58, "Invalid allowance")
    remaining = (8 + other_gib + 6 + 2)*GIB + math.ceil(4*GIB*(58-completed)/58)
    free = shutil.disk_usage(path).free
    inodes = os.statvfs(path).f_favail
    c.require(free >= remaining and inodes >= 10_000,
              f"Space gate requires {remaining} bytes and 10000 inodes, found {free} and {inodes}")
    return dict(available=free, required=remaining, free_inodes=inodes)


def command(plan, key, attempt=1, after=None):
    """All argv come from the authenticated plan. Wake dependencies are per-attempt."""
    wake = after is not None
    family = None if wake else plan["tasks"][key]["family"]
    budget = plan["resources"]["wake" if wake else key]
    label = ("wake-" if wake else "") + key
    campaign = plan["campaign"]
    tag = f"{campaign[:24]}-{label}-{attempt}"
    log = f"{BASE}/campaigns/{campaign}/attempts/{label}/{attempt}/slurm-%j.out"
    project = plan["project"]
    args = ["sbatch", "--parsable", "--partition="+("gpus" if family else "compute"),
            "--account=default", "--qos=normal", "--nodes=1", "--ntasks=1",
            "--cpus-per-task=8", f"--mem={budget['ram_gib']}G", f"--time={budget['minutes']}",
            "--no-requeue", "--export=NONE", "--job-name=r2hf_"+label,
            "--comment="+tag, "--chdir="+project, "--output="+log]
    if family:
        args.extend(["--gres="+placement.GRES[family], "--exclude="+",".join(BLOCKED)])
    if wake:
        args.extend(["--kill-on-invalid-dep=yes", "--dependency=afterany:"+after])
    return args + [project+"/sbatch/run2_hydra_campaign.sh", project, "wake" if wake else "execute",
                   campaign, plan["commit"], key, str(attempt)]


def layout(project, commit, campaign, budgets):
    tasks = graph()
    plan = dict(project=str(project), commit=commit, campaign=campaign, tasks=tasks,
                order=priority(tasks), resources=budgets, family_limit=CAP,
                excluded=list(BLOCKED), first=ready(tasks, set(), set(), set()))
    plan["commands"] = {k: dict(job=command(plan, k), wake=command(plan, k, after="{job_id}"))
                        for k in tasks}
    return plan


def preview():
    """Registry-only, offline exploration. Never construct an executable plan from placeholders."""
    tasks = graph()
    return dict(scope="preview", tasks=tasks, first=ready(tasks, set(), set(), set()),
                family_limit=CAP, excluded=list(BLOCKED), epochs=58*EPOCHS, source=SOURCE,
                profiles={k: proxies(k) for k in tasks if k != REPORT})
