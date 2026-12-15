"""Oscar-only planning, dependency-bound submission, and site acceptance."""
from __future__ import annotations

from importlib import metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from ..data.cache_contracts import sha256_file, write_immutable_json
from . import contracts as c, transfer, sampling

BASE = Path("/oscar/home/rlyang/hlt_classification")
RUNTIME = BASE / "environments/new_balanced_oscar_v1"
SCRATCH = Path("/oscar/scratch/rlyang/hlt_classification")
PROJECT = Path(__file__).resolve().parents[3]
WORKER = "sbatch/run_run3_pilot.sh"
REQUIRED = (WORKER, "sbatch/run3_pilot_environment.sh", "scripts/run3_pilot.py", "scripts/queue_run3_pilot.sh",
            "tests/test_run3_campaign.py", "docs/plans/RUN3_SCOUTING_PILOT.md",
            "tests/test_run3_class_balanced.py", "docs/RUN3_SCOUTING_CLASS_BALANCED_OSCAR.md",
            "docs/plans/RUN3_SCOUTING_CLASS_BALANCED_PLAN.md")
HOURS = dict(prepare=24, miniature=4, M0HLT=12, OFFLINE=12, CONCAT=24, DE050=12, DE000=12)
GIB = 2**30


def _run(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}
    result = subprocess.run(args, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()} {result.stdout.strip()}")
    return result.stdout.strip()


def source(commit):
    git = ["git", "-C", str(PROJECT)]
    if (not re.fullmatch("[0-9a-f]{40}", commit) or _run(git+["rev-parse", "HEAD"]) != commit
            or _run(git+["status", "--porcelain", "--untracked-files=all"])):
        raise ValueError("Expected a clean checkout at the exact supplied commit")
    _run(git + ["merge-base", "--is-ancestor", commit, "origin/main"])
    files = set(_run(git + ["ls-files"]).splitlines())
    pilot = {f.relative_to(PROJECT).as_posix() for f in Path(__file__).parent.glob("*.py")}
    if not set(REQUIRED).union(pilot).issubset(files):
        raise ValueError("Pilot implementation missing from the pinned commit")
    return dict(project=str(PROJECT), commit=commit, worker_sha256=sha256_file(PROJECT / WORKER),
                tree=_run(git+["rev-parse", "HEAD^{tree}"]))


def environment():
    if (Path(sys.prefix).resolve() != RUNTIME.resolve() or os.environ.get("PYTHONNOUSERSITE") != "1"
            or os.environ.get("LD_LIBRARY_PATH", "").split(":")[0] != str(RUNTIME/"lib")):
        raise ValueError("Use the registered Oscar Python environment")
    import weaver.nn.model.ParticleTransformer as part
    path = Path(part.__file__).resolve(strict=True)
    if not path.is_relative_to(RUNTIME.resolve()):
        raise ValueError("Unexpected installed Weaver location")
    packages = {name: metadata.version(name) for name in
                ("numpy", "awkward", "uproot", "scipy", "scikit-learn", "torch", "weaver-core")}
    return dict(runtime=str(RUNTIME), python=sys.version, packages=packages,
                particle_transformer=sha256_file(path))


def _balanced(spec):
    profile = spec.get("sampling_profile")
    if profile not in (None, sampling.PROFILE):
        raise ValueError("Unknown sampling profile")
    return profile == sampling.PROFILE


def _recipe(mode, class_balanced):
    return sampling.recipe(mode) if class_balanced else c.recipe(mode)


def read_spec(path):
    obj = c.load_json(path)
    kind = "BALANCED_SPEC" if _balanced(obj) else "SPEC"
    return c.read(path, kind)


def _job_prefix(class_balanced):
    return "r3scb_" if class_balanced else "r3sc_"


def locations(commit, mode, run, class_balanced=False):
    if mode not in ("mini", "pilot") or not re.fullmatch(r"r[1-9][0-9]*", run):
        raise ValueError("Expected mode mini or pilot and a run such as r1")
    prefix = "run3_scouting_balanced" if class_balanced else "run3_scouting"
    name = f"{prefix}_{commit[:8]}_{run}"
    return BASE/"checkpoints"/name/mode, SCRATCH/"caches"/name/mode


def dependencies(mode):
    if mode == "mini":
        return {"prepare": [], "miniature": ["prepare"]}
    if mode != "pilot":
        raise ValueError("Bad pilot mode")
    return {"prepare": [], "M0HLT": ["prepare"], "OFFLINE": ["prepare"], "CONCAT": ["prepare"],
            "DE050": list(c.STAGES[:3]), "DE000": ["DE050"]}


def commands(spec):
    out = {}
    for task in dependencies(spec["recipe"]["mode"]):
        gpu = task != "prepare"
        args = ["sbatch", "--parsable", "--no-requeue", "--nodes=1", "--ntasks=1",
                "--export=NONE", "--account=default", "--cpus-per-task=6", "--mem=64000M",
                "--partition=" + ("gpu" if gpu else "batch"), f"--time={HOURS[task]}:00:00",
                "--job-name=" + _job_prefix(_balanced(spec)) + task, "--chdir=" + spec["source"]["project"],
                "--output=" + str(Path(spec["root"]) / (task+"-%j.out"))]
        if gpu:
            args += ["--qos=norm-gpu", "--gres=gpu:l40s:1"]
        project = spec["source"]["project"]
        out[task] = args + [str(Path(project)/WORKER), project, spec["root"], str(RUNTIME), task]
    return out


def measurements(spec, cache, results, capacity):
    """Conservative compute projection from all five miniature fits. No quality gates."""
    balanced = _balanced(spec)
    def count(mode, role):
        return sum(_recipe(mode, balanced)["quotas"][role])
    population_ratio = count("pilot", "train") / count("mini", "train")
    train = sampling.draws(_recipe("pilot", balanced)) / sampling.draws(_recipe("mini", balanced))
    valid = count("pilot", "validation") / count("mini", "validation")
    epochs = _recipe("pilot", balanced)["epochs"]
    seconds = {"prepare": cache["seconds"] * max(population_ratio, valid)}
    for name, result in results.items():
        seconds[name] = (epochs*(result["train_seconds"]*train + result["validation_seconds"]*valid)
                         + result["export_seconds"]*population_ratio)
    peak = max(r["gpu_reserved_bytes"] for r in results.values())
    if set(results) != set(c.STAGES) or not 0 < peak < .94*capacity:
        raise ValueError("Incomplete miniature or insufficient GPU memory margin")
    import math
    for name, v in seconds.items():
        if not math.isfinite(v) or v <= 0 or 1.3*v + 1200 > 3600*HOURS[name]:
            raise ValueError(f"Review measured time for {name}: {v:.1f}s projected before margin")
    return dict(seconds=seconds, peak_reserved=peak, capacity=capacity,
                per_fit_reserved={k: r["gpu_reserved_bytes"] for k,r in results.items()},
                cache_bytes=cache["bytes"], mini_spec=spec["content_hash"])


def _population(spec):
    return c.read(Path(spec["root"])/"population.json", "POPULATION", {"spec": spec["content_hash"]})


def _qualification(spec):
    """Recheck the exact site miniature, its results and its teacher banks."""
    from . import training
    root = Path(spec["root"])
    cache = _population(spec)
    fits = {}
    for stage in c.STAGES:
        training.completed(spec, cache, stage, fits)
    final = c.read(root/"results.json", "RESULTS", training._parents(spec, cache, fits))
    receipt = c.read(root/"qualification.json", "QUALIFICATION",
                     dict(spec=spec["content_hash"], results=final["content_hash"]))
    _accepted(spec, "prepare", cache["job"]["attempt"], cache["job"]["id"])
    _terminal(cache["job"]["id"], "prepare", success=True, class_balanced=_balanced(spec))
    attempt = _accepted(spec, "miniature", receipt["attempt"], receipt["job"])
    if (attempt["job"] != receipt["job"]
            or receipt["resources"] != measurements(spec, cache, fits, receipt["resources"]["capacity"])
            or "L40S" not in receipt["gpu"].upper()):
        raise ValueError("Site qualification differs")
    _terminal(attempt["job"], "miniature", success=True, class_balanced=_balanced(spec))
    return receipt["content_hash"]


def specification(commit, mode, run, class_balanced=False):
    root, cache = locations(commit, mode, run, class_balanced)
    src, env = source(commit), environment()
    bundle = Path(transfer.DEST)/transfer.LOCKED_BUNDLE[:16]
    parents = dict(bundle=transfer.LOCKED_BUNDLE)
    if mode == "pilot":
        mini = read_spec(root.parent/"mini"/"campaign_spec.json")
        if (mini["source"] != src or mini["environment"] != env or mini["parents"] != parents
                or _balanced(mini) != class_balanced
                or mini["recipe"] != _recipe("mini", class_balanced) or mini["root"] != str(root.parent/"mini")
                or mini["bundle"] != str(bundle) or mini["run"] != run):
            raise ValueError("A matching Oscar miniature is required")
        parents["qualification"] = _qualification(mini)
    fields = dict(sampling_profile=sampling.PROFILE) if class_balanced else {}
    return c.record("BALANCED_SPEC" if class_balanced else "SPEC", parents,
                    run=run, root=str(root), cache=str(cache), bundle=str(bundle),
                    source=src, environment=env, recipe=_recipe(mode, class_balanced), dependencies=dependencies(mode),
                    evaluation_scope="development_validation", final_test_accessed=False,
                    event_independence_verified=False, **fields)


def _terminal(job, task, *, success=False, class_balanced=False):
    output = _run(["sacct", "-S", "now-60days", "-n", "-X", "-P", "-j", job,
                   "-o", "JobIDRaw,JobName%80,User,State%40,ExitCode"])
    fields = output.split("|")
    allowed = {"COMPLETED"} if success else {
        "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "PREEMPTED", "NODE_FAIL"}
    if (len(output.splitlines()) != 1 or len(fields) < 5
            or fields[:3] != [job, _job_prefix(class_balanced)+task, "rlyang"] or fields[3].split(" ")[0] not in allowed
            or success and fields[4] != "0:0"):
        raise ValueError(f"Check terminal Oscar accounting for {task}, job {job}: {output}")


def _accepted(spec, task, attempt, job):
    if not re.fullmatch("[1-9][0-9]*", job) or type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid job or attempt")
    folder = Path(spec["root"])/f"submit_{attempt}"
    plan = c.read(folder/"plan.json", "PLAN", dict(spec=spec["content_hash"]))
    row = c.read(folder/(task+".json"), "JOB", dict(plan=plan["content_hash"]))
    request = c.read(folder/(task+".request.json"), "REQUEST", dict(plan=plan["content_hash"]))
    deps = [c.read(folder/(k+".json"), "JOB", dict(plan=plan["content_hash"]))["job"]
            for k in spec["dependencies"][task] if k in plan["tasks"]]
    if (plan["attempt"] != attempt or row["dependencies"] != deps
            or request["command"] != _command(commands(spec)[task], deps, attempt)
            or row["job"] != job or row["task"] != task or plan["commands"][task] != commands(spec)[task]
            or row["attempt"] != attempt):
        raise ValueError("Unbound Slurm job")
    return row


def _command(template, deps, attempt):
    options = ["--dependency=afterok:"+":".join(deps), "--kill-on-invalid-dep=yes"] if deps else []
    return ["sbatch", *options, *template[1:], str(attempt)]


def _remaining(spec, attempt):
    root = Path(spec["root"])
    tasks = list(dependencies(spec["recipe"]["mode"]))
    if attempt == 1:
        return tasks
    for prev in range(1, attempt):
        ledger = c.read(root/f"submit_{prev}"/"ledger.json", "LEDGER", dict(spec=spec["content_hash"]))
        plan = c.read(root/f"submit_{prev}"/"plan.json", "PLAN", dict(spec=spec["content_hash"]))
        if ledger["plan"] != plan["content_hash"] or set(ledger["jobs"]) != set(plan["tasks"]):
            raise ValueError("Submission ledger incomplete")
        for task, job in ledger["jobs"].items():
            _accepted(spec, task, prev, job)
            _terminal(job, task, class_balanced=_balanced(spec))
    if (root/"population.json").exists():
        cache = _population(spec)
        tasks.remove("prepare")
        if spec["recipe"]["mode"] == "pilot":
            from .training import completed
            for task in c.STAGES:
                if (root/task/"training_report.json").exists() and task != "DE000":
                    completed(spec, cache, task)
                    tasks.remove(task)
    finish = "qualification.json" if spec["recipe"]["mode"] == "mini" else "results.json"
    if (root/finish).exists():
        raise FileExistsError("Campaign already published")
    return tasks


def submit(spec, home_gib, scratch_gib, attempt, execute=None):
    mode = spec["recipe"]["mode"]
    if spec["dependencies"] != dependencies(mode) or spec["recipe"] != _recipe(mode, _balanced(spec)):
        raise ValueError("Unregistered schedule or job dependencies")
    if mode == "pilot" and not spec["parents"].get("qualification"):
        raise PermissionError("Run the matching miniature first")
    if os.environ.get("USER") != "rlyang" or not re.search(
            r"(?m)^\s*ClusterName\s*=\s*slurmctld\s*$", _run(["scontrol", "show", "config"])):
        raise PermissionError("Submission is limited to the registered Oscar site")
    if type(attempt) is not int or not 1 <= attempt <= 20:
        raise ValueError("Invalid submission attempt")
    for path, needed, free in ((BASE, 1 if mode == "mini" else 6, home_gib),
                               (SCRATCH, 2 if mode == "mini" else 55, scratch_gib)):
        if free < needed or shutil.disk_usage(path).free < needed*GIB:
            raise ValueError(f"Need {needed} GiB available at {path}")
    if transfer.staged_manifest(spec["bundle"])["content_hash"] != spec["parents"]["bundle"]:
        raise ValueError("Unexpected Oscar bundle")
    root = Path(spec["root"])
    folder = root/f"submit_{attempt}"
    path = root/"campaign_spec.json"
    if execute is None and attempt == 1 and not path.exists():
        root.mkdir(parents=True, exist_ok=False)
        Path(spec["cache"]).mkdir(parents=True, exist_ok=False)
        write_immutable_json(path, spec)
    if (read_spec(path) != spec or not Path(spec["cache"]).is_dir()
            or (folder/"claimed").exists() or (root/f"submit_{attempt+1}").exists()):
        raise ValueError("Changed, missing or already submitted campaign. Inspect its exact ledger.")
    tasks = _remaining(spec, attempt)
    cmds = commands(spec)
    plan = c.record("PLAN", dict(spec=spec["content_hash"]), attempt=attempt,
                    tasks=tasks, commands={task: cmds[task] for task in tasks})
    if execute is None:
        for task in tasks:
            command = cmds[task]
            print(" ".join(command + [str(attempt)]), "afterok", spec["dependencies"][task], flush=True)
            print(task, _run(["sbatch", "--test-only", *command[1:], str(attempt)]), flush=True)
        write_immutable_json(folder/"plan.json", plan)
        print(f"Dry run only. No jobs submitted.\nRoot {root}\nPlan {plan['content_hash']}")
        return
    if execute != plan["content_hash"] or c.read(folder/"plan.json", "PLAN") != plan:
        raise PermissionError("Review and supply the exact dry-run plan digest")
    (folder/"claimed").mkdir()
    jobs = {}
    for task in tasks:
        deps = [jobs[k] for k in spec["dependencies"][task] if k in jobs]
        command = _command(cmds[task], deps, attempt)
        c.publish(folder/(task+".request.json"), "REQUEST", dict(plan=execute), command=command)
        job = _run(command).split(";")[0]
        if not re.fullmatch("[1-9][0-9]*", job):
            raise RuntimeError("Ambiguous sbatch result. Inspect request journal before any retry.")
        c.publish(folder/(task+".json"), "JOB", dict(plan=execute),
                  attempt=attempt, task=task, job=job, dependencies=deps)
        jobs[task] = job
        print(f"QUEUED {task} {job}", flush=True)
    c.publish(folder/"ledger.json", "LEDGER", dict(spec=spec["content_hash"]), jobs=jobs, plan=execute)
    print("Registered all jobs in", folder/"ledger.json")


def worker(root, task, attempt):
    root = Path(root)
    spec = read_spec(root/"campaign_spec.json")
    job = os.environ["SLURM_JOB_ID"]
    mode = spec["recipe"]["mode"]
    balanced = _balanced(spec)
    expected_root, expected_cache = locations(spec["source"]["commit"], mode, spec["run"], balanced)
    if (str(root) != spec["root"] or root != expected_root or Path(spec["cache"]) != expected_cache
            or task not in spec["dependencies"] or spec["parents"]["bundle"] != transfer.LOCKED_BUNDLE
            or spec["final_test_accessed"] is not False or spec["evaluation_scope"] != "development_validation"
            or (mode == "pilot" and not spec["parents"].get("qualification"))
            or os.environ.get("SLURM_JOB_NAME") != _job_prefix(balanced)+task or os.environ.get("USER") != "rlyang"
            or source(spec["source"]["commit"]) != spec["source"] or environment() != spec["environment"]
            or _recipe(mode, balanced) != spec["recipe"]
            or spec["dependencies"] != dependencies(spec["recipe"]["mode"])):
        raise ValueError("Foreign job, source or environment")
    # A very fast scheduler can start a job before sbatch returns its ID.
    for _ in range(60):
        if (root/f"submit_{attempt}"/(task+".json")).exists():
            break
        time.sleep(1)
    _accepted(spec, task, attempt, job)
    if mode == "pilot":
        proof = c.read(root.parent/"mini"/"qualification.json", "QUALIFICATION")
        if proof["content_hash"] != spec["parents"]["qualification"]:
            raise ValueError("Miniature evidence changed")
    (root/f"submit_{attempt}"/(task+".started")).mkdir()
    if task == "prepare":
        from . import population
        population.prepare(spec, job=dict(id=job, attempt=attempt))
        return
    import torch
    from . import training
    if (torch.cuda.device_count() != 1 or "L40S" not in torch.cuda.get_device_name().upper()
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one BF16 L40S")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    cache = _population(spec)
    for name in c.STAGES if task == "miniature" else (task,):
        training.fit(spec, cache, name, device, job)
    if task in ("miniature", "DE000"):
        final = training.summarize(spec, cache)
        if task == "miniature":
            fits = {}
            for stage in c.STAGES:
                training.completed(spec, cache, stage, fits)
            stats = measurements(spec, cache, fits, torch.cuda.get_device_properties(0).total_memory)
            c.publish(root/"qualification.json", "QUALIFICATION",
                      dict(spec=spec["content_hash"], results=final["content_hash"]),
                      job=job, attempt=attempt, gpu=torch.cuda.get_device_name(), resources=stats)
            print("Site miniature passed", stats)
