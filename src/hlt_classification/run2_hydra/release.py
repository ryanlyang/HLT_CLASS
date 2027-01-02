"""Reconstruct the training scope from completed Hydra evidence before any release."""
from dataclasses import replace
from types import SimpleNamespace
import re

import numpy as np

from ..data import cache_contracts as cache
from ..run2_inputs.membership import checked_path
from ..run3_hydra import artifacts, contracts as c, placement, scheduler, site
from . import (dispatch, engine, loader, miniature, oscar, planning as p, runtime, storage,
               study, worker)


def production_population(data):
    """Run requires the actual study mapping. Reject even a permutation of the same rows."""
    pop = loader.Population.create(data, False)
    c.require(set(pop.rows) == set(data.rows) == {"train", "validation"}
              and all(rows is data.rows[role] and np.array_equal(
                  pop.indices[role], np.arange(len(rows.labels))) for role, rows in pop.rows.items()),
              "Production row mapping changed")
    return replace(pop, rows=data.rows)


def check_source(project, commit):
    inventory = site.source(project, commit)
    snapshot = runtime.BASE/"worker_code"/p.SOURCE
    runtime.verify_source(snapshot, p.SOURCE)
    for name, sha in c.parse(snapshot/"source.json")["files"].items():
        c.require(cache.sha256_file(checked_path(project, name)) == sha, "Unqualified worker "+name)
    for name in ("scripts/run2_hydra_campaign.py", "sbatch/run2_hydra_campaign.sh"):
        c.require(site.git(project, "ls-files", "--", name) == name, "Untracked operator")
        inventory["files"][name] = cache.sha256_file(checked_path(project, name))
    return c.digest(inventory)


def job_record(folder, key, source, family=False):
    job = c.parse(folder/(key+".json"))
    field = "family" if family else "stage"
    c.require(job == {field: key, "source": source, "job": job["job"]}
              and dispatch.ID.fullmatch(job["job"]), "Foreign allocation")
    return job["job"]


def prerequisites():
    jobs = {}
    for family, keys, directory, pin, prefix in (
        (True, placement.DEVICES, "qualification", p.SOURCE, "r2hq_"),
        (False, oscar.TEACHERS, "bank_runs", worker.EXPORT, "r2hb_"),
    ):
        root = runtime.BASE/directory/pin
        for k in keys:
            job = job_record(root, k, pin, family)
            jobs[k] = (job, prefix+k, pin[:24]+"-"+k)
    rows = scheduler.accounting([x[0] for x in jobs.values()])
    for job, name, comment in jobs.values():
        row = rows.get(job)
        c.require(row and row["job"] == job and row["name"] == name and row["comment"] == comment
                  and dispatch.outcome(row) == "done", "Missing successful prerequisite "+name)
    return {k: rows[job] for k, (job, _, _) in jobs.items()}


def banks(data, jobs, environment):
    pins, times = {}, {}
    root = runtime.BASE/"banks"/worker.EXPORT
    for stage in oscar.TEACHERS:
        key = "OSCAR_"+stage
        doc = c.parse(root/key/"bank.json")
        pin = doc["content_hash"]
        storage.load_bank(data, root, stage, worker.EXPORT, pin)
        alloc = doc["runtime"]
        c.require(alloc["job"] == jobs[stage]["job"] and alloc["node"] not in p.BLOCKED
                  and c.digest(alloc["environment"]) == environment, "Foreign teacher bank")
        times[stage] = p.positive(alloc["validation_s"])
        pins[key] = pin
    return pins, times


def qualification(family):
    folder = runtime.BASE/"qualification"/p.SOURCE/family
    spec = c.parse(folder/"training.json")
    cache.validate_content_hash(spec, expected_contract=worker.PREFIX+"TRAINING/v1")
    doc = worker.read(folder/"qualified.json", "QUALIFICATION",
                      dict(spec=spec["content_hash"], source=p.SOURCE))
    c.require(spec["technical"] is True and doc["family"] == family
              and set(doc["results"]) == set(miniature.KEYS)
              and set(doc["parity"]) == {"hlt", "offline"}
              and all(v["passed"] is True for v in doc["parity"].values()), "Incomplete qualification")
    placement.verify_hardware(doc["allocation"]["hardware"], family)
    c.require(doc["recovery_smoke"] == miniature.check(doc["results"]), "Control replay drift")
    return folder, spec, doc


def inspect_short(data, family, job, environment):
    folder, spec, q = qualification(family)
    pop = loader.Population.create(data, True)
    c.require(q["allocation"]["job"] == job and q["allocation"]["node"] not in p.BLOCKED
              and c.digest(q["allocation"]["environment"]) == environment, "Wrong qualification job")
    pins = {k: v for k, v in spec["parents"].items() if k.startswith("OSCAR_")}
    c.require(spec == worker.manifest(p.SOURCE, pins, True, {k: v.proof() for k, v in pop.rows.items()})
              and set(q["imported"]) == set(pins), "Qualification coverage")
    for imported in q["imported"].values():
        storage.check_replay(imported["replay"], 192)
    mini = SimpleNamespace(rows=pop.rows, teachers=data.teachers,
                           index=dict(content_hash=c.digest(spec["populations"]),
                                      identity_sha256={r: v["ids"] for r, v in spec["populations"].items()}))
    profile = {}
    for key in miniature.KEYS:
        row = q["results"][key]
        path = folder/"fits"/key
        cfg = miniature.recipe(data.index["recipe"], key)
        parents = dict(spec=spec["content_hash"])
        for dep in data.teachers["execution"]["fresh"][key]["parents"].values():
            parents[dep] = pins[dep] if dep in pins else q["results"][dep]["content_hash"]
        inputs = worker.read(path/"inputs.json", "INPUTS", parents)
        binding = dict(spec=parents["spec"], inputs=inputs["content_hash"])
        log = engine.journal(path, p.SOURCE, binding, cfg, True, pop.rows["train"])
        c.require(len(log.chain) == cfg["epochs"] and row["history"] == [r["data"] for r in log.chain]
                  and row["allocation"] == q["allocation"], "Qualification journal drift")
        fit = worker.read(path/"fit.json", "FIT", dict(**parents, inputs=binding["inputs"],
                                                     epoch=log.chain[-1]["content_hash"]))
        c.require(fit == {k: v for k, v in row.items() if k not in ("history", "seconds")}
                  and fit["key"] == key, "Unbound miniature")
        c.verify(path, fit["state"], "selected.pt")
        winner = log.chain[-1]["data"]["best"]
        c.require(fit["epoch"] == winner and fit["validation"] == log.chain[winner-1]["data"]["validation"],
                  "Changed miniature winner")
        pred_parents = dict(spec=parents["spec"], source=p.SOURCE, selected=fit["state"]["sha256"],
                            epoch=fit["parents"]["epoch"])
        arrays = storage.load_predictions(mini, folder, key, pred_parents, fit["predictions"])
        c.require(c.array_hash("logits", arrays["logits"]) == fit["replay"], "Changed miniature logits")
        artifacts.check_metrics(key, fit["validation"],
                                artifacts.check_predictions(key, pop.rows["validation"], arrays), sealed=True)
        if key in ("R00", "C03"):
            for epoch in row["history"]:
                trace = epoch["diagnostics"]["trace"]
                c.require(len(trace) == 8 and all(set(v) == {"network", "gradients", "adam",
                          "rng", "negative"} for v in trace), "Incomplete paired trace")
        profile[key] = p.profile(row)
    return q["content_hash"], profile


def dry_run(project, commit, other_gib):
    """Run on Hydra once prerequisites finish. Never submit a real allocation here."""
    c.require(project == site.ROOT and re.fullmatch("[0-9a-f]{40}", commit), "Wrong checkout")
    evidence = prerequisites()
    tree = check_source(project, commit)
    environment = c.digest(site.environment())
    available = p.space(runtime.BASE, other_gib)
    data = runtime.inputs()
    # Read all shard digests once before release, including shards outside the short population.
    for shards in data.shards.values():
        for shard in shards:
            ref = shard.record
            path = checked_path(data.particles, ref["path"])
            c.require(path.stat().st_size == ref["bytes"] and cache.sha256_file(path) == ref["sha256"],
                      "Dataset drift "+str(path))
    pins, times = banks(data, evidence, environment)
    qualified, measurements = {}, {}
    for family in placement.DEVICES:
        qualified[family], measurements[family] = inspect_short(
            data, family, evidence[family]["job"], environment)
    pop = production_population(data)
    spec = worker.manifest(p.SOURCE, pins, False, {k: v.proof() for k, v in pop.rows.items()})
    plan = p.layout(project, commit, spec["content_hash"], p.resources(measurements, times))
    tests = dispatch.test_requests(plan)
    c.require(check_source(project, commit) == tree, "Changed release during review")
    parents = dict(spec=spec["content_hash"], source=p.SOURCE, tree=tree, environment=environment,
                   **qualified)
    doc = worker.record("RELEASE", parents, training=spec, prereqs=evidence, measurements=measurements,
                        bank_validation_seconds=times, available=available, other_gib=other_gib,
                        plan=plan, tests=tests)
    path = runtime.BASE/"reviews"/(doc["content_hash"]+".json")
    c.publish(path, doc)
    print("Exact dry run", path, "First six", plan["first"], "No jobs submitted.", flush=True)
    return doc


def review(pin, project, commit):
    cache.require_sha256(pin, name="review")
    path = runtime.BASE/"reviews"/(pin+".json")
    doc = c.parse(path)
    cache.validate_content_hash(doc, expected_contract=worker.PREFIX+"RELEASE/v1")
    c.require(doc["content_hash"] == pin, "Wrong dry run")
    tree, environment = check_source(project, commit), c.digest(site.environment())
    parents = dict(source=p.SOURCE, tree=tree, environment=environment,
                   spec=doc["training"]["content_hash"])
    for family in placement.DEVICES:
        _, _, q = qualification(family)
        parents[family] = q["content_hash"]
        c.require(q["allocation"]["job"] == doc["prereqs"][family]["job"]
                  and doc["measurements"][family] == {k: p.profile(v) for k, v in q["results"].items()},
                  "Changed qualification measurements")
    worker.read(path, "RELEASE", parents)
    spec = doc["training"]
    pins = {k: v for k, v in spec["parents"].items() if k.startswith("OSCAR_")}
    c.require(spec == worker.manifest(p.SOURCE, pins, False, spec["populations"]), "Wrong full spec")
    budgets = p.resources(doc["measurements"], doc["bank_validation_seconds"])
    plan = p.layout(project, commit, parents["spec"], budgets)
    c.require(doc["plan"] == plan, "Unreviewed commands")
    commands = dispatch.test_requests(plan, lambda _: {"code": 0})
    c.require(len(commands) == len(doc["tests"]) and all(
        r["response"]["code"] == 0 and r["command"] == t["command"]
        for t, r in zip(commands, doc["tests"])), "Missing request test")
    return doc


def verify_inputs(doc, data):
    env = doc["parents"]["environment"]
    pins, times = banks(data, doc["prereqs"], env)
    spec = worker.manifest(p.SOURCE, pins, False, {k: v.proof() for k, v in data.rows.items()})
    c.require(doc["training"] == spec and doc["bank_validation_seconds"] == times,
              "Recheck teacher sources and populations")
