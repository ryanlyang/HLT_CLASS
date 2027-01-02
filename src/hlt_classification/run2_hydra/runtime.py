"""Hydra boundaries for one qualification allocation or one reviewed fresh fit."""
import os
from pathlib import Path
import time

from ..data import cache_contracts as cache
from ..models import scouting_particle_transformer as weaver
from ..run2_campaign import contracts as old
from ..run2_inputs.membership import checked_path
from ..run3_hydra import contracts as c, parallel, placement, restart, site
from . import export, loader, miniature, study, worker

BASE = Path("/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1")
KIND = "run2_hydra_worker_v1"


def verify_source(project, pin, *, exact=True):
    doc = c.parse(project/"source.json")
    c.require(cache.canonical_sha256(doc) == pin and doc["kind"] == KIND, "Unapproved source")
    if exact:
        inventory = {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}
        c.require(inventory == set(doc["files"]) | {"source.json"}, "Unexpected source files")
    for path, digest in doc["files"].items():
        c.require(cache.sha256_file(checked_path(project, path)) == digest, "Changed source "+path)


def allocation(family):
    node = os.environ["SLURMD_NODENAME"]
    c.require(node not in {"gpu1701", "gpu1902"} and os.environ["SLURM_CPUS_PER_TASK"] == "8"
              and os.environ["SLURM_JOB_ID"].isdigit(), "Unexpected allocation")
    info = dict(job=os.environ["SLURM_JOB_ID"], node=node, environment=site.environment(),
                hardware=site.qualify_devices(family))
    print("Allocation", info["job"], node, family, info["hardware"]["driver"], flush=True)
    return info


def inputs():
    return study.Study.open(checked_path(BASE, "membership/"+old.MEMBERSHIP),
                            checked_path(BASE, "datasets/"+study.PARTICLES),
                            checked_path(BASE, "imports/"+study.TEACHERS))


def suite(run):
    results = {}
    for key in miniature.KEYS:
        # Exercise the spawned full-data reader without paying new pool
        # startup on every tiny tile. Both modes run exactly the same _read.
        run.workers = 3 if key == "M0HLT" else 0
        start = time.monotonic()
        result = run.execute(key)
        history = [r["data"] for r in run.log(key, result["parents"]["inputs"]).chain]
        results[key] = dict(history=history, seconds=time.monotonic()-start, **result)
        print("Qualified", key, round(results[key]["seconds"], 2), "s", flush=True)
    recovery = miniature.check(results)
    return results, recovery


def qualify(project, source, family):
    c.require(project == BASE/"worker_code"/source, "Wrong qualification root")
    verify_source(project, source)
    info = allocation(family)
    dest = checked_path(BASE, "qualification/"+source+"/"+family)
    with restart.exclusive(dest):
        c.require(not (dest/"qualified.json").exists(), "Already qualified")
        export.check_space(BASE, 4)
        parity = dict(hlt=weaver.validate_scouting_weaver_fp32_parity(),
                      offline=weaver.validate_native_offline_weaver_fp32_parity())
        c.require(all(row["passed"] is True for row in parity.values()), "Installed Weaver differs")
        print("Installed Weaver parity passed", flush=True)
        t = time.monotonic()
        pop = loader.Population.create(inputs(), True)
        setup_s = time.monotonic()-t
        print("Checked population", round(setup_s, 2), "s", flush=True)
        frozen, records = miniature.frozen(pop, parallel.DEVICES[0])
        pins = {"OSCAR_"+k: c.digest(worker.banks_for(a)) for k, a in frozen.items()}
        run = worker.Run(dest, pop, parallel.DEVICES, source, pins, local_banks=frozen,
                         allocation=info, guard=lambda: export.check_space(BASE, 1))
        results, recovery = suite(run)
        verify_source(project, source)
        receipt = worker.record("QUALIFICATION", dict(spec=run.pin, source=source),
                                setup_s=setup_s, imported=records, parity=parity, allocation=info,
                                results=results, recovery_smoke=recovery, family=family)
        c.publish(dest/"qualified.json", receipt)
        print("QUALIFIED", family, receipt["content_hash"], flush=True)


def train(project, source, campaign, key, commit):
    """No queueing authority. Require an independently prepared, reviewed spec."""
    for pin in (campaign, source):
        cache.require_sha256(pin, name="pin")
    root = checked_path(BASE, "campaigns/"+campaign)
    spec = c.parse(root/"training.json")
    cache.validate_content_hash(spec, expected_contract=worker.PREFIX+"TRAINING/v1")
    c.require(spec["content_hash"] == campaign and spec["technical"] is False
              and spec["parents"]["source"] == source, "Unreviewed training scope")
    snapshot = checked_path(BASE, "worker_code/"+source)

    def check():
        verify_source(snapshot, source)
        site.source(project, commit)
        hashes = c.parse(snapshot/"source.json")["files"]
        for name, digest in hashes.items():
            c.require(cache.sha256_file(checked_path(project, name)) == digest,
                      "Release differs from qualified worker "+name)

    check()
    for family in placement.DEVICES:
        path = checked_path(BASE, "qualification/"+source+"/"+family)
        short = c.parse(path/"training.json")
        cache.validate_content_hash(short, expected_contract=worker.PREFIX+"TRAINING/v1")
        q = worker.read(path/"qualified.json", "QUALIFICATION",
                        dict(spec=short["content_hash"], source=source))
        c.require(q["family"] == family and short["technical"] is True
                  and set(q["results"]) == set(miniature.KEYS), "Incomplete qualification")
        miniature.check(q["results"])
    info = allocation(placement.family(key))
    info["commit"] = commit
    pop = loader.Population.create(inputs(), False)
    pins = {k: v for k, v in spec["parents"].items() if k.startswith("OSCAR_")}
    def guard():
        export.check_space(BASE, 1)
        check()

    run = worker.Run(root, pop, parallel.DEVICES, source, pins, bank_root=BASE/"banks"/worker.EXPORT,
                     workers=3, guard=guard, allocation=info)
    c.require(run.pin == campaign and run.routes[key]["gpu"] == info["hardware"]["family"],
              "Unverified science allocation")
    with restart.exclusive(root/"checks"/key):
        run.execute(key)
        check()
