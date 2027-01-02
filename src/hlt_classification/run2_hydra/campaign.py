"""Operate one approved Run 2 study. No final-test path, automatic retries or cleanup."""
import os
import time

from ..data import cache_contracts as cache
from ..run2_inputs.membership import checked_path
from ..run3_hydra import contracts as c, parallel, placement, site
from . import dispatch, export, planning as p, release, results, runtime, storage, worker


def folder(campaign):
    cache.require_sha256(campaign, name="campaign")
    return checked_path(runtime.BASE, "campaigns/"+campaign)


def production_evidence(doc):
    """Bind both real allocations and their receipts from the revalidated release."""
    c.require(doc["parents"]["source"] == p.SOURCE, "Wrong qualification source")
    checks = {}
    for family in (placement.PASCAL, placement.TURING):
        job = doc["prereqs"].get(family, {}).get("job")
        c.require(isinstance(job, str) and dispatch.ID.fullmatch(job),
                  "Missing qualification allocation for "+family)
        digest = cache.require_sha256(doc["parents"].get(family), name=family+" qualification")
        checks[family] = dict(job=job, receipt=digest)
    c.require(len({r["job"] for r in checks.values()}) == 2
              and len({r["receipt"] for r in checks.values()}) == 2,
              "Hydra qualifications must be distinct")
    return dict(site="hydra", source=p.SOURCE, qualifications=checks)


def verify_outputs(root, doc, rows, keys):
    """Check each released dependency against its successful attempt and exact ancestry."""
    training = doc["training"]
    seen = {}
    def check(key):
        if key in seen:
            return seen[key]
        if key.startswith("OSCAR_"):
            return training["parents"][key]
        c.require(rows[key]["status"] == "done", "Unfinished parent "+key)
        path = root/"fits"/key
        parents = {k: check(k) for k in doc["plan"]["tasks"][key]["inputs"]}
        parents["spec"] = training["content_hash"]
        inputs = worker.read(path/"inputs.json", "INPUTS", parents)
        tip = c.read(path/"epochs"/"15.json", "EPOCH", "development_validation", p.SOURCE)
        fit = worker.read(path/"fit.json", "FIT", dict(**parents, inputs=inputs["content_hash"],
                                                     epoch=tip["content_hash"]))
        c.require(fit["content_hash"] == rows[key]["output"] and fit["key"] == key
                  and inputs["key"] == key and fit["epoch"] == tip["data"]["best"]
                  and tip["data"]["update"] == p.STEPS*p.EPOCHS, "Invalid completion "+key)
        c.verify(path, fit["state"], "selected.pt")
        dest = root/"predictions"/key
        pred = c.parse(dest/"validation.json")
        cache.validate_content_hash(pred, expected_contract=storage.PREDICTIONS)
        c.require(pred["content_hash"] == fit["predictions"] and pred["fit"] == key,
                  "Wrong prediction digest")
        c.verify(dest, pred["logits"], "logits.npy")
        seen[key] = fit["content_hash"]
        return seen[key]
    for key in keys:
        for parent in doc["plan"]["tasks"][key]["requires"]:
            check(parent)


def check_report(root, doc, rows):
    if rows.get(p.REPORT, {}).get("status") != "done":
        return
    parents = dict(spec=doc["parents"]["spec"], release=doc["content_hash"])
    parents.update({k: h for k, h in doc["training"]["parents"].items() if k.startswith("OSCAR_")})
    parents.update({k: rows[k]["output"] for k in doc["plan"]["tasks"][p.REPORT]["requires"]})
    c.require(results.verify(root/"report", parents) == rows[p.REPORT]["output"], "Report changed")


def launch(pin, commit, token):
    """Operator action only. Reverify after dry review. Never called from Slurm."""
    c.require(token == "SUBMIT_"+pin, "Explicit approval of the exact release required")
    doc = release.review(pin, site.ROOT, commit)
    evidence = production_evidence(doc)
    root = folder(doc["parents"]["spec"])
    with dispatch.serialized(root):
        c.require(not (root/"authorized.json").exists() and not (root/"attempts").exists(),
                  "Already registered. Use status then advance")
        c.require(release.prerequisites() == doc["prereqs"], "Changed prerequisite accounting")
        release.verify_inputs(doc, runtime.inputs())
        p.space(root, doc["other_gib"])
        c.publish(root/"training.json", doc["training"])
        auth = worker.record("AUTHORIZED", dict(release=pin, spec=doc["parents"]["spec"]),
                             approval=token, miniature=evidence)
        c.publish(root/"authorized.json", auth)
    return operate(doc["parents"]["spec"], commit, "advance")


def load(campaign, commit):
    root = folder(campaign)
    pin = c.parse(root/"authorized.json")["parents"]["release"]
    auth = worker.read(root/"authorized.json", "AUTHORIZED", dict(release=pin, spec=campaign))
    c.require(auth["approval"] == "SUBMIT_"+pin, "Missing approval")
    doc = release.review(pin, site.ROOT, commit)
    c.require(auth["miniature"] == production_evidence(doc), "Hydra qualification evidence changed")
    c.require(doc["parents"]["spec"] == campaign and c.parse(root/"training.json") == doc["training"],
              "Registered training changed")
    return root, doc


def guard_next(root, doc, rows, keys):
    completed = sum(r["status"] == "done" for k, r in rows.items() if k != p.REPORT)
    p.space(root, doc["other_gib"], completed)
    verify_outputs(root, doc, rows, keys)


def waiting(ledger, key, n, job, wake):
    # A newly started job may precede its own accounting row or the terminal
    # record of its afterany parent. Never infer completion from the dependency.
    for _ in range(36):
        job_ids = [job]
        if wake:
            job_ids.append(ledger.accepted(key, n)["job"])
        rows = ledger.accounting(job_ids)
        if (set(rows) == set(job_ids) and rows[job]["state"] == "RUNNING"
                and (not wake or dispatch.outcome(rows[job_ids[1]]) != "active")):
            return ledger.authenticate(key, n, job, wake)
        time.sleep(5)
    raise ValueError("Slurm accounting did not settle. Inspect with status")


def operate(campaign, commit, mode, *, key=None, n=None, job=None, wake=False):
    root, doc = load(campaign, commit)
    ledger = dispatch.Ledger(root, doc)
    if mode == "status":
        rows = ledger.scan()
        check_report(root, doc, rows)
        return dict(campaign=campaign, rows=rows, finished=rows.get("report", {}).get("status") == "done",
                    completed=sum(k != p.REPORT and v["status"] == "done" for k, v in rows.items()),
                    remaining=[k for k in doc["plan"]["tasks"] if k not in rows])
    with dispatch.serialized(root):
        if mode == "adopt":
            ledger.adopt(key, n, job, wake)
            return dict(adopted=job)
        if mode == "confirm-rejection":
            ledger.rejected(key, n, wake)
            return dict(rejected=key, attempt=n, wake=wake)
        if mode in ("wake", "execute"):
            job = os.environ["SLURM_JOB_ID"]
            receipt = waiting(ledger, key, n, job, mode == "wake")
        if mode != "execute":
            c.require(mode in ("advance", "retry", "wake"), "Unknown action")
            retry = (key, job) if mode == "retry" else None
            result = ledger.advance(lambda rows, keys: guard_next(root, doc, rows, keys), retry)
            if result["finished"]:
                check_report(root, doc, ledger.scan())
            return result
        rows = ledger.scan()
        c.require(rows[key]["job"] == job and rows[key]["status"] == "active", "Obsolete attempt")
        guard_next(root, doc, rows, [key])

    # Training and reporting run outside the campaign lock. Only the task's
    # own artifact writer holds an exclusive lock during the long computation.
    def guard():
        export.check_space(root, 1+doc["other_gib"])
        c.require(release.check_source(site.ROOT, commit) == doc["parents"]["tree"],
                  "Release changed during execution")

    info = None
    if key != p.REPORT:
        family = placement.family(key)
        info = runtime.allocation(family)
        info["commit"] = commit
        _, _, q = release.qualification(family)
        placement.check_compatibility(info["hardware"], q["allocation"]["hardware"], family, key)
    data = runtime.inputs()
    pop = release.production_population(data)
    pins = {k: v for k, v in doc["training"]["parents"].items() if k.startswith("OSCAR_")}
    run = worker.Run(root, pop, parallel.DEVICES, p.SOURCE, pins, bank_root=runtime.BASE/"banks"/worker.EXPORT,
                     workers=3, guard=guard, allocation=info)
    c.require(run.pin == campaign, "Training population changed")
    if key == p.REPORT:
        release.verify_inputs(doc, data)
        with dispatch.serialized(root/"report"):
            output = results.publish(run, doc, rows, guard)
    else:
        fit = run.execute(key)
        original = fit["allocation"]
        c.require(original["commit"] == commit and original["job"] in
                  {ledger.accepted(key, attempt)["job"] for attempt in range(1, n+1)
                   if not ledger.is_rejected(key, attempt)},
                  "Fit from another release or allocation")
        output = fit["content_hash"]
    guard()
    ledger.result(key, n, receipt, output)
    return dict(completed=key, attempt=n, output=output)
