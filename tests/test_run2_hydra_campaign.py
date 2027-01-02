"""No network or scheduler access. Exercise real campaign state transitions against fake Slurm."""
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.run2_hydra import (campaign, dispatch, loader, miniature, oscar,
                                           planning as p, release, results, study, worker)
from hlt_classification.run3_hydra import contracts as c, metrics, parallel, placement
from hlt_classification.run3_pilot import reporting


def measured():
    return {family: {k: dict(step=.5, validation=2., build=5., replay=2., export=10.,
                             process=3*p.GIB, child=2*p.GIB, gpu=3*p.GIB)
                     for k in miniature.KEYS} for family in placement.DEVICES}


def document():
    plan = p.layout("/cs/home/rlyang/hlt_u100_pairs/release", "a"*40, "b"*64,
                    p.resources(measured(), {"OFFLINE": 900}))
    return worker.record("RELEASE", {}, plan=plan)


class Fake:
    def __init__(self):
        self.records, self.requests = {}, []

    def send(self, argv):
        assert argv[0:2] == ["sbatch", "--parsable"]
        opts = dict(x.split("=", 1) for x in argv if x.startswith("--") and "=" in x)
        job = str(40000+len(self.records))
        self.requests.append(argv)
        self.records[job] = dict(job=job, name=opts["--job-name"], comment=opts["--comment"],
                                 state="PENDING", code="0:0")
        return dict(code=0, stdout=job+";hydra\n", stderr="")

    def read(self, jobs):
        return {j: self.records[j] for j in jobs}

    def finish(self, book, key, n=1, fail=False):
        receipt = book.accepted(key, n)
        job = receipt["job"]
        row = self.records[job]
        row["state"] = "RUNNING"
        assert book.authenticate(key, n, job) == receipt
        if fail:
            row.update(state="FAILED", code="1:0")
        else:
            book.result(key, n, receipt, c.digest([key, n]))
            row.update(state="COMPLETED")
        wake = book.accepted(key, n, job)
        self.records[wake["job"]]["state"] = "RUNNING"
        assert book.authenticate(key, n, wake["job"], True) == wake
        self.records[wake["job"]]["state"] = "COMPLETED"


def ledger(tmp_path):
    fake = Fake()
    return fake, dispatch.Ledger(tmp_path, document(), send=fake.send, accounting=fake.read,
                                 search=lambda *_: set(fake.records))


def guard(rows, chosen):
    for key in chosen:
        assert all(rows[k]["status"] == "done" for k in p.graph()[key]["requires"])


def test_plan_real_58_and_every_resource_shape():
    plan = document()["plan"]
    assert len(plan["commands"]) == 59
    assert plan["first"] == ["M0HLT", "OFFLINE", "R00", "COMMON", "T02", "Q07"]
    assert plan["tasks"]["M03"]["requires"] == ["T02", "FROZEN"]
    assert plan["tasks"]["FROZEN"]["requires"] == ["COMMON"]
    assert plan["tasks"]["R00"]["inputs"] == ["OSCAR_OFFLINE", "OSCAR_CONCAT", "OSCAR_DE050"]
    assert "CONCAT" not in plan["tasks"] and "DE050" not in plan["tasks"]
    assert Counter(t["family"] for t in plan["tasks"].values()) == {"1080ti": 28, "2080ti": 30, None: 1}
    for key, cmds in plan["commands"].items():
        assert cmds["job"][-5:] == ["execute", "b"*64, "a"*40, key, "1"]
        assert "--dependency=afterany:{job_id}" in cmds["wake"]
        assert "--partition=compute" in cmds["wake"]
        if key != "report":
            assert "--exclude=gpu1701,gpu1902" in cmds["job"]
            assert "--gres="+placement.GRES[placement.family(key)] in cmds["job"]
            assert plan["resources"][key]["minutes"] > 2880
    def test_only(args):
        assert args[:2] == ["sbatch", "--test-only"]
        assert not any("dependency=" in x or "{" in x for x in args)
        return {"code": 0}
    assert len(dispatch.test_requests(plan, test_only)) >= 4
    with pytest.raises(ValueError):
        dispatch.test_requests(plan, lambda args: {"code": 1})


def test_slurm_rolling_release_and_final_report(tmp_path):
    fake, book = ledger(tmp_path)
    start = book.advance(guard)
    assert len(start["issued"]) == 6 and not book.advance(guard)["issued"]
    fake.finish(book, "COMMON")
    assert book.advance(guard)["issued"] == ["FROZEN"]
    # Finish in non-registry order. A failed historical attempt needs explicit retry.
    fake.finish(book, "T02", fail=True)
    fake.finish(book, "OFFLINE")
    result = book.advance(guard)
    assert result["failed"] == ["T02"] and "T02" not in result["issued"]
    assert not set(result["issued"]) & {"T02_W10", "M01", "M03"}
    with pytest.raises(ValueError):
        book.advance(guard, ("T02", "999"))
    retry_id = book.accepted("T02", 1)["job"]
    book.advance(guard, ("T02", retry_id))
    for _ in range(60):
        rows = book.scan()
        active = [k for k, v in rows.items() if v["status"] == "active"]
        if not active:
            break
        assert max(Counter(book.plan["tasks"][k]["family"] for k in active).values()) <= 3
        if "report" in active:
            assert len(rows) == 59 and len(active) == 1
        for k in active[::-1]:
            fake.finish(book, k, rows[k]["attempt"])
        book.advance(guard)
    assert len(fake.requests) == 120
    assert book.advance(guard)["finished"]
    assert book.scan()["T02"]["attempt"] == 2
    assert len(fake.requests) == 120


def test_uncertain_submit_recovers_by_verified_id_without_duplicate(tmp_path):
    fake, book = ledger(tmp_path)
    def interrupted(argv):
        fake.send(argv)
        raise TimeoutError
    book.send = interrupted
    with pytest.raises(TimeoutError):
        book.advance(guard)
    book.send = fake.send
    with pytest.raises(ValueError, match="Unresolved"):
        book.advance(guard)
    fake.records["40000"]["comment"] += "-wrong"
    with pytest.raises(ValueError, match="Mismatched"):
        book.adopt("M0HLT", 1, "40000")
    fake.records["40000"]["comment"] = fake.records["40000"]["comment"].removesuffix("-wrong")
    book.adopt("M0HLT", 1, "40000")
    assert "M0HLT" not in book.advance(guard)["issued"]
    assert len(fake.records) == 12
    fake.records["40000"]["state"] = "COMPLETED"
    with pytest.raises(FileNotFoundError):
        book.scan()


def test_stale_request_owner_and_result_drift(tmp_path):
    fake, book = ledger(tmp_path)
    book.advance(guard)
    fake.records["40000"]["comment"] = ""
    with pytest.raises(ValueError, match="Mismatched"):
        book.advance(guard)
    assert len(fake.requests) == 12
    path = book.path("M0HLT", 1)/"intent.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Request drift"):
        book.scan()
    with pytest.raises(ValueError):
        book.path("../bad", 1)


def test_population_identity_and_permutation(monkeypatch):
    rows = {k: SimpleNamespace(labels=np.arange(100)) for k in ("train", "validation")}
    data = SimpleNamespace(rows=rows)
    pop = release.production_population(data)
    assert pop.rows is rows
    pop.indices["train"] = pop.indices["train"][::-1]
    monkeypatch.setattr(loader.Population, "create", lambda *_: pop)
    with pytest.raises(ValueError, match="Production row mapping"):
        release.production_population(data)


def test_capacity_and_profile_failure(monkeypatch):
    v = measured()
    v["1080ti"]["R00"]["gpu"] = 10*p.GIB
    with pytest.raises(ValueError, match="R00"):
        p.resources(v, {"OFFLINE": 1})
    monkeypatch.setattr(p.os, "statvfs", lambda _: SimpleNamespace(f_favail=10_000), raising=False)
    monkeypatch.setattr(p.shutil, "disk_usage", lambda _: SimpleNamespace(free=21*p.GIB))
    assert p.space(".", 1)["required"] == 21*p.GIB
    with pytest.raises(ValueError):
        p.space(".", 2)
    with pytest.raises(ValueError):
        p.space(".", -1)
    with pytest.raises(ValueError):
        campaign.launch("a"*64, "a"*40, "SUBMIT_other")


@pytest.mark.parametrize("missing", ["1080ti", "2080ti"])
def test_hydra_evidence_requires_both_families(missing):
    doc = dict(parents=dict(source=p.SOURCE), prereqs={})
    for i, family in enumerate(placement.DEVICES):
        doc["prereqs"][family] = dict(job=str(i+1))
        doc["parents"][family] = c.digest(family)
    other = next(f for f in placement.DEVICES if f != missing)
    for field in ("parents", "prereqs"):
        altered = deepcopy(doc)
        del altered[field][missing]
        with pytest.raises(ValueError, match="qualification"):
            campaign.production_evidence(altered)
        altered[field][missing] = altered[field][other]
        with pytest.raises(ValueError, match="distinct"):
            campaign.production_evidence(altered)


def test_bootstrap_ties_stratification_censor_and_resume(tmp_path):
    y = np.repeat(np.arange(6), [60, 12, 21, 7, 9, 32])
    z = np.random.default_rng(10).integers(-1, 2, (len(y), 6)).astype("f4")
    z[y == 2, 2] += 9
    xs = results.weights(y, 19)
    for k in range(6):
        assert np.all(xs[:, y == k].sum(1) == (y == k).sum())
    values = metrics.measures(reporting.metrics(y, z))
    args = (tmp_path, "R00", {"fit": "b"*64}, values, y, z, xs)
    scores, pin = results.checkpoint(*args)
    assert results.checkpoint(*args)[1] == pin
    assert np.isnan(scores["R50/X_cc"]).all()
    for i in (0, 3, 18):
        idx = np.repeat(np.arange(len(y)), xs[i])
        independent = metrics.measures(reporting.metrics(y[idx], z[idx]))
        for name, value in independent.items():
            if value is None:
                assert np.isnan(scores[name][i])
            else:
                assert scores[name][i] == pytest.approx(value, abs=1e-14)
    (tmp_path/"R00"/"replicates.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Payload changed"):
        results.checkpoint(*args)


def test_report_comparisons_all_models_and_controls():
    y = np.repeat(np.arange(6), 14)
    z = np.zeros((len(y), 6), "f4")
    m = reporting.metrics(y, z)
    fits = {k: dict(epoch=4, metrics=deepcopy(m), family=t["family"], role="row", deployable=False)
            for k, t in p.graph().items() if k != p.REPORT}
    for key, value in (("M0HLT", 2), ("OFFLINE", 6), ("R00", 3), ("M03", 4), ("T02_W10", 7)):
        fits[key]["metrics"]["R50"]["X_bb"]["rejection"] = value
    fits["M01"]["metrics"]["R30"]["X_cc"]["rejection"] = None
    def draws(v):
        return np.full(14, np.nan if v is None else float(v))
    samples = {k: {m: draws(v) for m, v in metrics.measures(fit["metrics"]).items()}
               for k, fit in fits.items()}
    data = dict(fits=fits, imported={}, **results.summarize(fits, samples))
    assert len(data["ranking"]) == 42
    assert not set(data["ranking"]) & {"C01", "C02", "C03"}
    row = data["against_T02_W10"]["M03"]["R50/X_bb"]
    assert row["delta"] == -3 and row["recovery"] == 50 and row["delta_pp"] == -75
    assert data["against_R00"]["T02_W10"]["R50/X_bb"]["recovery"] == 125
    assert data["against_R00"]["M01"]["R30/X_cc"]["reason"] == "censored"
    assert data["against_R00"]["M01"]["R50/X_ss"]["reason"] == "nonpositive_gap"
    assert b"X_bb" in results.display(data)
    c.encode(data)


@pytest.mark.skipif(not os.environ.get("R2H_WORK"), reason="needs the original Run 2 workstation")
def test_real_production_scope_without_training(tmp_path):
    base = Path(os.environ["R2H_WORK"])
    data = study.Study.open(base/"membership", base/"relay", base/"verified_oscar3")
    pop = release.production_population(data)
    pins = {"OSCAR_"+k: c.digest(k) for k in oscar.TEACHERS}
    run = worker.Run(tmp_path, pop, parallel.DEVICES, p.SOURCE, pins, bank_root=tmp_path/"empty")
    assert len(run.routes) == 58 and not run.technical
    assert run.spec["populations"]["train"]["rows"] == 3000000
    assert run.spec["populations"]["validation"]["rows"] == 1000000
    for key, spec in run.routes.items():
        assert set(spec["parents"].values()) == set(p.graph()[key]["inputs"])
    with pytest.raises(FileNotFoundError):
        run.targets("R00", {}, None)


def test_report_artifacts_resume_and_reject_changed_csv(monkeypatch, tmp_path):
    y = np.tile(np.arange(6), 6)
    z = np.zeros((len(y), 6), "f4")
    m = reporting.metrics(y, z)
    cfg = p.graph()
    fits = {k: dict(epoch=1, metrics=m, family=t["family"], role="row", deployable=False,
                    receipt=c.digest(k)) for k, t in cfg.items() if k != p.REPORT}
    d = dict(epoch=1, update=1, best=1, diagnostics=dict(draws=3_000_000, train_seconds=1.,
             validation_seconds=1., means={}, probes={}), sampling=dict(content_hash="e"*64), validation=m)
    history = {k: [d]*15 for k in fits}
    run = SimpleNamespace(root=tmp_path, pin="a"*64, pins={"OSCAR_"+k: c.digest(k) for k in oscar.TEACHERS})
    imported = {k: dict(metrics=m, epoch=1) for k in run.pins}
    def collect(*_):
        return fits, history, dict.fromkeys(fits, z), y, imported, []
    monkeypatch.setattr(results, "collect", collect)
    monkeypatch.setattr(results, "COUNT", 4)
    release_doc = {"content_hash": "c"*64}
    args = (run, release_doc, {}, lambda: None)
    output = results.publish(*args)
    assert results.publish(*args) == output
    path = tmp_path/"report"
    assert len((path/"epochs.csv").read_text().splitlines()) == 871
    assert len((path/"rejection.csv").read_text().splitlines()) == 581
    assert set(c.parse(path/"results.json")["imported"]) == set(run.pins)
    (path/"rejection.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Payload changed"):
        results.publish(*args)


def test_no_submission_for_failed_prerequisite(monkeypatch, tmp_path):
    monkeypatch.setattr(release.runtime, "BASE", tmp_path)
    inputs = {}
    for key in [*placement.DEVICES, *oscar.TEACHERS]:
        family = key in placement.DEVICES
        source = p.SOURCE if family else worker.EXPORT
        job = str(len(inputs)+100)
        record = dict(source=source, job=job)
        record["family" if family else "stage"] = key
        folder = "qualification" if family else "bank_runs"
        c.publish(tmp_path/folder/source/(key+".json"), record)
        inputs[job] = dict(job=job, name=("r2hq_" if family else "r2hb_")+key,
                           state="COMPLETED", code="0:0", comment=source[:24]+"-"+key)
    monkeypatch.setattr(release.scheduler, "accounting", lambda ids: inputs)
    assert len(release.prerequisites()) == 5
    inputs["101"]["state"] = "PENDING"
    with pytest.raises(ValueError, match="Missing successful"):
        release.prerequisites()
    inputs["101"].update(state="COMPLETED", comment="other")
    with pytest.raises(ValueError, match="Missing successful"):
        release.prerequisites()


@pytest.mark.skipif(not os.environ.get("R2H_WORK"), reason="needs original packaged worker")
def test_unchanged_qualified_snapshot():
    base = Path(os.environ["R2H_WORK"])/"worker_code"/p.SOURCE
    release.runtime.verify_source(base, p.SOURCE)
    project = Path(__file__).resolve().parents[1]
    files = c.parse(base/"source.json")["files"]
    assert len(files) == 119
    for k, digest in files.items():
        assert release.cache.sha256_bytes((project/k).read_bytes().replace(b"\r\n", b"\n")) == digest, k


def test_rejected_request_and_recovery(tmp_path):
    fake, book = ledger(tmp_path)
    book.send = lambda _: dict(code=1, stdout="", stderr="sbatch: error: Batch job submission failed")
    with pytest.raises(ValueError, match="Unresolved"):
        book.advance(guard)
    assert not fake.records
    book.search = lambda *_: {"412"}
    with pytest.raises(ValueError, match="definitive"):
        book.rejected("M0HLT", 1)
    book.search = lambda *_: set()
    book.rejected("M0HLT", 1)
    book.send = fake.send
    assert book.scan()["M0HLT"]["status"] == "failed"
    assert "M0HLT" in book.advance(guard, ("M0HLT", "rejected-1"))["issued"]
    assert book.scan()["M0HLT"]["attempt"] == 2


def test_disk_guard_before_any_submission_and_lost_wake(tmp_path):
    fake, book = ledger(tmp_path)
    def low_space(*_):
        raise ValueError("Quota")
    with pytest.raises(ValueError, match="Quota"):
        book.advance(low_space)
    assert not fake.requests
    job = book.issue("M0HLT", 1)
    book.advance(guard)
    assert len(fake.requests) == 12
    assert "--dependency=afterany:"+job in fake.requests[1]
    assert not book.advance(guard)["issued"]
    (book.path("M0HLT", 1)/"response.json").write_text("{}")
    with pytest.raises(ValueError):
        book.scan()


def test_full_dry_round_trip_never_submits(monkeypatch, tmp_path):
    from hlt_classification.run2_hydra import development, runtime, storage
    from hlt_classification.run2_campaign import data, sampling
    from hlt_classification.run3_hydra import paired, population

    project = tmp_path/"repo"
    monkeypatch.setattr(release.site, "ROOT", project)
    monkeypatch.setattr(runtime, "BASE", tmp_path)
    monkeypatch.setattr(release.site, "environment", lambda: {})
    monkeypatch.setattr(release, "check_source", lambda *_: "e"*64)
    monkeypatch.setattr(p, "space", lambda *_: {"available": 30*p.GIB})
    def rows(role, n):
        return population.Index(role, data.identity_keys("1"*64, np.arange(n)), np.arange(n) % 6)
    cfg = development.recipe(dict(train=[960]*6, validation=[32]*6))
    graph = oscar.execution(cfg)
    inputs = SimpleNamespace(index=dict(recipe=cfg), teachers=dict(execution=graph), shards={},
                             rows=dict(train=rows("train", 5760), validation=rows("validation", 192)))
    monkeypatch.setattr(runtime, "inputs", lambda: inputs)
    external = {"OSCAR_"+k: c.digest(k) for k in oscar.TEACHERS}
    monkeypatch.setattr(release, "banks", lambda *_: (external, {"OFFLINE": 700}))
    jobs = {}
    for i, (family, (name, cap)) in enumerate(placement.DEVICES.items()):
        job = str(4000+i)
        jobs[family] = dict(job=job)
        allocation = dict(job=job, node="gpu1901", environment={}, hardware=dict(
            family=family, capability=list(cap), names=[name]*4, driver=["610.12"], runtime="11.8",
            transport=dict(devices=["cuda:"+str(i) for i in range(4)], reduction="0+1+2+3", peer_copy=False),
            numerical=dict(contract=placement.PROBE, values=[[1.]*placement.WIDTH]*4)))
        root = tmp_path/"qualification"/p.SOURCE/family
        spec = worker.manifest(p.SOURCE, external, True, {k: v.proof() for k, v in inputs.rows.items()})
        inputs.index.update(content_hash=c.digest(spec["populations"]),
                            identity_sha256={r: v["ids"] for r, v in spec["populations"].items()})
        c.publish(root/"training.json", spec)
        fits = {}
        for k in miniature.KEYS:
            path = root/"fits"/k
            deps = {"spec": spec["content_hash"]}
            for dep in graph["fresh"][k]["parents"].values():
                deps[dep] = external[dep] if dep in external else fits[dep]["content_hash"]
            source = worker.record("INPUTS", deps, key=k)
            c.publish(path/"inputs.json", source)
            bound = dict(spec=deps["spec"], inputs=source["content_hash"])
            params = miniature.recipe(cfg, k)
            history = []
            for e in range(1, params["epochs"]+1):
                diag = dict(trace=[dict.fromkeys(("network","gradients","adam","rng","negative"),"c"*64)]*8,
                            probes={paired.PROBE: {name: dict(norm=0.) for name in ("encoder","particle","class")}},
                            restart_exact=True, train_seconds=4., validation_seconds=1.,
                            step_seconds=dict(steady_max=.55))
                y = inputs.rows["validation"].labels
                m = reporting.metrics(y, np.zeros((len(y), 6), "f4"))
                epoch = c.record("EPOCH", "technical", p.SOURCE, bound, epoch=e, update=e*8,
                                 sampling=sampling.evidence(inputs.rows["train"], params, e),
                                 validation=m, diagnostics=diag, state={}, best=1)
                c.publish(path/"epochs"/f"{e:02d}.json", epoch)
                history.append(epoch["data"])
                bound = dict(bound, previous=epoch["content_hash"])
            state = c.write(path/"selected.pt", lambda f: f.write(b"state"))
            z = np.zeros((len(y), 6), "f4")
            prediction = storage.publish_predictions(inputs, root, k, dict(
                spec=spec["content_hash"], source=p.SOURCE, selected=state["sha256"], epoch=bound["previous"]),
                dict(logits=z, labels=y, identities=inputs.rows["validation"].ids))
            fit = worker.record("FIT", dict(**deps, inputs=source["content_hash"], epoch=bound["previous"]),
                                key=k, epoch=1, state=state, replay=c.array_hash("logits", z),
                                predictions=prediction["content_hash"], allocation=allocation, validation=m,
                                memory=dict(cuda=[dict(reserved=p.GIB)]*4, process_peak_kib=1000,
                                            max_child_kib=500), export_s=1., replay_s=1., build_s=2.)
            c.publish(path/"fit.json", fit)
            fits[k] = dict(fit, history=history, seconds=10.)
        receipt = worker.record("QUALIFICATION", dict(spec=spec["content_hash"], source=p.SOURCE),
                                allocation=allocation, family=family, results=fits,
                                parity=dict(hlt=dict(passed=True), offline=dict(passed=True)),
                                imported={k: dict(replay=dict(rows=192, worst_row=0, changed_classes=0,
                                          max_abs=0., rms=0., p99_abs=0.)) for k in external},
                                recovery_smoke=miniature.check(fits))
        c.publish(root/"qualified.json", receipt)
    monkeypatch.setattr(release, "prerequisites", lambda: jobs)
    def dry_only(argv, **kwargs):
        assert argv[:2] == ["sbatch", "--test-only"]
        return SimpleNamespace(returncode=0, stdout="", stderr="ok")
    monkeypatch.setattr(dispatch.subprocess, "run", dry_only)
    doc = release.dry_run(project, "a"*40, 2)
    assert release.review(doc["content_hash"], project, "a"*40) == doc
    assert not (tmp_path/"campaigns").exists()
    review = c.parse(tmp_path/"reviews"/(doc["content_hash"]+".json"))
    assert p.priority(review["plan"]["tasks"]) == review["plan"]["order"]
    with pytest.raises(ValueError):
        release.review(doc["content_hash"], project, "b"*40)
    fake = Fake()
    cls = dispatch.Ledger
    monkeypatch.setattr(dispatch, "Ledger", lambda root, doc: cls(root, doc, send=fake.send, accounting=fake.read))
    launch = (doc["content_hash"], "a"*40, "SUBMIT_"+doc["content_hash"])
    assert campaign.launch(*launch)["issued"] == doc["plan"]["first"]
    assert len(fake.requests) == 12
    campaign_root = tmp_path/"campaigns"/doc["parents"]["spec"]
    auth = c.parse(campaign_root/"authorized.json")
    assert auth["miniature"] == dict(site="hydra", source=p.SOURCE, qualifications={
        family: dict(job=jobs[family]["job"], receipt=doc["parents"][family])
        for family in ("1080ti", "2080ti")})
    with pytest.raises(ValueError, match="Already registered"):
        campaign.launch(*launch)
    assert not campaign.operate(doc["parents"]["spec"], "a"*40, "advance")["issued"]
    assert len(fake.requests) == 12
    # A valid outer hash cannot authorize a different miniature on resume.
    wrong = deepcopy(auth["miniature"])
    wrong["qualifications"]["2080ti"]["receipt"] = "f"*64
    for evidence in (wrong, dict(site="tigris", reviewed_receipt="1"*64)):
        forged = worker.record("AUTHORIZED", auth["parents"], approval=auth["approval"],
                               miniature=evidence)
        (campaign_root/"authorized.json").write_bytes(c.encode(forged))
        with pytest.raises(ValueError, match="Hydra qualification evidence changed"):
            campaign.operate(doc["parents"]["spec"], "a"*40, "advance")
    assert len(fake.requests) == 12
    (root/"fits"/"R00"/"selected.pt").write_bytes(b"mutated")
    with pytest.raises(ValueError, match="Payload changed"):
        release.dry_run(project, "a"*40, 2)
