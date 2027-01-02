"""One append-only Slurm ledger per campaign. Every job gets one afterany CPU wake."""
from contextlib import contextmanager, ExitStack
import os
import getpass
from pathlib import Path
import re
import subprocess
import time

from ..run3_hydra import contracts as c, restart, scheduler
from . import planning as p, worker

LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING"}
ID = re.compile("[1-9][0-9]*")


@contextmanager
def serialized(root):
    # The shared restart lock is nonblocking. Multiple completed jobs can wake at once.
    end = time.monotonic()+900
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(restart.exclusive(root))
                break
            except BlockingIOError:
                if time.monotonic() > end:
                    raise
                time.sleep(2)
        yield


def submit(argv):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SBATCH_", "SLURM_"))}
    result = subprocess.run(argv, text=True, capture_output=True, timeout=120, env=env)
    return dict(code=result.returncode, stdout=result.stdout, stderr=result.stderr)


def test_requests(plan, send=submit):
    """Exercise each distinct allocation shape. The dry plan contains all commands."""
    records = []
    seen = set()
    for commands in plan["commands"].values():
        for phase, argv in commands.items():
            shape = tuple(x for x in argv if x.startswith(("--partition=", "--gres=", "--mem=",
                                                           "--time=", "--exclude=", "--cpus-per-task=")))
            if shape in seen:
                continue
            seen.add(shape)
            # There is no live parent job during dry review. Test its CPU shape only.
            probe = ["sbatch", "--test-only"] + [x for x in argv[2:] if not x.startswith(
                ("--dependency=", "--kill-on-invalid-dep="))]
            response = send(probe)
            c.require(response["code"] == 0, "Slurm dry run failed "+str(response))
            records.append(dict(phase=phase, command=probe, response=response))
    return records


def identity(argv, row):
    opts = dict(x.split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    c.require(row["name"] == opts["--job-name"] and row["comment"] == opts["--comment"],
              "Mismatched Slurm job or comment")


def outcome(row):
    state = row["state"]
    if state in LIVE:
        return "active"
    if state in scheduler.FAILED:
        return "failed"
    c.require(state == "COMPLETED", "Unknown Slurm state "+state)
    return "done" if row["code"] == "0:0" else "failed"


def acceptance(response):
    match = re.fullmatch(r"([1-9][0-9]*)(?:;[a-zA-Z0-9_.-]+)?", response["stdout"].strip())
    return match[1] if match and response["code"] == 0 else None


def lookup(folder, request):
    """Find a lost submission by both exact tags, including allocations not yet in sacct."""
    options = dict(x.split("=", 1) for x in request["argv"] if x.startswith("--") and "=" in x)
    user, name, tag = getpass.getuser(), options["--job-name"], options["--comment"]
    # This date limits the accounting query only.
    start = time.strftime("%Y-%m-%d", time.localtime((folder/"intent.json").stat().st_mtime-86400))
    records = subprocess.check_output(["sacct", "-X", "-nP", "--user="+user, "--starttime="+start,
                                       "--format=JobIDRaw,User,JobName%90,Comment%100"], text=True, timeout=60)
    live = subprocess.check_output(["squeue", "--me", "-h", "-o", "%i|%u|%j|%k"], text=True, timeout=60)
    found = set()
    for text, is_live in ((records, False), (live, True)):
        for row in text.splitlines():
            if not row.strip():
                continue
            job, owner, title, comment = row.split("|", 3)
            if owner == user and title == name:
                if is_live:
                    c.require(comment not in ("", "(null)", "N/A"), "Missing live identity")
                if comment == tag:
                    c.require(ID.fullmatch(job), "Ambiguous allocation")
                    found.add(job)
    return found


class Ledger:
    """Mutating entry points run under serialized(root). Never infer success from a path."""
    def __init__(self, root, release, *, send=submit, accounting=scheduler.accounting, search=lookup):
        self.root = Path(root)
        self.plan = release["plan"]
        self.parents = dict(release=release["content_hash"])
        self.send, self.accounting, self.search = send, accounting, search

    def path(self, key, n, wake=False):
        c.require(key in self.plan["tasks"] and type(n) is int and n >= 1, "Unknown task or attempt")
        return c.plain(self.root/"attempts"/(("wake-" if wake else "")+key)/str(n))

    def intent(self, key, n, after=None):
        return worker.record("INTENT", self.parents, key=key, attempt=n, after=after,
                             argv=p.command(self.plan, key, n, after))

    def accepted(self, key, n, after=None):
        path = self.path(key, n, after is not None)
        request = self.intent(key, n, after)
        c.require(c.parse(path/"intent.json") == request, "Request drift "+str(path))
        if not (path/"accepted.json").exists():
            raise ValueError(f"Unresolved submission at {path}. Inspect and reconcile before advancing")
        obj = worker.read(path/"accepted.json", "ACCEPTED", dict(intent=request["content_hash"]))
        c.require(ID.fullmatch(obj["job"]), "Invalid job receipt")
        if "response" in obj:
            response = worker.read(path/"response.json", "RESPONSE", obj["parents"])
            c.require(obj["response"] == response["content_hash"] and acceptance(response) == obj["job"],
                      "Changed sbatch response")
        else:
            identity(request["argv"], obj["adopted"])
            c.require(obj["adopted"]["job"] == obj["job"], "Adopted ID changed")
        return obj

    def issue(self, key, n, after=None):
        path = self.path(key, n, after is not None)
        request = self.intent(key, n, after)
        path.mkdir(parents=True, exist_ok=False)
        c.publish(path/"intent.json", request)
        response = self.send(request["argv"])
        parents = dict(intent=request["content_hash"])
        reply = c.publish(path/"response.json", worker.record("RESPONSE", parents, **response))
        job = acceptance(response)
        c.require(job, f"Unresolved sbatch at {path} {response}")
        c.publish(path/"accepted.json", worker.record("ACCEPTED", parents, job=job,
                                                    response=reply["content_hash"]))
        print(path.parent.name, n, "accepted", job, flush=True)
        return job

    def adopt(self, key, n, job, wake=False):
        """Explicit repair for a lost receipt. Validate against Slurm by owner, ID and exact tag."""
        c.require(ID.fullmatch(job), "Invalid job ID")
        path = self.path(key, n, wake)
        after = self.accepted(key, n)["job"] if wake else None
        request = self.intent(key, n, after)
        c.require(not (path/"accepted.json").exists() and not (path/"rejected.json").exists()
                  and c.parse(path/"intent.json") == request,
                  "No matching unresolved intent")
        parents = dict(intent=request["content_hash"])
        if (path/"response.json").exists():
            reply = worker.read(path/"response.json", "RESPONSE", parents)
            c.require(acceptance(reply) in (None, job), "Conflicting sbatch reply")
        c.require(self.search(path, request) == {job}, "Ambiguous Slurm reconciliation")
        row = self.accounting([job])[job]
        identity(request["argv"], row)
        c.require(row["job"] == job, "Wrong adoption")
        c.publish(path/"accepted.json", worker.record("ACCEPTED", parents, job=job, adopted=row))

    def rejected(self, key, n, wake=False):
        """Close a documented submission rejection, never an ambiguous network failure."""
        path = self.path(key, n, wake)
        after = self.accepted(key, n)["job"] if wake else None
        intent = self.intent(key, n, after)
        c.require(not (path/"accepted.json").exists() and c.parse(path/"intent.json") == intent,
                  "Already accepted or changed request")
        response = worker.read(path/"response.json", "RESPONSE", dict(intent=intent["content_hash"]))
        c.require(response["code"] > 0 and not response["stdout"].strip()
                  and "Batch job submission failed" in response["stderr"]
                  and not self.search(path, intent), "No definitive rejection")
        c.publish(path/"rejected.json", worker.record("REJECTED", dict(intent=intent["content_hash"],
                  response=response["content_hash"]), key=key, attempt=n))

    def is_rejected(self, key, n, after=None):
        path = self.path(key, n, after is not None)
        if not (path/"rejected.json").exists():
            return False
        intent = self.intent(key, n, after)
        parents = dict(intent=intent["content_hash"])
        response = worker.read(path/"response.json", "RESPONSE", parents)
        expected = worker.record("REJECTED", dict(**parents, response=response["content_hash"]),
                                 key=key, attempt=n)
        c.require(not (path/"accepted.json").exists() and c.parse(path/"intent.json") == intent
                  and c.parse(path/"rejected.json") == expected, "Conflicting rejection")
        return True

    def authenticate(self, key, n, job, wake=False):
        after = self.accepted(key, n)["job"] if wake else None
        accepted = self.accepted(key, n, after)
        c.require(job == accepted["job"] and not (self.path(key, n, wake)/"terminal.json").exists(),
                  "Unscheduled worker")
        row = self.accounting([job])[job]
        identity(p.command(self.plan, key, n, after), row)
        c.require(row["state"] == "RUNNING", "Inactive allocation")
        return accepted

    def result(self, key, n, receipt, digest=None):
        path = self.path(key, n)/"result.json"
        parents = dict(accepted=receipt["content_hash"], release=self.parents["release"])
        if digest is not None:
            c.publish(path, worker.record("RESULT", parents, key=key, job=receipt["job"], output=digest))
        result = worker.read(path, "RESULT", parents)
        c.require(result["job"] == receipt["job"] and result["key"] == key and
                  re.fullmatch("[0-9a-f]{64}", result["output"]), "Invalid job result")
        return result

    def scan(self, persist=False):
        root = self.root/"attempts"
        tasks = self.plan["tasks"]
        allowed = set(tasks) | {"wake-"+k for k in tasks}
        c.require(all(d.name in allowed for d in root.glob("*")), "Foreign attempt folder")
        pending, rows, seen, receipts = {}, {}, set(), {}
        for key in tasks:
            folders = list((root/key).glob("*"))
            c.require({x.name for x in folders} == {str(i+1) for i in range(len(folders))},
                      "Attempt sequence changed")
            for n in range(1, len(folders)+1):
                path = self.path(key, n)
                if self.is_rejected(key, n):
                    rows[key, n] = None
                    continue
                receipt = self.accepted(key, n)
                receipts[key, n] = receipt
                job = receipt["job"]
                c.require(job not in seen, "Duplicate allocation")
                seen.add(job)
                parents = dict(accepted=receipt["content_hash"])
                if (path/"terminal.json").exists():
                    end = worker.read(path/"terminal.json", "TERMINAL", parents)
                    rows[key, n] = end["row"]
                else:
                    pending[job] = key, n
        if pending:
            for delay in (0, 2, 5, 10, 15):
                if delay:
                    time.sleep(delay)
                lookup = self.accounting(list(pending))
                if set(lookup) == set(pending):
                    break
            c.require(set(lookup) == set(pending), "Incomplete Slurm accounting. Recheck status")
            for job, row in lookup.items():
                rows[pending[job]] = row
        latest = {}
        for (key, n), row in sorted(rows.items()):
            path = self.path(key, n)
            if key in latest:
                older = latest[key]
                c.require(older["status"] == "failed" and self.retry_authorized(key, older),
                          "Unapproved retry")
            if row is None:
                latest[key] = dict(attempt=n, job="rejected-"+str(n), status="failed",
                                   state="REJECTED", code=None, output=None)
                continue
            receipt = receipts[key, n]
            c.require(row["job"] == receipt["job"], "Job identity changed")
            identity(p.command(self.plan, key, n), row)
            status = outcome(row)
            output = self.result(key, n, receipt)["output"] if status == "done" else None
            if persist and status != "active" and row["job"] in pending:
                c.publish(path/"terminal.json", worker.record("TERMINAL",
                          dict(accepted=receipt["content_hash"]), row=row))
            latest[key] = dict(attempt=n, job=row["job"], status=status, state=row["state"],
                               code=row["code"], output=output)
        return latest

    def retry_path(self, key, row):
        return self.path(key, row["attempt"])/"retry.json"

    def retry_record(self, key, row):
        c.require(row["status"] == "failed", "Only failed attempts may be retried")
        return worker.record("RETRY", self.parents, key=key, failed=row,
                             argv=p.command(self.plan, key, row["attempt"]+1))

    def retry_authorized(self, key, row):
        path = self.retry_path(key, row)
        if not path.exists():
            return False
        c.require(c.parse(path) == self.retry_record(key, row), "Retry approval changed")
        return True

    def advance(self, guard, retry=None):
        rows = self.scan(persist=True)
        if retry:
            key, job = retry
            row = rows[key]
            c.require(row["job"] == job, "Stale retry request")
            c.publish(self.retry_path(key, row), self.retry_record(key, row))
        done = {k for k, v in rows.items() if v["status"] == "done"}
        active = {k for k, v in rows.items() if v["status"] == "active"}
        failed = {k for k, v in rows.items() if v["status"] == "failed" and not self.retry_authorized(k, v)}
        # Repair an interruption between receipt and wake. Never duplicate a submitted wake.
        for key in sorted(active):
            n, job = rows[key]["attempt"], rows[key]["job"]
            if self.path(key, n, True).exists():
                if not self.is_rejected(key, n, job):
                    self.accepted(key, n, job)
            else:
                self.issue(key, n, job)
        chosen = p.ready(self.plan["tasks"], done, active, failed)
        if chosen:
            guard(rows, chosen)
        for key in chosen:
            n = rows[key]["attempt"]+1 if key in rows else 1
            job = self.issue(key, n)
            self.issue(key, n, job)
        return dict(completed=sorted(done), active=sorted(active), failed=sorted(failed),
                    issued=chosen, finished=p.REPORT in done)
