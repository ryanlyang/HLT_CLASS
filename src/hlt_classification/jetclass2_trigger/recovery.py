"""Four matched-preset fits, frozen teacher exports and provenance checks."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..jetclass2_delphes.native_concat_model import SourceTaggedEmbedding
from ..run3_pilot import contracts as files, objectives, reporting, sampling
from ..run3_pilot.model import predictor
from . import data as d, population as pop, training as base
from . import recovery_inputs as inputs

PHASE1 = "d955b7ef6e0c8110de3171083d6c106f79dc290690675e93cafce6e8c2db24a9"
ANCHORS = {"OFFLINE": ("offline", "367315"), "M0HLT": ("matched", "367316")}
TEACHERS = {"CONCAT": (), "DirectKD": ("OFFLINE",), "DE050": files.TEACHERS["DE050"],
            "DE000": files.TEACHERS["DE000"]}
EXPORTS = (*ANCHORS, "CONCAT", "DE050")
STUDENTS = ("DirectKD", "DE000")


def specification(mini):
    parent = base.specification(mini)
    r = base.recipe(mini)
    aux = files.recipe("pilot")
    r.update({k: aux[k] for k in ("embedding", "embedding_weight", "logit_weight", "kd_temperature",
                                 "contrastive")})
    r.update(objective="matched_recovery_v1", teachers={k: list(v) for k, v in TEACHERS.items()},
             direct_kd_weight=.75, preset=d.PRESETS["matched"], direct_kd_head="native",
             intermediate=inputs.salience_views.view_contract(inputs.CANDIDATE)["content_hash"],
             u="1", f="1/2", concat=["offline", "matched"], deployed=list(STUDENTS))
    if mini:
        r["contrastive"].update(broad=12, same=8, pool=64, ranks=[5, 32], hard=8)
    release = Path(__file__).resolve().parents[3]/"SHA256SUMS"
    if release.is_file():
        source = d.sha256_file(release)
    else:
        if not mini or "SLURM_JOB_ID" in os.environ:
            raise ValueError("Pilot requires a verified release")
        source = hashlib.sha256(b"".join(p.read_bytes() for p in
                                        sorted(Path(__file__).parent.glob("recovery*.py")))).hexdigest()
    return d.record("RECOVERY_SPEC", dict(source=source, baseline=parent["content_hash"],
                    baseline_release=PHASE1, bundle=pop.BUNDLE), recipe=r,
                    baseline_jobs={k: ("367314" if mini else job) for k, (_, job) in ANCHORS.items()},
                    scope="development_validation")


def _job():
    return os.environ.get("SLURM_JOB_ID", "local")


def _bound_job(root, spec, task):
    if _job() == "local" and spec["recipe"]["mode"] == "mini":
        return "local"
    lines = (root.parent/"jobs.tsv").read_text().splitlines()
    if lines[0] != "release\t"+spec["parents"]["source"]:
        raise ValueError("Unexpected recovery release")
    name = "mini" if spec["recipe"]["mode"] == "mini" else task
    jobs = [line.split("\t")[2] for line in lines if line.startswith("submitted\t"+name+"\t")]
    if len(jobs) != 1 or not jobs[0].isdigit():
        raise ValueError("Missing or ambiguous job binding for "+name)
    return jobs[0]


def check_worker(root, spec, task):
    if _job() != _bound_job(root, spec, task):
        raise ValueError("Worker job differs")
    d.write_immutable_json(root/"spec.json", spec)


def _check_rows(a, sample):
    if any(not np.array_equal(a[k], getattr(sample, k)) for k in ("labels", "ids", "pt")):
        raise ValueError("Selected validation population differs")


def _compare_metrics(saved, replay, path):
    """Allow roundoff only for recomputed float64 reductions across CPU families."""
    if type(saved) is not type(replay):
        raise ValueError(f"Validation replay type differs at {path}")
    if isinstance(saved, dict):
        if saved.keys() != replay.keys():
            raise ValueError(f"Validation replay keys differ at {path}")
        for key in saved:
            _compare_metrics(saved[key], replay[key], f"{path}/{key}")
        return
    if saved == replay:
        return
    field = path.split("/")[1]
    if (isinstance(saved, float) and field in {"cross_entropy", "brier", "ece15", "ovr_auc", "macro_ovr_auc"}
            and np.isfinite(saved) and np.isfinite(replay) and abs(saved - replay) <= 1e-12):
        print(f"Float64 replay {path} saved={saved:.17g} replay={replay:.17g} "
              f"delta={replay-saved:+.3g}", flush=True)
        return
    raise ValueError(f"Validation replay differs at {path}: saved={saved!r} replay={replay!r}")


def _selected(root, spec, view):
    """Phase 1 selection with strict saved bindings and cross-CPU metric replay."""
    folder = root/view
    fit = d.read(folder/"training_report.json", d.PREFIX+"FIT/v1")
    rows = []
    parents = dict(spec=spec["content_hash"])
    for epoch in range(1, spec["recipe"]["epochs"]+1):
        row = d.read(folder/f"epoch_{epoch:02}.json", d.PREFIX+"EPOCH/v1")
        if row["epoch"] != epoch or row["view"] != view or row["parents"] != parents or row["job"] != fit["job"]:
            raise ValueError("Epoch chain differs")
        rows.append(row)
        parents["previous"] = row["content_hash"]
    best = max(rows, key=reporting.selection)
    if (fit["view"] != view or fit["epoch"] != best["epoch"] or fit["validation"] != best["validation"]
            or fit["parents"] != dict(spec=spec["content_hash"], selected=best["content_hash"],
                                      last=rows[-1]["content_hash"])):
        raise ValueError("Fit binding or selection differs")
    files.verified(folder, fit["checkpoint"], "selected.pt")
    with np.load(files.verified(folder, fit["predictions"], "validation.npz"), allow_pickle=False) as src:
        a = dict(src)
    _compare_metrics(best["validation"], reporting.metrics(a["labels"], a["logits"]), view)
    return fit, a, [r["order_sha256"] for r in rows]


def anchor(parent, spec, name, *, hydra=False):
    view, _ = ANCHORS[name]
    old = d.read(parent/"spec.json", d.PREFIX+"SPEC/v1", spec["parents"]["baseline"])
    fit, a, draws = _selected(parent, old, view)
    expected = spec["baseline_jobs"][name]
    if not hydra and _job() == "local" and spec["recipe"]["mode"] == "mini":
        expected = "local"
    if fit["job"] != expected:
        raise ValueError(f"Unexpected Phase 1 job for {name}")
    return fit, a, draws


def model(name, r):
    net = base.load_weaver_particle_transformer_class()(**r["config"])
    if name == "CONCAT":
        net.embed = SourceTaggedEmbedding(net.embed)
    return net


def with_embedding(net, sample, ix, device):
    captured = []
    def capture(module, args):
        captured.append(args[0])
    handle = net.fc.register_forward_pre_hook(capture)
    try:
        z = base.logits(net, sample, ix, device)
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0].shape != (len(ix), 128):
        raise ValueError("Unexpected Weaver pre-classifier embedding")
    return z, captured[0].float()


@torch.no_grad()
def export(root, spec, name, fit, train, net, device):
    if name not in EXPORTS or train.role != "train":
        raise PermissionError("Only selected TRAIN teachers can publish banks")
    net.eval()
    batch = spec["recipe"]["microbatch"]
    embeddings = np.empty((len(train.ids), 128), np.float32)
    logits = np.empty((len(train.ids), 6), np.float32)
    for j in range(0, len(embeddings), batch):
        ix = np.arange(j, min(j+batch, len(embeddings)))
        z, h = with_embedding(net, train, ix, device)
        logits[ix], embeddings[ix] = z.cpu().numpy(), h.cpu().numpy()
        if (j//batch+1) % 2500 == 0:
            print(f"Exporting {name} through row {ix[-1]+1:,}", flush=True)
    targets, mean, scale = objectives.standardize(embeddings)
    arrays = dict(identities=train.ids, labels=train.labels, targets=targets,
                  mean=mean, scale=scale, logits=logits)
    objectives.teacher_bank(train, arrays, "cpu")
    folder = root/"banks"/name
    ref = files.save_arrays(folder/"train.npz", arrays)
    record = d.record("RECOVERY_BANK", dict(spec=spec["content_hash"], fit=fit["content_hash"],
                      checkpoint=fit["checkpoint"]["sha256"]), name=name, job=_job(),
                      epoch=fit["epoch"], payload=ref)
    d.write_immutable_json(folder/"bank.json", record)
    print(f"Saved {name} TRAIN bank from epoch {fit['epoch']}", flush=True)


def export_anchor(bundle, parent, root, spec, name, device):
    fit, a, _ = anchor(parent, spec, name)
    view = ANCHORS[name][0]
    state = files.load_state(parent/view, fit["checkpoint"], "selected.pt")
    if (state["epoch"], state["spec"], state["view"]) != (
            fit["epoch"], spec["parents"]["baseline"], view):
        raise ValueError("Wrong Phase 1 checkpoint")
    r = spec["recipe"]
    net = model(name, r).to(device)
    net.load_state_dict(state["model"], strict=True)
    val = inputs.sample(bundle, root, spec, name, "validation")
    _check_rows(a, val)
    # Different GPU models can give slightly different FP32 results.
    replay = base.predict(net, val, device, r["microbatch"])
    if not np.allclose(replay, a["logits"], rtol=2e-4, atol=2e-4):
        raise ValueError("Selected anchor validation replay differs")
    del val, replay, a
    export(root, spec, name, fit, inputs.sample(bundle, root, spec, name, "train"), net, device)


class Lineage:
    """Validate the parent DAG once per process, before using any teacher targets."""
    def __init__(self, parent, root, spec):
        self.parent, self.root, self.spec = parent, root, spec
        self.fits, self.banks = {}, {}

    def stage_spec(self, stage):
        parents = dict(spec=self.spec["content_hash"])
        for name in TEACHERS[stage]:
            parents[name] = self.bank(name)["content_hash"]
        if stage == "DE050":
            parents["half"] = inputs.manifest(self.root, self.spec)["content_hash"]
        return d.record("RECOVERY_STAGE", parents, stage=stage, recipe=self.spec["recipe"])

    def selected(self, name):
        if name not in self.fits:
            if name in ANCHORS:
                result = anchor(self.parent, self.spec, name)
            else:
                stage = self.stage_spec(name)
                if d.read(self.root/name/"stage.json", d.PREFIX+"RECOVERY_STAGE/v1") != stage:
                    raise ValueError("Teacher stage differs")
                result = _selected(self.root, stage, name)
                if result[0]["job"] != _bound_job(self.root, self.spec, name):
                    raise ValueError("Wrong recovery fit job")
            self.fits[name] = result
        return self.fits[name]

    def bank(self, name):
        if name not in self.banks:
            fit, _, _ = self.selected(name)
            folder = self.root/"banks"/name
            b = d.read(folder/"bank.json", d.PREFIX+"RECOVERY_BANK/v1")
            if (b["parents"] != dict(spec=self.spec["content_hash"], fit=fit["content_hash"],
                                     checkpoint=fit["checkpoint"]["sha256"])
                    or b["name"] != name or b["epoch"] != fit["epoch"]
                    or b["job"] != _bound_job(self.root, self.spec, name)):
                raise ValueError("Mismatched teacher bank")
            files.verified(folder, b["payload"], "train.npz")
            self.banks[name] = b
        return self.banks[name]

    def targets(self, name, train, device):
        self.bank(name)
        with np.load(self.root/"banks"/name/"train.npz", allow_pickle=False) as a:
            return objectives.teacher_bank(train, a, device)


class Heads(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.embedding = nn.ModuleDict({k: predictor() for k in TEACHERS[stage]})
        self.logit = nn.ModuleDict({k: nn.Linear(128, 6) for k in TEACHERS[stage]})
        self.query = predictor() if stage == "DE000" else None

    def forward(self, z, h):
        return (z, h, {k: head(h) for k, head in self.embedding.items()},
                {k: head(h) for k, head in self.logit.items()},
                self.query(h) if self.query is not None else None)


def direct_loss(z, y, teacher, r):
    t, w = r["kd_temperature"], r["direct_kd_weight"]
    kd = F.kl_div(F.log_softmax(z/t, 1), F.softmax(teacher/t, 1), reduction="batchmean")
    return (1-w)*F.cross_entropy(z, y) + w*t*t*kd


def train_epoch(stage, net, heads, train, banks, matching, order, opt, r, epoch, device):
    if stage == "CONCAT":
        return base._train(net, train, order, opt, r, epoch, device)
    net.train()
    rng = np.random.default_rng([r["seed"], epoch, 1])
    batch, micro = r["batch"], r["microbatch"]
    steps = len(order)//batch
    total = torch.zeros((), device=device, dtype=torch.float64)
    start = perf_counter()
    for j in range(steps):
        update = (epoch-1)*steps+j+1
        group = opt.param_groups[0]
        group["lr"] = base.lr(r, update, steps)
        opt.zero_grad(set_to_none=True)
        for off in range(j*batch, (j+1)*batch, micro):
            ix = order[off:off+micro]
            y = torch.from_numpy(train.labels[ix]).to(device)
            if stage == "DirectKD":
                z = base.logits(net, train, ix, device)
                teacher = banks["OFFLINE"][1][torch.as_tensor(ix, device=device)]
                loss = direct_loss(z, y, teacher, r)
            else:
                z, h = with_embedding(net, train, ix, device)
                loss, _ = objectives.objective(stage, heads(z, h), y, banks, ix, r, update/steps,
                                               matching=matching, rng=rng)
            (loss*(micro/batch)).backward()
            total += loss.detach().double()*(micro/batch)
        nn.utils.clip_grad_norm_(group["params"], float("inf"), error_if_nonfinite=True)
        opt.step()
        if (j+1) % 500 == 0:
            print(f"Epoch {epoch}, batch {j+1}/{steps}, {perf_counter()-start:.1f}s", flush=True)
    return float(total.item()/steps)


def fit(bundle, parent, root, spec, stage, device):
    lineage = Lineage(parent, root, spec)
    stage_spec = lineage.stage_spec(stage)
    folder = root/stage
    folder.mkdir(exist_ok=False)
    d.write_immutable_json(folder/"stage.json", stage_spec)
    r = spec["recipe"]
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    random.seed(r["seed"])
    np.random.seed(r["seed"])
    torch.manual_seed(r["seed"])
    train, val = [inputs.sample(bundle, root, spec, stage, role) for role in d.ROLES]
    for sample in (train, val):
        if np.bincount(sample.labels, minlength=6).tolist() != r["quotas"][sample.role]:
            raise ValueError("Recovery population differs")
    banks = {k: lineage.targets(k, train, device) for k in TEACHERS[stage]}
    net = model(stage, r).to(device)
    heads = Heads(stage).to(device) if stage.startswith("DE") else None
    params = list(net.parameters()) + ([] if heads is None else list(heads.parameters()))
    opt = torch.optim.AdamW(params, lr=r["peak_lr"], betas=tuple(r["betas"]),
                            weight_decay=r["weight_decay"], eps=r["eps"])
    matching = (objectives.OfflineMatching(train, banks["OFFLINE"][0], r["contrastive"])
                if stage == "DE000" else None)
    best = None
    parents = dict(spec=stage_spec["content_hash"])
    print(f"{stage} {r['mode']} | {len(train.ids):,} train, {len(val.ids):,} validation", flush=True)
    for epoch in range(1, r["epochs"]+1):
        t0 = perf_counter()
        ix = sampling.order(train, r, epoch)
        if len(ix) % r["batch"] or np.bincount(train.labels[ix]).tolist() != [len(ix)//6]*6:
            raise ValueError("Unequal TRAIN draws")
        digest = hashlib.sha256(train.ids[ix].tobytes()).hexdigest()
        if any(draws[epoch-1] != digest for _, _, draws in lineage.fits.values()):
            raise ValueError("Teacher training draw order differs")
        loss = train_epoch(stage, net, heads, train, banks, matching, ix, opt, r, epoch, device)
        t1 = perf_counter()
        z = base.predict(net, val, device, r["microbatch"])
        metrics = reporting.metrics(val.labels, z)
        row = d.record("EPOCH", parents.copy(), view=stage, epoch=epoch, job=_job(),
                       objective_mean=loss, validation=metrics, train_seconds=t1-t0,
                       validation_seconds=perf_counter()-t1, order_sha256=digest,
                       unique_jets=len(np.unique(ix)))
        d.write_immutable_json(folder/f"epoch_{epoch:02}.json", row)
        parents["previous"] = row["content_hash"]
        if best is None or reporting.selection(row) > reporting.selection(best):
            best = row
            selected = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            selected_z = z.copy()
        print(f"{stage} epoch {epoch} loss {loss:.5f} | validation AUC {metrics['macro_ovr_auc']:.8f}"
              f" accuracy {metrics['accuracy']:.6f}", flush=True)
    checkpoint = files.save_state(folder/"selected.pt", dict(view=stage, epoch=best["epoch"],
                                  spec=stage_spec["content_hash"], model=selected))
    state = files.load_state(folder, checkpoint, "selected.pt")
    net.load_state_dict(state["model"], strict=True)
    if not np.array_equal(base.predict(net, val, device, r["microbatch"]), selected_z):
        raise ValueError("Selected checkpoint replay differs")
    predictions = files.save_arrays(folder/"validation.npz", dict(ids=val.ids, logits=selected_z,
                                     pt=val.pt, labels=val.labels))
    gpu = device.type == "cuda"
    result = d.record("FIT", dict(spec=stage_spec["content_hash"], selected=best["content_hash"],
                                  last=row["content_hash"]), view=stage, epoch=best["epoch"],
                      job=_job(), checkpoint=checkpoint, predictions=predictions,
                      validation=best["validation"], seconds=perf_counter()-start,
                      gpu=torch.cuda.get_device_name() if gpu else None,
                      peak_bytes=torch.cuda.max_memory_reserved() if gpu else 0)
    d.write_immutable_json(folder/"training_report.json", result)
    if stage in EXPORTS:
        export(root, spec, stage, result, train, net, device)
    return result
