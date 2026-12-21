"""Public JetClass-II development pilot. No historical private teacher or test path."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from . import data as d, population as pop, recovery as one, four_students as four
from . import public_data as src, public_views as views, report
from ..run3_pilot import contracts as files, reporting

BASELINES = dict(OFFLINE="offline", M0HLT="direct", Matched="matched")
STAGES = (*BASELINES, *one.TEACHERS)
INPUTS = {**{k:(v,) for k,v in BASELINES.items()}, "CONCAT":("offline","direct"),
          "DirectKD":("direct",), "DE050":("half",), "DE000":("direct",)}


def specification(manifest, source, mini, acceptance=None):
    if (acceptance is None) != mini:
        raise ValueError("Check the public miniature before the pilot")
    r = one.specification(mini)["recipe"]
    r.update(public_jetclass2=True, presets=d.PRESETS, inputs={k:list(v) for k,v in INPUTS.items()},
             draws_per_epoch=768 if mini else 2_999_808,
             quotas=r["quotas"] if mini else manifest["counts"],
             preset=d.PRESETS["direct"], concat=["offline","direct"], half_shell="direct",
             recovery_view="direct", comparison_only=["Matched"],
             objective="public_ce_baselines_then_direct_recovery_v1")
    if (r["pt_sampling"] is not None or r["batch"] != 128 or r["microbatch"] != 32
            or r["draws_per_epoch"] % 384 or r["loss_class_weights"] is not None):
        raise ValueError("Unexpected sampling or optimizer profile")
    parents = dict(source=source, bundle=manifest["content_hash"])
    if not mini:
        parents["miniature"] = acceptance
    return d.record("PUBLIC_DIRECT_SPEC", parents, recipe=r, ranks=four.WORLD, stages=list(STAGES),
                    scope="development_validation", final_test_sealed=True,
                    profile="fp32_ddp_ordered_local_bn32", environment=one.base._runtime())


class PublicLineage(one.Lineage):
    def stage_spec(self, stage):
        if stage not in STAGES:
            raise ValueError("Unexpected public fit")
        parents = dict(spec=self.spec["content_hash"], views=views.load(self.root,self.spec)["content_hash"])
        for name in one.TEACHERS.get(stage, ()):
            parents[name] = self.bank(name)["content_hash"]
        if stage == "DE050":
            parents["half"] = views.load(self.root, self.spec, True)["content_hash"]
        return d.record("PUBLIC_DIRECT_STAGE", parents, stage=stage, recipe=self.spec["recipe"])

    def selected(self, name):
        if name not in self.fits:
            stage = self.stage_spec(name)
            if d.read(self.root/name/"stage.json", d.PREFIX+"PUBLIC_DIRECT_STAGE/v1") != stage:
                raise ValueError("Wrong public stage")
            result = one._selected(self.root, stage, name)
            if result[0]["job"] != one._bound_job(self.root, self.spec, name):
                raise ValueError("Unbound public teacher")
            self.fits[name] = result
        return self.fits[name]


def particle_block(path, ref, row):
    with np.load(files.verified(path, views.payload(ref), ref["name"]), allow_pickle=False) as a:
        entries, y, pt = a["entries"], a["labels"], a["pt"]
        offsets, raw = a["offsets"], a["values"].T
    if (not np.array_equal(entries, d.split_registry.unpack_entries(row["mask"], 100000))
            or y.dtype != np.int64 or y.shape != entries.shape or not np.isfinite(pt).all()
            or pt.shape != y.shape or offsets.shape != (len(y)+1,) or raw.dtype != np.float32
            or len(raw) != ref["particles"] or np.bincount(y, minlength=6).tolist() != row["counts"]
            or int(np.diff(offsets).max()) != ref["maximum"]):
        raise ValueError("Invalid public training shard")
    ids = np.column_stack((np.full_like(entries, row["index"]), entries))
    # Limit peak memory even for files with several million particles.
    data = np.empty((len(raw),21), np.float32)
    if offsets[0] != 0 or offsets[-1] != len(raw):
        raise ValueError("Inconsistent offsets")
    for first in range(0, len(y), 4096):
        off = offsets[first:first+4097]
        sl = slice(off[0], off[-1])
        data[sl] = pop._features(raw[sl], off-off[0])
    return dict(ids=ids, labels=y, pt=pt), np.diff(offsets), data


def cache_inputs(bundle, lineage, stage, scratch):
    """Expand a single shard at a time to shared node-local arrays for four ranks."""
    root, spec = lineage.root, lineage.spec
    mini = spec["recipe"]["mode"] == "mini"
    rows = views.load(root, spec, stage == "DE050")["shards"]
    names = INPUTS[stage]
    teachers = one.TEACHERS.get(stage, ())
    needed = sum(s["views"][v]["particles"]*84 for s in rows for v in names)
    needed += sum(spec["recipe"]["quotas"]["train"])*536*len(teachers)
    if shutil.disk_usage(scratch).free < needed + 2**30:
        raise OSError("Insufficient node-local scratch")
    refs = {}

    def save(key, array):
        path = scratch/(key+".npy")
        np.save(path, array, allow_pickle=False)
        refs[key] = files.ref(path)

    for role in d.ROLES:
        shared = None
        parts = [s for s in rows if s["role"] == role]
        for j, view in enumerate(names):
            src_dir = bundle if view == "offline" and not mini else root/("half" if view == "half" else "views")
            size = sum(s["views"][view]["particles"] for s in parts)
            prefix = f"{role}_{j}_"
            path = scratch/(prefix+"particles.npy")
            particles = np.lib.format.open_memmap(path, mode="w+", dtype="f4", shape=(size,21))
            metadata, counts, start = [], [], 0
            for s in parts:
                ref = s["views"][view]
                if ref["name"] != f"{view}_{s['index']:03d}.npz":
                    raise ValueError("Wrong model input")
                meta, lengths, data = particle_block(src_dir, ref, s)
                metadata.append(meta)
                counts.append(lengths)
                particles[start:start+len(data)] = data
                start += len(data)
                del data
            particles.flush()
            del particles
            refs[prefix+"particles"] = files.ref(path)
            if start != size:
                raise ValueError("Incomplete training input")
            save(prefix+"offsets", np.cumsum(np.r_[0,np.concatenate(counts)], dtype=np.int64))
            arrays = {k:np.concatenate([m[k] for m in metadata]) for k in ("ids","labels","pt")}
            if shared is None:
                shared = arrays
                for key, value in arrays.items():
                    save(role+"_"+key, value)
            elif any(not np.array_equal(arrays[k], shared[k]) for k in shared):
                raise ValueError("Unpaired CONCAT views")
        sample = pop.Sample(role, **shared, particles=None, offsets=None)
        if (np.bincount(sample.labels).tolist() != spec["recipe"]["quotas"][role]
                or len(np.unique(sample.ids, axis=0)) != len(sample.labels)):
            raise ValueError("Unexpected class or identity inventory")
        for name in teachers:
            if role == "train":
                h, z = lineage.targets(name, sample, "cpu")
                save(name+"_h", h.numpy())
                save(name+"_z", z.numpy())
                del h, z
            else:
                one._check_rows(lineage.selected(name)[1], sample)
    return refs


def fit(bundle, lineage, stage, backend):
    folder = lineage.root/stage
    folder.mkdir(exist_ok=False)
    task = lineage.stage_spec(stage)
    d.write_immutable_json(folder/"stage.json", task)
    orders = [lineage.selected(v)[2] for v in one.TEACHERS.get(stage, ())]
    if any(x != orders[0] for x in orders):
        raise ValueError("Teacher draw orders differ")
    with tempfile.TemporaryDirectory(prefix="jc2_public_") as temp:
        scratch = Path(temp).resolve()
        refs = cache_inputs(bundle, lineage, stage, scratch)
        for key, ref in refs.items():
            files.verified(scratch, ref, key+".npy")
        print("Starting",stage,flush=True)
        torch.multiprocessing.spawn(four.worker, (scratch, refs, lineage.spec, task, folder,
                                    orders[0] if orders else None, backend), nprocs=four.WORLD, join=True)
    lineage.selected(stage)


def baselines(lineage):
    fits, scores = {}, {}
    ref = None
    for stage, view in BASELINES.items():
        f, a, order = lineage.selected(stage)
        if ref is None:
            ref, draws = a, order
        elif order != draws or any(not np.array_equal(a[k],ref[k]) for k in ("labels","ids","pt")):
            raise ValueError("Baseline comparison differs")
        fits[view], scores[view] = f, a["logits"]
    y, pt = ref["labels"], ref["pt"]
    if (np.bincount(y).tolist() != lineage.spec["recipe"]["quotas"]["validation"]
            or len(np.unique(ref["ids"],axis=0)) != len(y) or not np.isfinite(pt).all()):
        raise ValueError("Unexpected baseline population")
    regions = {}
    for name,(lo,hi) in {"inclusive":(-np.inf,np.inf),**pop.BINS}.items():
        mask = (pt >= lo) & (pt < hi)
        metrics = {k:reporting.metrics(y[mask], z[mask]) for k,z in scores.items()}
        regions[name] = dict(metrics=metrics, gaps=report.gaps(metrics))
    result = d.record("PUBLIC_DIRECT_BASELINES", dict(spec=lineage.spec["content_hash"],
                      **{k:f["content_hash"] for k,f in fits.items()}), job=one._job(),
                      mode=lineage.spec["recipe"]["mode"], epochs={k:f["epoch"] for k,f in fits.items()},
                      regions=regions)
    d.write_immutable_json(lineage.root/"baselines.json", result)
    text = "Public JetClass-II | M0HLT = Direct. Matched is a CE comparison only.\n" + report.display(result)
    d.atomic_publish_bytes(lineage.root/"baselines.txt", text.encode())
    print(text, flush=True)


def run(task, bundle, root, recipe, key, source, backend="nccl"):
    if task not in ("mini","prepare","half","baselines","report",*STAGES):
        raise ValueError("Unexpected public task")
    mini = task == "mini"
    if not mini and (backend != "nccl" or not one._job().isdigit()):
        raise PermissionError("Pilot requires the registered Hydra job")
    manifest = src.registered(bundle, key)
    acceptance = None
    if not mini:
        previous = root.parent/"mini"
        technical = specification(manifest, source, True)
        result = d.read(previous/"results.json", d.PREFIX+"PUBLIC_DIRECT_RESULTS/v1")
        if (result["parents"]["spec"] != technical["content_hash"]
                or result["job"] != one._bound_job(previous, technical, "mini")):
            raise ValueError("Missing public miniature")
        acceptance = result["content_hash"]
    spec = specification(manifest, source, mini, acceptance)
    if (spec["recipe"]["inputs"]["M0HLT"] != ["direct"] or
            spec["recipe"]["inputs"]["Matched"] != ["matched"] or
            spec["recipe"]["inputs"]["CONCAT"] != ["offline", "direct"] or
            any(spec["recipe"]["inputs"][s] != ["direct"] for s in one.STUDENTS)):
        raise ValueError("Unexpected Direct or comparison view")
    one.check_worker(root, spec, task)
    lineage = PublicLineage(None, root, spec)
    for step in ("prepare", "half"):
        if mini or task == step:
            views.prepare(bundle, root, recipe, manifest, spec, 1 if mini else 8, step == "half")
    for stage in STAGES:
        if mini or task == stage:
            fit(bundle, lineage, stage, backend)
    if mini or task == "baselines":
        baselines(lineage)
    if mini or task == "report":
        four.summarize(lineage, public_direct=True)
