"""Short, real Run 2 training checks. Nothing here may serve as a science parent."""
import time

import numpy as np
import torch

from ..data import cache_contracts as cache
from ..run2_campaign import contracts as old
from ..run3_hydra import banks, contracts as c, paired, registry
from ..run3_pilot import reporting
from . import export, loader, oscar, storage, study

KEYS = ("M0HLT", "OFFLINE", "R00", "C03", "COMMON", "FROZEN", "T02", "T06",
        "Q07", "SCOUT_SV_MATCH", "R08", "M03", "M15")


def recipe(cfg, key):
    c.require(key in KEYS, "Outside the qualification matrix")
    return dict(cfg, quotas=dict(train=[960]*6, validation=[32]*6), draws_per_epoch=960,
                per_class=160, steps_per_epoch=8, epochs=2 if key in paired.PAIR else 1,
                probes=[1], bootstrap=0)


def _tiles(store):
    for pos in range(0, len(store.ids), export.TILE):
        ix = np.arange(pos, min(pos+export.TILE, len(store.ids)))
        batch = store.batch(ix, torch.device("cpu"))
        c.require(not batch["side"] and not batch["target"], "Unexpected Oscar side data")
        yield pos, store.ids[ix].tobytes(), torch.from_numpy(store.labels[ix]), [
            g[:3] for g in batch["groups"]]


def frozen(pop, device):
    """Verify the actual three selected checkpoints and export only miniature TRAIN."""
    records, targets = {}, {}
    for stage in oscar.TEACHERS:
        start = time.monotonic()
        model = oscar.load_teacher(pop.study.package, study.TEACHERS, stage).to(device)
        folder = pop.study.package/stage
        ref = pop.study.teachers["models"][stage]["predictions"]
        saved = cache.load_npz_arrays(old.verified(folder, ref, "validation.npz"))
        ix = pop.indices["validation"]
        val = loader.prepare(pop, stage, "validation")
        c.require(np.array_equal(val.ids, saved["identities"][ix])
                  and np.array_equal(val.labels, saved["labels"][ix]), "Wrong replay rows")
        pred = export.predict(model, val, _tiles(val), device)
        replay = storage.compare_logits(pred["logits"], saved["logits"][ix])
        storage.check_replay(replay, len(ix))
        del saved, val
        train = loader.prepare(pop, stage, "train")
        before = time.monotonic()
        raw = export.predict(model, train, _tiles(train), device)
        values, proof = banks.generate(stage, train, raw)
        targets[stage] = banks.verify(train, values, proof)
        records["OSCAR_"+stage] = dict(replay=replay, proof=proof, setup_s=before-start,
                                        export_s=time.monotonic()-before)
        print("Verified miniature Oscar", stage, replay, flush=True)
        del train, model
    return targets, records


def check(results):
    for i in range(2):
        left, right = (results[k]["history"][i] for k in paired.PAIR)
        c.require(left["sampling"] == right["sampling"], "Unpaired exposures")
        paired.compare(left["diagnostics"]["trace"], right["diagnostics"]["trace"])
        if i == 0:
            paired.detached(right["diagnostics"]["probes"])
        else:
            c.require(all(d["diagnostics"]["restart_exact"] for d in (left, right)),
                      "Missing continuation check")
    c.require(results["R00"]["replay"] == results["C03"]["replay"], "Detached replay drift")
    metrics = {k: d["validation"] for k, d in results.items()}
    recoveries = {}
    for k in KEYS:
        if registry.FITS[k].student:
            recoveries[k] = {}
            for op in ("R50", "R30"):
                recoveries[k][op] = {
                    name: reporting.recovery(*(metrics[m][op][name]["rejection"]
                                               for m in (k, "M0HLT", "OFFLINE")))
                    for name in metrics[k][op]}
    return recoveries
