"""Run 2 campaign protocol. A fit becomes reusable only after selected-model replay."""
from dataclasses import replace
import gc
import os
from pathlib import Path
import time

import numpy as np
import torch

from ..data import cache_contracts as cache
from ..run3_hydra import artifacts, contracts as c, native, registry, restart, students, training
from . import engine, loader, miniature, oscar, storage, study, transient

EXPORT = "cc683c287ac894e4e882bf0fd21f6665e23b5f0cee28c36ad371ff255d57271d"
PREFIX = "RUN2_CMS_HYDRA_"


def record(kind, parents, **values):
    for name, value in parents.items():
        cache.require_sha256(value, name=name)
    return cache.with_content_hash(dict(contract=PREFIX+kind+"/v1", schema_version=1,
                                        design=oscar.DESIGN, final_test_accessed=False,
                                        parents=parents, **values))


def read(path, kind, parents):
    doc = c.parse(path)
    cache.validate_content_hash(doc, expected_contract=PREFIX+kind+"/v1")
    c.require(doc["parents"] == parents and doc["schema_version"] == 1
              and doc["design"] == oscar.DESIGN and doc["final_test_accessed"] is False,
              "Stale or foreign "+kind)
    return doc


def manifest(source, pins, technical, indices):
    expected = {"OSCAR_"+k for k in oscar.TEACHERS}
    c.require(set(pins) == expected, "Exactly three supervision banks required")
    parents = dict(source=source, registry=registry.PIN, development=study.INDEX, particles=study.PARTICLES,
                   teachers=study.TEACHERS, exporter=source if technical else EXPORT, **pins)
    return record("TRAINING", parents, technical=technical, populations=indices,
                  qualification=list(miniature.KEYS) if technical else None)


def memory(devices):
    stats = {}
    if os.name == "posix":
        import resource
        stats["process_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["max_child_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if devices[0].type == "cuda":
        stats["cuda"] = [dict(allocated=torch.cuda.max_memory_allocated(d),
                              reserved=torch.cuda.max_memory_reserved(d)) for d in devices]
    return stats


class Run:
    def __init__(self, root, pop, devices, source, pins, *, bank_root=None, local_banks=None,
                 guard=lambda: None, workers=0, allocation=None):
        self.root = c.plain(root)
        self.pop, self.devices, self.source = pop, devices, source
        self.bank_root, self.local_banks, self.pins = bank_root, local_banks, pins
        self.guard, self.workers, self.allocation = guard, workers, allocation
        self.technical = local_banks is not None
        self.cfg = pop.study.index["recipe"]
        self.routes = pop.study.teachers["execution"]["fresh"]
        c.require(pop.study.teachers["execution"] == oscar.execution(self.cfg)
                  and len(devices) == 4, "Unexpected design or topology")
        indices = {k: rows.proof() for k, rows in pop.rows.items()}
        if self.technical:
            c.require(bank_root is None and set(local_banks) == set(oscar.TEACHERS)
                      and all(c.digest(banks_for(a)) == pins["OSCAR_"+k] for k, a in local_banks.items()),
                      "Wrong miniature banks")
            # A subset receipt cannot claim the full population's identity digest.
            mini_index = dict(content_hash=c.digest(indices),
                              identity_sha256={r: d["ids"] for r, d in indices.items()})
            self.data = replace(pop.study, rows=pop.rows, index=mini_index)
        else:
            self.data = pop.study
            c.require(bank_root is not None and self.data.rows is pop.rows
                      and all(d["counts"] == self.cfg["quotas"][r] for r, d in indices.items()),
                      "Production requires all development rows and reviewed banks")
        self.spec = manifest(source, pins, self.technical, indices)
        self.pin = self.spec["content_hash"]
        c.publish(self.root/"training.json", self.spec)

    def config(self, key):
        c.require(key in self.routes, "Not a fresh fit")
        return miniature.recipe(self.cfg, key) if self.technical else self.cfg

    def folder(self, key):
        self.config(key)
        return c.plain(self.root/"fits"/key)

    def store(self, key, role, moments=None):
        return loader.prepare(self.pop, key, role, moments=moments, workers=self.workers)

    def dependencies(self, key, checked):
        bound = dict(spec=self.pin)
        for logical, resolved in self.routes[key]["parents"].items():
            if logical in oscar.TEACHERS:
                c.require(resolved == "OSCAR_"+logical, "Fresh anchor used as supervision")
                bound[resolved] = self.pins[resolved]
            else:
                bound[resolved] = self.verify(resolved, checked)["content_hash"]
        return bound

    def selected(self, key, checked):
        return restart.load(self.folder(key), checked[key]["state"], "selected.pt")

    def model(self, key, checked):
        common = self.selected("COMMON", checked) if key in registry.FROZEN else None
        return students.build_fit(registry.FITS[key], common)

    def forward(self, parent, digest, checked):
        c.require(digest == checked[parent]["state"]["sha256"], "Wrong producer checkpoint")
        model = self.model(parent, checked)
        native.restore(model.selected, self.selected(parent, checked))
        train = self.store(parent, "train")
        prior = c.parse(self.folder(parent)/"inputs.json")
        c.require(c.digest(train.signature()) == prior["train"], "Regenerated producer inputs differ")
        yield from transient.batches(model.to(self.devices[0]), train, self.devices)

    def targets(self, key, checked, prior):
        parents = {p: checked[p]["state"]["sha256"] for p in transient.slots(key)}
        extra, proof = transient.prepare(
            key, self.pop.rows["train"], parents, lambda k, h: self.forward(k, h, checked),
            allowance=32*2**30, expected=prior)
        if self.technical:
            base = {p: self.local_banks[p] for p in oscar.TEACHERS if p in self.routes[key]["parents"]}
        else:
            base = storage.imported_targets(self.data, self.bank_root, key, EXPORT, self.pins)
        return {**base, **extra}, proof

    def log(self, key, binding):
        return engine.journal(self.folder(key), self.source, dict(spec=self.pin, inputs=binding),
                              self.config(key), self.technical, self.pop.rows["train"])

    def verify(self, key, checked):
        if key in checked:
            return checked[key]
        dest = self.folder(key)
        parents = self.dependencies(key, checked)
        binding = read(dest/"inputs.json", "INPUTS", parents)
        c.require(binding["key"] == key, "Wrong input owner")
        log = self.log(key, binding["content_hash"])
        c.require(len(log.chain) == log.cfg["epochs"], "Incomplete epoch chain")
        tip = log.chain[-1]
        doc = read(dest/"fit.json", "FIT", dict(**parents, inputs=binding["content_hash"],
                                               epoch=tip["content_hash"]))
        best = tip["data"]["best"]
        c.require(doc["key"] == key and doc["epoch"] == best
                  and doc["validation"] == log.chain[best-1]["data"]["validation"]
                  and doc["deployable"] == (registry.FITS[key].student or key == "M0HLT"),
                  "Selection, metrics or deployment role changed")
        c.verify(dest, doc["state"], "selected.pt")
        arrays = storage.load_predictions(self.data, self.root, key, self.prediction_parents(doc),
                                          doc["predictions"])
        c.require(doc["replay"] == c.array_hash("logits", arrays["logits"]), "Changed replay")
        observed = artifacts.check_predictions(key, self.pop.rows["validation"], arrays)
        artifacts.check_metrics(key, doc["validation"], observed, sealed=True)
        checked[key] = doc
        return doc

    def prediction_parents(self, doc):
        return dict(spec=self.pin, selected=doc["state"]["sha256"], source=self.source,
                    epoch=doc["parents"]["epoch"])

    def replay(self, key, checked, doc, binding):
        """Rebuild from disk. Deployable inference has no access to any teacher tensors."""
        state = restart.load(self.folder(key), doc["state"], "selected.pt")
        if doc["deployable"]:
            model = students.Deployment(state)
        else:
            model = self.model(key, checked)
            native.restore(model.selected, state)
        val = self.store(key, "validation", binding["tree"])
        c.require(c.digest(val.signature()) == binding["validation"], "Replay inputs drifted")
        saved = storage.load_predictions(self.data, self.root, key, self.prediction_parents(doc),
                                         doc["predictions"])
        actual = training.predict(model.to(self.devices[0]), val, self.devices)["logits"]
        h = c.array_hash("logits", actual)
        c.require(h == c.array_hash("logits", saved["logits"]), f"{key} independent replay differs")
        return h

    def execute(self, key):
        path = self.folder(key)
        with restart.exclusive(path):
            if (path/"fit.json").exists():
                result = self.verify(key, {})
                self.log(key, result["parents"]["inputs"]).retire(True)
                return result
            return self._execute(key)

    def _execute(self, key):
        checked = {}
        parents = self.dependencies(key, checked)
        path = self.folder(key)
        self.guard()
        if self.devices[0].type == "cuda":
            torch.cuda.empty_cache()
            for d in self.devices:
                torch.cuda.reset_peak_memory_stats(d)
        start = time.monotonic()
        prior = read(path/"inputs.json", "INPUTS", parents) if (path/"inputs.json").exists() else None
        loaded, proof = self.targets(key, checked, prior["transient"] if prior else None)
        export_s = time.monotonic()-start
        train = self.store(key, "train")
        val = self.store(key, "validation", train.stats.get("tree"))
        binding = record("INPUTS", parents, key=key, train=c.digest(train.signature()),
                         validation=c.digest(val.signature()), tree=train.stats.get("tree"),
                         stats=train.stats, transient=proof)
        c.publish(path/"inputs.json", binding)
        log = self.log(key, binding["content_hash"])
        build_s = time.monotonic()-start-export_s
        winner = engine.fit(lambda: self.model(key, checked), train, val, loaded, log, self.devices,
                            miniature=self.technical, guard=self.guard)
        del train, val, loaded
        gc.collect()
        tip = log.chain[-1]
        c.require(len(log.chain) == log.cfg["epochs"] and tip["data"]["best"] == winner["epoch"]
                  and winner["validation"] == log.chain[winner["epoch"]-1]["data"]["validation"],
                  "Invalid winner")
        self.guard()
        state = restart.save(path/"selected.pt", winner["selected"])
        doc = dict(key=key, state=state, epoch=winner["epoch"], validation=winner["validation"],
                   deployable=registry.FITS[key].student or key == "M0HLT",
                   parents=dict(**parents, inputs=binding["content_hash"], epoch=tip["content_hash"]))
        val = self.pop.rows["validation"]
        arrays = dict(logits=winner["logits"].numpy(), identities=val.ids, labels=val.labels)
        artifacts.check_metrics(key, winner["validation"], artifacts.check_predictions(key, val, arrays),
                                sealed=False)
        published = storage.publish_predictions(self.data, self.root, key, self.prediction_parents(doc), arrays)
        doc["predictions"] = published["content_hash"]
        before = time.monotonic()
        doc["replay"] = self.replay(key, checked, doc, binding)
        self.guard()
        report = record("FIT", **doc, allocation=self.allocation, export_s=export_s, build_s=build_s,
                        replay_s=time.monotonic()-before, memory=memory(self.devices))
        c.publish(path/"fit.json", report)
        result = self.verify(key, checked)
        log.retire(True)
        print("FIT_VERIFIED", key, result["content_hash"], flush=True)
        return result


def banks_for(arrays):
    return {k: c.array_hash(k, a) for k, a in arrays.items()}
