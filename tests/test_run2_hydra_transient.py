"""Cover every fresh fit's optional producer routes and restart evidence."""
from collections import Counter

import numpy as np
import pytest
import torch

from hlt_classification.run2_campaign import contracts as old, data
from hlt_classification.run2_hydra import development, oscar, transient
from hlt_classification.run3_hydra import banks, graphs, population, registry, students, training


def index():
    return population.HostStore("train", data.identity_keys("6"*64, range(24)),
                                np.arange(24, dtype=np.int64) % 6, {})


def test_graph_teacher_stream_matches_full_export_including_short_last_batch():
    n = 192
    arrays = dict(nodes=np.random.default_rng(11).normal(size=(n,149,5)),
                  counts=np.ones(n, dtype=np.int64), children=np.full((n,149,2), -1, np.int16))
    graphs.normalize(arrays, "train", None)
    train = population.HostStore("train", data.identity_keys("9"*64, range(n)),
                                 np.arange(n, dtype=np.int64) % 6, arrays)
    net = students.build_fit(registry.FITS["T02"])
    devices = (torch.device("cpu"),) * 4
    values = training.predict(net, train, devices, export=True)
    gold, _ = banks.generate("T02", train, values)
    def forward(k, pin):
        return transient.batches(net, train, devices)
    extra, _ = transient.prepare("T02_W10", train, {"T02":"a"*64}, forward, allowance=2**30)
    np.testing.assert_array_equal(extra["T02"]["E_targets"], gold["E_targets"])
    assert torch.is_grad_enabled()


def test_all_58_recipes_attach_only_required_extra_slots_with_original_numbers():
    train = index()
    graph = oscar.execution(development.recipe(old.QUOTAS))
    rng = np.random.default_rng(123)
    records, gold = {}, {}
    for producer, slots in registry.SLOTS.items():
        values = {k: rng.normal(size=(24, width)).astype("f4") for k, width in dict(slots, logits=6).items()}
        records[producer] = values
        gold[producer], _ = banks.generate(producer, train, values)
    n = 0
    for fit in graph["fresh"]:
        spec = registry.FITS[fit]
        plan = transient.slots(fit)
        if spec.student:
            assert set(plan) == set(spec.parents) - set(oscar.TEACHERS)
        else:
            assert not plan
        parents = {k:"9"*64 for k in plan}
        calls = Counter()

        def forward(k, pin):
            calls[k] += 1
            assert pin == parents[k]
            for ix in [slice(0, 11), slice(11, None)]:
                yield train.ids[ix], train.labels[ix], {s:v[ix] for s,v in records[k].items()}

        allowance = transient.working_bytes(fit, len(train.ids))
        extra, proof = transient.prepare(fit, train, parents, forward, allowance=allowance)
        assert calls == Counter(plan.keys())
        assert set(proof["slots"]) == set(plan)
        # attach() freezes auxiliary slots, including C01's OFFLINE duplicate.
        # Real workers have separate copy-on-write mappings per fit.
        imported = {p: {k:v.copy() for k,v in gold[p].items()}
                    for p in spec.parents if p in oscar.TEACHERS}
        expected = {p: {k:v.copy() for k,v in gold[p].items()} for p in spec.parents}
        fresh, reference = index(), index()
        banks.attach(spec, fresh, {**imported, **extra}, "cpu")
        banks.attach(spec, reference, expected, "cpu")
        assert fresh.stats == reference.stats and fresh.targets.keys() == reference.targets.keys()
        for name, target in fresh.targets.items():
            np.testing.assert_array_equal(target, reference.targets[name])
        n += 1
    assert n == 58
    assert transient.slots("R12") == {"FROZEN":{"E":64}}
    assert transient.slots("R15") == {"FROZEN":{"logits":6,"z0":6}}
    assert transient.working_bytes("R00", 3_000_000) == 0
    assert len(transient.slots("M15")["Q07"]) == 6


def test_rebuild_checks_digests_memory_rows_and_completeness():
    train = index()
    a = np.zeros((24, 128), np.float32)
    def forward(k, digest):
        yield train.ids, train.labels, dict(E=a)
    def run(fn=forward, rows=train, allowance=2**30, pin="0"*64, expected=None):
        return transient.prepare("T02_W10", rows, {"T02":pin}, fn, allowance=allowance, expected=expected)
    _, proof = run()
    run(expected=proof)
    with pytest.raises(ValueError, match="lineage"):
        run(pin="1"*64, expected=proof)
    a[0, 0] = 1
    with pytest.raises(ValueError, match="lineage"):
        run(expected=proof)
    with pytest.raises(ValueError, match="memory"):
        run(allowance=0)
    with pytest.raises(ValueError, match="Incomplete"):
        run(lambda *_: iter(()))
    with pytest.raises(ValueError, match="order"):
        run(lambda *_: [(train.ids[::-1], train.labels, dict(E=a))])
    a[2, 0] = np.nan
    with pytest.raises(ValueError, match="slot"):
        run()
    train.role = "validation"
    with pytest.raises(PermissionError):
        run()
