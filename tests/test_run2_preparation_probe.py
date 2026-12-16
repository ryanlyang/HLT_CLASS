"""Dense-window selection, actual poisoned-test ROOT exclusion and conservative timing."""
from copy import deepcopy

import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, data, preparation_probe as p
from test_run2_campaign_data import packed_source


def test_dense_plan_is_deterministic_class_covered_and_ordinary_only():
    n=12*1024
    labels=np.repeat(np.arange(6),2*1024)
    roles=np.tile(np.array([0,0,0,1,2],np.uint8),n//5+1)[:n]
    members=dict(labels=labels,roles=roles)
    first=p.window_plan(members,"a"*64);again=p.window_plan(members,"a"*64)
    assert p.describe(first)==p.describe(again)
    assert first["starts"]==sorted(set(first["starts"]))
    assert first["full_counts"]==first["sample_counts"]
    for role,ix in first["selected"].items():
        assert np.all(roles[ix]==data.frozen.ROLES.index(role))
        assert np.all(np.isin(ix//data.READ_ROWS,np.asarray(first["starts"])//data.READ_ROWS))
    assert np.median(first["batch_sizes"])==128
    assert sum(first["batch_sizes"])==sum(first["sample_counts"])


def test_actual_source_worker_keeps_poisoned_test_rows_out_and_resume_authenticates(packed_source,monkeypatch):
    spec,_=packed_source
    manifest=data.foundation(spec["foundation"],spec["parents"]["membership"])
    ref=manifest["files"][0]
    source=p._source((spec,ref))
    assert source["full_counts"]==source["sample_counts"]==[4]*6
    assert sum(source["batch_sizes"])==24
    assert not source["shards"][0]["final_test_returned"]
    assert not (data.Path(spec["root"])/"population.json").exists()
    monkeypatch.setattr(data,"_source_task",lambda *args:pytest.fail("Completed source must not be rebuilt"))
    assert p._source((spec,ref))==source
    row=source["shards"][0]["roles"][0]
    path=data.Path(spec["cache"])/"shards"/source["shards"][0]["name"]/row["role"]/"hlt/values0.npy"
    path.write_bytes(path.read_bytes()+b"corrupt")
    with pytest.raises(ValueError,match="corrupt"):
        p._source((spec,ref))


def test_changed_registered_windows_and_corrupt_raw_fail_closed(packed_source):
    spec,_=packed_source
    manifest=data.foundation(spec["foundation"],spec["parents"]["membership"])
    ref=manifest["files"][0]
    foreign=dict(spec,selections={ref["sha256"]:dict(starts=[1024])})
    with pytest.raises(ValueError,match="selection differs"):
        p._source((foreign,ref))
    path=data.Path(spec["raw"])/ref["path"]
    path.write_bytes(path.read_bytes()+b"corrupt")
    with pytest.raises(ValueError,match="ROOT payload"):
        p._source((spec,ref))


def test_source_weighted_worst_shard_rate_and_io_allowances():
    sources=[]
    for sha,multiplier in (("a",10),("b",20)):
        rows=[dict(rows=6,counts=[1]*6,
                   view_class_bytes={view:[100]*6 for view in c.LAYOUTS})]
        sources.append(dict(source=sha,raw_bytes=1000,full_counts=[2*multiplier]*6,sample_counts=[2]*6,
                            batch_sizes=[128,128,20],shards=[dict(builder_seconds=.6,roles=rows),
                                                          dict(builder_seconds=1.2,roles=rows)]))
    estimate=p.estimate(sources)
    assert estimate["ordinary_rows"]==360 and estimate["sample_rows"]==24
    assert estimate["projected_builder_worker_seconds"]==pytest.approx(72.)
    assert estimate["predicted_view_bytes"]=={view:36000. for view in c.LAYOUTS}
    assert estimate["median_builder_batch_rows"]==128 and estimate["batching_representative"]
    assert estimate["projected_prepare_seconds"]>600+1.5*72/4
    assert estimate["projected_scheduled_seconds"]==pytest.approx(1.3*estimate["projected_prepare_seconds"]+1200)
    assert estimate["qualification_granted"] is False
    doubled=p.estimate(sources,workers=8)
    base=estimate["fixed_seconds"]+estimate["io_allowance_seconds"]
    assert doubled["projected_prepare_seconds"]==pytest.approx(base+(estimate["projected_prepare_seconds"]-base)/2)
    assert doubled["workers"]==8 and doubled["qualification_granted"] is False
    bad=deepcopy(sources);bad[0]["sample_counts"][0]=0
    with pytest.raises(ValueError,match="cover every"):
        p.estimate(bad)
    bad=deepcopy(sources);bad[0]["shards"][0]["builder_seconds"]=float("nan")
    with pytest.raises(ValueError,match="Invalid measured"):
        p.estimate(bad)


@pytest.mark.parametrize("workers",[4,8])
def test_real_spawned_worker_publishes_technical_report_only(packed_source,monkeypatch,workers):
    spec,_=packed_source
    spec=c.with_content_hash(dict(spec,policy=dict(workers=workers)))
    monkeypatch.setattr(c,"QUOTAS",dict(train=[2]*6,validation=[2]*6))
    report=p.run(spec,"synthetic-cpu")
    assert report["estimate"]["ordinary_rows"]==24
    assert report["estimate"]["workers"]==workers
    assert report["estimate"]["qualification_granted"] is False
    assert report["training_performed"] is False and report["inference_performed"] is False
    assert report["final_test_accessed"] is False
    assert report["hardware"]["timing_clock"]=="monotonic_wall_per_worker"
    assert (data.Path(spec["root"])/"results.txt").is_file()
    assert not (data.Path(spec["root"])/"population.json").exists()


@pytest.mark.parametrize("workers",[0,6,16,True])
def test_unregistered_concurrency_is_rejected(workers):
    with pytest.raises(ValueError,match="4 or 8"):
        p.parallelism(workers)
