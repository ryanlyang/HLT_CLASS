"""Metadata-only status/cost fixtures; no scheduler or model payloads exist."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import (
    artifacts as a, contracts as c, metrics, planning, reporting, submission,
)
from test_luka_target_diversity_execution import fixture


def accepted(root,task):
    spec,res,plan=fixture(root)
    value=submission.submit(root,task,spec=spec,resources=res,plan=plan,authorization=c.AUTH,
        runner=lambda argv:SimpleNamespace(returncode=0,stdout="17001\n",stderr=""))
    return value


def stage(root,task,value,number,name,*,job_id=17001):
    marker=c.artifact("TASK",parents=dict(accepted=value["content_hash"]),task=task,attempt=0,
        accepted_job_id=job_id,stage=name,error_type="InjectedTechnicalFailure",error="synthetic failure")
    a.publish(root,f"attempts/{task}/0000/stages/{number:02d}_{name}.json",marker)
    return marker


def epochs(root,task,count):
    y=np.repeat(np.arange(6,dtype=np.int64),20)
    good=metrics.evaluate(y,np.eye(6,dtype=np.float32)[y])
    poor=metrics.evaluate(y,np.full((len(y),6),1/6,np.float32))
    base=dict(source="a"*64,inputs="b"*64,architecture="c"*64,initialization="d"*64)
    records=[]
    for index in range(1,count+1):
        parents=dict(base)
        if records: parents["previous_epoch"]=records[-1]["content_hash"]
        value=c.artifact("EPOCH",parents=parents,task=task,epoch=index,draws=index*c.DRAWS,
            draws_per_epoch=c.DRAWS,updates=index*4688,selected_snapshots_embedded=True,
            state=dict(path=f"epochs/{index:02d}/state.pt",sha256="e"*64,bytes=1),
            row=dict(epoch=index,draws=c.DRAWS,updates=index*4688,readouts=dict(RAW=good if index==1 else poor),
                train_seconds=.1,evaluation_seconds=.2,probe_seconds=.03))
        a.publish(root/f"fits/{task}",f"epochs/{index:02d}/epoch.json",value)
        records.append(value)
    return records


def test_results_preserve_startup_failure_and_block_only_true_children(tmp_path):
    task="teacher_OFFLINE_s10"; value=accepted(tmp_path,task)
    stage(tmp_path,task,value,99,"technical_failure")
    rows={row["task"]:row for row in reporting.results(tmp_path)["rows"]}
    assert rows[task]["status"]=="failed_startup" and rows[task]["accepted_job_id"]==17001
    assert rows["teacher_U100_s10"]["status"]=="blocked_by_technical_parent"
    assert rows["B03_s10"]["status"]=="blocked_by_technical_parent"
    assert rows["B00_s10"]["status"]==rows["teacher_CONCAT_s10"]["status"]=="pending"
    assert len(rows)==122 and not (tmp_path/"fits").exists()


def test_provisional_best_costs_and_current_epoch_are_distinct(tmp_path):
    task="B00_s10"; value=accepted(tmp_path,task)
    stage(tmp_path,task,value,2,"training_entered")
    epochs(tmp_path,task,2)
    row=next(row for row in reporting.results(tmp_path)["rows"] if row["task"]==task)
    assert row["status"]=="incomplete_training" and row["committed_epochs"]==2
    assert row["provisional_best"]["RAW"]["epoch"]==1
    assert row["provisional"]["RAW"]["primary"]["macro_ovr_auc"]==.5
    assert row["epoch_costs"]["train_seconds"]==pytest.approx(.2)
    assert row["epoch_costs"]["evaluation_seconds"]==pytest.approx(.4)
    assert not row["epoch_costs"]["full_allocation_wall_time_included"]
    assert not row["payloads_verified"]


def test_export_failure_is_not_reported_as_ongoing_training(tmp_path):
    task="B00_s10"; value=accepted(tmp_path,task)
    epochs(tmp_path,task,20)
    stage(tmp_path,task,value,3,"export_entered")
    stage(tmp_path,task,value,99,"technical_failure")
    row=next(row for row in reporting.results(tmp_path)["rows"] if row["task"]==task)
    assert row["status"]=="export_failed" and row["committed_epochs"]==20
    assert row["technical_error"]["error_type"]=="InjectedTechnicalFailure"


def test_published_outcome_survives_later_cleanup_error(tmp_path):
    task="B00_s10"; value=accepted(tmp_path,task)
    history=epochs(tmp_path,task,20); folder=tmp_path/"fits"/task
    arch=c.artifact("ARCHITECTURE",parents=dict(source="a"*64),total_parameters=20,
        trainable_parameters=20,native_parameters=12,auxiliary_parameters=8)
    a.publish(folder,"architecture.json",arch)
    report=c.artifact("TRAINING_REPORT",task=task,late16_20_auc=dict(RAW=.5))
    a.publish(folder,"training_report.json",report)
    fit=c.artifact("FIT",parents=dict(source="a"*64,inputs="b"*64,population="f"*64,training_report=report["content_hash"]),
        task=task,epochs=20,draws=20*c.DRAWS,updates=93760,report=a.reference(folder,"training_report.json"),
        architecture=a.reference(folder,"architecture.json"),
        readouts=dict(RAW=dict(epoch=1,update=4688,metrics=history[0]["row"]["readouts"]["RAW"])))
    a.publish(folder,"fit.json",fit)
    stage(tmp_path,task,value,4,"published_and_verified")
    stage(tmp_path,task,value,99,"technical_failure")
    row=next(row for row in reporting.results(tmp_path)["rows"] if row["task"]==task)
    assert row["status"]=="published_metadata_only" and row["technical_error"]
    assert row["accepted_job_id"]==17001 and row["parameter_counts"]["native_parameters"]==12
    assert row["epoch_costs"]["train_seconds"]==pytest.approx(2)
    assert row["metadata_verified"] and not row["payloads_verified"]


def test_epoch_lineage_and_stage_job_drift_fail_closed(tmp_path):
    task="B00_s10"; records=epochs(tmp_path,task,2)
    path=tmp_path/f"fits/{task}/epochs/02/epoch.json"
    fields={key:item for key,item in records[1].items() if key not in {"contract","schema_version","scope","parents","content_hash",*c.FLAGS}}
    bad=c.artifact("EPOCH",parents=dict(records[1]["parents"],source="f"*64),**fields)
    path.write_text(json.dumps(bad),encoding="utf-8")
    with pytest.raises(ValueError): planning.progress(tmp_path)
    value=accepted(tmp_path/"stage_case",task)
    stage(tmp_path/"stage_case",task,value,99,"technical_failure",job_id=17002)
    with pytest.raises(ValueError): reporting.results(tmp_path/"stage_case")


def test_describe_exposes_exact_base_and_extra_coefficient_schedules():
    base=planning.describe("B03_s10")["coefficient_schedule"]
    assert base["base"]["U"]==dict(constant=[10,3],ramped_increment=[0,1])
    assert base["contrastive_ramped"]==[3,10]
    extra=planning.describe("B04_s10")["coefficient_schedule"]
    assert extra["base"]["U"]["ramped_increment"]==[5,3]
    query=planning.describe("Q10_W10_s11")
    assert query["coefficient_schedule"]["new_targets_ramped"]["Q10"]==[10,1]
    assert set(query["base_slots"])=={"U","C","F"}
