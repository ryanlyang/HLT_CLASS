from copy import deepcopy
import torch
import pytest

from hlt_classification.luka_target_diversity_600k_hydra.checkpoints import Store
from hlt_classification.luka_target_diversity_600k_hydra import artifacts as a


def state(epoch):
    return dict(kernel=dict(task="B00_s10",technical=True,draws_per_epoch=320,draws=epoch*320,updates=epoch*3,
                model={"w":torch.full((8,),float(epoch))}),
                selected={"RAW":dict(epoch=1,state={"w":torch.ones(8)})})


def store(tmp_path):
    return Store(tmp_path/"fit","B00_s10",parents=dict(spec="a"*64,source="b"*64,inputs="c"*64),technical=True,draws_per_epoch=320)


def test_epochs_rolling_retention_exact_state_corruption_and_poor_metrics(tmp_path):
    s=store(tmp_path)
    for epoch in range(1,5): s.commit(epoch,state(epoch),dict(macro_ovr_auc=.01,negative_recovery=-70),job_id=0)
    assert len(s.history())==4
    assert not (s.root/"epochs/01/state.pt").exists() and not (s.root/"epochs/02/state.pt").exists()
    assert (s.root/"epochs/03/state.pt").is_file() and (s.root/"epochs/04/state.pt").is_file()
    resumed=s.restore()
    torch.testing.assert_close(resumed["kernel"]["model"]["w"],torch.full((8,),4.))
    torch.testing.assert_close(resumed["selected"]["RAW"]["state"]["w"],torch.ones(8))
    with pytest.raises(ValueError): s.commit(4,state(4),{},job_id=0)
    with (s.root/"epochs/04/state.pt").open("r+b") as f: f.seek(-1,2); f.write(b"x")
    with pytest.raises(ValueError): s.restore()


def test_interruption_before_epoch_manifest_is_not_a_committed_epoch(tmp_path,monkeypatch):
    s=store(tmp_path); s.commit(1,state(1),{},job_id=0)
    original=a.publish
    def interrupted(root,name,value):
        if name=="epoch.json" and str(root).endswith("02"): raise RuntimeError("injected interruption")
        return original(root,name,value)
    monkeypatch.setattr(a,"publish",interrupted)
    with pytest.raises(RuntimeError): s.commit(2,state(2),{},job_id=0)
    assert len(s.history())==1 and s.restore()["kernel"]["draws"]==320
    assert (s.root/"epochs/02/state.pt").is_file() and not (s.root/"epochs/02/epoch.json").exists()
    with pytest.raises(FileExistsError): s.commit(2,state(2),{},job_id=0)
    monkeypatch.setattr(a,"publish",original)
    s.commit(2,state(2),{},job_id=1)
    assert len(s.history())==2
    preserved=list((s.root/"interrupted_epochs/02").glob("*/payload/state.pt"))
    assert len(preserved)==1 and preserved[0].is_file()
