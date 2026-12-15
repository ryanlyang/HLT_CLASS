"""Real tiny files exercise exact deletion, preserved outputs and interrupted recovery."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

spec=importlib.util.spec_from_file_location('b5_retirement',Path(__file__).parents[1]/'scripts/retire_luka_d20_b5_snapshots.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def old(kind,**fields):
    value=dict(contract=h.OLD+'_'+kind+'/v1',schema_version=1,**fields)
    return dict(value,content_hash=h.digest(value))


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,dict):data=json.dumps(data).encode()
    path.write_bytes(data)
    return h.reference(path,path.parent)


@contextmanager
def test_lock(folder):
    folder.mkdir(parents=True,exist_ok=True)
    yield

test_lock.__test__=False


@pytest.fixture
def world(tmp_path):
    base=tmp_path/'base';root=base/'runs'/h.ROOT_NAME;root.mkdir(parents=True)
    src=old('SPEC',root=str(root),commit=h.ORIGINAL_COMMIT)
    put(root/'campaign_spec.json',src)
    states=[]
    for task,job in h.JOBS.items():
        fit=root/'fits'/task;out=fit/'runs'/job/'fit';refs={}
        for name in h.READOUTS:
            for kind,suffix in [('checkpoint','selected.pt'),('predictions','predictions.npz'),('metrics','metrics.json')]:
                refs[name+'_'+kind]=put(out/name/suffix,(task+name+kind).encode())
        refs['report']=put(out/'training_report.json',old('TRAINING_REPORT',task=task,epochs=20,native_reload=True,selected={n:{} for n in h.READOUTS}))
        refs['initialization']=put(out/'initialization.json',b'initialization')
        parents=dict(spec=src['content_hash'],initialization='fixture')
        for epoch in h.EPOCHS:
            state=out/f'state_{epoch:02d}.pt';ref=put(state,(task+str(epoch)).encode());states.append(state)
            put(fit/'epochs'/f'{epoch:02d}.json',old('EPOCH',task=task,epoch=epoch,job_id=job,parents=parents,state=ref))
        put(fit/'result.json',old('RESULT',task=task,job_id=job,parents=dict(spec=src['content_hash']),fit_parents=parents,files=refs))
    put(root/'fits'/next(iter(h.JOBS))/'runs'/'unrelated'/'fit'/'state_20.pt',b'not-an-approved-job')
    put(base/'runs'/'td600k_7a11a2c8_r1'/'sentinel',b'active TD6')
    put(base/'datasets'/'sentinel',b'raw dataset')
    put(base/'runs'/'balanced_reco_600k_dc5920f0_r1'/'population'/'sentinel',b'required population')
    before={str(p.relative_to(base)):p.read_bytes() for p in base.rglob('*') if p.is_file() and p not in states}
    return SimpleNamespace(base=base,root=root,states=states,before=before,
        folder=base/'retired_campaigns'/h.OPERATION)


def execute(w,**kwargs):
    return h.execute(w.base,guard=lambda root:{},locker=test_lock,**kwargs)


def assert_retained(w):
    for name,data in w.before.items():assert (w.base/name).read_bytes()==data


def test_preview_is_read_only_and_covers_exact_allowlist(world):
    result=execute(world)
    assert result['preview'] and result['files']==32
    assert result['bytes']==sum(p.stat().st_size for p in world.states)
    assert not world.folder.exists() and all(p.exists() for p in world.states)
    assert_retained(world)


def test_apply_deletes_only_approved_files_and_repeated_apply_is_idempotent(world):
    result=execute(world,apply=True,authorization=h.AUTH)
    assert result['files']==32 and result['selected_outputs_verified']
    assert all(not p.exists() for p in world.states);assert_retained(world)
    assert len(list(world.folder.glob('*.intent.json')))==32
    assert len(list(world.folder.glob('*.done.json')))==32
    assert execute(world,apply=True,authorization=h.AUTH)==result


def test_authorization_is_required_before_publication(world):
    with pytest.raises(ValueError,match='authorization'):execute(world,apply=True)
    assert not world.folder.exists() and all(p.exists() for p in world.states)


def test_corrupt_later_snapshot_prevents_any_deletion(world):
    world.states[-1].write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='differs'):execute(world,apply=True,authorization=h.AUTH)
    assert all(p.exists() for p in world.states) and not list(world.folder.glob('*.intent.json'))


def test_missing_retained_selected_model_prevents_deletion(world):
    selected=next(world.root.glob('fits/*/runs/*/fit/RAW/selected.pt'));selected.unlink()
    with pytest.raises(FileNotFoundError):execute(world,apply=True,authorization=h.AUTH)
    assert not world.folder.exists() and all(p.exists() for p in world.states)


def test_missing_snapshot_without_a_prior_intent_cannot_be_blessed(world):
    world.states[0].unlink()
    with pytest.raises(ValueError,match='without prior'):execute(world,apply=True,authorization=h.AUTH)
    assert sum(p.exists() for p in world.states)==31


def test_crash_between_unlink_and_done_resumes_from_durable_intent(world):
    def crash(index):raise RuntimeError('simulated abrupt loss after unlink')
    with pytest.raises(RuntimeError,match='abrupt'):execute(world,apply=True,authorization=h.AUTH,after_unlink=crash)
    assert sum(p.exists() for p in world.states)==31
    assert (world.folder/'00.intent.json').exists() and not (world.folder/'00.done.json').exists()
    assert execute(world,apply=True,authorization=h.AUTH)['files']==32
    assert_retained(world)


def test_reappeared_deleted_snapshot_is_rejected(world):
    execute(world,apply=True,authorization=h.AUTH)
    world.states[0].write_bytes(b'reappeared')
    with pytest.raises(ValueError,match='reappeared'):execute(world,apply=True,authorization=h.AUTH)


def test_changed_journal_prevents_further_deletion(world):
    def crash(index):raise RuntimeError()
    with pytest.raises(RuntimeError):execute(world,apply=True,authorization=h.AUTH,after_unlink=crash)
    path=world.folder/'00.intent.json';value=json.loads(path.read_text());value['index']=17;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='hash differs'):execute(world,apply=True,authorization=h.AUTH)
    assert sum(p.exists() for p in world.states)==31


def test_corrupt_done_record_is_rejected_before_any_further_unlink(world):
    calls=[]
    def guard(root):
        calls.append(1)
        if len(calls)==3:raise RuntimeError('stop after first done')
    with pytest.raises(RuntimeError):
        h.execute(world.base,apply=True,authorization=h.AUTH,guard=guard,locker=test_lock)
    path=world.folder/'00.done.json';value=json.loads(path.read_text());value['index']=20;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='hash differs'):execute(world,apply=True,authorization=h.AUTH)
    assert sum(p.exists() for p in world.states)==31


def test_corrupt_completion_record_is_rejected(world):
    execute(world,apply=True,authorization=h.AUTH)
    path=world.folder/'complete.json';value=json.loads(path.read_text());value['files']=64;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='hash differs'):execute(world,apply=True,authorization=h.AUTH)


def test_hard_link_count_change_prevents_any_deletion(world):
    os.link(world.states[-1],world.root/'extra-hardlink')
    with pytest.raises(ValueError,match='hard-link'):execute(world,apply=True,authorization=h.AUTH)
    assert all(p.exists() for p in world.states)


def test_active_replay_job_blocks_but_other_campaigns_are_allowed(world):
    def runner(command,**kwargs):return SimpleNamespace(stdout='362451|/code_td600k_7a11a2c8|/code_td600k_7a11a2c8/qualify.sh\n')
    assert h.queue_guard(world.root,runner=runner)['check']=='fresh_squeue_workdir_and_command'
    def active(command,**kwargs):return SimpleNamespace(stdout='42|'+str(world.root)+'|/old/run.sh\n')
    with pytest.raises(ValueError,match='references the old replay'):h.queue_guard(world.root,runner=active)
    def malformed(command,**kwargs):return SimpleNamespace(stdout='unexpected')
    with pytest.raises(ValueError,match='Unexpected scheduler'):h.queue_guard(world.root,runner=malformed)


def test_scheduler_failure_before_next_unlink_leaves_recoverable_prefix(world):
    calls=[]
    def guard(root):
        calls.append(1)
        if len(calls)==3:raise RuntimeError('scheduler is unavailable')
    with pytest.raises(RuntimeError,match='scheduler'):
        h.execute(world.base,apply=True,authorization=h.AUTH,guard=guard,locker=test_lock)
    assert sum(p.exists() for p in world.states)==31
    assert execute(world,apply=True,authorization=h.AUTH)['files']==32
    assert_retained(world)


def test_symlink_target_is_never_unlinked(world):
    target=world.states[-1];data=target.read_bytes();target.unlink();outside=world.base/'outside';outside.write_bytes(data)
    try:target.symlink_to(outside)
    except OSError:pytest.skip('OS does not permit unprivileged symlinks')
    with pytest.raises(ValueError,match='Redirected|Symlink'):execute(world,apply=True,authorization=h.AUTH)
    assert outside.read_bytes()==data and target.is_symlink()
