"""Native-reader equality, bounded retries and selective live-campaign recovery."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import errno
import multiprocessing
import subprocess
import threading
import time
import numpy as np
import pytest
import uproot
from hlt_classification.luka_d20_input_recovery import contracts as c,reader,decode,runtime,controller,probe,submission
from hlt_classification.luka_d20_full_hydra import basket_reader as original_reader,inputs,population
from hlt_classification.luka_d20_full_hydra import campaign as campaign,contracts as science
from hlt_classification.data.cache_contracts import sha256_file,with_content_hash
from test_luka_fullstat import write_root


def arguments(tmp_path,n=6):
    path=tmp_path/'raw.bin';path.write_bytes(b'authenticated source')
    record=dict(path=path.name,sha256=c.digest(path))
    return [(str(tmp_path),record,0,i,i+1,0,np.ones(1,bool),'D000',False,'a'*64,{}) for i in range(n)]


def singles(args):return ([arg] for arg in args)


def echo(batch):return [arg[3] for arg in batch]


class FakeContext:
    def __init__(self,outcome):self.pools=[];self.outcome=outcome;self.calls=[]
    def Pool(self,*args,**kwargs):
        owner=self;generation=len(self.pools)
        class Pool:
            terminated=False
            def apply_async(self,function,args):
                batch=args[1];owner.calls.append((generation,batch[0][3],args[2]))
                class Future:
                    def get(self,timeout):
                        failure=owner.outcome(generation,batch[0][3])
                        if failure is not None:raise failure
                        return function(*args)
                return Future()
            def terminate(self):self.terminated=True
            def join(self):pass
        pool=Pool();self.pools.append(pool);return pool


def test_retry_preserves_accepted_prefix_order_and_checksums(tmp_path,monkeypatch):
    args=arguments(tmp_path);ctx=FakeContext(lambda g,i:multiprocessing.TimeoutError() if g==0 and i==1 else None)
    hashes=[];native=c.digest
    monkeypatch.setattr(c,'digest',lambda p:(hashes.append(str(p)) or native(p)))
    events=[]
    actual=list(decode.decoded(args,workers=3,function=echo,batcher=singles,context=ctx,on_retry=events.append))
    assert [value for _,value in actual]==list(range(6))
    assert sum(i==0 for _,i,_ in ctx.calls)==1  # Accepted prefix never replays.
    assert all(recheck for generation,i,recheck in ctx.calls if generation==1 and i in (1,2,3))
    assert len(hashes)==3 and len(events)==1 and events[0]['replayed_batches']==3
    assert len(ctx.pools)==2 and all(p.terminated for p in ctx.pools)


@pytest.mark.parametrize('error',[ValueError('invalid data'),MemoryError('RAM'),
    PermissionError(errno.EACCES,'forbidden'),FileNotFoundError(errno.ENOENT,'missing')])
def test_invalid_inputs_are_never_retried(tmp_path,error):
    ctx=FakeContext(lambda g,i:error)
    with pytest.raises(type(error)):
        list(decode.decoded(arguments(tmp_path),workers=2,function=echo,batcher=singles,context=ctx))
    assert len(ctx.pools)==1 and ctx.pools[0].terminated


def test_io_retry_is_bounded_and_checksum_mismatch_fails_closed(tmp_path):
    args=arguments(tmp_path)
    def fail(g,i):
        if g==0:
            (tmp_path/'raw.bin').write_bytes(b'changed')
            return OSError(errno.EIO,'temporary filesystem error')
    ctx=FakeContext(fail)
    with pytest.raises(ValueError,match='checksum differs'):
        list(decode.decoded(args,workers=2,function=echo,batcher=singles,context=ctx))
    assert len(ctx.pools)==2 and all(p.terminated for p in ctx.pools)


def test_repeated_timeouts_exhaust_exactly_two_restarts(tmp_path):
    ctx=FakeContext(lambda g,i:multiprocessing.TimeoutError())
    with pytest.raises(TimeoutError,match='2 pool restarts.*no rows skipped'):
        list(decode.decoded(arguments(tmp_path),workers=2,function=echo,batcher=singles,context=ctx))
    assert len(ctx.pools)==3 and all(p.terminated for p in ctx.pools)


def test_unreapable_pool_never_retries_or_blocks_indefinitely():
    event=threading.Event()
    pool=SimpleNamespace(terminate=lambda:event.wait(5),join=lambda:None)
    try:
        begun=time.monotonic()
        with pytest.raises(decode.UnreapedPoolError):decode.stop(pool,timeout=.02)
        assert time.monotonic()-begun<1
    finally:event.set()


def test_spawned_numeric_batches_and_timeout_cleanup(tmp_path):
    args=arguments(tmp_path,4);before={p.pid for p in multiprocessing.active_children()}
    result=list(decode.decoded(args,workers=2,function=list,batcher=singles,task_timeout=60,max_restarts=0))
    assert [arg[3] for _,arg in result]==list(range(4))
    with pytest.raises(TimeoutError,match='no rows skipped'):
        list(decode.decoded(args,workers=2,function=list,batcher=singles,task_timeout=.00001,max_restarts=0))
    assert not ({p.pid for p in multiprocessing.active_children()}-before)


@pytest.mark.parametrize('coordinate,targets',[('D000',True),('D000',False),('OFFLINE',False),('U100',False)])
def test_native_source_full_builder_is_byte_equal_and_role_bounded(tmp_path,monkeypatch,coordinate,targets):
    path=tmp_path/'raw/a.root';write_root(path,[1]*6)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=6)
    roles=np.array([0,1,2,3,3,0],np.uint8)
    member=dict(labels=np.array([1,2,0,3,5,4]),jet_pt=np.full(6,250.),roles=roles,
        jet_nparticles=np.full(6,3),hlt_jet_nparticles=np.full(6,2))
    counts,outside,particles,maxima,arrays,classes=population.donor.inventory(dict(files=[record]),[member],[roles])
    p=with_content_hash(dict(counts=counts,role_particles=particles,maximum_support=maxima))
    parent=(p,dict(files=[record]),[member],[roles],arrays)
    spec=dict(root=str(tmp_path/'study'),dataset=str(tmp_path),population=p,maximum=3,content_hash='a'*64)
    original=original_reader.Reader;calls=[];native_arrays=original.arrays
    def guarded(self,keys,**kw):
        lo,hi=kw['entry_start'],kw['entry_stop']
        assert roles[lo] in (0,1) and np.all(roles[lo:hi]==roles[lo])
        if coordinate=='D000' and (roles[lo]==1 or not targets):assert all(k.startswith('hlt_') for k in keys)
        calls.append((lo,hi));return native_arrays(self,keys,**kw)
    monkeypatch.setattr(original,'arrays',guarded)
    try:
        old=inputs.prepare_node(spec,tmp_path/'baseline',coordinate,targets=targets,workers=1,loaded=(p,parent,arrays))
        original_reader.close_reader()
        Native=reader.make_reader(original);monkeypatch.setattr(original_reader,'Reader',Native)
        with _owned_reader(Native,path) as value:
            assert isinstance(value.handle.file.source,uproot.source.file.MultithreadedFileSource)
        new=inputs.prepare_node(spec,tmp_path/'native',coordinate,targets=targets,workers=1,loaded=(p,parent,arrays))
        for file in (tmp_path/'baseline').glob('*.npy'):
            assert file.read_bytes()==(tmp_path/'native'/file.name).read_bytes(),file.name
        assert old['normalization']==new['normalization'] and calls
    finally:original_reader.close_reader()


from contextlib import contextmanager
@contextmanager
def _owned_reader(cls,path):
    value=cls(path,'tree')
    try:yield value
    finally:value.close()


def fixture_old(tmp_path,monkeypatch):
    root=tmp_path/'original';project=tmp_path/'old_code';root.mkdir();script=project/'sbatch/run_luka_d20_full_hydra.sh'
    script.parent.mkdir(parents=True);script.write_bytes(b'#!/usr/bin/env bash\nexit 0\n')
    spec=dict(root=str(root),project=str(project),content_hash='a'*64,population=dict(content_hash='e'*64))
    records=[dict(task=t,job=str(300000+i)) for i,t in enumerate(science.tasks())]
    latest={r['task']:r for r in records};latest['M0HLT_s22_p01']['job']='243576';latest['report']['job']='243624'
    states={r['job']:('PENDING','0:0') for r in records}
    for phase in ('prepare','qualify','release'):states[latest[phase]['job']]=('COMPLETED','0:0')
    states['243576']=('FAILED','1:0')
    for part in (2,3,4):states[latest[f'M0HLT_s22_p{part:02d}']['job']]=('CANCELLED','0:0')
    for name in ('OFFLINE_s20_p01','OFFLINE_s21_p01','OFFLINE_s22_p01','M0HLT_s20_p02','M0HLT_s21_p02'):
        states[latest[name]['job']]=('RUNNING','0:0')
    old=SimpleNamespace(spec=spec,contracts=science,campaign=SimpleNamespace(
        accepted_jobs=lambda s,**kw:records,commands=campaign.commands,script_index=campaign.script_index),
        worker=SimpleNamespace(task_receipt=lambda s,t:dict(job=latest[t]['job'],task=t)),
        resources=SimpleNamespace(qualification=lambda s:dict(content_hash='c'*64)))
    repair=dict(root=str(tmp_path/'repair'),project=str(tmp_path/'new_code'),content_hash='b'*64,
        qualification_hash='c'*64,qualification_job=latest['qualify']['job'],
        requested_tasks={'M0HLT_s22_p01':'243576'},future_ema_fits=[])
    Path(repair['root']).mkdir();c.publish(Path(repair['root'])/'repair_spec.json',repair)
    monkeypatch.setattr(controller,'states',lambda jobs:{j:states[j] for j in jobs})
    return repair,old,records,latest,states


def test_only_failed_chain_and_report_are_replaced_while_other_jobs_run(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    plan=controller.replacements(spec,old)
    assert [r['task'] for r in plan['commands']]==[f'M0HLT_s22_p{i:02d}' for i in range(1,5)]+['report']
    assert [r['task'] for r in plan['cancel']]==['report']
    for name in ('OFFLINE_s20_p01','M0HLT_s20_p02','M0HLT_s21_p02'):
        assert plan['preserved'][name]==latest[name]['job']
    command=plan['commands'][1]['command']
    assert '--dependency=afterok:{M0HLT_s22_p01}' in command
    assert '--gres=gpu:geforce_gtx_1080_ti:4' in command and '--time=2880' in command
    assert '--chdir='+old.spec['project'] in command
    report=plan['commands'][-1]['command'];dep=next(v for v in report if v.startswith('--dependency='))
    assert '{M0HLT_s22_p04}' in dep and latest['OFFLINE_s20_p04']['job'] in dep


@pytest.mark.parametrize('change',['root_running','root_completed','new_attempt','descendant_running'])
def test_active_or_changed_recovery_targets_are_preserved(tmp_path,monkeypatch,change):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    if change=='root_running':status['243576']=('RUNNING','0:0')
    elif change=='root_completed':status['243576']=('COMPLETED','0:0')
    elif change=='new_attempt':latest['M0HLT_s22_p01']['job']='777';status['777']=('FAILED','1:0')
    else:status[latest['M0HLT_s22_p02']['job']]=('RUNNING','0:0')
    with pytest.raises(ValueError):controller.replacements(spec,old)


def test_cancel_uses_exact_bound_pending_id_and_scheduler_state_filter(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch);calls=[];row=latest['report']
    fields=f"JobId={row['job']} JobState=PENDING JobName=lukadfull_report Comment={old.spec['content_hash']}:report WorkDir={old.spec['project']}"
    monkeypatch.setattr(controller.subprocess,'check_output',lambda *a,**kw:fields)
    def cancel(command,**kw):
        calls.append(command);status[row['job']]=('CANCELLED','0:0')
    monkeypatch.setattr(controller.subprocess,'run',cancel)
    controller.cancel_pending(spec,old,[row])
    assert calls==[['scancel','--state=PENDING','243624']]
    assert (Path(spec['root'])/'cancellations/243624.intent.json').exists()


def test_cancel_refuses_job_that_started_or_has_foreign_binding(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch);row=latest['report']
    monkeypatch.setattr(controller.subprocess,'run',lambda *a,**kw:pytest.fail('Running/foreign job cancelled'))
    status[row['job']]=('RUNNING','0:0')
    with pytest.raises(ValueError):controller.cancel_pending(spec,old,[row])
    status[row['job']]=('PENDING','0:0')
    monkeypatch.setattr(controller.subprocess,'check_output',lambda *a,**kw:'JobId=243624 JobState=PENDING JobName=foreign')
    with pytest.raises(ValueError):controller.cancel_pending(spec,old,[row])


def test_actual_replacement_journal_is_accepted_by_original_campaign(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    rows=controller.replacements(spec,old)['commands'];calls=[]
    def submit(command,**kw):
        calls.append(command);return SimpleNamespace(returncode=0,stdout=str(500+len(calls))+'\n',stderr='')
    monkeypatch.setattr(controller.subprocess,'run',submit)
    result=controller.submit(spec,rows,Path(old.spec['root'])/'submission/attempt_001',old=old)
    accepted=campaign.accepted_jobs(old.spec)
    assert len(accepted)==5 and result['M0HLT_s22_p01']=='501'
    assert all(r['execution_recovery']==spec['content_hash'] for r in accepted)
    assert '--dependency=afterok:501' in calls[1]
    assert all('{' not in arg for command in calls for arg in command)


def test_uncertain_submission_stays_blocked_without_duplicate_retry(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch);calls=[]
    monkeypatch.setattr(controller.subprocess,'run',lambda args,**kw:(calls.append(args) or SimpleNamespace(returncode=1,stdout='',stderr='uncertain')))
    rows=controller.replacements(spec,old)['commands'];folder=Path(old.spec['root'])/'submission/attempt_001'
    with pytest.raises(ValueError,match='Uncertain'):controller.submit(spec,rows,folder,old=old)
    assert len(calls)==1 and (folder/'M0HLT_s22_p01.intent.json').exists()
    with pytest.raises(ValueError,match='Ambiguous'):campaign.accepted_jobs(old.spec)


def test_native_source_probe_does_not_accept_changed_numeric_payloads():
    value=SimpleNamespace(features=np.ones((2,17),np.float32),vectors=np.ones((2,4),np.float32))
    left=([('a'*64,value)],[]);probe.exact(left,deepcopy(left))
    changed=deepcopy(left);changed[0][0][1].features[0,0]=2
    with pytest.raises(ValueError,match='numeric bytes'):probe.exact(left,changed)


def test_release_cannot_cancel_or_submit_without_successful_reader_probe(tmp_path,monkeypatch):
    spec,old,*_=fixture_old(tmp_path,monkeypatch)
    monkeypatch.setattr(runtime,'check',lambda *a:old)
    monkeypatch.setattr(controller,'bound',lambda *a:'111')
    monkeypatch.setattr(runtime,'parity',lambda *a:(_ for _ in ()).throw(FileNotFoundError('probe absent')))
    monkeypatch.setattr(controller,'cancel_pending',lambda *a:pytest.fail('Cancelled before parity'))
    monkeypatch.setattr(controller,'submit',lambda *a,**kw:pytest.fail('Submitted before parity'))
    with pytest.raises(FileNotFoundError,match='probe absent'):controller.release(spec)


def test_release_preserves_active_science_and_orders_probe_review_cancel_submit(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch);events=[]
    old.campaign.submission_lock=__import__('hlt_classification.luka_sixclass_tail_hydra.campaign',fromlist=['submission_lock']).submission_lock
    monkeypatch.setattr(runtime,'check',lambda *a:old)
    monkeypatch.setattr(controller,'bound',lambda *a:'111')
    status['222']=('COMPLETED','0:0')
    monkeypatch.setattr(runtime,'parity',lambda *a:(events.append('parity') or dict(job='222')))
    monkeypatch.setattr(controller,'dry_review',lambda rows:events.append('dry review'))
    def cancel(spec,old,rows):
        assert [r['job'] for r in rows]==['243624'];events.append('cancel pending report')
    monkeypatch.setattr(controller,'cancel_pending',cancel)
    def submit(command,**kw):
        events.append('submit');return SimpleNamespace(returncode=0,stdout=str(800+len(events))+'\n',stderr='')
    monkeypatch.setattr(controller.subprocess,'run',submit)
    jobs=controller.release(spec)
    assert events[:3]==['parity','dry review','cancel pending report']
    assert len(jobs)==5 and all(status[latest[name]['job']][0]=='RUNNING' for name in ('OFFLINE_s20_p01','M0HLT_s20_p02'))
    assert c.read(Path(spec['root'])/'released.json')['preserved']['M0HLT_s20_p02']==latest['M0HLT_s20_p02']['job']
    with pytest.raises(ValueError,match='Release already'):controller.release(spec)


def test_real_torchrun_parser_accepts_recovery_script_and_arguments(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_full_hydra import launch
    from hlt_classification.luka_d20_full_hydra import basket_reader,worker,resources,training,artifacts,kernel
    root=Path(__file__).resolve().parents[1]
    spec=dict(root=str(tmp_path),project=str(root),content_hash='b'*64)
    old=SimpleNamespace(spec=dict(project=str(root),root=str(tmp_path/'parent')),
        inputs=inputs,basket_reader=basket_reader,launch=launch)
    for obj,name in [(inputs,'decoded'),(basket_reader,'Reader'),(launch,'command')]:
        monkeypatch.setattr(obj,name,getattr(obj,name))
    monkeypatch.setattr(runtime,'_INSTALLED',None)
    monkeypatch.setattr(runtime,'check',lambda *a,**kw:old)
    runtime.install(spec)
    argv=launch.command(str(root),old.spec['root'],'M0HLT_s22_p01','/dev/shm/rlyang_d20full_123')
    parsed=launch.validate(argv)
    assert Path(parsed['training_script']).name=='recover_luka_d20_inputs.py'
    assert parsed['training_script_args'][:3]==['rank','--repair-spec',str(tmp_path/'repair_spec.json')]
    assert '--time=00:15:00' in launch.startup_command(str(root),old.spec['root'],'M0HLT_s22_p01','/dev/shm/rlyang_d20full_123')


def test_clean_repair_deployment_and_stale_source_detection(tmp_path):
    import sys
    project=tmp_path/'deploy';project.mkdir();root=Path(__file__).resolve().parents[1]
    for name in runtime.required_files():
        target=project/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((root/name).read_bytes().replace(b'\r\n',b'\n'))
    def git(*args):return subprocess.check_output(['git','-C',str(project),*args],text=True,stderr=subprocess.STDOUT).strip()
    git('init');git('add','--','.');git('-c','commit.gpgsign=false','-c','user.name=InputRecoveryFixture',
        '-c','user.email=fixture@example.invalid','commit','--no-verify','-m','Isolated repair fixture')
    commit=git('rev-parse','HEAD');git('update-ref','refs/remotes/origin/main',commit)
    code='''import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'src'))
from hlt_classification.luka_d20_input_recovery.runtime import source
assert source(sys.argv[1])['commit']==sys.argv[2]
p=Path(sys.argv[1])/'src/hlt_classification/luka_d20_input_recovery/reader.py'
p.write_text(p.read_text()+'\\n# drift\\n')
try:source(sys.argv[1])
except ValueError:print('PASS clean deployment and stale source rejection')
else:raise AssertionError('Stale source accepted')
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(project),commit],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS clean deployment' in result.stdout


def test_original_successful_qualification_is_required_before_reuse(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    controller.qualified(spec,old)
    status[spec['qualification_job']]=('FAILED','1:0')
    with pytest.raises(ValueError,match='did not finish'):controller.qualified(spec,old)
    status[spec['qualification_job']]=('COMPLETED','0:0');spec['qualification_hash']='d'*64
    with pytest.raises(ValueError,match='qualification or accepted'):controller.qualified(spec,old)


def test_bootstrap_journals_are_bound_to_exact_cpu_commands(tmp_path,monkeypatch):
    spec,old,*_=fixture_old(tmp_path,monkeypatch);calls=[]
    def submitted(command,**kw):
        calls.append(command);return SimpleNamespace(returncode=0,stdout=str(100+len(calls))+'\n',stderr='')
    monkeypatch.setattr(controller.subprocess,'run',submitted)
    rows=controller.bootstrap_commands(spec)
    assert all('--partition=compute' in row['command'] and not any('--gres=' in v for v in row['command']) for row in rows)
    controller.submit(spec,rows,Path(spec['root'])/'submission/bootstrap')
    assert c.bootstrap_receipt(spec,'probe')['job']=='101'
    assert c.bootstrap_receipt(spec,'release')['job']=='102'
    assert '--dependency=afterok:101' in calls[1]
    path=Path(spec['root'])/'submission/bootstrap/probe.submitted.json';value=c.read(path)
    value['command'][2]='--partition=gpus'
    path.unlink();c.publish(path,c.artifact('SUBMITTED',**{k:v for k,v in value.items()
        if k not in ('content_hash','contract','schema_version',*c.FLAGS)}))
    with pytest.raises(ValueError,match='provenance'):c.bootstrap_receipt(spec,'probe')


@pytest.mark.parametrize('damage',[None,'missing_view','test_role','missing_bad_file','wrong_job'])
def test_reader_probe_requires_complete_authorized_matrix_and_job_binding(tmp_path,monkeypatch,damage):
    spec,old,*_=fixture_old(tmp_path,monkeypatch)
    spans=[(path,0) for path in c.BAD_FILES]+[(c.BAD_FILE,1),('raw/signal/train.root',0),('raw/signal/validation.root',1)]
    records=[dict(path=path,sha256='a'*64,role=role,start=role,stop=role+1,
        coordinate=coordinate,targets=role==0 and coordinate=='D000',byte_equal=True)
        for path,role in spans
        for coordinate in ('D000','OFFLINE','U100')]
    if damage=='missing_view':records.pop()
    elif damage=='test_role':records[0]['role']=2
    elif damage=='missing_bad_file':
        for row in records:
            if row['path']==c.BAD_FILE:row['path']='raw/qcd/another.root'
    proof=c.artifact('READER_PARITY',parents=dict(repair=spec['content_hash'],qualification=spec['qualification_hash']),
        job='404' if damage=='wrong_job' else '303',records=records,cases=len(records),passed=True,models_updated=False,
        population_sha256=old.spec['population']['content_hash'],probe_policy=c.probe_policy())
    c.publish(Path(spec['root'])/'reader_parity.json',proof)
    monkeypatch.setattr(c,'bootstrap_receipt',lambda *a:dict(job='303'))
    if damage is None:assert runtime.parity(spec,old)==proof
    else:
        with pytest.raises(ValueError):runtime.parity(spec,old)


def probe_population(tmp_path,*,real_root=False):
    """Regression population: each ROOT file has only one authorized role."""
    p=dict(content_hash='e'*64);members=[]
    paths=[(path,0) for path in c.BAD_FILES]+[
        ('raw/qcd/validation.root',1),('raw/signal/train.root',0),('raw/signal/validation.root',1)]
    for index,(name,role) in enumerate(paths):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True)
        if real_root:write_root(path,[1]*6)
        else:path.write_bytes(('fixture '+name).encode())
        record=dict(path=name,sha256=c.digest(path),tree_key='tree',entries=6)
        codes=np.array([255,role,role,255,role,255],np.uint8);keep=codes!=255
        a=dict(hlt_jet_nparticles=np.full(6,2),jet_nparticles=np.full(6,3))
        members.append((index,record,a,codes,keep))
    old=SimpleNamespace(spec=dict(dataset=str(tmp_path),root=str(tmp_path/'parent'),population=p),
        population=SimpleNamespace(load=lambda *a:(p,(p,),{}),selections=lambda *a:iter(members)))
    return old,members


def test_role_split_files_select_independent_authorized_spans_without_crossing_roles(tmp_path):
    old,members=probe_population(tmp_path)
    samples=probe.samples(old)
    assert len(samples)==21
    assert set(c.BAD_FILES)<={arg[1]['path'] for arg in samples}
    assert {('qcd' if arg[1]['path'].startswith('raw/qcd/') else 'signal',arg[5]) for arg in samples}=={
        (family,role) for family in ('qcd','signal') for role in (0,1)}
    for arg in samples:
        codes=members[arg[2]][3];lo,hi,role=arg[3:6]
        assert 0<hi-lo<=4 and np.all(codes[lo:hi]==role) and np.all(arg[6])
        assert arg[8] is (role==0 and arg[7]=='D000')


@pytest.mark.parametrize('missing',['qcd_validation','signal_train','signal_validation','stalled_train','all_roles'])
def test_missing_global_coverage_fails_before_any_particle_source_hash(tmp_path,monkeypatch,missing):
    old,members=probe_population(tmp_path)
    positions=dict(qcd_validation=4,signal_train=5,signal_validation=6,stalled_train=0)
    for position in (range(len(members)) if missing=='all_roles' else (positions[missing],)):
        members[position][3][:]=255;members[position][4][:]=False
    monkeypatch.setattr(c,'digest',lambda *a:pytest.fail('Particle source touched without global role coverage'))
    with pytest.raises(ValueError,match='Probe'):probe.samples(old)


def test_full_numeric_reader_probe_publishes_v2_for_single_role_root_files(tmp_path,monkeypatch):
    old,members=probe_population(tmp_path,real_root=True)
    spec=dict(root=str(tmp_path/'repair'),content_hash='b'*64,qualification_hash='c'*64)
    original=original_reader.Reader
    original_reader.close_reader()
    monkeypatch.setattr(original_reader,'_d20_original_reader',original,raising=False)
    monkeypatch.setattr(original_reader,'Reader',reader.make_reader(original))
    monkeypatch.setattr(runtime,'install',lambda *a:old)
    def local_decoded(args,*,function=None,**kw):
        function=inputs.work_batch if function is None else function
        for batch in inputs.batches(args):yield from zip(batch,function(batch),strict=True)
    monkeypatch.setattr(decode,'decoded',local_decoded)
    monkeypatch.setattr(c,'bootstrap_receipt',lambda *a:dict(job='303'))
    try:
        proof=probe.run(spec,'303')
        assert proof['contract'].endswith('READER_PARITY/v2') and proof['cases']==21
        assert proof['population_sha256']==old.spec['population']['content_hash']
        assert runtime.parity(spec,old)==proof
    finally:original_reader.close_reader()


@pytest.mark.parametrize('kind',['SPEC','POLICY','PROBE_POLICY','READER_PARITY'])
def test_v1_probe_and_execution_records_are_not_interchangeable_with_v2(kind):
    record=c.artifact(kind)
    assert c.validate(record,kind)==record
    body={k:v for k,v in record.items() if k!='content_hash'}
    body['contract']=c.PREFIX+'_'+kind+'/v1';body['schema_version']=1
    import hashlib
    old=dict(body,content_hash=hashlib.sha256(c.canonical(body)).hexdigest())
    with pytest.raises(ValueError,match='schema'):c.validate(old,kind)


def test_all_five_failed_branches_requeue_72_segments_and_preserve_completed_epochs(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    failures=dict(zip(c.RECOVERY_TASKS,('243538','243542','243554','243576','243582')))
    for task,job in failures.items():latest[task]['job']=job
    closure=controller.descendants(science.tasks(),failures)
    for row in records:
        status[row['job']]=('FAILED','1:0') if row['task'] in failures else (
            ('CANCELLED','0:0') if row['task'] in closure-{'report'} else ('COMPLETED','0:0'))
    spec['requested_tasks']=failures
    preserved=Path(old.spec['root'])/'fits/U100_s20/epochs'
    preserved.mkdir(parents=True)
    for epoch in range(1,11):(preserved/f'{epoch:02d}.json').write_bytes(b'original committed epoch')
    before={p:p.read_bytes() for p in preserved.iterdir()}
    result=controller.replacements(spec,old)
    assert len(result['commands'])==73 and not result['cancel']
    assert {r['task'] for r in result['commands']}==closure
    assert len(closure-set(failures)-{'report'})==67
    assert len(result['preserved'])==23
    first=next(r for r in result['commands'] if r['task']=='U100_s20_p03')
    assert not any(arg.startswith('--dependency=') for arg in first['command'])
    assert first['satisfied_dependencies'][0]['job']==latest['U100_s20_p02']['job']
    student=next(r for r in result['commands'] if r['task']=='D20_s20_p01')
    assert '--dependency=afterok:{U100_s20_p04}' in student['command']
    report=result['commands'][-1]
    assert report['task']=='report' and '{OFFLINE_s21_p04}' in ' '.join(report['command'])
    assert before=={p:p.read_bytes() for p in preserved.iterdir()}
    commands=[]
    def submitted(command,**kw):
        commands.append(command)
        return SimpleNamespace(returncode=0,stdout=str(900000+len(commands))+'\n',stderr='')
    monkeypatch.setattr(controller.subprocess,'run',submitted)
    jobs=controller.submit(spec,result['commands'],Path(old.spec['root'])/'submission/attempt_001',old=old)
    assert len(campaign.accepted_jobs(old.spec))==len(jobs)==73
    row=next(command for command in commands if '--job-name=lukadfull_D20_s20_p01' in command)
    assert '--dependency=afterok:'+jobs['U100_s20_p04'] in row
    final=next(arg for arg in commands[-1] if arg.startswith('--dependency='))
    assert final.count('afterany:')==72
    assert len(report['satisfied_dependencies'])==20
    assert all('{' not in arg for command in commands for arg in command)
    assert before=={p:p.read_bytes() for p in preserved.iterdir()}


def test_completed_prerequisites_need_matching_receipts_and_successful_exit(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    task='M0HLT_s22_p01'
    # A first segment needs no teacher; a resumed U100 segment needs its prior segment.
    spec['requested_tasks']={'U100_s20_p03':latest['U100_s20_p03']['job']}
    status[latest['U100_s20_p03']['job']]=('FAILED','1:0')
    status[latest['U100_s20_p02']['job']]=('COMPLETED','0:0')
    plan=controller.replacements(spec,old)
    row=next(r for r in plan['commands'] if r['task']=='U100_s20_p03')
    assert not any(arg.startswith('--dependency=') for arg in row['command'])
    assert row['satisfied_dependencies'][0]['receipt']['job']==latest['U100_s20_p02']['job']
    old.worker.task_receipt=lambda *args:dict(job='foreign')
    with pytest.raises(ValueError,match='receipt job differs'):controller.replacements(spec,old)
    status[latest['U100_s20_p02']['job']]=('FAILED','1:0')
    with pytest.raises(ValueError,match='prerequisite failed'):controller.replacements(spec,old)


def rejection_fixture(tmp_path,monkeypatch):
    spec,old,records,latest,status=fixture_old(tmp_path,monkeypatch)
    old.campaign.accepted_jobs=campaign.accepted_jobs
    task='M0HLT_s20_p03';folder=Path(old.spec['root'])/'submission/attempt_003';folder.mkdir(parents=True)
    command=['sbatch','--parsable','--dependency=afterok:243537','/absolute/worker.sh']
    rows=[dict(task=task,command=command)]
    parents=dict(spec=old.spec['content_hash'])
    plan=science.artifact('PLAN',parents=parents,commands=rows,execution_recovery=spec['content_hash'])
    c.publish(folder/'plan.json',plan)
    fields=dict(parents=parents,task=task,plan=plan['content_hash'],command=command,
        execution_recovery=spec['content_hash'],execution_spec=c.ref(Path(spec['root'])/'repair_spec.json'))
    ip=folder/(task+'.intent.json');rp=folder/(task+'.response.json')
    c.publish(ip,science.artifact('SUBMISSION_INTENT',**fields))
    c.publish(rp,science.artifact('SUBMISSION_RESPONSE',**fields,returncode=1,stdout='',stderr=submission.REJECTION+'\n'))
    refs=dict(intent=c.ref(ip),response=c.ref(rp))
    return spec,old,status,refs,fields


def test_only_proven_rejected_intent_is_skipped_without_editing_old_journals(tmp_path,monkeypatch):
    spec,old,status,refs,fields=rejection_fixture(tmp_path,monkeypatch)
    original={path:path.read_bytes() for path in Path(old.spec['root']).rglob('*.json')}
    with pytest.raises(ValueError,match='Ambiguous'):campaign.accepted_jobs(old.spec)
    submission.install(old,[refs])
    assert old.campaign.accepted_jobs(old.spec)==[]
    assert {path:path.read_bytes() for path in original}==original
    # Another unknown intent must still stop default submission/recovery.
    ip=Path(old.spec['root'])/'submission/attempt_004/other.intent.json'
    c.publish(ip,science.artifact('SUBMISSION_INTENT',**fields))
    with pytest.raises(ValueError,match='Ambiguous'):old.campaign.accepted_jobs(old.spec)
    assert old.campaign.accepted_jobs(old.spec,unambiguous=False)==[]


@pytest.mark.parametrize('change',['job_id','other_error','accepted','checksum'])
def test_ambiguous_or_changed_scheduler_response_cannot_be_reconciled(tmp_path,monkeypatch,change):
    spec,old,status,refs,fields=rejection_fixture(tmp_path,monkeypatch)
    path=Path(refs['response']['path']);value=c.read(path)
    if change=='accepted':
        c.publish(path.with_name(path.name.replace('.response.json','.submitted.json')),
            science.artifact('SUBMITTED',job='999',**fields))
    else:
        if change=='job_id':value['stdout']='999\n'
        elif change=='other_error':value['stderr']='Connection lost; acceptance unknown'
        else:value['stderr']+=' changed'
        path.unlink();c.publish(path,with_content_hash({k:v for k,v in value.items() if k!='content_hash'}))
        if change!='checksum':refs['response']=c.ref(path)
    with pytest.raises(ValueError):submission.rejected(refs['intent'],refs['response'],old)


def test_previous_probe_bootstrap_queues_release_only_and_authenticates_command(tmp_path,monkeypatch):
    spec,old,*_=fixture_old(tmp_path,monkeypatch)
    spec['previous_repair']=dict(probe_job='303')
    calls=[]
    monkeypatch.setattr(controller.subprocess,'run',lambda args,**kw:(calls.append(args) or
        SimpleNamespace(returncode=0,stdout='808\n',stderr='')))
    rows=controller.bootstrap_commands(spec)
    assert [r['task'] for r in rows]==['release']
    assert not any(arg.startswith('--dependency=') for arg in rows[0]['command'])
    controller.submit(spec,rows,Path(spec['root'])/'submission/bootstrap')
    assert c.bootstrap_receipt(spec,'release')['job']=='808'


def test_prior_probe_reuse_keeps_original_proof_bytes_and_owner_parents(tmp_path,monkeypatch):
    spec,old,*_=fixture_old(tmp_path,monkeypatch)
    previous={**spec,'parent_spec':dict(path='original-spec'),'requested_tasks':spec['requested_tasks']}
    previous.pop('content_hash')
    previous.update(contract=c.PREFIX+'_SPEC/v2',schema_version=2,parents={},**c.FLAGS)
    previous=with_content_hash(previous)
    pp=Path(spec['root'])/'old_spec.json';c.publish(pp,previous)
    proof_path=Path(previous['root'])/'reader_parity.json'
    spans=[(p,0) for p in c.BAD_FILES]+[(c.BAD_FILE,1),('raw/signal/a',0),('raw/signal/b',1)]
    records=[dict(path=p,sha256='a'*64,role=role,start=0,stop=1,coordinate=v,
        targets=role==0 and v=='D000',byte_equal=True) for p,role in spans for v in ('D000','OFFLINE','U100')]
    proof=c.artifact('READER_PARITY',parents=dict(repair=previous['content_hash'],qualification=spec['qualification_hash']),
        passed=True,cases=len(records),records=records,models_updated=False,job='303',
        population_sha256=old.spec['population']['content_hash'],probe_policy=c.probe_policy())
    c.publish(proof_path,proof);before=proof_path.read_bytes()
    claim=Path(spec['root'])/'old_release.intent.json';c.publish(claim,c.artifact('RELEASE_INTENT'))
    spec['parent_spec']=previous['parent_spec']
    spec['previous_repair']=dict(spec=c.ref(pp),reader_parity=c.ref(proof_path),probe_job='303',release_intent=c.ref(claim))
    monkeypatch.setattr(c,'bootstrap_receipt',lambda *args:dict(job='303'))
    assert runtime.parity(spec,old)==proof
    assert proof_path.read_bytes()==before and proof['parents']['repair']==previous['content_hash']
    spec['requested_tasks']={}
    with pytest.raises(ValueError,match='scientific binding'):runtime.parity(spec,old)


def previous_fixture(tmp_path,monkeypatch):
    _,old,*_=fixture_old(tmp_path,monkeypatch)
    monkeypatch.setattr(c,'BASE',tmp_path)
    root=tmp_path/'runs/old_repair';project=tmp_path/'old_adapter';project.mkdir()
    owned=Path(submission.__file__).parent;files={}
    for name in ('reader.py','decode.py','probe.py','donors.json'):
        relative='src/hlt_classification/luka_d20_input_recovery/'+name
        path=project/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((owned/name).read_bytes());files[relative]=c.digest(path)
    original_path=Path(old.spec['root'])/'campaign_spec.json';c.publish(original_path,old.spec)
    policy=c.policy()
    policy={k:v for k,v in policy.items() if k not in ('content_hash','dependencies','rejected_submission','prior_probe','future_readouts')}
    policy.update(contract=c.PREFIX+'_POLICY/v2',schema_version=2);policy=with_content_hash(policy)
    prior=c.artifact('SPEC',root=str(root),project=str(project),source=dict(commit='f'*40,files=files),
        policy=policy,parent_spec=c.ref(original_path),requested_tasks={'M0HLT_s20_p03':'243538'})
    prior={k:v for k,v in prior.items() if k!='content_hash'}
    prior.update(contract=c.PREFIX+'_SPEC/v2',schema_version=2);prior=with_content_hash(prior)
    path=root/'repair_spec.json';c.publish(path,prior)
    command=['sbatch','--parsable','--dependency=afterok:243537','/absolute/worker.sh']
    rows=[dict(task='M0HLT_s20_p03',command=command)]
    folder=Path(old.spec['root'])/'submission/attempt_003';parents=dict(spec=old.spec['content_hash'])
    plan=science.artifact('PLAN',parents=parents,commands=rows,execution_recovery=prior['content_hash'])
    c.publish(folder/'plan.json',plan)
    fields=dict(parents=parents,task=rows[0]['task'],command=command,plan=plan['content_hash'],
        execution_recovery=prior['content_hash'],execution_spec=c.ref(path))
    c.publish(folder/'M0HLT_s20_p03.intent.json',science.artifact('SUBMISSION_INTENT',**fields))
    c.publish(folder/'M0HLT_s20_p03.response.json',science.artifact('SUBMISSION_RESPONSE',**fields,
        returncode=1,stdout='',stderr=submission.REJECTION+'\n'))
    c.publish(root/'release.intent.json',c.artifact('RELEASE_INTENT',parents=dict(repair=prior['content_hash']),
        plan=dict(commands=rows)))
    c.publish(root/'reader_parity.json',c.artifact('READER_PARITY',job='303'))
    monkeypatch.setattr(subprocess,'check_output',
        lambda args,**kw:'f'*40 if 'rev-parse' in args else b'')
    monkeypatch.setattr(c,'bootstrap_receipt',lambda spec,phase:dict(job='303' if phase=='probe' else '304'))
    status={'303':('COMPLETED','0:0'),'304':('FAILED','1:0')}
    return old,path,status


def test_previous_repair_reconciliation_authenticates_source_proof_and_rejection(tmp_path,monkeypatch):
    old,path,status=previous_fixture(tmp_path,monkeypatch)
    before={p:p.read_bytes() for p in tmp_path.rglob('*.json')}
    previous=submission.previous(old,path,lambda jobs:status,lambda *args:dict(job='303'))
    assert previous['probe_job']=='303' and previous['release_job']=='304'
    assert len(previous['rejected_submissions'])==1
    old.campaign.accepted_jobs=campaign.accepted_jobs
    submission.install(old,previous['rejected_submissions'])
    assert old.campaign.accepted_jobs(old.spec)==[]
    assert {p:p.read_bytes() for p in before}==before
    with pytest.raises(ValueError,match='schema'):c.validate(c.read(path),'SPEC')
    status['304']=('RUNNING','0:0')
    with pytest.raises(ValueError,match='accounting differs'):
        submission.previous(old,path,lambda jobs:status,lambda *args:dict(job='303'))


def test_changed_numerical_reader_cannot_reuse_old_probe(tmp_path,monkeypatch):
    old,path,status=previous_fixture(tmp_path,monkeypatch)
    native=c.digest;owned=Path(submission.__file__).parent/'reader.py'
    monkeypatch.setattr(c,'digest',lambda p:'0'*64 if Path(p)==owned else native(p))
    with pytest.raises(ValueError,match='numerical source changed'):
        submission.previous(old,path,lambda jobs:status,lambda *args:dict(job='303'))
