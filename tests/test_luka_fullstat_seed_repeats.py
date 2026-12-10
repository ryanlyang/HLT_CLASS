"""Frozen-recipe, sealed I/O, resumed updates and serial submission regressions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import subprocess
import numpy as np
import pytest
import torch
import uproot
from test_luka_fullstat import fullstat, durable
from test_luka_attention import cache as tiny_cache
from test_luka_embedding_aux import tiny
from test_luka_fullstat_six_teacher import fit_fixture, subbank, probabilities
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.data.cache_contracts import write_immutable_json, with_content_hash
from hlt_classification.context_fusion.worker import save_state
from hlt_classification.luka_fullstat import data, cache as original_cache
from hlt_classification.luka_fullstat_seed_repeats import (
    contracts as c, model, training, banks, cache, registration, submission, reporting, worker, startup)


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def spec_fixture(tmp_path):
    parents = {}
    for kind, module in (('six',c.six),('multi3',c.multi)):
        parents[kind] = module.artifact('SPEC', recipe=module.recipe(),
            nodes={module.TASK:dict(initialization_seed=33,sampler_seed=44,coordinate='D000',context_coordinate=None)})
    return c.artifact('SPEC', parents={k:v['content_hash'] for k,v in parents.items()}, parents_data=parents,
        counts=c.COUNTS, recipe=c.recipe(), nodes={t:c.node(parents[v['kind']],**v) for t,v in c.FITS.items()},
        root=str(tmp_path/'results'),work_root=str(tmp_path/'work'), prepared_hash='f'*64,
        source=dict(project='/project'),runtime='/runtime')


def test_registered_recipes_seeds_and_native_initialization(tmp_path):
    s = spec_fixture(tmp_path); c.check_spec(s)
    assert c.recipe()['methods']['six'] == c.six.recipe()
    assert c.recipe()['methods']['multi3'] == c.multi.recipe()
    assert len(c.FITS) == 4 and c.recipe()['teacher_fits'] == c.recipe()['preflight_jobs'] == 0
    assert set(c.seed_streams(1101).values()).isdisjoint(c.seed_streams(1102).values())
    a, b = model.new_model('six',1101), model.new_model('multi3',1101)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items() if k.startswith('mod.'))
    assert all(torch.equal(v,b.matching.state_dict()[k]) for k,v in a.matching.state_dict().items())
    other = model.new_model('six',1102)
    for group in ('mod','predictors','logit_heads','matching','subclass'):
        assert any(not torch.equal(v,getattr(other,group).state_dict()[k]) for k,v in getattr(a,group).state_dict().items())
    again = model.new_model('six',1101)
    assert all(torch.equal(v,again.state_dict()[k]) for k,v in a.state_dict().items())
    changed = deepcopy(s); changed['recipe']['epochs'] = 30
    with pytest.raises(ValueError): c.check_spec(with_content_hash(changed))
    with pytest.raises(ValueError): c.seed_streams(1103)


@pytest.mark.parametrize('kind',['six','multi3'])
def test_loss_and_gradient_arithmetic_exactly_matches_donor(monkeypatch,kind):
    tiny(monkeypatch)
    tr = tiny_cache(coordinate='D000',rows=22); ids = np.arange(3)
    net = model.new_model(kind,1101)
    names = c.six.TEACHERS if kind == 'six' else c.multi.TEACHERS
    targets = {n:SimpleNamespace(targets=np.random.default_rng(i).normal(size=(22,128)).astype(np.float32),
               probabilities=probabilities(22,i)) for i,n in enumerate(names)}
    keys = torch.nn.functional.normalize(torch.randn(3,1025,128),dim=-1)
    sampler = SimpleNamespace(candidate_keys=lambda _:keys,subclass_bank=subbank(tr))
    candidates = np.column_stack((ids,np.tile(np.arange(1024),(3,1))))
    for update in (1,3,20):
        net.train(); net.zero_grad(set_to_none=True); rng = torch.get_rng_state()
        total, parts = model.objective(kind,net,tr.batch(ids),ids,targets,sampler,candidates,update,1,'cpu')
        total.backward(); grad = {k:p.grad.clone() for k,p in net.named_parameters() if p.grad is not None}
        net.clear(); net.zero_grad(set_to_none=True); torch.set_rng_state(rng)
        if kind == 'six':
            expected, p = model.six.objective(net,tr.batch(ids),ids,targets,sampler,candidates,c.six.coefficient(update,1),
                'cpu',subclass_weight=c.six.subclass_coefficient(update,1),ramp=c.six.auxiliary_ramp(update,1))
        else:
            expected, p = model.multi.objective(net,tr.batch(ids),ids,targets,sampler,candidates,c.multi.coefficient(update,1),'cpu')
        expected.backward()
        assert torch.equal(total,expected) and parts.keys() == p.keys()
        for k,parameter in net.named_parameters():
            if k in grad: assert torch.equal(parameter.grad,grad[k])


def test_rebuilt_hlt_matches_original_and_never_reads_offline_or_test(fullstat,durable,tmp_path,monkeypatch):
    raw, froot, f = fullstat; output, authenticated = durable
    foundation, members = data.load(froot)
    s = dict(work_root=str(tmp_path/'scratch'), raw_container=str(raw), counts=f['counts'],
             content_hash='c'*64,prepared_hash=authenticated[0]['content_hash'])
    old = uproot.behaviors.TBranch.HasBranches.arrays
    def guarded(tree, expressions, *args, **kwargs):
        assert all(x.startswith('hlt_') for x in expressions)
        path = Path(tree.file.file_path)
        fi = next(i for i,r in enumerate(f['files']) if path == data.source_path(raw/'raw',r['path'])[0])
        lo,hi = kwargs['entry_start'],kwargs['entry_stop']
        assert not np.isin(members[fi]['roles'][lo:hi],(2,3)).any()
        return old(tree,expressions,*args,**kwargs)
    monkeypatch.setattr(uproot.behaviors.TBranch.HasBranches,'arrays',guarded)
    cache.prepare(s,foundation,members,workers=1)
    tr,val,m = cache.load(s,foundation,members)
    for value in (tr,val):
        original = original_cache.load(output,authenticated,role=value.role,coordinate='D000',max_ram_bytes=2**30)
        assert value.foundation_sha256 == original.foundation_sha256
        for start in range(0,len(value),31):
            ids = np.arange(start,min(start+31,len(value)))
            for key,a in value.batch(ids).items():
                np.testing.assert_array_equal(a,original.batch(ids)[key])
    assert cache.prepare(s,foundation,members,workers=1) == m
    chunkpath = Path(m['chunks'][0]['path']); chunk = c.read(chunkpath)
    payload = Path(s['work_root'])/'hlt_cache'/chunk['blocks'][0]['payload']['path']
    payload.write_bytes(b'corrupt')
    with pytest.raises(ValueError): cache.load(s,foundation,members)


def test_archive_fallback_only_when_original_absent_and_hash_matches(tmp_path):
    ckpt = tmp_path/'checkpoints'; archive = tmp_path/'archive'
    old = ckpt/'run/targets.npz'; old.parent.mkdir(parents=True); old.write_bytes(b'original')
    ref = file_ref(old); saved = archive/'run/targets.npz'; saved.parent.mkdir(parents=True); saved.write_bytes(old.read_bytes())
    old.unlink()
    found = banks.locate(ref,old.parent,ckpt,archive)
    assert found['path'] == str(saved)
    destination = tmp_path/'staged/targets.npz'
    banks.copy_verified(found,destination); banks.copy_verified(found,destination)
    assert destination.read_bytes() == b'original'
    old.write_bytes(b'corrupted')
    with pytest.raises(ValueError): banks.locate(ref,old.parent,ckpt,archive)
    old.unlink(); saved.write_bytes(b'corrupted')
    with pytest.raises(ValueError): banks.locate(ref,old.parent,ckpt,archive)


@pytest.mark.parametrize('kind',['six','multi3'])
def test_real_twenty_epoch_restart_is_identical_and_complete_fit_does_not_train(tmp_path,monkeypatch,kind):
    tr,val,targets,sampler = fit_fixture(monkeypatch,'cpu')
    monkeypatch.setattr(training,'Lookahead',training.old_six.Lookahead)
    if kind == 'multi3':
        targets['U100'] = targets['OFFLINE']
        targets = {n:targets[n] for n in c.multi.TEACHERS}
    s = spec_fixture(tmp_path)
    s['counts'] = dict(c.COUNTS,train=len(tr),validation=len(val))
    s['prepared_hash'] = tr.foundation_sha256
    task = kind+'_1101'
    captured = []
    def save(epoch,row,state):
        d = Path(s['work_root'])/'states'/task/f'{epoch:02d}';d.mkdir(parents=True)
        save_state(d/'state.pt',state)
        rec = c.artifact('EPOCH',parents=training.parents(s,task),job_id='123',row=row,state=file_ref(d/'state.pt'))
        write_immutable_json(d/'receipt.json',rec)
        captured.append((deepcopy(row),deepcopy(state)))
    net, report = training.train(s,task,tr,val,targets,sampler,'cpu',save)
    # Replay the first seven completed states into a fresh execution directory.
    s['work_root'] = str(tmp_path/'resume')
    for epoch,(row,state) in enumerate(captured[:7],1):
        save(epoch,row,state)
    net2, report2 = training.train(s,task,tr,val,targets,sampler,'cpu',save)
    assert report['validation'] == report2['validation']
    assert report['selected_pass'] == report2['selected_pass']
    assert all(torch.equal(v,net2.state_dict()[k]) for k,v in net.state_dict().items())
    assert all(a['losses'] == b['losses'] and a['validation'] == b['validation'] for a,b in
               zip(report['validation_history'],report2['validation_history']))
    monkeypatch.setattr(model,'objective',lambda *a:pytest.fail('Completed fit optimized'))
    _, done = training.train(s,task,tr,val,targets,sampler,'cpu',lambda *a:pytest.fail('New epoch'))
    assert done == report2


def test_serial_dry_review_exact_submission_and_pending_retry_guard(tmp_path,monkeypatch):
    s = spec_fixture(tmp_path); Path(s['root']).mkdir()
    monkeypatch.setattr(c,'load',lambda root:s)
    monkeypatch.setattr(registration,'check_inputs',lambda *a:None)
    monkeypatch.setenv('USER','rlyang')
    calls=[]; counter=100
    def run(cmd,**kw):
        nonlocal counter
        calls.append(cmd)
        if cmd[0]=='scontrol': return SimpleNamespace(stdout='ClusterName = slurmctld\n')
        if cmd[0]=='sacct':
            job=cmd[cmd.index('-j')+1]
            return SimpleNamespace(stdout=f'{job}|lukafsseed_prepare|rlyang|PENDING|0:0\n')
        if '--test-only' in cmd: return SimpleNamespace(stdout='dry review',stderr='',returncode=0)
        counter+=1; return SimpleNamespace(stdout=str(counter)+'\n',stderr='',returncode=0)
    monkeypatch.setattr(submission.subprocess,'run',run)
    ledger = submission.submit(s['root'],authorization=c.AUTHORIZE)
    jobs = list(ledger['jobs'].values()); assert len(jobs)==5
    live=[x for x in calls if x[0]=='sbatch' and '--test-only' not in x]
    assert all('--dependency=afterok:'+jobs[i-1] in live[i] for i in range(1,5))
    assert not any(x.startswith('--dependency=') for x in live[0])
    assert '--partition=batch' in live[0] and all('--gres=gpu:l40s:1' in x for x in live[1:])
    assert len([x for x in calls if '--test-only' in x]) == 5
    with pytest.raises(ValueError,match='terminal'): submission.submit(s['root'],authorization=c.AUTHORIZE,resume=True)
    assert len([x for x in calls if x[0]=='sbatch' and '--test-only' not in x])==5


def test_equal_log_probability_ensemble_matches_raw_logits_and_zeros_unresolved():
    rng=np.random.default_rng(1);a,b=rng.normal(size=(80,11)),rng.normal(size=(80,11))
    def softmax(x):
        x=np.exp(x-x.max(1,keepdims=True));return x/x.sum(1,keepdims=True)
    np.testing.assert_allclose(reporting.ensemble(softmax(a),softmax(b)),softmax((a+b)/2),rtol=1e-14,atol=1e-14)
    bad=softmax(a);bad[0,0]=0
    assert reporting.ensemble(bad,softmax(b)) is None


@pytest.mark.parametrize('kind',['six','multi3'])
def test_production_worker_publishes_selected_native_and_detects_tampering(tmp_path,monkeypatch,kind):
    from hlt_classification.data.cache_contracts import atomic_publish_bytes,deterministic_npz_bytes
    tr,val,targets,sampler = fit_fixture(monkeypatch,'cpu')
    monkeypatch.setattr(training,'Lookahead',training.old_six.Lookahead)
    if kind == 'multi3':
        targets['U100']=targets['OFFLINE']; targets={n:targets[n] for n in c.multi.TEACHERS}
    s=spec_fixture(tmp_path); Path(s['root']).mkdir()
    s.update(counts=dict(c.COUNTS,train=len(tr),validation=len(val)),prepared_hash=tr.foundation_sha256)
    p=tmp_path/'reference.npz'
    atomic_publish_bytes(p,deterministic_npz_bytes(dict(identities=val.identities,labels=val.labels)))
    s['references']={'M0HLT':{'refs':{'predictions':file_ref(p)}}}
    task=kind+'_1101'
    monkeypatch.setattr(submission,'execution',lambda *a:'123')
    monkeypatch.setattr(submission,'accepted',lambda *a:[])
    monkeypatch.setattr(registration,'check_inputs',lambda *a,**k:(None,None))
    monkeypatch.setattr(cache,'load',lambda *a:(tr,val,{}))
    monkeypatch.setattr(banks,'load',lambda *a,**k:(targets,sampler))
    monkeypatch.setattr(worker,'storage',lambda *a:None)
    complete=worker.completed
    monkeypatch.setattr(worker,'completed',lambda spec,task:None if task=='prepare' else complete(spec,task))
    class CPU:
        def __init__(self,*a): pass
        def __enter__(self):return self
        def __exit__(self,*a): pass
        def memory(self):return 0
    monkeypatch.setattr(worker,'CPUWorkers',CPU)
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1,gpu_peak_bytes=0))
    monkeypatch.setattr(startup,'run',lambda spec,task,*a:c.artifact('STARTUP',parents=training.parents(spec,task)))
    receipt=worker.run(s,task,device='cpu')
    assert receipt['task_id']==task and len(training.records(s,task))==20
    report,a=worker.validate_fit(s,task)
    assert report['passes']==20 and len(a['probabilities'])==len(val)
    p=Path(s['root'])/task/'selected.pt';p.write_bytes(b'corrupt')
    with pytest.raises(ValueError):worker.completed(s,task)


def test_real_installed_weaver_parity_for_rebuilt_endpoint():
    from hlt_classification.jetclass2_delphes.acceptance import installed_parity
    # The authoritative installed model and production wrapper, not a mock.
    installed_parity(tiny_cache(coordinate='D000',rows=22),device='cpu')


def test_ambiguous_submission_is_never_automatically_retried(tmp_path,monkeypatch):
    s=spec_fixture(tmp_path);Path(s['root']).mkdir()
    monkeypatch.setattr(c,'load',lambda _:s)
    monkeypatch.setattr(registration,'check_inputs',lambda *a:None)
    live=[]
    def run(cmd,**kwargs):
        if cmd[0]=='scontrol':return SimpleNamespace(stdout='ClusterName = slurmctld\n')
        if '--test-only' in cmd:return SimpleNamespace(stdout='',stderr='',returncode=0)
        live.append(cmd);return SimpleNamespace(stdout='',stderr='connection lost',returncode=1)
    monkeypatch.setattr(submission.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='ambiguous'):submission.submit(s['root'],authorization=c.AUTHORIZE)
    assert len(live)==1 and list((Path(s['root'])/'submissions').rglob('*_intent.json'))
    with pytest.raises(ValueError,match='Ambiguous'):submission.submit(s['root'],authorization=c.AUTHORIZE,resume=True)
    assert len(live)==1


@pytest.mark.parametrize('kind',['SPEC','RECOVERY_SPEC'])
def test_historical_multiview_owner_versions_are_explicit_and_checked(tmp_path,kind):
    import json
    from hlt_classification.luka_fullstat_multiview import contracts as original
    value=original.artifact(kind,root=str(tmp_path),fixture='owner')
    path=tmp_path/'campaign_spec.json';write_immutable_json(path,value)
    assert c.read_multiview_owner(path)==value
    if kind=='SPEC':
        # The exact prior failure: generic repeat JSON defaults to schema 1.
        with pytest.raises(ValueError,match='schema version'):c.read(path)
    broken=dict(value,fixture='modified')
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError,match='content hash'):c.read_multiview_owner(path)
    for schema in (0,3,1 if kind=='SPEC' else 2):
        path.write_text(json.dumps(with_content_hash(dict(value,schema_version=schema))))
        with pytest.raises(ValueError,match='schema version'):c.read_multiview_owner(path)
    path.write_text(json.dumps(with_content_hash(dict(value,contract='UNKNOWN_SPEC/v2',schema_version=2))))
    with pytest.raises(ValueError,match='Unsupported'):c.read_multiview_owner(path)
    path.write_text(json.dumps(with_content_hash(dict(value,final_test_accessed=True))))
    with pytest.raises(PermissionError):c.read_multiview_owner(path)
    path.write_text(json.dumps(with_content_hash(dict(value,root=str(tmp_path/'elsewhere')))))
    with pytest.raises(ValueError,match='root differs'):c.read_multiview_owner(path)


def test_mixed_v2_v1_owners_survive_inventory_staging_and_training_bank_load(tmp_path,monkeypatch):
    from hlt_classification.data.cache_contracts import deterministic_npz_bytes,atomic_publish_bytes
    from hlt_classification.luka_fullstat_multiview import targets as mv
    from hlt_classification.luka_fullstat_six_teacher import kd_banks as kd, targets as subclass, sampling
    from hlt_classification.luka_fullstat_embedding_sweep import banks as offline
    from hlt_classification.luka_fullstat_u100_embedding import banks as u100
    from hlt_classification.luka_embedding_aux.targets import standardize
    tr=tiny_cache(coordinate='D000',rows=22)
    values,mean,scale=standardize(np.random.default_rng(9).normal(size=(len(tr),128)).astype(np.float32))
    contents=deterministic_npz_bytes(dict(identities=tr.identities,labels=tr.labels,targets=values,mean=mean,scale=scale))
    checkpoints=tmp_path/'checkpoints';entries={};owners={};refs={}
    for name in c.TEACHERS:
        d=checkpoints/name;d.mkdir(parents=True)
        (d/'selected.pt').write_bytes(b'fixture teacher '+name.encode())
        write_immutable_json(d/'training_report.json',c.artifact('FIXTURE_REPORT'))
        refs[name]={k:file_ref(d/f) for k,f in [('checkpoint','selected.pt'),('report','training_report.json')]}
        owner=None
        if name in ('CONCAT','FUSION'):
            owners[name]=mv.artifact('SPEC' if name=='CONCAT' else 'RECOVERY_SPEC',root=str(d),
                anchor=dict(evidence=dict(prepared=tr.foundation_sha256)))
            write_immutable_json(d/'campaign_spec.json',owners[name]);owner=file_ref(d/'campaign_spec.json')
        b=d/'bank';b.mkdir();atomic_publish_bytes(b/'targets.npz',contents)
        if owner:
            m=mv.artifact('BANK',parents=mv.parents(owners[name],name,refs[name]),teacher=name,role='train',
                rows=len(tr),width=128,checkpoint=refs[name]['checkpoint'],report=refs[name]['report'],
                payload=file_ref(b/'targets.npz',root=b),export_batch=128,precision='FP32_no_autocast',
                normalization=mv.recipe()['normalization'])
        else:
            m=c.artifact('FIXTURE_BANK',payload=file_ref(b/'targets.npz',root=b))
        write_immutable_json(b/'manifest.json',m)
        entries[name]=dict(manifest=file_ref(b/'manifest.json'),manifest_hash=m['content_hash'],refs=refs[name],owner=owner)
    sixroot=checkpoints/'six'
    kdrefs={}
    for name in c.six.TEACHERS:
        d=sixroot/'logit_targets'/name;d.mkdir(parents=True)
        (d/'probabilities.npz').write_bytes(b'unrelated KD fixture')
        write_immutable_json(d/'manifest.json',c.artifact('FIXTURE_KD',payload=file_ref(d/'probabilities.npz',root=d)))
        kdrefs[name]=file_ref(d/'manifest.json')
    d=sixroot/'subclasses';d.mkdir()
    for name in ('targets.npz','prototypes.npz'):(d/name).write_bytes(b'unrelated subclass fixture')
    write_immutable_json(d/'manifest.json',c.artifact('FIXTURE_SUBCLASS',targets=file_ref(d/'targets.npz',root=d),
        prototypes=file_ref(d/'prototypes.npz',root=d)))
    six=dict(root=str(sixroot),reuse=dict(banks={n:entries[n] for n in c.six.PRIMARY},
        ladder=dict(refs=refs,banks={n:dict(embedding=entries[n]['manifest'],kd=kdrefs[n])
                                   for n in ('OFFLINE','UE100','DE066','DE033')})))
    multi=dict(reuse=dict(banks={n:entries[n] for n in ('OFFLINE','U100','CONCAT','FUSION')}))
    # This regression keeps multiview contracts, hashes, staging and Bank real.
    # Unrelated KD/subclass lineage and other bank families have separate suites.
    monkeypatch.setattr(kd,'manifest',lambda s,n,**k:c.read(kdrefs[n]['path']))
    monkeypatch.setattr(subclass,'check_reuse',lambda *a:None)
    monkeypatch.setattr(subclass,'check_manifest',lambda *a:None)
    inventory=banks.inventory(six,multi,checkpoints=checkpoints,archive=tmp_path/'archive')
    assert len(inventory)==14
    s=dict(work_root=str(tmp_path/'scratch'),banks=inventory)
    banks.stage(s)
    def unrelated_bank(*args,**kwargs):
        return SimpleNamespace(targets=values,identities=tr.identities,labels=tr.labels)
    monkeypatch.setattr(offline,'Bank',unrelated_bank);monkeypatch.setattr(u100,'Bank',unrelated_bank)
    monkeypatch.setattr(sampling,'Sampler',lambda *a,**k:SimpleNamespace())
    loaded,_=banks.load(s,tr,kind='multi3',seed=1101,device='cpu')
    for name in ('CONCAT','FUSION'):
        np.testing.assert_array_equal(loaded[name].targets,values)
        assert loaded[name].manifest['parents']['spec']==owners[name]['content_hash']
        assert loaded[name].manifest['schema_version']==1
    # Updating a file checksum cannot redirect a bank to another owner identity.
    changed=with_content_hash(dict(owners['CONCAT'],unrelated_change=True))
    path=Path(entries['CONCAT']['owner']['path'])
    path.write_text(__import__('json').dumps(changed));entries['CONCAT']['owner']=file_ref(path)
    with pytest.raises(ValueError,match='Artifact parents differ'):
        banks.inventory(six,multi,checkpoints=checkpoints,archive=tmp_path/'archive')


def test_detached_launcher_creates_log_before_background_redirection(tmp_path,monkeypatch):
    import os
    bash=Path('C:/Program Files/Git/bin/bash.exe')
    if not bash.exists():
        import shutil
        found=shutil.which('bash')
        if not found:pytest.skip('Bash unavailable')
        bash=Path(found)
    def posix(path):
        if os.name!='nt':return str(path)
        return subprocess.run([str(bash),'-c','cygpath -u "$1"','bash',str(path)],
            text=True,capture_output=True,check=True).stdout.strip()
    project=tmp_path/'project';(project/'scripts').mkdir(parents=True)
    text=Path('scripts/launch_luka_fullstat_seed_repeats.sh').read_text().replace('\r\n','\n')
    assert text.index(': > "${ROOT}.launch/launcher.log"')<text.index('nohup bash')<text.index('tail -n')
    script=project/'scripts/launch.sh';script.write_bytes(text.encode())
    raw,archive,runtime=[tmp_path/n for n in ('raw','archive','runtime')]
    (raw/'raw').mkdir(parents=True);archive.mkdir();(runtime/'bin').mkdir(parents=True)
    py=runtime/'bin/python';py.write_bytes(b'#!/bin/sh\nexit 99\n');py.chmod(0o755)
    stub=tmp_path/'stub.sh'
    stub.write_bytes(('git() { if [[ "$3" == rev-parse ]]; then printf "%s\\n" "'+('a'*40)+'"; fi; return 0; }\n'
        'nohup() { return 0; }\n'
        'tail() { [[ -f "${@: -1}" ]] || return 99; printf "LOG_PRESENT\\n"; }\n').encode())
    root=tmp_path/'result';work=tmp_path/'work'
    env=dict(os.environ,BASH_ENV=posix(stub))
    args=[str(bash),posix(script),'a'*40,*[posix(p) for p in (root,work,raw,archive,runtime)],
          '4','300','--authorize',c.AUTHORIZE]
    run=subprocess.run(args,env=env,text=True,capture_output=True,timeout=20)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'DETACHED' in run.stdout and 'LOG_PRESENT' in run.stdout
    assert (Path(str(root)+'.launch')/'launcher.log').is_file()
    second=subprocess.run(args,env=env,text=True,capture_output=True,timeout=20)
    assert second.returncode!=0  # Existing launch is preserved, never truncated.
