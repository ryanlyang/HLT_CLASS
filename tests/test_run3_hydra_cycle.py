"""Run the whole dependency graph on tiny paired inputs via the production fit functions."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hlt_classification.run3_hydra import (
    artifacts, contracts as c, graphs, native, parallel, population, registry, sets, students,
    targets, views, training, restart,
)

CPU = (torch.device('cpu'),)*4


def fixture(n=4):
    a = {}
    for prefix, length, fields in [('scoutpfcand',4,views.C+views.N),('cpfcandlt',3,views.F+('pt_nopuppi',)),
                                   ('npfcand',1,views.N),('sv',2,views.V)]:
        for name in fields+views.P4:
            k = name.removesuffix('_nopuppi') if prefix=='scoutpfcand' else name
            a[prefix+'_'+k] = [np.zeros(length,np.float32) for _ in range(n)]
        for i in range(n):
            a[prefix+'_px'][i][:] = 1+np.arange(length)+.01*i
            a[prefix+'_py'][i][:] = np.arange(length)*.12
            a[prefix+'_energy'][i][:] = 2+np.arange(length)+.01*i
    for j in range(n):
        for field in ('cpfcandlt','scoutpfcand'):
            a[field+'_charge'][j][:3] = [1,-1,1]
            a[field+'_isChargedHad'][j][:3] = 1
        a['scoutpfcand_isGamma'][j][-1] = 1
        a['npfcand_isGamma'][j][0] = 1
        a['cpfcandlt_pt_nopuppi'][j][:] = [2,2,5]
        a['cpfcandlt_isLostTrack'][j][:] = [1,0,1]
        a['cpfcandlt_btagSip3dSig'][j][:] = [j,10,-14]
        a['sv_d3dsig'][j][:] = [7+j,24]
        a['sv_normchi2'][j][0] = -42.
    return dict(a,n_cpfcands=np.full(n,2),n_lts=np.ones(n,int),n_npfcands=np.ones(n,int),
                n_scoutpfcands=np.full(n,4),n_sv=np.full(n,2))


def index(role,n):
    y = np.arange(n,dtype=np.int64)%6
    return population.Index(role,np.array([f'{role}{j}' for j in range(n)],'S64'),y)


def test_replayed_prediction_diagnostics():
    val = index('validation',12)
    z = np.zeros((12,6),np.float32)
    payload = dict(logits=z,identities=val.ids,labels=val.labels)
    assert artifacts.check_predictions('M0HLT',val,payload)==artifacts.reporting.metrics(val.labels,z)
    for patch,reason in (
        (dict(aux=z),'unexpected validation arrays'),
        (dict(logits=z.astype(np.float64)),'invalid validation logits'),
        (dict(logits=z[:,:5]),'invalid validation logits'),
        (dict(logits=np.full_like(z,np.nan)),'invalid validation logits'),
        (dict(identities=val.ids[::-1]),'validation population differs at ids'),
        (dict(labels=val.labels[::-1]),'validation population differs at labels'),
    ):
        with pytest.raises(ValueError,match='M0HLT: '+reason):
            artifacts.check_predictions('M0HLT',val,dict(payload,**patch))


@pytest.mark.parametrize('key,field,saved,recomputed',[
    ('M0HLT','ece15',0.11242487397529242,0.11242487397529241),
    ('DE050','brier',0.49648186628807567,0.4964818662880756),
    ('R00','ece15',0.12271487643600949,0.1227148764360095),
    ('OFFLINE','cross_entropy',2.,2.0000000000000004),
])
def test_cpu_metric_replay_only_after_sealing(key,field,saved,recomputed,capsys):
    original = {field:saved}
    replayed = {field:recomputed}
    with pytest.raises(ValueError,match=key+': validation metric '+field):
        artifacts.check_metrics(key,original,replayed,sealed=False)
    artifacts.check_metrics(key,original,replayed,sealed=True)
    assert key+': CPU metric roundoff '+field in capsys.readouterr().out
    assert original[field]==saved
    for bad in (saved+1.e-12,1,True,None,float('inf'),float('nan'),-1.e-20):
        with pytest.raises(ValueError,match=key):
            artifacts.check_metrics(key,original,{field:bad},sealed=True)


def test_replay_metric_contract():
    assert registry.recipe()['metric_replay']==dict(
        contract='SCOUTING_RUN3_HYDRA_METRIC_REPLAY/v1',
        sealed_fields=['ece15','brier','cross_entropy'],max_scaled_error=8*np.finfo(np.float64).eps)
    compare = artifacts.check_metrics
    for name in ('accuracy','macro_ovr_auc','ovr_auc','class_efficiency','R30','R50','future'):
        with pytest.raises(ValueError,match=name):
            compare('M0HLT',{name:{'x':0.5}},{name:{'x':0.5000000000000001}},sealed=True)
    with pytest.raises(ValueError,match='fields'):
        compare('M0HLT',{'brier':0.5},{},sealed=True)
    with pytest.raises(ValueError,match='rows'):
        compare('M0HLT',{'rows':1},{'rows':True},sealed=True)
    for level in ('R30','R50'):
        with pytest.raises(ValueError,match=level):
            compare('DE050',{level:{'X_bb':{'rejection':None}}},{level:{'X_bb':{'rejection':0}}},sealed=True)
    limit = 8*float(np.finfo(np.float64).eps)
    for value in (.5,2.):
        edge = value+limit*max(1.,value)
        compare('X',{'cross_entropy':value},{'cross_entropy':edge},sealed=True)
        with pytest.raises(ValueError,match='cross_entropy'):
            compare('X',{'cross_entropy':value},{'cross_entropy':float(np.nextafter(edge,np.inf))},sealed=True)


def test_cross_host_teacher_read_preserves_seals(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    published = run.execute('M0HLT',CPU)
    folder = run.folder('M0HLT')
    files = [folder/p for p in ('epochs/01.json','selected.json','fit.json','validation.npz')]
    before = [c.sha256_file(f) for f in files]
    original = artifacts.reporting.metrics
    def shifted(y,z):
        result = original(y,z)
        result['ece15'] = float(np.nextafter(result['ece15'],np.inf))
        return result
    monkeypatch.setattr(artifacts.reporting,'metrics',shifted)
    assert run.verify('M0HLT',{})['fit']==published
    with pytest.raises(ValueError,match='M0HLT: validation metric ece15'):
        run.replay('M0HLT',CPU)
    assert before==[c.sha256_file(f) for f in files]
    payload = bytearray(files[-1].read_bytes())
    payload[-1] ^= 1
    files[-1].write_bytes(payload)
    with pytest.raises(ValueError,match='Payload changed'):
        run.verify('M0HLT',{})


def store(spec,idx,*,moments=None,small=True):
    key = spec.physical if idx.role=='train' else None
    d,t = population.construct(spec.view,fixture(len(idx.ids)),idx.ids.astype(str).tolist(),key)
    if small:
        for k in list(d):
            if k.startswith(('slot','x','m','p')) and k[-1].isdigit():
                d[k] = d[k][...,:6].copy()
    obj = population.HostStore(idx.role,idx.ids,idx.labels,d,t)
    if key:
        obj.stats['target'] = (sets.normalize if key.startswith('S.') else targets.normalize)(key,t)
    if spec.name=='T02':
        obj.stats['tree'] = graphs.normalize(d,idx.role,moments)
    return obj


def tiny(root,monkeypatch):
    cfg = registry.recipe(True)
    cfg.update(quotas={'train':[4]*6,'validation':[2]*6},draws_per_epoch=12,probes=[])
    cfg['contrastive'].update(pool=5,ranks=[1,2],hard=1,same=1,broad=6)
    idx = {'train':index('train',24),'validation':index('validation',12)}
    pop = SimpleNamespace(indices=idx,fingerprints={k:i.proof() for k,i in idx.items()})
    spec = c.record('SPEC','technical','a'*64,{},recipe=cfg,population=pop.fingerprints,cache=registry.LADDER)
    run = artifacts.Run(root,spec,pop)
    def build(key,role,moments=None,deploy=False):
        return store(registry.FITS[key],idx[role],moments=moments)
    monkeypatch.setattr(run,'store',build)
    return run


@pytest.mark.skipif(os.getenv('R3H_CYCLE')!='1',reason='Opt-in 60-fit local integration exercise')
def test_cycle(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    checked = {}
    for key in registry.FITS:
        print('Exercising',key,flush=True)
        fit = run.execute(key,CPU)
        assert fit==run.verify(key,checked)['fit']
        assert not list((run.folder(key)/'live').glob('*.pt'))
    assert len(checked)==60
    r00,c03 = (run.state(k,checked[k]['selected']) for k in ('R00','C03'))
    for k,x in r00['weights'].items():
        assert torch.equal(x,c03['weights'][k]),k
    assert run.execute('M03',CPU)==checked['M03']['fit']
    from hlt_classification.run3_hydra import reporting
    result = reporting.report(run,replicates=10)
    assert len(result['fits'])==60 and len(result['ranked'])==42
    from hlt_classification.run3_hydra import placement
    assert {k:v['gpu'] for k,v in result['fits'].items()}==placement.policy()['family']
    with monkeypatch.context() as context:
        context.setattr(reporting,'report',lambda run:result)
        published = reporting.publish(run)
        assert published==reporting.publish(run)
        assert len((published/'epochs.csv').read_text().splitlines())==61
        assert len((published/'rejection.csv').read_text().splitlines())==601
        assert 'Fixed-checkpoint flavor' in (published/'results.md').read_text(encoding='utf8')
    bad = run.folder('OFFLINE')/'bank.npz'
    bad.write_bytes(b'corruption')
    # The standalone deployed path must not open even a cached TRAIN target.
    assert run.replay('M03',CPU)==checked['M03']['fit']['data']['replay']
    with pytest.raises(ValueError):
        run.verify('M03',{})


def test_native_prefix_independent_of_training_heads():
    """A CPU forward can be exact even when CUDA sees a different weight alignment."""
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    for key, spec in registry.FITS.items():
        if not spec.student and key != 'M0HLT':
            continue
        fit = students.build_fit(spec)
        for collection in ('parameters', 'buffers'):
            packed = list(getattr(fit, collection)())
            selected = list(getattr(fit.selected, collection)())
            assert selected and all(a is b for a, b in zip(packed[:len(selected)], selected, strict=True)), key


def test_fixed_evaluation_replica_lifetime(monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    spec = registry.FITS['R08']
    data = store(spec,index('validation',132))
    fit = students.build_fit(spec).eval()
    with torch.no_grad():
        assert parallel.inference_copies(fit,CPU) is None
        for trim in fit.selected.trim:
            trim._counter.fill_(5)
    state = native.snapshot(fit)
    cached = training.predict(fit,data,CPU)
    from hlt_classification.run3_hydra import qualification
    qualification.equal(state,native.snapshot(fit))
    monkeypatch.setattr(parallel,'inference_copies',lambda *args:None)
    uncached = training.predict(fit,data,CPU)
    assert np.array_equal(cached['logits'],uncached['logits'])
    with pytest.raises(ValueError):
        parallel.forward(fit.train(),data,np.arange(4),CPU,copies=[None]*4)


def test_replay_preflight_rejects_one_bit(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    from hlt_classification.run3_hydra import qualification
    monkeypatch.setattr(qualification,'DEV',CPU)
    run = tiny(tmp_path,monkeypatch)
    proof = qualification.replay_layouts(run)
    assert set(proof)=={'R02','R03','R04','R05','R06','R10','M03','M08','M15'}
    original = training.predict

    def altered(model,*args):
        result = original(model,*args)
        if isinstance(model,students.Deployment):
            result['logits'].view(np.uint32)[0,0] ^= 1
        return result

    monkeypatch.setattr(training,'predict',altered)
    with pytest.raises(ValueError,match='layout differs for R02'):
        qualification.replay_layouts(run)


def test_probe_and_restart(tmp_path):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    spec = registry.FITS['R14']
    train = store(spec,index('train',24))
    for k,_ in spec.terms:
        train.targets[k] = np.zeros((24,registry.WIDTH[k]),np.float32)
    fit = students.build_fit(spec)
    opt = training.optimizer(fit,registry.recipe())
    snap = restart.capture()
    state = native.snapshot(fit)
    def closure(net):
        z = parallel.forward(net,train,np.arange(8),CPU)['logits']
        return z.sum(),{'ce':z.sum(),'extra_test':z.square().sum()},None
    stats = training.probe(fit,closure,np.random.default_rng(7))
    assert stats['ce']['encoder']['cosine']==pytest.approx(1)
    assert torch.equal(snap['cpu'],torch.get_rng_state())
    for k,x in fit.state_dict().items():
        assert torch.equal(x,state['weights'][k])
    assert all(p.grad is None for p in fit.parameters())


@pytest.mark.skipif(os.getenv('R3H_CYCLE')!='1',reason='Opt-in full and tail mechanics')
def test_mechanics_protocol(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    from hlt_classification.run3_hydra import qualification
    torch.set_num_threads(1)
    monkeypatch.setattr(qualification,'DEV',CPU)
    run = tiny(tmp_path,monkeypatch)
    replay = qualification.continuation(run)
    assert replay['epochs']==2 and replay['updates']==2
    monkeypatch.setattr(run,'store',lambda k,role:store(registry.FITS[k],index(role,132)))
    for key in ('M0HLT','OFFLINE','CONCAT'):
        receipt = qualification.parity(run,key)
        assert receipt['reload']==5 and receipt['steps']==7
