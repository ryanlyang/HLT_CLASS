from copy import deepcopy
from pathlib import Path

import pytest

from hlt_classification.operations import run2_t02_fine_pivot as p


@pytest.fixture
def setup(tmp_path,monkeypatch):
    root=tmp_path/'full';monkeypatch.setattr(p,'ROOT',root)
    spec=dict(root=str(root),source=dict(commit=p.COMMIT),mode='full',content_hash='spec')
    ledger=dict(parents=dict(spec='spec'),jobs=dict(p.JOBS),content_hash='ledger')
    states={t:dict(JobState='PENDING',Priority='100',Dependency='afterok:'+p.JOBS[up])
        for t,up in (('W125','W100'),('W150','W125'),('W200','W150'),('report','W200'))}
    states['W100']=dict(JobState='RUNNING',Priority='100',Dependency='(null)')
    calls=[]
    def run(args):
        calls.append(args)
        if args[:3]==['scontrol','show','job']:
            job=args[-1];task=next(t for t,j in p.JOBS.items() if j==job)
            f=dict(JobId=job,JobName='r2t02h_'+task,UserId='rlyang(123)',StdOut=str(root/(task+'-'+job+'.out')),**states[task])
            return ' '.join(k+'='+v for k,v in f.items())
        if args[0]=='scancel':
            task=next(t for t,j in p.JOBS.items() if j==args[1]);states[task]['JobState']='CANCELLED';return ''
        if args[1] in ('hold','release'):
            task=next(t for t,j in p.JOBS.items() if j==args[2]);states[task]['Priority']='0' if args[1]=='hold' else '100';return ''
        assert args[:2]==['scontrol','update']
        job=args[2].split('=',1)[1];task=next(t for t,j in p.JOBS.items() if j==job)
        states[task]['Dependency']=args[3].split('=',1)[1];return ''
    return spec,ledger,states,calls,run


def test_exact_two_cancels_after_both_rewires_keeps_w100_w150(setup):
    spec,ledger,states,calls,run=setup;done=p.amend(spec,ledger,run)
    changes=[a for a in calls if a[0]=='scancel' or a[1] in ('hold','release','update')]
    assert changes==[
        ['scontrol','hold','11694031'],['scontrol','hold','11694029'],
        ['scontrol','update','JobId=11694029','Dependency=afterok:11694027'],
        ['scontrol','update','JobId=11694031','Dependency=afterok:11694029'],
        ['scancel','11694028'],['scancel','11694030'],['scontrol','release','11694029']]
    assert states['W100']['JobState']=='RUNNING' and states['W150']['Priority']=='100'
    assert states['report']['Priority']=='0' and done['cancel_requested']==['W125','W200']
    before=len(calls);assert p.amend(spec,ledger,run)==done and len(calls)==before


def test_wrong_source_job_ledger_or_dependency_never_changes_queue(setup):
    spec,ledger,states,calls,run=setup
    bad=deepcopy(ledger);bad['jobs']['W125']='999'
    with pytest.raises(ValueError):p.amend(spec,bad,run)
    states['W150']['Dependency']='afterok:999'
    with pytest.raises(ValueError,match='dependency'):p.amend(spec,ledger,run)
    assert not any(a[0]=='scancel' or a[1] in ('hold','release','update') for a in calls)


def test_failed_dependency_update_leaves_jobs_held_and_never_cancels(setup):
    spec,ledger,states,calls,run=setup
    def fail(args):
        if args[:2]==['scontrol','update']:raise RuntimeError('controller refused update')
        return run(args)
    with pytest.raises(RuntimeError,match='refused'):p.amend(spec,ledger,fail)
    assert states['W150']['Priority']=='0' and states['report']['Priority']=='0'
    assert states['W100']['JobState']=='RUNNING' and not any(a[0]=='scancel' for a in calls)
    with pytest.raises(RuntimeError,match='Incomplete'):p.amend(spec,ledger,run)


def test_changed_live_job_identity_fails_closed(setup):
    spec,ledger,states,calls,run=setup
    def wrong(args):return run(args).replace('UserId=rlyang(', 'UserId=someoneelse(')
    with pytest.raises(ValueError,match='identity'):p.amend(spec,ledger,wrong)
    assert not any(a[0]=='scancel' for a in calls)
