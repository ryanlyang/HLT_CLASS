"""Exact pending-job amendment; retains W100/W150 and holds obsolete report."""
import json
import os
from pathlib import Path
import re

from hlt_classification.data.cache_contracts import with_content_hash, canonical_json_bytes, write_immutable_json, sha256_file
from hlt_classification.run2_t02_refinement import contracts as c, oscar

COMMIT='e3a0d70f5ce592491f2c62e5d284c13af2cf0611'
ROOT=Path('/oscar/home/rlyang/hlt_classification/checkpoints/run2_t02_high_weights_e3a0d70f_r1/full')
JOBS={'W30':'11694024','W40':'11694025','W75':'11694026','W100':'11694027',
      'W125':'11694028','W150':'11694029','W200':'11694030','report':'11694031'}
PREFIX='RUN2_T02_FINE_QUEUE_'


def publish(path,kind,parents,**fields):
    obj=with_content_hash(dict(contract=PREFIX+kind+'/v1',schema_version=1,parents=parents,**fields))
    write_immutable_json(path,obj);return obj


def show(task,run):
    job=JOBS[task];out=run(['scontrol','show','job','-o',job])
    f=dict(re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=([^\s]*)',out))
    if (f.get('JobId')!=job or f.get('JobName')!='r2t02h_'+task or not f.get('UserId','').startswith('rlyang(')
            or f.get('StdOut')!=str(ROOT/(task+'-'+job+'.out'))):
        raise ValueError('Unexpected job identity/output: '+out)
    f['Dependency']=re.sub(r'\([^)]*\)','',f.get('Dependency',''))
    return f


def amend(spec,ledger,run):
    if (spec['root']!=str(ROOT) or spec['source']['commit']!=COMMIT or spec['mode']!='full'
            or ledger['parents']!={'spec':spec['content_hash']} or ledger['jobs']!=JOBS):
        raise ValueError('Unexpected original campaign/ledger')
    folder=ROOT/'control/fine_weight_pivot_v1';parents=dict(spec=spec['content_hash'],ledger=ledger['content_hash'])
    if (folder/'complete.json').exists():
        from hlt_classification.data.cache_contracts import load_json,validate_content_hash
        done=load_json(folder/'complete.json');validate_content_hash(done,expected_contract=PREFIX+'COMPLETE/v1')
        if done['parents']!=parents:raise ValueError('Existing pivot belongs to a different campaign')
        print('ALREADY COMPLETE '+str(folder/'complete.json'),flush=True);return done
    if (folder/'claimed').exists():raise RuntimeError('Incomplete pivot exists; inspect action journal before retrying')
    before={task:show(task,run) for task in ('W100','W125','W150','W200','report')}
    if before['W100']['JobState'] not in ('RUNNING','PENDING','COMPLETING'):
        raise ValueError('W100 no longer has the reported active state; inspect current queue')
    for task,upstream in (('W125','W100'),('W150','W125'),('W200','W150'),('report','W200')):
        if before[task]['JobState']!='PENDING' or before[task]['Dependency']!='afterok:'+JOBS[upstream]:
            raise ValueError('Unexpected pending dependency: '+task+' '+str(before[task]))
    folder.mkdir(parents=True,exist_ok=True);(folder/'claimed').mkdir()
    plan=publish(folder/'plan.json','PLAN',parents,before=before,cancel=['W125','W200'],keep=['W100','W150'],
        report='held_obsolete_all_seven_report',helper_sha256=sha256_file(Path(__file__)))
    def action(number,args,check=None):
        publish(folder/f'action_{number:02d}.request.json','ACTION_REQUEST',dict(plan=plan['content_hash']),command=args)
        output=run(args)
        if check is not None:check()
        publish(folder/f'action_{number:02d}.complete.json','ACTION_COMPLETE',dict(plan=plan['content_hash']),command=args,output=output)
    def held(task):
        f=show(task,run)
        if f['JobState']!='PENDING' or f.get('Priority')!='0':raise ValueError('Job was not held: '+task)
    def dependency(task,upstream):
        f=show(task,run)
        if f['JobState']!='PENDING' or f['Dependency']!='afterok:'+JOBS[upstream]:raise ValueError('Dependency update differs: '+task)
    action(1,['scontrol','hold',JOBS['report']],lambda:held('report'))
    action(2,['scontrol','hold',JOBS['W150']],lambda:held('W150'))
    action(3,['scontrol','update','JobId='+JOBS['W150'],'Dependency=afterok:'+JOBS['W100']],lambda:dependency('W150','W100'))
    action(4,['scontrol','update','JobId='+JOBS['report'],'Dependency=afterok:'+JOBS['W150']],lambda:dependency('report','W150'))
    held('W150');held('report');dependency('W150','W100');dependency('report','W150')
    action(5,['scancel',JOBS['W125']]);action(6,['scancel',JOBS['W200']])
    action(7,['scontrol','release',JOBS['W150']])
    after={task:show(task,run) for task in ('W100','W150','report')}
    if after['W150']['JobState'] not in ('PENDING','RUNNING','CONFIGURING') or after['report'].get('Priority')!='0':
        raise ValueError('Retained/held job state differs after pivot')
    done=publish(folder/'complete.json','COMPLETE',parents,plan=plan['content_hash'],cancel_requested=['W125','W200'],
        retained=['W100','W150'],jobs=JOBS,after=after,old_report_held=True,final_test_accessed=False)
    print('COMPLETE: canceled only W125/W200; W100 untouched; W150 follows W100; old report held.',flush=True)
    print('RECEIPT '+str(folder/'complete.json'),flush=True);return done


def main():
    oscar.oldsite._site();spec=c.read(ROOT/'campaign_spec.json','SPEC')
    if spec['source']!=oscar.source(COMMIT) or spec['environment']!=oscar.oldsite.site.environment():
        raise ValueError('Use the unchanged qualified e3a0d70f checkout/runtime')
    ledger=c.read(ROOT/'submit_1/ledger.json','LEDGER',dict(spec=spec['content_hash']))
    for task,job in JOBS.items():oscar.accepted(spec,task,1,job)
    amend(spec,ledger,oscar.oldsite.site._run)


if __name__=='__main__':main()
