#!/usr/bin/env python3
"""Version-2 Run2 T02 high weights, progress and exact operator stop."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.run2_t02_refinement import contracts as c, oscar


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('register');q.add_argument('--commit',required=True);q.add_argument('--phase',choices=('mini','full'),required=True)
    q.add_argument('--parent',required=True);q.add_argument('--run',default='r1');q.add_argument('--miniature');q.add_argument('--prior-recovery')
    for action in ('dry-run','submit'):
        q=sub.add_parser(action);q.add_argument('--root',required=True);q.add_argument('--home-gib',type=int,required=True)
        q.add_argument('--scratch-gib',type=int,required=True);q.add_argument('--attempt',type=int,default=1)
        if action=='submit':q.add_argument('--review',required=True);q.add_argument('--authorize',required=True)
    q=sub.add_parser('worker');q.add_argument('root');q.add_argument('task');q.add_argument('attempt',type=int)
    q=sub.add_parser('status');q.add_argument('--root',required=True)
    q=sub.add_parser('progress');q.add_argument('--root',required=True);q.add_argument('--task')
    q.add_argument('--metric',choices=('R50','R30'),default='R50')
    q=sub.add_parser('stop');q.add_argument('--root',required=True);q.add_argument('--from-weight',type=int,required=True)
    q.add_argument('--attempt',type=int,default=1);q.add_argument('--apply',action='store_true')
    a=p.parse_args()
    if a.action=='register':oscar.register(a.commit,a.phase,a.run,a.parent,a.miniature,a.prior_recovery)
    elif a.action=='worker':oscar.worker(a.root,a.task,a.attempt)
    else:
        root=Path(a.root);spec=c.read(root/'campaign_spec.json','SPEC')
        if a.action=='progress':
            from hlt_classification.run2_t02_refinement import progress
            progress.run(spec,a.task,a.metric)
        elif a.action=='stop':
            from hlt_classification.run2_t02_refinement import control
            control.stop(spec,a.from_weight,a.attempt,apply=a.apply)
        elif a.action=='status':
            for path in sorted(root.glob('submit_*/ledger.json')):
                ledger=c.read(path,'LEDGER',dict(spec=spec['content_hash']));print(json.dumps(ledger['jobs'],indent=2))
                print(oscar.oldsite.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',','.join(ledger['jobs'].values()),
                    '-o','JobIDRaw,JobName%40,State%40,ExitCode,Elapsed']))
        else:oscar.review(spec,a.home_gib,a.scratch_gib,a.attempt,execute=getattr(a,'review',None),authorization=getattr(a,'authorize',None))


if __name__=='__main__':main()
