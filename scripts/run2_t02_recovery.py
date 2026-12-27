#!/usr/bin/env python3
"""Thin CLI for the authenticated gpu3003 ECC continuation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.run2_t02 import recovery as r


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('register');q.add_argument('--commit',required=True);q.add_argument('--parent',required=True);q.add_argument('--run',default='r1')
    for action in ('dry-run','submit'):
        q=sub.add_parser(action);q.add_argument('--root',required=True);q.add_argument('--home-gib',type=int,required=True)
        q.add_argument('--scratch-gib',type=int,required=True);q.add_argument('--attempt',type=int,default=1)
        if action=='submit':
            q.add_argument('--review',required=True)
            q.add_argument('--authorize',required=True,choices=['AUTHORIZE_RUN2_T02_ECC_RECOVERY_V1'])
    q=sub.add_parser('worker');q.add_argument('root');q.add_argument('task');q.add_argument('attempt',type=int)
    q=sub.add_parser('status');q.add_argument('--root',required=True)
    a=p.parse_args()
    if a.action=='register':
        s=r.specification(a.commit,a.parent,a.run)
        r.write_immutable_json(Path(s['root'])/'recovery_spec.json',s)
        print('REGISTERED '+s['root']+' '+s['content_hash'],flush=True)
        print('RECOVERY_RESOURCE_BUDGET '+json.dumps(s['resources'],sort_keys=True),flush=True)
    elif a.action=='worker':r.worker(a.root,a.task,a.attempt)
    elif a.action=='status':
        root=Path(a.root);s=r.read(root/'recovery_spec.json','SPEC')
        for path in sorted(root.glob('submit_*/ledger.json')):
            row=r.read(path,'LEDGER',dict(spec=s['content_hash']))
            print(json.dumps(row['jobs'],indent=2))
            print(r.oscar.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',','.join(row['jobs'].values()),
                                    '-o','JobIDRaw,JobName%40,State%40,ExitCode,Elapsed']))
    else:
        s=r.read(Path(a.root)/'recovery_spec.json','SPEC')
        r.review(s,a.home_gib,a.scratch_gib,a.attempt,execute=getattr(a,'review',None))


if __name__=='__main__':main()
