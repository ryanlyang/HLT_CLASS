#!/usr/bin/env python3
"""Thin CLI for the independent Run 2 T02 graph-teacher campaign."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.run2_t02 import contracts as c, oscar


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('register')
    p.add_argument('--commit',required=True);p.add_argument('--phase',choices=['benchmark','mini','full'],required=True)
    p.add_argument('--run',default='r1');p.add_argument('--parent',required=True)
    p.add_argument('--benchmark');p.add_argument('--miniature')
    for action in ('dry-run','submit'):
        p=sub.add_parser(action);p.add_argument('--root',required=True);p.add_argument('--home-gib',type=int,required=True)
        p.add_argument('--scratch-gib',type=int,required=True);p.add_argument('--attempt',type=int,default=1)
        if action=='submit':p.add_argument('--review',required=True);p.add_argument('--authorize',required=True)
    p=sub.add_parser('worker');p.add_argument('root');p.add_argument('task');p.add_argument('attempt',type=int)
    p=sub.add_parser('status');p.add_argument('--root',required=True)
    p=sub.add_parser('local-probe');p.add_argument('--metadata',required=True);p.add_argument('--raw',required=True);p.add_argument('--output',required=True)
    a=parser.parse_args()
    if a.action=='register':
        oscar.register(a.commit,a.phase,a.run,a.parent,a.benchmark,a.miniature)
    elif a.action=='worker':oscar.worker(a.root,a.task,a.attempt)
    elif a.action=='local-probe':
        from hlt_classification.run2_t02 import probe
        print(json.dumps(probe.run(a.metadata,a.raw,a.output),indent=2))
    elif a.action=='status':
        root=Path(a.root);s=c.read(root/'campaign_spec.json','SPEC')
        for p in sorted(root.glob('submit_*/ledger.json')):
            ledger=c.read(p,'LEDGER',dict(spec=s['content_hash']))
            print(json.dumps(ledger['jobs'],indent=2))
            print(oscar.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',','.join(ledger['jobs'].values()),
                                  '-o','JobIDRaw,JobName%40,State%40,ExitCode,Elapsed']))
    else:
        s=c.read(Path(a.root)/'campaign_spec.json','SPEC')
        oscar.review(s,a.home_gib,a.scratch_gib,a.attempt,
                     execute=getattr(a,'review',None),authorization=getattr(a,'authorize',None))


if __name__=='__main__':main()
