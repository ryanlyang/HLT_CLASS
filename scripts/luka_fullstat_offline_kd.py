#!/usr/bin/env python3
"""Register, run or inspect the paired pure-OFFLINE KD comparison."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for cmd in ('prepare','submit','resume','worker','results'):
        p = sub.add_parser(cmd)
        p.add_argument('--root',required=True)
        if cmd in ('prepare','submit','resume'):
            p.add_argument('--authorize',required=True)
        if cmd == 'prepare':
            for key in ('parent-root','runtime','commit','project'):
                p.add_argument('--'+key,required=True)
            p.add_argument('--home-gib',type=int,required=True)
        if cmd == 'worker':
            p.add_argument('--task',required=True)
        if cmd == 'results':
            p.add_argument('--json',action='store_true')
    args = parser.parse_args()
    from hlt_classification.luka_fullstat_offline_kd import contracts as c
    if args.command == 'prepare':
        from hlt_classification.luka_fullstat_offline_kd.registration import create
        spec = create(args.root,args.parent_root,args.project,args.commit,runtime=args.runtime,
                      home_gib=args.home_gib,authorization=args.authorize)
        print('Registered',spec['content_hash'])
    elif args.command in ('submit','resume'):
        from hlt_classification.luka_fullstat_offline_kd.submission import launch
        receipt = launch(args.root,authorization=args.authorize,resume=args.command=='resume')
        print(json.dumps(receipt,indent=2))
    elif args.command == 'worker':
        from hlt_classification.luka_fullstat_offline_kd.worker import run
        print('Published',run(c.load(args.root),args.task)['content_hash'])
    else:
        from hlt_classification.luka_fullstat_offline_kd import evaluation, reporting
        spec = c.load(args.root)
        results = dict(validation=reporting.validation(spec))
        for task in ('test','direct_test'):
            if (Path(spec['root'])/task/'task_receipt.json').exists():
                results[task] = evaluation.published(spec,task)['results']
                break
        if args.json:
            print(json.dumps(results,indent=2,allow_nan=False))
        else:
            for split,rows in results.items():
                print(reporting.render(rows,split.upper()))
            if 'test' not in results:
                print('Student test report pending. This command reads saved results only.')


if __name__ == '__main__':
    main()
