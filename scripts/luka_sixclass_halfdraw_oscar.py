"""Register, queue and inspect one half-draw B256 DE000 experiment."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.luka_sixclass_halfdraw_oscar import contracts as c


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('register')
    for key in ('dataset','root','commit','environment'):p.add_argument('--'+key,required=True)
    p.add_argument('--available-gib',type=int,required=True)
    p.add_argument('--reference-spec',help='Completed B128 spec; default discovers the unique job 9771555 campaign')
    for command in ('queue','run','progress','results'):
        p=sub.add_parser(command);p.add_argument('--spec',required=True)
        if command=='queue':
            p.add_argument('--execute',action='store_true');p.add_argument('--authorize')
            p.add_argument('--resume',action='store_true');p.add_argument('--available-gib',type=int)
        if command=='run':p.add_argument('--task',choices=list(c.tasks()),required=True)
    args=parser.parse_args();project=Path(__file__).resolve().parents[1]
    if args.command=='register':
        from hlt_classification.luka_sixclass_halfdraw_oscar import campaign
        result=campaign.create(args.dataset,args.root,project,args.commit,args.environment,available_gib=args.available_gib,reference_spec=args.reference_spec)
        print('Registered:',result['root'],'spec:',result['content_hash']);return
    spec=load_json(args.spec)
    if Path(args.spec).resolve()!=Path(spec['root'])/'campaign_spec.json':raise ValueError('Noncanonical spec locator')
    if args.command=='queue':
        from hlt_classification.luka_sixclass_halfdraw_oscar import campaign
        result=campaign.queue(spec,execute=args.execute,authorization=args.authorize,resume=args.resume,available_gib=args.available_gib)
    elif args.command=='run':
        from hlt_classification.luka_sixclass_halfdraw_oscar import worker
        result=worker.run(spec,args.task)
    else:
        from hlt_classification.luka_sixclass_halfdraw_oscar import inspect
        if args.command=='progress':inspect.progress(spec);return
        inspect.print_results(inspect.results(spec));return
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
