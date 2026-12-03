"""Isolated TRAIN encoder-gradient and AdamW-update probe on Hydra."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('create');a.add_argument('--root',required=True);a.add_argument('--commit',required=True)
    a.add_argument('--tasks',nargs='+')
    for mode in ('queue','run','rank','results'):
        a=sub.add_parser(mode);a.add_argument('--spec',required=True)
        if mode=='queue':a.add_argument('--execute',action='store_true');a.add_argument('--authorize')
        if mode=='run':a.add_argument('--task',choices=('prepare','probe'),required=True)
    args=parser.parse_args();project=Path(__file__).resolve().parents[1];sys.path.insert(0,str(project/'src'))
    from hlt_classification.luka_d20_full_hydra import kernel
    from hlt_classification.luka_d20_encoder_updates_hydra import campaign,contracts as c
    kernel.configure(1,12)
    if args.mode=='create':
        value=campaign.create(args.root,project,args.commit,tasks=c.DEFAULT_TASKS if args.tasks is None else args.tasks)
        print('Captured '+', '.join(f'{t}: epoch {s["epoch"]}' for t,s in value['snapshots'].items()),flush=True)
    else:
        from hlt_classification.data.cache_contracts import load_json
        spec=load_json(args.spec)
        if Path(args.spec).resolve()!=Path(spec['root'])/'campaign_spec.json':raise ValueError('Use the canonical diagnostic spec')
        if args.mode=='queue':value=campaign.queue(spec,execute=args.execute,authorization=args.authorize)
        elif args.mode=='results':
            from hlt_classification.luka_d20_encoder_updates_hydra.reporting import table
            table(spec);return
        else:
            from hlt_classification.luka_d20_encoder_updates_hydra import worker
            value=worker.run(spec,args.task) if args.mode=='run' else worker.rank(spec)
    if value is not None:print(json.dumps(value,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
