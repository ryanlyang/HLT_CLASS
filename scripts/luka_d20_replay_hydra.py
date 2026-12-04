"""Controlled26-fit replay of the600k D20 study, with independent full-fit jobs."""
import argparse,json,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('create');a.add_argument('--root',required=True);a.add_argument('--commit',required=True);a.add_argument('--available-gib',required=True,type=int)
    for mode in ('queue','run','rank','results','curves'):
        a=sub.add_parser(mode);a.add_argument('--spec',required=True)
        if mode=='queue':a.add_argument('--execute',action='store_true');a.add_argument('--authorize')
        if mode in ('run','rank','curves'):a.add_argument('--task',required=True)
        if mode=='rank':a.add_argument('--node');a.add_argument('--startup-only',action='store_true')
        if mode=='results':a.add_argument('--readout',default='RAW',choices=('RAW','RAW_BN','EMA05','EMA10'));a.add_argument('--rejections',action='store_true')
        if mode=='curves':a.add_argument('--readout',default='RAW',choices=('RAW','RAW_BN','EMA05','EMA10'))
    args=p.parse_args();project=Path(__file__).resolve().parents[1];sys.path.insert(0,str(project/'src'))
    from hlt_classification.luka_d20_replay_hydra import campaign,kernel
    from hlt_classification.luka_d20_replay_hydra import diagnostics
    if args.mode not in ('results','curves'):diagnostics.enable_stall_traces()
    kernel.configure(1,4)
    if args.mode=='create':value=campaign.create(args.root,project,args.commit,args.available_gib)
    else:
        from hlt_classification.data.cache_contracts import load_json
        spec=load_json(args.spec)
        if Path(args.spec).resolve()!=Path(spec['root'])/'campaign_spec.json':raise ValueError('Canonical replay spec path required')
        if args.mode=='queue':value=campaign.submit(spec,campaign.BOOT,execute=args.execute,authorization=args.authorize)
        elif args.mode=='results':
            from hlt_classification.luka_d20_replay_hydra.reporting import table
            table(spec,args.readout,rejections=args.rejections);return
        elif args.mode=='curves':
            from hlt_classification.luka_d20_replay_hydra.reporting import curves
            curves(spec,args.task,args.readout);return
        else:
            from hlt_classification.luka_d20_replay_hydra import worker
            value=worker.run(spec,args.task) if args.mode=='run' else worker.rank(spec,args.task,args.node,startup_only=args.startup_only)
    if value is not None:print(json.dumps(value,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
