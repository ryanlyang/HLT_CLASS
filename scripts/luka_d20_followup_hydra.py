"""Isolated 26-fit follow-up and two checkpoint-mixture evaluations on Hydra."""
import argparse,json,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('create');a.add_argument('--root',required=True);a.add_argument('--commit',required=True)
    a.add_argument('--available-gib',required=True,type=int)
    for mode in ('queue','retry','run','rank','results','curves','mix-results','progress','uncertainty','science-plan','release-only'):
        a=sub.add_parser(mode);a.add_argument('--spec',required=True)
        if mode in ('queue','retry','release-only'):
            a.add_argument('--execute',action='store_true');a.add_argument('--authorize')
        if mode=='queue':a.add_argument('--accept-only',action='store_true',help='Prepare and discarded technical acceptance; no release job')
        if mode in ('retry','run','rank','curves','uncertainty'):a.add_argument('--task',required=True)
        if mode=='rank':a.add_argument('--node');a.add_argument('--startup-only',action='store_true')
        if mode in ('results','curves','uncertainty'):
            a.add_argument('--readout',default='RAW',choices=('RAW','RAW_BN','EMA05','EMA10','EMA05_START9','EMA10_START9'))
        if mode in ('results','curves'):a.add_argument('--rejections',action='store_true')
        if mode=='results':a.add_argument('--common-window',action='store_true');a.add_argument('--references',action='store_true')
    args=p.parse_args();project=Path(__file__).resolve().parents[1];sys.path.insert(0,str(project/'src'))
    from hlt_classification.luka_d20_followup_hydra import campaign,kernel,contracts as c,diagnostics
    metadata=args.mode in ('results','curves','mix-results','progress','uncertainty')
    if not metadata:diagnostics.enable_stall_traces()
    kernel.configure(1,4)
    if args.mode=='create':value=campaign.create(args.root,project,args.commit,args.available_gib)
    else:
        from hlt_classification.data.cache_contracts import load_json
        spec=load_json(args.spec);c.validate(spec,'SPEC')
        if Path(args.spec).resolve()!=Path(spec['root'])/'campaign_spec.json':raise ValueError('Canonical spec path required')
        if args.mode=='queue':
            value=campaign.submit(spec,campaign.BOOT[:2] if args.accept_only else campaign.BOOT,
                                  execute=args.execute,authorization=args.authorize)
        elif args.mode=='release-only':
            from hlt_classification.luka_d20_followup_hydra.admission import validate
            validate(spec,load_json(Path(spec['root'])/'acceptance.json'))
            value=campaign.submit(spec,('release',),execute=args.execute,authorization=args.authorize)
        elif args.mode=='retry':
            value=campaign.submit(spec,(args.task,),execute=args.execute,authorization=args.authorize,retry=True)
        elif args.mode=='science-plan':value=campaign.science_plan(spec)
        elif metadata:
            from hlt_classification.luka_d20_followup_hydra import reporting
            if args.mode=='results':reporting.table(spec,args.readout,rejections=args.rejections,common=args.common_window,references=args.references)
            elif args.mode=='curves':reporting.curves(spec,args.task,args.readout,rejections=args.rejections)
            elif args.mode=='mix-results':reporting.mixing_table(spec)
            elif args.mode=='uncertainty':
                from hlt_classification.luka_d20_followup_hydra import uncertainty
                print(json.dumps(uncertainty.run(spec,args.task,args.readout),indent=2,allow_nan=False))
            else:reporting.progress(spec)
            return
        else:
            from hlt_classification.luka_d20_followup_hydra import worker
            value=worker.run(spec,args.task) if args.mode=='run' else worker.rank(spec,args.task,args.node,startup_only=args.startup_only)
    if value is not None:print(json.dumps(value,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
