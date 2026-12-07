"""Manual CONCAT early-finalization recovery CLI; mutations require explicit execute."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.luka_sixclass_ema_early_oscar import contracts as c, campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('register')
    for name in ('parent', 'root', 'commit', 'concat-job'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--available-gib', type=int, required=True)
    p = sub.add_parser('queue'); p.add_argument('--spec', required=True)
    p.add_argument('--execute', action='store_true'); p.add_argument('--authorize')
    p.add_argument('--retry', action='store_true'); p.add_argument('--available-gib', type=int)
    p = sub.add_parser('run'); p.add_argument('--spec', required=True)
    p.add_argument('--task', choices=c.tasks(), required=True)
    p = sub.add_parser('results'); p.add_argument('--spec', required=True); p.add_argument('--json', action='store_true')
    p = sub.add_parser('progress'); p.add_argument('--spec', required=True)
    p.add_argument('--stage', choices=c.STAGES, required=True)
    args = parser.parse_args(); project = Path(__file__).resolve().parents[1]
    if args.command == 'register':
        spec = campaign.create(args.parent, args.root, project, args.commit,
            concat_job=args.concat_job, available_gib=args.available_gib)
        print('REGISTERED', spec['root'], 'CONCAT cut', spec['cut']['completed_epochs'], flush=True)
        return
    spec = load_json(args.spec)
    if Path(args.spec).resolve() != Path(spec['root'])/'campaign_spec.json':
        raise ValueError('Noncanonical recovery spec path')
    if args.command == 'queue':
        from hlt_classification.luka_sixclass_ema_early_oscar.submission import queue
        result = queue(spec, execute=args.execute, authorization=args.authorize,
                       retry=args.retry, available_gib=args.available_gib)
    elif args.command == 'run':
        from hlt_classification.luka_sixclass_ema_early_oscar.worker import run
        result = run(spec, args.task)
    else:
        from hlt_classification.luka_sixclass_ema_early_oscar import inspect
        if args.command == 'progress':
            inspect.progress(spec, args.stage); return
        result = inspect.results(spec)
        if not args.json:
            inspect.print_results(result); return
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
