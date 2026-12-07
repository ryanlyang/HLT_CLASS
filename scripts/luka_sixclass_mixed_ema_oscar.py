"""Replace pending students with one mixed-teacher DE000 and control its finish."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.luka_sixclass_mixed_ema_oscar import contracts as c, campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('register')
    for name in ('parent', 'root', 'commit'):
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
    for command in ('finish', 'status'):
        p = sub.add_parser(command); p.add_argument('--spec', required=True)
        p.add_argument('--stage', choices=c.STUDENTS, required=True)
        if command == 'finish':
            p.add_argument('--job'); p.add_argument('--reason', default='Operator requested completion')
    args = parser.parse_args(); project = Path(__file__).resolve().parents[1]
    if args.command == 'register':
        spec = campaign.create(args.parent, args.root, project, args.commit,
            available_gib=args.available_gib)
        print('REGISTERED', spec['root'], 'existing CONCAT finalizer preserved', flush=True)
        return
    spec = load_json(args.spec)
    if Path(args.spec).resolve() != Path(spec['root'])/'campaign_spec.json':
        raise ValueError('Noncanonical recovery spec path')
    if args.command in ('finish', 'status'):
        from hlt_classification.luka_sixclass_mixed_ema_oscar import controls
        result = controls.finish(spec, args.stage, job=args.job, reason=args.reason) if args.command == 'finish' else controls.status(spec, args.stage)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == 'finish': print('Finish request saved. Finalization follows the next validation boundary; no job was cancelled.')
        return
    if args.command == 'queue':
        from hlt_classification.luka_sixclass_mixed_ema_oscar.submission import queue
        result = queue(spec, execute=args.execute, authorization=args.authorize,
                       retry=args.retry, available_gib=args.available_gib)
    elif args.command == 'run':
        from hlt_classification.luka_sixclass_mixed_ema_oscar.worker import run
        result = run(spec, args.task)
    else:
        from hlt_classification.luka_sixclass_mixed_ema_oscar import inspect
        if args.command == 'progress':
            inspect.progress(spec, args.stage); return
        result = inspect.results(spec)
        if not args.json:
            inspect.print_results(result); return
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
