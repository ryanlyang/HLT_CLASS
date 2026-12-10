#!/usr/bin/env python3
"""Thin registered four-student repetition CLI."""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation', required=True)
    a = sub.add_parser('prepare')
    for key in ('root','work-root','six-spec','multi-spec','project','commit','runtime','raw-container','archive','authorize'):
        a.add_argument('--'+key, required=True)
    a.add_argument('--home-gib',type=int,required=True)
    a.add_argument('--scratch-gib',type=int,required=True)
    for name in ('submit','resume','worker','results','progress'):
        a = sub.add_parser(name); a.add_argument('--root',required=True)
        if name in ('submit','resume'):
            a.add_argument('--authorize',required=True)
        if name == 'worker':
            a.add_argument('--task',required=True)
    a = p.parse_args()
    from hlt_classification.luka_fullstat_seed_repeats import contracts as c
    if a.operation == 'prepare':
        from hlt_classification.luka_fullstat_seed_repeats.registration import create
        result = create(a.root,a.work_root,a.six_spec,a.multi_spec,a.project,a.commit,runtime=a.runtime,
            raw_container=a.raw_container,archive=a.archive,home_gib=a.home_gib,scratch_gib=a.scratch_gib,
            authorization=a.authorize)
        print('REGISTERED: '+result['content_hash']); return
    if a.operation in ('submit','resume'):
        from hlt_classification.luka_fullstat_seed_repeats.submission import submit
        result = submit(a.root,authorization=a.authorize,resume=a.operation == 'resume')
    elif a.operation == 'worker':
        from hlt_classification.luka_fullstat_seed_repeats.worker import run
        result = run(c.load(a.root),a.task)
    else:
        from hlt_classification.luka_fullstat_seed_repeats import reporting
        if a.operation == 'progress':
            reporting.progress(c.load(a.root)); return
        result = reporting.results(c.load(a.root))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
