#!/usr/bin/env python3
"""Thin CLI for the explicitly locked original FullStat final-test ensemble."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('prepare')
    for name in ('root', 'six-spec', 'project', 'commit', 'runtime', 'authorize'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--quota-gib', type=int, required=True)
    p.add_argument('--raw-container', help='Restored original container containing raw/; authenticated against the foundation')
    for op in ('submit', 'resume', 'infer', 'report', 'results'):
        p = sub.add_parser(op)
        p.add_argument('--root', required=True)
        if op in ('submit', 'resume'):
            p.add_argument('--authorize', required=True)
    a = parser.parse_args()
    if a.operation == 'prepare':
        from hlt_classification.luka_fullstat_ensemble_test.registration import create
        result = create(a.root, a.six_spec, a.project, a.commit, runtime=a.runtime,
                        quota_gib=a.quota_gib, authorization=a.authorize, raw_container=a.raw_container)
        print('FINALISTS LOCKED '+result['content_hash'], flush=True)
    elif a.operation in ('submit', 'resume'):
        from hlt_classification.luka_fullstat_ensemble_test.submission import submit
        print(json.dumps(submit(a.root, authorization=a.authorize, resume=a.operation == 'resume'), indent=2))
    elif a.operation == 'infer':
        from hlt_classification.luka_fullstat_ensemble_test.inference import run
        run(a.root)
    elif a.operation == 'report':
        from hlt_classification.luka_fullstat_ensemble_test.reporting import run
        run(a.root)
    else:
        from pathlib import Path
        from hlt_classification.luka_fullstat_ensemble_test.contracts import read
        from hlt_classification.luka_fullstat_ensemble_test.reporting import tables
        print(tables(read(Path(a.root)/'report.json', 'REPORT')))


if __name__ == '__main__':
    main()
