#!/usr/bin/env python3
"""Explore five saved FullStat students using validation predictions only."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    from hlt_classification.operations.fullstat_ensemble_sweep import run
    run(args.checkpoints, args.output, workers=args.workers, resume=args.resume)


if __name__ == '__main__':
    main()
