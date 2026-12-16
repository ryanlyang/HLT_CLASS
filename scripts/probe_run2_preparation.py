"""Review, submit or execute the CPU-only dense Run2 preparation benchmark."""
import argparse
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main():
    from hlt_classification.run2_campaign import preparation_probe_oscar as site
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    queue=sub.add_parser("queue")
    queue.add_argument("commit")
    queue.add_argument("run")
    queue.add_argument("home_gib",type=int)
    queue.add_argument("scratch_gib",type=int)
    queue.add_argument("--attempt",type=int,default=1)
    queue.add_argument("--execute")
    queue.add_argument("--workers",type=int,choices=(4,8),default=4)
    worker=sub.add_parser("worker")
    worker.add_argument("root",type=Path)
    worker.add_argument("attempt",type=int)
    args=parser.parse_args()
    if args.action=="queue":
        site.submit(site.specification(args.commit,args.run,workers=args.workers),args.home_gib,args.scratch_gib,args.attempt,args.execute)
    else:
        site.worker(args.root,args.attempt)


if __name__=="__main__":
    main()
