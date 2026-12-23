"""Qualify and resume only the 500k DirectW ladder on Hydra."""
import argparse
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"src"),str(root/"scripts")]
from check_jetclass2_six_source import check
from hlt_classification.jetclass2_six import design, release


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("local","qualify","watch","launch","submit"))
    p.add_argument("--commit")
    p.add_argument("--authorize",choices=[design.DIRECTW_AUTH])
    args=p.parse_args()
    full=args.action in ("submit","launch")
    if full and (not args.commit or not args.authorize):
        p.error("Full DirectW recovery requires --commit and --authorize")
    path,key=release.build()
    check(path,args.commit,release=key)
    print("Run",design.BASE+"/runs/six_"+key[:16]+"_r1/directw",flush=True)
    if args.action!="local":
        approval=(args.commit,args.authorize) if full else None
        release.transfer(path,key,"qualify" if args.action=="launch" else args.action,
                         approval,directw=True)


if __name__=="__main__":
    main()
