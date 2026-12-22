"""Verify and stage three deterministic public JetClass-II IPSafe ladders on Hydra."""
import argparse
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
sys.path.insert(0,str(root/"scripts"))
from check_jetclass2_six_source import check
from hlt_classification.jetclass2_six import design, release


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("local","qualify","watch","submit","launch"))
    parser.add_argument("--commit")
    parser.add_argument("--authorize")
    args=parser.parse_args()
    full=args.action in ("submit","launch")
    if full and (not args.commit or args.authorize!=design.IP_AUTH):
        parser.error("IPSafe submission requires --commit and --authorize")
    path,key=release.build(ipsafe=True)
    check(path,args.commit,release=key)
    print("Run",design.BASE+"/runs/six_"+key[:16]+"_r1",flush=True)
    if args.action!="local":
        approval=(args.commit,args.authorize) if full else None
        release.transfer(path,key,"qualify" if args.action=="launch" else args.action,
                         approval,ipsafe=True)


if __name__=="__main__":
    main()
