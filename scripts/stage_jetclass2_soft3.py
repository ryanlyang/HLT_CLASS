"""Package, qualify or launch only the 3M public SoftW development study."""
import argparse
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
sys.path.insert(0,str(root/"scripts"))
from check_jetclass2_six_source import check
from hlt_classification.jetclass2_six import contracts, design, membership, release


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("local","qualify","watch","submit","launch"))
    p.add_argument("--commit")
    p.add_argument("--authorize")
    p.add_argument("--retry",action="store_true",help="Resume only the failed 371613 branch")
    args=p.parse_args()
    full=args.action in ("submit","launch")
    token=design.RETRY_AUTH if args.retry else design.SCALE_AUTH
    if full and (not args.commit or args.authorize!=token):
        p.error("Full SoftW requires --commit and --authorize")
    folder=root/"artifacts/jc2_soft3"
    if args.action=="local":
        data=membership.freeze(root/"artifacts/jetclass2_public_v1/bundle",scaled=True)
        design.require(data["content_hash"]==design.SCALE_MEMBERSHIP,"Unexpected SoftW split")
        if not (folder/"membership.json").exists():
            contracts.atomic(folder/"membership.json",contracts.canonical(data))
    path,key=release.build(scaled=True)
    check(path,args.commit,release=key)
    print("Run",design.BASE+"/runs/six_"+key[:16]+"_r1",flush=True)
    if args.action!="local":
        action="qualify" if args.action=="launch" else args.action
        approval=(args.commit,args.authorize) if full else None
        release.transfer(path,key,action,approval,scaled=True,retry=args.retry)


if __name__=="__main__":
    main()
