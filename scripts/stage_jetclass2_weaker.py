"""Verify exact pushed code before the explicitly authorized four-ladder replacement."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from check_jetclass2_six_source import blobs
from hlt_classification.jetclass2_six import design as cfg, release, revision


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--commit",required=True)
    parser.add_argument("--authorize",choices=[revision.AUTH])
    parser.add_argument("--switch-pending",action="store_true")
    args=parser.parse_args()
    path,key=release.build()
    with ZipFile(path) as archive:
        names=sorted(n for n in archive.namelist() if n.startswith(("src/","scripts/","sbatch/")))
        for name,data in blobs(args.commit,names):
            cfg.require(archive.read(name)==data.replace(b"\r\n",b"\n"),"Wrong source "+name)
    print("Verified",len(names),"code files",args.commit,"release",key,flush=True)
    if args.authorize:
        release.transfer(path,key,"switch" if args.switch_pending else "qualify",(args.commit,args.authorize))


if __name__=="__main__":
    main()
