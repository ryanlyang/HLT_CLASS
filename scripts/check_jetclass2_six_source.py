"""Check the qualified code against the checkout or a fetched origin/main commit.

The two supplied trigger assets and the generated split are checked by digest.
No commit, push, Slurm call or dataset read is performed here.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hlt_classification.jetclass2_six import contracts as c, design as cfg

RELEASE="6751f1bfbdfea13768e8f3fdf82eafbbc06bbdf9fcbeabd38450c15aa4170b2f"


def git(*args,**kwargs):
    return subprocess.check_output(["git",*args],cwd=ROOT,**kwargs)


def blobs(commit,names):
    cfg.require(re.fullmatch("[0-9a-f]{40}",commit),"Expected a full Git commit ID")
    git("merge-base","--is-ancestor",commit,"origin/main")
    import io
    requests="".join(commit+":"+n+"\n" for n in names).encode()
    data=io.BytesIO(git("cat-file","--batch",input=requests))
    for name in names:
        fields=data.readline().split()
        cfg.require(len(fields)==3 and fields[1]==b"blob","Missing committed file "+name)
        raw=data.read(int(fields[2]))
        cfg.require(data.read(1)==b"\n","Unexpected git cat-file response")
        yield name,raw


def check(path,commit=None,release=None):
    release=release or RELEASE
    with ZipFile(path) as z:
        sums=z.read("SHA256SUMS")
        cfg.require(c.digest(sums)==release,"Unexpected qualification snapshot")
        refs={}
        for line in sums.decode().splitlines():
            sha,name=line.split("  ")
            cfg.require(c.digest(z.read(name))==sha,"Damaged archive member "+name)
            refs[name]=sha
        cfg.require(set(z.namelist())==set(refs)|{"SHA256SUMS"},"Unknown member")
        code=sorted(n for n in refs if n.startswith(("src/","sbatch/","scripts/")))
        assets={"membership.json","recipe/make_trigger_view.py","recipe/trigger_track_model.npz"}
        cfg.require(set(refs)-set(code)==assets,"Unexpected release assets")
        values=blobs(commit,code) if commit else ((n,(ROOT/n).read_bytes()) for n in code)
        for name,raw in values:
            cfg.require(c.digest(raw.replace(b"\r\n",b"\n"))==refs[name],"Source differs "+name)
    print("Verified",len(code),"code files against",commit or "working tree")
    print("Verified archived recipe, track model and membership against release",release)
    if not commit:
        print("Working tree only. Pushed Git commit remains unverified.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--commit")
    parser.add_argument("--archive",type=Path,
                        default=ROOT/"artifacts/jc2_six_v1"/f"source_{RELEASE[:16]}.zip")
    args=parser.parse_args()
    check(args.archive,args.commit)
