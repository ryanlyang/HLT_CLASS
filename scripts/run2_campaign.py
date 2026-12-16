"""Thin Oscar entry point for the frozen Run2 five-model campaign."""
import argparse
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main():
    from hlt_classification.run2_campaign import oscar, contracts as c
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("queue")
    q.add_argument("commit")
    q.add_argument("mode",choices=("mini","full","recover"))
    q.add_argument("run")
    q.add_argument("home_gib",type=int)
    q.add_argument("scratch_gib",type=int)
    q.add_argument("--attempt",type=int,default=1)
    q.add_argument("--execute")
    q.add_argument("--reuse-prepared",type=Path)
    q.add_argument("--preparation-report",type=Path)
    q.add_argument("--recovery-root",type=Path)
    w=sub.add_parser("worker")
    w.add_argument("root",type=Path)
    w.add_argument("task")
    w.add_argument("attempt",type=int)
    probe=sub.add_parser("restart-probe")
    probe.add_argument("root",type=Path)
    probe.add_argument("attempt",type=int)
    r=sub.add_parser("results")
    r.add_argument("root",type=Path)
    r.add_argument("--epochs",action="store_true")
    r.add_argument("--readout",choices=("raw","ema","both"),default="both")
    x=p.parse_args()
    if x.action=="queue":
        spec=oscar.specification(x.commit,x.mode,x.run,reuse_prepared=x.reuse_prepared,
                                preparation_report=x.preparation_report,recovery_root=x.recovery_root)
        oscar.submit(spec,x.home_gib,x.scratch_gib,x.attempt,x.execute)
    elif x.action=="worker":
        oscar.worker(x.root,x.task,x.attempt)
    elif x.action=="restart-probe":
        oscar.restart_probe(x.root,x.attempt)
    else:
        from hlt_classification.run2_campaign.reporting import show
        show(x.root,epochs=x.epochs,readout=x.readout)


if __name__=="__main__":
    main()
