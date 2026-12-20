"""Queue or execute whole-model continuation of the original Run2 full campaign."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from hlt_classification.run2_campaign import whole_recovery as r,contracts as c
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("queue")
    q.add_argument("commit");q.add_argument("parent",type=Path);q.add_argument("run")
    q.add_argument("home_gib",type=int);q.add_argument("scratch_gib",type=int)
    q.add_argument("--attempt",type=int,default=1);q.add_argument("--execute")
    w=sub.add_parser("worker")
    w.add_argument("root",type=Path);w.add_argument("stage");w.add_argument("attempt",type=int)
    x=p.parse_args()
    if x.action=="worker":
        return r.worker(x.root,x.stage,x.attempt)
    root=r.oscar.BASE/"checkpoints"/("run2_whole_recovery_"+x.commit[:8]+"_"+x.run)
    if (root/"recovery_spec.json").exists():
        spec=c.read(root/"recovery_spec.json","WHOLE_RECOVERY_SPEC")
        if spec["parent_root"]!=str(x.parent) or spec["source"]["commit"]!=x.commit:
            raise ValueError("Use the registered original campaign and commit")
    else:
        spec=r.specification(x.commit,x.parent,x.run)
    r.submit(spec,x.home_gib,x.scratch_gib,x.attempt,x.execute)


if __name__=="__main__":
    main()
