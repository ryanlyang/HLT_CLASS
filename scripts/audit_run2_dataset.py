"""Register or run the CPU-only full-source Run 2 audit."""
import argparse
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main():
    from hlt_classification.run2_inputs import full_audit as a
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    register=sub.add_parser("register")
    register.add_argument("--dataset",type=Path,required=True)
    register.add_argument("--output",type=Path,required=True)
    register.add_argument("--reference",type=Path,required=True)
    register.add_argument("--checksums",type=Path)
    register.add_argument("--workers",type=int,default=4)
    register.add_argument("--reuse-from",type=Path)
    run=sub.add_parser("run")
    run.add_argument("--spec",type=Path,required=True)
    run.add_argument("--spec-hash",required=True)
    x=p.parse_args()
    if x.action=="register":
        result=a.create_spec(x.dataset,PROJECT,x.output,x.reference,workers=x.workers,
                             checksum_path=x.checksums,reuse_from=x.reuse_from)
        print("REGISTERED",x.output/"audit_spec.json",result["content_hash"],flush=True)
    else:
        result=a.run(x.spec,expected_hash=x.spec_hash)
        print("AUDIT COMPLETE",result["content_hash"],flush=True)


if __name__=="__main__":
    main()

