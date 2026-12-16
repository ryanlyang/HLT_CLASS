"""Register, freeze or verify scalar-only Run 2 six-class membership."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main():
    from hlt_classification.run2_inputs import membership as m
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--audit",type=Path,required=True)
    reg.add_argument("--output",type=Path,required=True)
    reg.add_argument("--audit-spec",required=True)
    run = sub.add_parser("run")
    run.add_argument("--spec",type=Path,required=True)
    run.add_argument("--spec-hash",required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--root",type=Path,required=True)
    x = p.parse_args()
    if x.action=="register":
        _,r,_ = m.authenticate_audit(x.audit,expected_spec=x.audit_spec)
        if r["totals"]["six_class_counts"]!=m.EXPECTED_CLASSES or r["totals"]["flow"]["raw"]!=8_081_321:
            raise ValueError("Production population differs from the accepted audit")
        path,s = m.register(x.audit,x.output,PROJECT,expected_audit_spec=x.audit_spec)
        print("MEMBERSHIP_REGISTERED",path,s["content_hash"],flush=True)
    elif x.action=="run":
        result = m.run(x.spec,expected_hash=x.spec_hash)
        print("MEMBERSHIP_COMPLETE",result["content_hash"],flush=True)
    else:
        result = m.verify(x.root)
        print("MEMBERSHIP_VERIFIED",result["content_hash"],flush=True)


if __name__=="__main__":
    main()
