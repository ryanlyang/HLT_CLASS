"""Build or upload the isolated CPU audit source bundle to Oscar."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

if __name__=="__main__":
    from hlt_classification.run2_inputs.audit_oscar import stage
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upload",action="store_true")
    p.add_argument("--reuse-from",help="Exact previous Oscar audit root; preserves its completed checks")
    args=p.parse_args()
    stage(upload=args.upload,reuse_from=args.reuse_from)

