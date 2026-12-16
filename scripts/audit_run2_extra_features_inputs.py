"""Check every row of the two local files using the declared Run 2 preprocessing."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main():
    from hlt_classification.run2_inputs.audit import inspect
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,
                   default=PROJECT/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1")
    p.add_argument("--output",type=Path,help="New immutable output path; defaults to inputs_audit.json in the sample folder")
    a=p.parse_args()
    result=inspect(a.folder,output=a.output)
    print("Input audit saved",a.output or a.folder/"inputs_audit.json",result["content_hash"],flush=True)


if __name__=="__main__":
    main()
