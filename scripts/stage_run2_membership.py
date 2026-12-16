"""Stage the accepted Run 2 six-class split and optionally submit its CPU freeze."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

if __name__=="__main__":
    from hlt_classification.run2_inputs.membership_oscar import stage
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upload",action="store_true")
    stage(upload=p.parse_args().upload)
