"""Read-only frozen metadata fetch or local real TRAIN forward/gradient mechanics."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

if __name__=="__main__":
    from hlt_classification.run2_campaign import probe
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    x=p.parse_args()
    if x.fetch:probe.fetch()
    else:
        result=probe.run(x.device)
        print("REAL TRAIN MECHANICS PASSED",result["content_hash"],flush=True)
