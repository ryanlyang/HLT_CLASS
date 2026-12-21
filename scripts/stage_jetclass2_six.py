"""Build locally, qualify on Hydra or reconnect to qualification."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from hlt_classification.jetclass2_six.release import stage

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("local","qualify","watch"))
    stage(parser.parse_args().action)
