"""Create the six-class paired TRAIN and validation bundle locally."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def main():
    from hlt_classification.run3_pilot.data import prepare
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROJECT.parent / "data/ScoutingAK8_native_compact/2024/train")
    p.add_argument("--work", type=Path, default=PROJECT / "artifacts/run3_scouting_pilot_v1")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    prepare(args.data, args.work, args.workers)


if __name__ == "__main__":
    main()
