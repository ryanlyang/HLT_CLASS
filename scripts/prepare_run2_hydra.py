"""Materialize or check the 3M/1M Run 2 development index. Scalar metadata only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hlt_classification.run2_hydra.development import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    doc = prepare(args.membership, args.output, verify_only=args.verify_only)
    print("Verified", doc["contract"], doc["content_hash"])
    for role, quota in doc["recipe"]["quotas"].items():
        print(role, sum(quota), quota, doc["identity_sha256"][role])
    print("Fit definitions", len(doc["recipe"]["fits"]), "No jobs submitted.")


if __name__ == "__main__":
    main()
