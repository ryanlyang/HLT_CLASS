"""Prepare or verify the Run 2 3M Oscar teacher package without any job submission."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hlt_classification.run2_hydra import oscar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--membership", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--verify", metavar="EXPECTED_MANIFEST_DIGEST")
    args = parser.parse_args()
    sources = (args.membership, args.selection, args.snapshot)
    if args.verify is not None:
        if any(sources):
            parser.error("Destination verification takes only --output and --verify")
        doc = oscar.verify(args.output, args.verify)
    else:
        if not all(sources):
            parser.error("Preparation requires --membership, --selection and --snapshot")
        doc = oscar.prepare(*sources, args.output)
    print("Verified", doc["contract"], doc["content_hash"])
    for k, record in doc["models"].items():
        print(k, "RAW epoch", record["epoch"], "validation AUC", record["validation_auc"])
    print(len(doc["execution"]["fresh"]), "fresh fits. No jobs submitted.")


if __name__ == "__main__":
    main()
