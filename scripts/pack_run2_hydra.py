"""Pack development shards from Oscar ROOT files, or verify a staged copy by digest."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hlt_classification.run2_hydra import bundle, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw", type=Path, help="Registered raw ROOT directory")
    mode.add_argument("--verify", metavar="BUNDLE_SHA256", help="Pinned bundle content hash")
    args = parser.parse_args()
    if args.raw:
        doc = bundle.prepare(args.membership, args.selection, args.raw, args.output)
        print("Packed", doc["content_hash"])
    else:
        doc = verify.verify(args.membership, args.selection, args.output, args.verify)
        print("Verified", doc["content_hash"])
    print(doc["counts"], len(doc["shards"]), "shards",
          sum(s["bytes"] for s in doc["shards"]), "bytes")


if __name__ == "__main__":
    main()
