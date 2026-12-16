"""Download two new Run 2 development files and inspect their actual schema locally."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/"src"))


def main():
    from hlt_classification.operations.run2_extra_features import download, inspect_local
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--folder", type=Path,
                        default=PROJECT/"artifacts/datasets/run2_extrafeatures_20261214_dev_v1")
    args = parser.parse_args()
    if not args.inspect_only:
        download(args.folder)
    inspect_local(args.folder)


if __name__ == "__main__":
    main()
