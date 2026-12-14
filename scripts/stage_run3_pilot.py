"""Check the pilot locally. Add --upload to stage the verified subset on Oscar."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from hlt_classification.run3_pilot.transfer import stage, staged_manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=PROJECT / "artifacts/run3_scouting_pilot_v1/bundle")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--verify-staged", action="store_true",
                      help="Verify the transferred bundle on Oscar without opening SSH.")
    args = p.parse_args()
    if args.verify_staged:
        report = staged_manifest(args.bundle)
        print(f"Verified {len(report['shards'])} staged shards, manifest {report['content_hash']}")
        for role, counts in report["quotas"].items():
            print(f"{role} pairs: {sum(counts):,}")
    else:
        stage(args.bundle, args.upload)
