"""Run 2 campaign operator. Preview is local. Dry run never creates Slurm jobs."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/"src"))


def main():
    from hlt_classification.run2_hydra import campaign, planning, release

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("preview")
    dry = commands.add_parser("dry-run")
    dry.add_argument("commit")
    dry.add_argument("--other-gib", type=int, required=True, help="Outstanding other project commitments")
    start = commands.add_parser("start")
    start.add_argument("review")
    start.add_argument("commit")
    start.add_argument("--approve", required=True)
    for mode in ("status", "advance", "retry", "adopt", "confirm-rejection", "execute", "wake"):
        sub = commands.add_parser(mode)
        sub.add_argument("campaign")
        sub.add_argument("commit")
        if mode not in ("status", "advance"):
            sub.add_argument("key")
            if mode != "retry":
                sub.add_argument("n", type=int)
            if mode in ("retry", "adopt"):
                sub.add_argument("job")
            if mode in ("adopt", "confirm-rejection"):
                sub.add_argument("--wake", action="store_true")

    opts = vars(parser.parse_args())
    mode = opts.pop("mode")
    if mode == "preview":
        result = planning.preview()
    elif mode == "dry-run":
        doc = release.dry_run(PROJECT, **opts)
        result = dict(review=doc["content_hash"], campaign=doc["parents"]["spec"],
                      requests=len(doc["plan"]["commands"]), tested_shapes=len(doc["tests"]),
                      first=doc["plan"]["first"], available=doc["available"],
                      miniature=campaign.production_evidence(doc))
    elif mode == "start":
        result = campaign.launch(opts["review"], opts["commit"], opts["approve"])
    else:
        result = campaign.operate(mode=mode, **opts)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
