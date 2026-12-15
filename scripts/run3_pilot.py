"""Review, submit or execute the paired Run 3 Scouting development pilot."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from hlt_classification.run3_pilot import oscar
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("queue")
    plan.add_argument("commit")
    plan.add_argument("mode", choices=["mini", "pilot"])
    plan.add_argument("run")
    plan.add_argument("home_gib", type=int)
    plan.add_argument("scratch_gib", type=int)
    plan.add_argument("--attempt", type=int, default=1)
    plan.add_argument("--class-balanced", action="store_true",
                      help="Fresh five-fit campaign with 100,000 TRAIN draws per class per full epoch.")
    plan.add_argument("--execute", metavar="REVIEWED_PLAN_SHA256")
    worker = sub.add_parser("worker")
    worker.add_argument("root", type=Path)
    worker.add_argument("task")
    worker.add_argument("attempt", type=int)
    args = parser.parse_args()
    if args.action == "queue":
        spec = oscar.specification(args.commit, args.mode, args.run, args.class_balanced)
        oscar.submit(spec, args.home_gib, args.scratch_gib, args.attempt, args.execute)
    else:
        oscar.worker(args.root, args.task, args.attempt)


if __name__ == "__main__":
    main()
