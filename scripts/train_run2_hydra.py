"""Snapshot, qualify, or execute one reviewed Run 2 fit. Never submits jobs."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/"src"))

from hlt_classification.data import cache_contracts as cache
from hlt_classification.run2_inputs.membership import checked_path
from hlt_classification.run2_hydra import runtime
from hlt_classification.run3_hydra import placement, registry


def snapshot(parent):
    # Physical TRAIN targets are imported lazily inside views.build.
    from hlt_classification.run2_hydra import physical
    files = {Path(__file__).resolve(), Path(physical.__file__),
             Path(registry.__file__).with_name("registry.json"),
             PROJECT/"sbatch/run3_hydra_environment.sh", PROJECT/"sbatch/run2_hydra_train.sh"}
    for name, module in tuple(sys.modules.items()):
        if name == "hlt_classification" or name.startswith("hlt_classification."):
            if getattr(module, "__file__", None):
                files.add(Path(module.__file__).resolve())
    payload = {p.relative_to(PROJECT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in files}
    doc = dict(kind=runtime.KIND, files={k: cache.sha256_bytes(v) for k, v in payload.items()})
    pin = cache.canonical_sha256(doc)
    dest = checked_path(parent, pin)
    for name, value in payload.items():
        cache.atomic_publish_bytes(checked_path(dest, name), value)
    cache.write_immutable_json(checked_path(dest, "source.json"), doc)
    runtime.verify_source(dest, pin)
    print("Source", pin, len(files), "files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    cmds.add_parser("snapshot").add_argument("parent", type=Path)
    q = cmds.add_parser("qualify")
    q.add_argument("source")
    q.add_argument("family", choices=placement.DEVICES)
    train = cmds.add_parser("fit")
    train.add_argument("source")
    train.add_argument("campaign")
    train.add_argument("key", choices=set(registry.FITS)-{"CONCAT", "DE050"})
    train.add_argument("commit")
    args = parser.parse_args()
    if args.mode == "snapshot":
        snapshot(args.parent)
    elif args.mode == "qualify":
        runtime.qualify(PROJECT, cache.require_sha256(args.source, name="source"), args.family)
    else:
        runtime.train(PROJECT, args.source, args.campaign, args.key, args.commit)


if __name__ == "__main__":
    main()
