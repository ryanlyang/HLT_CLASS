"""Build a data-only source snapshot or export one frozen Oscar teacher."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from hlt_classification.data import cache_contracts as cache
from hlt_classification.run2_hydra import export, oscar
from hlt_classification.run2_inputs.membership import checked_path
from hlt_classification.run3_hydra import placement, registry


def snapshot(parent):
    """Capture just the worker and its project import closure, including runtime imports."""
    from hlt_classification.models import scouting_particle_transformer
    files = {Path(__file__).resolve(), Path(registry.__file__).with_name("registry.json"),
             PROJECT / "sbatch/run3_hydra_environment.sh",
             PROJECT / "sbatch/run2_hydra_bank.sh", Path(scouting_particle_transformer.__file__)}
    for name, module in tuple(sys.modules.items()):
        if name == "hlt_classification" or name.startswith("hlt_classification."):
            if getattr(module, "__file__", None):
                files.add(Path(module.__file__).resolve())
    payload = {p.relative_to(PROJECT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in files}
    manifest = dict(kind="run2_bank_export_v1", files={k: cache.sha256_bytes(v) for k, v in payload.items()})
    pin = cache.canonical_sha256(manifest)
    dest = checked_path(parent, pin)
    for name, value in payload.items():
        cache.atomic_publish_bytes(checked_path(dest, name), value)
    cache.write_immutable_json(checked_path(dest, "source.json"), manifest)
    export.verify_source(dest, pin)
    print("Source", pin, len(files), "files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("snapshot")
    build.add_argument("parent", type=Path)
    run = commands.add_parser("export")
    run.add_argument("base", type=Path)
    run.add_argument("source")
    run.add_argument("stage", choices=oscar.TEACHERS)
    run.add_argument("family", choices=placement.DEVICES)
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.parent)
    else:
        cache.require_sha256(args.source, name="source")
        export.export(args.base, args.source, args.stage, args.family)


if __name__ == "__main__":
    main()
