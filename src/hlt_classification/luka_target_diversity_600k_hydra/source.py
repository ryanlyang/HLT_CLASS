"""Transitive internal source inventory, clean/pushed execution guard and licenses."""
from __future__ import annotations
import ast
from io import BytesIO
import importlib.util
from pathlib import Path
import subprocess

from hlt_classification.data.cache_contracts import sha256_file
from . import contracts as c


def git(project, *args):
    return subprocess.check_output(["git","-C",str(project),*args],text=True).strip()


def consumed_files(project):
    project = Path(project).resolve()
    package = project/"src/hlt_classification/luka_target_diversity_600k_hydra"
    pending = list(package.glob("*.py")); seen = set()
    def internal(name):
        if not name.startswith("hlt_classification"): return []
        path = project/"src"/name.replace(".","/")
        return [p for p in (path.with_suffix(".py"),path/"__init__.py") if p.is_file()]
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        if project not in path.parents: raise ValueError("Source inventory escaped project")
        seen.add(path)
        module = path.relative_to(project/"src").with_suffix("").as_posix().replace("/",".")
        package_name = module.removesuffix(".__init__") if path.name == "__init__.py" else module.rsplit(".",1)[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            names = []
            if isinstance(node,ast.Import): names = [x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom):
                name = importlib.util.resolve_name("."*node.level+(node.module or ""),package_name) if node.level else node.module or ""
                names = [name]+[name+"."+x.name for x in node.names]
            elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr == "import_module":
                if node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str): names = [node.args[0].value]
            for name in names: pending.extend(internal(name))
    seen.add(package/"registry.json")
    if (package/"donors.json").is_file(): seen.add(package/"donors.json")
    seen.add(project/"pyproject.toml")
    for name in ("docs/plans/LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md",
                 "docs/contracts/LUKA_TARGET_DIVERSITY_600K_HYDRA.md"):
        if (project/name).is_file(): seen.add(project/name)
    for pattern in ("scripts/luka_target_diversity_600k_hydra*","scripts/launch_luka_target_diversity_600k_hydra*",
                    "sbatch/*target_diversity_600k_hydra*"):
        seen.update(project.glob(pattern))
    return {p.relative_to(project).as_posix():sha256_file(p) for p in sorted(seen)}


def snapshot(project, *, require_pushed=False, development=False):
    files = consumed_files(project)
    commit = git(project,"rev-parse","HEAD")
    mismatches = []
    import hashlib
    names = list(files)
    request = "".join(f"{commit}:{name}\n" for name in names).encode()
    proc = subprocess.run(["git","-C",str(project),"cat-file","--batch"],input=request,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    stream = BytesIO(proc.stdout)
    for name in names:
        header = stream.readline().split()
        if len(header) == 2 and header[-1] == b"missing":
            mismatches.append(name)
            continue
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError("Invalid Git batch-object response for "+name)
        blob = stream.read(int(header[2]))
        if stream.read(1) != b"\n": raise ValueError("Truncated Git object inventory")
        if hashlib.sha256(blob).hexdigest() != files[name]: mismatches.append(name)
    if stream.read(): raise ValueError("Unexpected Git object inventory suffix")
    if mismatches and not development:
        raise ValueError("Execution requires consumed bytes committed exactly: "+", ".join(mismatches))
    refs = [line.split()[1] for line in git(project,"ls-remote","--heads","origin").splitlines()
            if line.split()[0] == commit] if require_pushed else []
    if require_pushed and not refs: raise ValueError("Source commit has no authenticated remote-tracking containment")
    return c.artifact("SOURCE",technical=development,commit=commit,files=files,
        committed_exactly=not mismatches,uncommitted_consumed_files=mismatches,remote_containment=refs)


def verify(project, value, *, development=False):
    c.validate(value,"SOURCE",technical=development)
    current = snapshot(project,development=development)
    if current["commit"] != value["commit"] or current["files"] != value["files"]:
        raise ValueError("Consumed source drift")
    return value
