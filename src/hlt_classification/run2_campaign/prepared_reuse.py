"""Authenticate and rebind the completed first miniature's identical packed bytes."""
from __future__ import annotations

import ast
from copy import deepcopy
import os
from pathlib import Path
from time import monotonic

from . import contracts as c, data

PARENT_COMMIT="4044535263d988bef313fafb7e3e8c3a7b607028"


def producers(project):
    """Conservative inventory of cache builders and their repository dependencies."""
    project=Path(project)
    files=[project/"src/hlt_classification/data/cache_contracts.py",
           project/"src/hlt_classification/jetclass2_delphes/inventory.py",
           project/"src/hlt_classification/operations/run2_extra_features.py"]
    for folder in ("run2_inputs","run3_pilot","scouting"):
        files.extend((project/"src/hlt_classification"/folder).glob("*.py"))
    files.extend(project/"src/hlt_classification/run2_campaign"/p for p in ("contracts.py","views.py"))
    result={p.relative_to(project).as_posix():c.sha256_file(p) for p in sorted(files)}
    path=project/"src/hlt_classification/run2_campaign/data.py"
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    tree.body=[node for node in tree.body if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
               or node.name!="load"]
    result[path.relative_to(project).as_posix()+":excluding_load"]=c.canonical_sha256(ast.dump(tree))
    return result


def binding(parent_root, new_spec):
    """Build a deterministic proof; no particle decoding, cache mutation or GPU use."""
    from . import oscar
    parent_root=Path(parent_root)
    expected,expected_cache=oscar.locations(PARENT_COMMIT,"mini","r1")
    if parent_root!=expected or parent_root.resolve()!=parent_root:
        raise ValueError("Prepared reuse is limited to the original 40445352 miniature")
    parent=c.read(parent_root/"campaign_spec.json","SPEC")
    if (new_spec["recipe"]["mode"]!="mini" or parent["source"]["commit"]!=PARENT_COMMIT
            or parent["root"]!=str(parent_root) or parent["cache"]!=str(expected_cache)
            or parent["parents"]!={"membership":c.MEMBERSHIP}
            or any(parent[k]!=new_spec[k] for k in ("recipe","raw","foundation","environment"))):
        raise ValueError("Prepared reuse recipe, population, runtime or source differs")
    project=Path(parent["source"]["project"])
    git=["git","-C",str(project)]
    if (oscar._run(git+["rev-parse","HEAD"])!=PARENT_COMMIT
            or oscar._run(git+["status","--porcelain","--untracked-files=all"])
            or oscar._run(git+["rev-parse","HEAD^{tree}"])!=parent["source"]["tree"]
            or c.sha256_file(project/oscar.WORKER)!=parent["source"]["worker_sha256"]):
        raise ValueError("Original preparation checkout changed")
    oscar._run(git+["merge-base","--is-ancestor",PARENT_COMMIT,"origin/main"])
    inventory=producers(project)
    if inventory!=producers(new_spec["source"]["project"]):
        raise ValueError("Cache-producing code changed; prepare a fresh population")
    population=c.read(parent_root/"population.json","POPULATION",dict(spec=parent["content_hash"]))
    job=population["job"]
    oscar._accepted(parent,"prepare",job["attempt"],job["id"])
    oscar._terminal(job["id"],"prepare",success=True)
    # No old worker may still be using a partially committed miniature.
    ledger=c.read(parent_root/f"submit_{job['attempt']}"/"ledger.json","LEDGER",
                  dict(spec=parent["content_hash"]))
    for task,job_id in ledger["jobs"].items():
        oscar._accepted(parent,task,job["attempt"],job_id)
        oscar._terminal(job_id,task)
    return c.record("PREPARED_REUSE",dict(spec=parent["content_hash"],population=population["content_hash"]),
                    root=str(parent_root),cache=parent["cache"],source=parent["source"],
                    spec_payload=c.ref(parent_root/"campaign_spec.json"),
                    population_payload=c.ref(parent_root/"population.json"),
                    producer_equivalence=inventory,prepare_job=job)


def validate(spec):
    proof=spec["prepared_reuse"]
    expected=binding(proof["root"],spec)
    if (proof!=expected or spec["parents"]!={"membership":c.MEMBERSHIP,"prepared_reuse":proof["content_hash"]}):
        raise ValueError("Prepared reuse proof differs")
    root=Path(proof["root"])
    c.verified(root,proof["spec_payload"],"campaign_spec.json")
    c.verified(root,proof["population_payload"],"population.json")
    return c.read(root/"campaign_spec.json","SPEC"),c.read(root/"population.json","POPULATION")


def _safe(root, relative):
    return data.frozen.checked_path(root,relative)


def prepare(spec, *, job):
    start=monotonic()
    parent,population=validate(spec)
    proof=spec["prepared_reuse"]
    existing=Path(spec["root"])/"population.json"
    if existing.exists():
        saved=c.read(existing,"POPULATION",dict(spec=spec["content_hash"]))
        if (saved.get("reused_from")!=population["content_hash"] or saved.get("reuse_proof")!=proof["content_hash"]
                or saved.get("seconds")!=population["seconds"]):
            raise ValueError("Published reused population differs")
        for shard in saved["shards"]:
            data.verify_shard(spec,shard)
        return saved
    # Authenticate the complete old payload before linking any new cache path.
    for shard in population["shards"]:
        folder=_safe(Path(parent["cache"])/"shards",shard["name"])
        if c.read(folder/"shard.json","CACHE_SHARD")!=shard:
            raise ValueError("Original packed shard metadata differs")
        data.verify_shard(parent,shard)
    for view in c.LAYOUTS:
        stage=next(k for k,v in c.VIEWS.items() if v==view)
        for role in ("train","validation"):
            data.load(parent,population,stage,role)
    shards=[]
    for old in population["shards"]:
        folder=_safe(Path(spec["cache"])/"shards",old["name"])
        for row in old["roles"]:
            for view,ref,name in [(None,row["common"],"rows.npz")]+[
                    (v,ref,key+".npy") for v,a in row["views"].items() for key,ref in a.items()]:
                rel=Path("shards")/old["name"]/row["role"]
                if view is not None:
                    rel/=view
                source=c.verified(_safe(parent["cache"],rel),ref,name)
                target=_safe(spec["cache"],rel/name)
                target.parent.mkdir(parents=True,exist_ok=True)
                try:
                    os.link(source,target)
                except FileExistsError:
                    c.verified(target.parent,ref,name)
        fields=deepcopy({k:v for k,v in old.items() if k not in ("content_hash","contract","schema_version","parents")})
        fields["reused_from"]=old["content_hash"]
        fields["reuse_proof"]=proof["content_hash"]
        shard=c.publish(folder/"shard.json","CACHE_SHARD",
                        dict(spec=spec["content_hash"],membership=c.MEMBERSHIP),**fields)
        shards.append(data.verify_shard(spec,shard))
    fields=deepcopy({k:v for k,v in population.items() if k not in (
        "content_hash","contract","schema_version","parents","shards","job")})
    # Preserve the measured ROOT-builder timings for full resource projection.
    return c.publish(Path(spec["root"])/"population.json","POPULATION",dict(spec=spec["content_hash"]),
                     **fields,shards=shards,job=job,original_job=population["job"],
                     reused_from=population["content_hash"],reuse_proof=proof["content_hash"],
                     reuse_seconds=monotonic()-start)
