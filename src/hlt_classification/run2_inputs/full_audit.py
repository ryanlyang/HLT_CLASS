"""Full unassigned Run 2 source audit, with bounded CPU workers and immutable evidence."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
import ast
import json
from pathlib import Path, PurePosixPath
import re
import sys

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import (
    canonical_sha256, sha256_file, validate_content_hash, with_content_hash, write_immutable_json,
)
from . import contracts as c, inputs

SOURCE = "/eos/user/l/llambrec/jetclass/output_20261214_extrafeatures"
DATASET = Path("/oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1")
EXPECTED_BYTES = 49_139_321_751
PT_POOLS = ("170to300","300to470","470to600","600to800","800to1000",
            "1000to1400","1400to1800","1800to2400","2400to3200","3200toInf")
EXPECTED_MEMBERS = tuple(sorted(
    [f"jetclass2/train_higgs2p/merged/ntuple_merged_{i}.root" for i in range(11)] +
    [f"jetclass2sb/QCD_PT-{pool}/merged/ntuple_merged_{i}.root"
     for pool in PT_POOLS for i in range(1 if pool=="170to300" else 2)]
))
NAMES = ("QCD","X_bb","X_cc","X_ss","X_qq","X_gg")
RAW_TO_SIX = dict(zip((0,1,2,3,9),NAMES[1:]))
RAW_TO_SIX.update({i:"QCD" for i in range(161,188)})
KNOWN_CODES = set(RAW_TO_SIX) | {10,11,12,13,14}
EDGES = (0,200,400,600,800,1000,1400,1800,2200,2600,3000,5000,10000,20000,1_000_000)
PREFIX = "RUN2_FULL_DATASET_AUDIT_"
LEGACY_SPEC_HASH = "6bef7a0d4ed8ed74b1b734aeae1502e5ed39f64d52bffe3a2c8917d53c87ff8f"
LEGACY_INPUT_HASH = "9ba4cbd08124f0ed4f795c5bc169ca4c1d64eb2a2886e92fc20420b27da08bbb"
LEGACY_INPUT_SOURCE = "5d4ff69e5cea227bf2fda87f5dc4030754e96ac0c3e7a739bd23a8c3c151d680"


def read(path, kind):
    obj = json.loads(Path(path).read_bytes())
    validate_content_hash(obj, expected_contract=PREFIX+kind+"/v1")
    return obj


def record(kind, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+"/v1",schema_version=1,**fields))


def checksums(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+([ *]?)(.+)", line)
        if not match:
            raise ValueError("Invalid checksum line in "+str(path))
        digest,_,name = match.groups()
        name = name.removeprefix("./").removeprefix("raw/")
        if name not in EXPECTED_MEMBERS or name in result:
            raise ValueError("Unexpected or duplicated checksum member: "+name)
        result[name] = digest.lower()
    if set(result) != set(EXPECTED_MEMBERS):
        raise ValueError("Checksum inventory does not contain the exact 30 expected ROOT files")
    return result


def _path(raw, name):
    path = raw/name
    if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Missing, linked or redirected ROOT file: "+str(path))
    return path


def inventory(container, *, checksum_path=None):
    root = Path(container).absolute()
    if root.is_symlink() or root.resolve() != root:
        raise ValueError("Expected the real dataset container")
    raw = root/"raw"
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError("Missing real raw directory")
    actual = sorted(p.relative_to(raw).as_posix() for p in raw.rglob("*.root"))
    if tuple(actual) != EXPECTED_MEMBERS:
        raise ValueError("ROOT inventory differs: missing="+str(sorted(set(EXPECTED_MEMBERS)-set(actual)))+
                         " extra="+str(sorted(set(actual)-set(EXPECTED_MEMBERS))))
    candidates = [Path(checksum_path)] if checksum_path else [
        p for folder in (root,raw) for p in folder.iterdir()
        if p.is_file() and not p.is_symlink() and
        ("sha" in p.name.lower() or "sum" in p.name.lower()) and p.stat().st_size < 1024*1024
    ]
    valid = []
    for path in sorted(candidates):
        try:
            values = checksums(path)
        except (ValueError,UnicodeError):
            if checksum_path:
                raise
        else:
            valid.append((path,values))
    if not valid:
        raise ValueError("No complete CERN SHA-256 list found in the container or raw directory")
    if any(values != valid[0][1] for _,values in valid):
        raise ValueError("Conflicting complete checksum manifests")
    sums,expected = valid[0]
    refs = []
    for name in EXPECTED_MEMBERS:
        p = _path(raw,name)
        refs.append(dict(path=name,bytes=p.stat().st_size,sha256=expected[name]))
    if sum(r["bytes"] for r in refs) != EXPECTED_BYTES:
        raise ValueError("Total ROOT bytes differ from the operator's verified transfer")
    return record("INVENTORY",parents={},container=str(root),raw=str(raw),upstream=SOURCE,
                  checksum_manifest=dict(path=str(sums),sha256=sha256_file(sums)),
                  source_manifest_provenance="operator_transferred_CERN_checksum_list",
                  expected_file_count=len(EXPECTED_MEMBERS),total_bytes=EXPECTED_BYTES,files=refs)


def source_snapshot(project):
    project = Path(project).resolve()
    files = []
    names = ("src/hlt_classification/__init__.py", "src/hlt_classification/data/__init__.py",
             "src/hlt_classification/scouting/__init__.py", "src/hlt_classification/run2_inputs/__init__.py",
             "src/hlt_classification/run2_inputs/full_audit.py", "src/hlt_classification/run2_inputs/contracts.py",
             "src/hlt_classification/run2_inputs/inputs.py", "src/hlt_classification/data/cache_contracts.py",
             "src/hlt_classification/data/schema.py", "src/hlt_classification/scouting/inputs.py",
             "src/hlt_classification/scouting/schema.py", "scripts/audit_run2_dataset.py")
    for path in sorted(project/name for name in names):
        files.append(dict(path=path.relative_to(project).as_posix(),bytes=path.stat().st_size,
                          sha256=sha256_file(path)))
    return dict(kind="isolated_source_snapshot",files=files)


def _non_sv_ast(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!="_sv"]
    return canonical_sha256(ast.dump(tree,include_attributes=False))


def reuse_proof(parent_root, inv):
    root = Path(parent_root).resolve()
    parent = read(root/"audit_spec.json","SPEC")
    report = read(root/"report.json","REPORT")
    if parent["content_hash"]!=LEGACY_SPEC_HASH or report["parents"]!={"spec":parent["content_hash"]}:
        raise ValueError("Not the exact registered parent audit")
    old = parent["input_contract"]
    validate_content_hash(old,expected_contract="RUN2_EXTRA_FEATURES_INPUTS/v2")
    if old["content_hash"]!=LEGACY_INPUT_HASH or c.CONTRACT!="RUN2_EXTRA_FEATURES_INPUTS/v3":
        raise ValueError("Unsupported input-contract reuse bridge")
    before = {k:v for k,v in old.items() if k not in ("contract","content_hash")}
    after = {k:v for k,v in c.contract().items() if k not in ("contract","content_hash","sv_mass_policy")}
    if canonical_sha256(before)!=canonical_sha256(after):
        raise ValueError("Non-SV feature or input definitions changed")
    if parent["inventory"]["files"]!=inv["files"] or parent["inventory"]["raw"]!=inv["raw"]:
        raise ValueError("Recovery ROOT inventory differs")
    if parent["raw_to_six"]!={str(k):v for k,v in RAW_TO_SIX.items()} or parent["pt_edges"]!=list(EDGES):
        raise ValueError("Recovery labels or diagnostic binning differs")
    if report["environment"]!={"python":sys.version,"packages":{
            k:importlib.metadata.version(k) for k in ("numpy","awkward","uproot")}}:
        raise ValueError("Numerical environment changed since the parent audit")
    old_project = Path(parent["project"])
    for ref in parent["source"]["files"]:
        path = old_project/ref["path"]
        if path.is_symlink() or path.stat().st_size!=ref["bytes"] or sha256_file(path)!=ref["sha256"]:
            raise ValueError("Parent source snapshot changed")
    old_input = old_project/"src/hlt_classification/run2_inputs/inputs.py"
    if sha256_file(old_input)!=LEGACY_INPUT_SOURCE or _non_sv_ast(old_input)!=_non_sv_ast(inputs.__file__):
        raise ValueError("Code outside the SV builder changed")
    if report["unknown_raw_codes"] or report["duplicate_payloads"]:
        raise ValueError("Parent has unresolved label or duplicate-payload diagnostics")
    passed = {}
    expected = {r["path"]:r for r in inv["files"]}
    for row in report["files"]:
        validate_content_hash(row,expected_contract=PREFIX+"FILE/v1")
        name = row["payload"]["path"]
        if name in passed or row["parents"]!={"spec":parent["content_hash"]} or row["payload"]!=expected.get(name):
            raise ValueError("Invalid completed parent file binding")
        passed[name] = row
    return record("REUSE_PROOF",parents=dict(previous_spec=parent["content_hash"],
                    previous_report=report["content_hash"],new_inputs=c.contract()["content_hash"]),
                  parent_spec=dict(path=str(root/"audit_spec.json"),sha256=sha256_file(root/"audit_spec.json")),
                  parent_report=dict(path=str(root/"report.json"),sha256=sha256_file(root/"report.json")),
                  positive_mass_equivalence="v2_success_implies_all_selected_SV_masses_nonnegative_and_v3_hypot_unchanged",
                  non_sv_code_sha256=_non_sv_ast(old_input),files=passed)


def create_spec(container, project, output, reference, *, workers=4, checksum_path=None, reuse_from=None):
    if workers not in (1,2,4):
        raise ValueError("Use one, two or four CPU workers")
    project,output = Path(project).resolve(),Path(output).absolute()
    inv = inventory(container,checksum_path=checksum_path)
    ref = json.loads(Path(reference).read_bytes())
    # Reference is the already authenticated two-file development schema.
    validate_content_hash(ref,expected_contract="RUN2_AUDIT_REFERENCE/v1")
    if ref.get("input_contract")!=c.contract()["content_hash"]:
        raise ValueError("Reference input mapping differs")
    registered = {r["path"]:r for r in inv["files"]}
    if any(registered.get(r["path"])!=r for r in ref["development_payloads"]):
        raise ValueError("Full dataset differs from the authenticated development payloads")
    source = source_snapshot(project)
    reuse = reuse_proof(reuse_from,inv) if reuse_from is not None else None
    spec = record("SPEC",parents=dict(inventory=inv["content_hash"],inputs=c.contract()["content_hash"],
                                     reference=ref["content_hash"],
                                     **({"reuse_proof":reuse["content_hash"]} if reuse else {})),
                  inventory=inv,input_contract=c.contract(),reference=ref,source=source,
                  project=str(project),output=str(output),workers=workers,step_size=1024,
                  reuse=reuse,
                  six_classes=list(NAMES),raw_to_six={str(k):v for k,v in RAW_TO_SIX.items()},
                  physics_label_mapping="provisional_JetClass2_numeric_codes",
                  label_source_commit="3a7a1355f4230b5790669286466080d7fa3b6794",
                  pt_edges=list(EDGES),training_selection_assigned=False,split_assigned=False,
                  model_inference=False,learned_statistics_fitted=False)
    write_immutable_json(output/"audit_spec.json",spec)
    return spec


def _counter(values):
    k,n = np.unique(values,return_counts=True)
    return {str(int(i)):int(j) for i,j in zip(k,n,strict=True)}


def _lengths(a):
    for prefix,scalar in (("part_","jet_nparticles"),("hlt_part_","hlt_jet_nparticles"),
                          ("losttrack_","nlosttrack"),("sv_","nsv")):
        fields = [k for k in a if k.startswith(prefix)]
        lengths = ak.to_numpy(ak.num(a[fields[0]]))
        for key in fields[1:]:
            if not np.array_equal(lengths,ak.to_numpy(ak.num(a[key]))):
                raise ValueError("Collection multiplicities disagree: "+key)
        if scalar in a and not np.array_equal(lengths,ak.to_numpy(a[scalar])):
            raise ValueError("Declared collection count differs: "+scalar)


def _packed(groups, name, counts):
    if not np.logical_or.reduce([g.mask.any(axis=(1,2)) for g in groups]).all():
        raise ValueError("No valid objects in selected "+name+" jet")
    for i,g in enumerate(groups):
        if not np.isfinite(g.features).all() or not np.isfinite(g.vectors).all() or g.mask.dtype!=bool:
            raise ValueError("Invalid "+name+" tensors")
        counts[f"{name}_retained_objects_{i}"] += int(g.mask.sum())
        counts[f"{name}_truncated_objects_{i}"] += int(np.maximum(g.raw_lengths-g.mask.shape[2],0).sum())


def scan_file(spec, ref):
    inv = spec["inventory"]
    path = _path(Path(inv["raw"]),ref["path"])
    before = path.stat()
    if before.st_size!=ref["bytes"] or sha256_file(path)!=ref["sha256"]:
        raise ValueError("ROOT checksum differs: "+ref["path"])
    destination = Path(spec["output"])/"files"/(ref["path"].replace("/","__")+".json")
    previous = (spec.get("reuse") or {}).get("files",{}).get(ref["path"])
    expected_parents = dict(spec=spec["content_hash"])
    if previous is not None:
        expected_parents["previous_file"] = previous["content_hash"]
    if destination.exists():
        saved = read(destination,"FILE")
        if saved["parents"] != expected_parents or saved["payload"]!=ref:
            raise ValueError("Stale completed file audit")
        return saved
    if previous is not None:
        validate_content_hash(previous,expected_contract=PREFIX+"FILE/v1")
        if previous["payload"]!=ref:
            raise ValueError("Reused file payload differs")
        now=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(now.st_size,now.st_mtime_ns):
            raise ValueError("Reused ROOT file changed while being authenticated")
        body = {k:v for k,v in previous.items() if k not in ("contract","schema_version","content_hash","parents")}
        body["reuse_proof"] = spec["reuse"]["content_hash"]
        result = record("FILE",parents=expected_parents,**body)
        write_immutable_json(destination,result)
        print("REUSED VERIFIED V2 FILE",ref["path"],flush=True)
        return result
    raw_counts,matched_counts,six_counts,flow,repairs,bad,scalars = (Counter() for _ in range(7))
    ranges = {n:dict(count=0,min=None,max=None,histogram=[0]*(len(EDGES)-1),outside=0) for n in NAMES}
    offset = 0
    with uproot.open(path, num_workers=1) as f:
        cycles = [k for k in f.keys(cycle=True,recursive=False) if k.rsplit(";",1)[0]=="tree"]
        if not cycles:
            raise ValueError("No ROOT tree")
        tree_key = max(cycles,key=lambda k:int(k.rsplit(";",1)[1]))
        tree = f[tree_key]
        types = dict(sorted(tree.typenames().items()))
        if types != spec["reference"]["branches"]:
            raise ValueError("Schema differs from the authenticated 127-branch reference: "+ref["path"])
        for a in tree.iterate(step_size=spec["step_size"],library="ak",how=dict):
            n = len(a["jet_label"])
            labels = ak.to_numpy(a["jet_label"])
            if labels.dtype.kind not in "iu" or labels.ndim!=1:
                raise ValueError("Invalid raw label vector")
            matched = ak.to_numpy(a["hlt_matched"])
            if matched.dtype!=bool:
                raise ValueError("Nonboolean HLT-match flag")
            try:
                _lengths(a)
                for key,value in a.items():
                    x = ak.to_numpy(ak.flatten(value)) if value.ndim==2 else ak.to_numpy(value)
                    count = int((~np.isfinite(x)).sum())
                    if count:
                        (bad if value.ndim==2 else scalars)[key] += count
                populated = (ak.to_numpy(a["jet_nparticles"])>0)&(ak.to_numpy(a["hlt_jet_nparticles"])>0)
                keep = matched&populated
                raw_counts.update(_counter(labels))
                matched_counts.update(_counter(labels[keep]))
                flow["raw"] += n
                flow["unmatched"] += int((~matched).sum())
                flow["matched_empty"] += int((matched&~populated).sum())
                flow["inputs_built"] += int(keep.sum())
                if keep.any():
                    b = {k:v[keep] for k,v in a.items()}
                    _packed(inputs.hlt(b,repairs),"HLT",repairs)
                    _packed(inputs.offline(b,repairs),"OFFLINE",repairs)
                    pt = ak.to_numpy(b["jet_pt"]).astype(float)
                    if not np.isfinite(pt).all() or np.any(pt<=0):
                        raise ValueError("Invalid selected Offline jet pT")
                    selected_labels = labels[keep]
                    for name in NAMES:
                        mask = np.isin(selected_labels,[k for k,v in RAW_TO_SIX.items() if v==name])
                        values = pt[mask]
                        if len(values):
                            six_counts[name] += len(values)
                            row = ranges[name]
                            row["count"] += len(values)
                            row["min"] = float(values.min()) if row["min"] is None else min(row["min"],float(values.min()))
                            row["max"] = float(values.max()) if row["max"] is None else max(row["max"],float(values.max()))
                            hist = np.histogram(values,EDGES)[0]
                            row["histogram"] = (np.array(row["histogram"])+hist).tolist()
                            row["outside"] += int(len(values)-hist.sum())
            except Exception as exc:
                raise ValueError(f"{ref['path']} rows [{offset},{offset+n}): {exc}") from exc
            offset += n
            if offset % 102400 < n:
                print(ref["path"],f"{offset:,}/{tree.num_entries:,} rows",flush=True)
        if offset != tree.num_entries:
            raise ValueError("Incomplete ROOT scan")
    after = path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("ROOT file changed while being audited")
    result = record("FILE",parents=dict(spec=spec["content_hash"]),payload=ref,tree=tree_key,
                    branch_count=len(types),schema_sha256=canonical_sha256(types),flow=dict(flow),
                    raw_label_counts=dict(raw_counts),matched_label_counts=dict(matched_counts),
                    six_class_counts={n:int(six_counts[n]) for n in NAMES},pt=ranges,
                    unknown_raw_codes=sorted(int(k) for k in raw_counts if int(k) not in KNOWN_CODES),
                    repairs=dict(repairs),raw_nonfinite_counts=dict(bad),scalar_nonfinite_counts=dict(scalars))
    write_immutable_json(destination,result)
    print("COMPLETE FILE",ref["path"],dict(flow),flush=True)
    return result


def run(spec_path, *, expected_hash=None):
    spec = read(spec_path,"SPEC")
    if expected_hash is not None and spec["content_hash"]!=expected_hash:
        raise ValueError("Execution-bound spec hash differs")
    validate_content_hash(spec["inventory"],expected_contract=PREFIX+"INVENTORY/v1")
    validate_content_hash(spec["reference"],expected_contract="RUN2_AUDIT_REFERENCE/v1")
    validate_content_hash(spec["input_contract"],expected_contract=c.CONTRACT)
    project = Path(spec["project"]).resolve()
    if any(not Path(m.__file__).resolve().is_relative_to(project) for m in (c,inputs)):
        raise ValueError("Loaded input adapters are outside the registered source snapshot")
    if (spec["input_contract"]["content_hash"]!=c.contract()["content_hash"]
            or spec["source"]!=source_snapshot(spec["project"])):
        raise ValueError("Input/source binding differs")
    if spec.get("reuse") is not None:
        validate_content_hash(spec["reuse"],expected_contract=PREFIX+"REUSE_PROOF/v1")
        for kind in ("parent_spec","parent_report"):
            ref = spec["reuse"][kind]
            if sha256_file(ref["path"])!=ref["sha256"]:
                raise ValueError("Parent metadata changed after recovery registration")
    rows,errors = [],[]
    refs = spec["inventory"]["files"]
    if spec["workers"]==1:
        for ref in refs:
            try:
                rows.append(scan_file(spec,ref))
            except Exception as exc:
                errors.append(dict(path=ref["path"],error=repr(exc)))
                print("FAILED FILE",ref["path"],str(exc),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=spec["workers"]) as pool:
            pending = {pool.submit(scan_file,spec,ref):ref for ref in refs}
            for future in as_completed(pending):
                try:
                    rows.append(future.result())
                except Exception as exc:
                    errors.append(dict(path=pending[future]["path"],error=repr(exc)))
                    print("FAILED FILE",pending[future]["path"],str(exc),flush=True)
    rows.sort(key=lambda r:r["payload"]["path"])
    errors.sort(key=lambda r:r["path"])
    if spec["source"]!=source_snapshot(spec["project"]):
        raise ValueError("Audit source changed while workers were running")
    totals = {}
    for key in ("flow","six_class_counts","raw_label_counts","matched_label_counts","repairs",
                "raw_nonfinite_counts","scalar_nonfinite_counts"):
        count = Counter()
        for row in rows:
            count.update(row[key])
        totals[key] = dict(count)
    unknown = sorted({v for row in rows for v in row["unknown_raw_codes"]})
    pt = {}
    for name in NAMES:
        values = [r["pt"][name] for r in rows if r["pt"][name]["count"]]
        pt[name] = dict(count=sum(r["count"] for r in values),
                        min=min((r["min"] for r in values),default=None),
                        max=max((r["max"] for r in values),default=None),
                        histogram=np.sum([r["histogram"] for r in values],axis=0).astype(int).tolist()
                            if values else [0]*(len(EDGES)-1),
                        outside=sum(r["outside"] for r in values))
    report = record("REPORT",parents=dict(spec=spec["content_hash"]),complete=len(rows)==len(refs) and not errors,
                    input_contract=spec["input_contract"],files=rows,errors=errors,totals=totals,
                    reused_file_count=sum("reuse_proof" in row for row in rows),
                    pt=pt,pt_edges=list(EDGES),
                    unknown_raw_codes=unknown,provisional_label_map_covers_observed_codes=not unknown,
                    schema_count=len({r["schema_sha256"] for r in rows}),
                    event_independence_verified=False,duplicate_payloads=[
                        [r["path"] for r in refs if r["sha256"]==digest]
                        for digest in sorted({r["sha256"] for r in refs})
                        if sum(r["sha256"]==digest for r in refs)>1],
                    model_inference=False,split_assigned=False,learned_statistics_fitted=False,
                    training_ready=False,source=spec["source"],
                    environment=dict(python=sys.version,packages={k:importlib.metadata.version(k)
                                                               for k in ("numpy","awkward","uproot")}))
    output = Path(spec["output"])
    write_immutable_json(output/"report.json",report)
    lines = ["Run 2 complete-source input audit",f"Files passed: {len(rows)}/{len(refs)}",
             f"Complete technical scan: {report['complete']}",
             f"Input contract: {c.CONTRACT}",f"Raw rows: {totals['flow'].get('raw',0):,}",
             f"Matched nonempty rows built: {totals['flow'].get('inputs_built',0):,}",
             "", "SIX-CLASS CANDIDATE COUNTS -- provisional raw-code mapping"]
    lines += [f"{n:<8} {totals['six_class_counts'].get(n,0):>12,}" for n in NAMES]
    lines += ["",f"Unknown raw codes: {unknown}",
              "All input-valid rows audited, including classes outside the six-class candidate set.",
              "No pT cut, class resampling, membership assignment, model inference or training.",
              "Exact producer and event independence remain unverified; this is not a training release."]
    if errors:
        lines += ["", "FILE ERRORS"]+[r["path"]+": "+r["error"] for r in errors]
    # Atomic immutable publication of the human summary.
    from ..data.cache_contracts import atomic_publish_bytes
    atomic_publish_bytes(output/"results.txt",("\n".join(lines)+"\n").encode())
    print("\n".join(lines),flush=True)
    if not report["complete"] or unknown or report["duplicate_payloads"]:
        raise RuntimeError("Audit found blocking integrity/input/label diagnostics; inspect report.json")
    return report

