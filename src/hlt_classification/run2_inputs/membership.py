"""Immutable six-class Run 2 row membership; scalar metadata only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import uproot

from ..data.cache_contracts import (
    atomic_publish_bytes, canonical_sha256, deterministic_npz_bytes, load_npz_arrays,
    sha256_file, validate_content_hash, with_content_hash, write_immutable_json,
)
from . import contracts as c, full_audit as audit

PREFIX = "RUN2_SIXCLASS_MEMBERSHIP_"
COUNTS = dict(train=4_507_526, validation=1_000_000, final_test=2_000_000)
EXPECTED_CLASSES = dict(zip(audit.NAMES, (6_349_444,229_586,229_949,229_550,230_083,238_914)))
AUDIT_SPEC = "69bc7f5d4644ee24b87fd911b94cc00e930304a0e4be9d9352392bd423f20704"
AUDIT_ROOT = "/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_5d9ded1048ff_r1"
OUTPUT = "/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1"
SEED = 12345
ROLES = ("train", "validation", "final_test", "unused")
ALLOCATION_ORDER = ("validation", "final_test", "train")
EXCLUDED = 255
SCALARS = ("jet_label", "hlt_matched", "jet_nparticles", "hlt_jet_nparticles", "jet_pt")
DTYPES = dict(jet_label=np.dtype("<i4"), hlt_matched=np.dtype("bool"),
              jet_nparticles=np.dtype("<i4"), hlt_jet_nparticles=np.dtype("<i4"),
              jet_pt=np.dtype("<f4"), labels=np.dtype("i1"), roles=np.dtype("u1"))


def record(kind, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+"/v1", schema_version=1, **fields))


def read(path, kind):
    obj = json.loads(Path(path).read_bytes())
    validate_content_hash(obj, expected_contract=PREFIX+kind+"/v1")
    return obj


def checked_path(root, name):
    root = Path(root).absolute()
    path = root/name
    if (root.resolve()!=root or path.resolve()!=path or path.is_symlink()
            or not path.is_relative_to(root)):
        raise ValueError("Redirected or unsafe membership path")
    return path


def authenticate_audit(root, *, expected_spec=None):
    root = Path(root).absolute()
    s = audit.read(checked_path(root,"audit_spec.json"),"SPEC")
    r = audit.read(checked_path(root,"report.json"),"REPORT")
    if expected_spec is not None and s["content_hash"]!=expected_spec:
        raise ValueError("Unexpected audit spec identity")
    validate_content_hash(s["inventory"], expected_contract=audit.PREFIX+"INVENTORY/v1")
    validate_content_hash(s["reference"], expected_contract="RUN2_AUDIT_REFERENCE/v1")
    validate_content_hash(s["input_contract"], expected_contract=c.CONTRACT)
    if (not r["complete"] or r["errors"] or r["unknown_raw_codes"] or r["duplicate_payloads"]
            or r["schema_count"]!=1 or r["parents"]!={"spec":s["content_hash"]}
            or r["input_contract"]!=s["input_contract"]
            or s["input_contract"]["content_hash"]!=c.contract()["content_hash"]
            or s["six_classes"]!=list(audit.NAMES)
            or s["raw_to_six"]!={str(k):v for k,v in audit.RAW_TO_SIX.items()}
            or r["source"]!=s["source"]):
        raise ValueError("Audit is incomplete or its scientific bindings differ")
    for ref in s["source"]["files"]:
        path = checked_path(s["project"],ref["path"])
        if path.stat().st_size!=ref["bytes"] or sha256_file(path)!=ref["sha256"]:
            raise ValueError("Audited source snapshot changed")
    refs = {x["path"]:x for x in s["inventory"]["files"]}
    if len(refs)!=len(s["inventory"]["files"]) or len({x["sha256"] for x in refs.values()})!=len(refs):
        raise ValueError("Duplicate source identity")
    rows = {}
    for row in r["files"]:
        validate_content_hash(row, expected_contract=audit.PREFIX+"FILE/v1")
        name = row["payload"]["path"]
        if (name in rows or row["payload"]!=refs.get(name)
                or row["parents"].get("spec")!=s["content_hash"] or row["unknown_raw_codes"]):
            raise ValueError("Audit file parent or payload differs")
        rows[name] = row
    if set(rows)!=set(refs):
        raise ValueError("Audit coverage differs")
    totals = {name:sum(row["six_class_counts"][name] for row in rows.values()) for name in audit.NAMES}
    if (totals!=r["totals"]["six_class_counts"]
            or sum(row["flow"]["raw"] for row in rows.values())!=r["totals"]["flow"]["raw"]):
        raise ValueError("Audit totals differ")
    return s,r,rows


def apportion(total, capacities):
    """Exact integer Hamilton quotas, with class-index tie breaking."""
    caps = np.asarray(capacities, dtype=np.int64)
    if (type(total) is not int or total<0 or caps.ndim!=1 or np.any(caps<0)
            or total>int(caps.sum())):
        raise ValueError("Invalid quota budget")
    if not caps.sum():
        return np.zeros_like(caps)
    numerators = caps*total
    quotas = numerators//caps.sum()
    order = np.lexsort((np.arange(len(caps)), -(numerators % caps.sum())))
    quotas[order[:total-int(quotas.sum())]] += 1
    if np.any(quotas>caps) or int(quotas.sum())!=total:
        raise ValueError("Quota allocation failed")
    return quotas


def class_labels(arrays):
    n = len(arrays["jet_label"])
    for name in SCALARS:
        x = np.asarray(arrays[name])
        if (x.shape!=(n,) or x.dtype.kind not in ("biuf")
                or (name!="jet_pt" and not np.isfinite(x).all())):
            raise ValueError("Invalid scalar vector: "+name)
    if (arrays["hlt_matched"].dtype!=bool or arrays["jet_label"].dtype.kind not in "iu"
            or any(arrays[k].dtype.kind not in "iu" or np.any(arrays[k]<0)
                   for k in ("jet_nparticles","hlt_jet_nparticles"))
            or not set(np.unique(arrays["jet_label"]).tolist()) <= audit.KNOWN_CODES):
        raise ValueError("Unknown label or invalid match/multiplicity")
    keep = arrays["hlt_matched"] & (arrays["jet_nparticles"]>0) & (arrays["hlt_jet_nparticles"]>0)
    if np.any(arrays["jet_pt"][keep]<=0) or not np.isfinite(arrays["jet_pt"][keep]).all():
        raise ValueError("Invalid matched jet pT")
    labels = np.full(n,-1,np.int8)
    for raw,name in audit.RAW_TO_SIX.items():
        labels[keep & (arrays["jet_label"]==raw)] = audit.NAMES.index(name)
    return labels


def population(files):
    """Path-independent identity and canonical file order."""
    ordered = sorted(files, key=lambda r:r["sha256"])
    if len({r["sha256"] for r in ordered})!=len(ordered):
        raise ValueError("Duplicate payload identity")
    value = dict(domain=PREFIX+"POPULATION/v1", files=[dict(sha256=r["sha256"],rows=r["rows"])
                 for r in ordered], eligibility="known_six_raw_label_and_hlt_matched_and_both_nonempty",
                 classes=list(audit.NAMES),raw_to_six={str(k):v for k,v in audit.RAW_TO_SIX.items()})
    return canonical_sha256(value),ordered


def partition(files, labels_by_sha, counts, seed):
    if (set(counts)!=set(COUNTS) or any(type(x) is not int or x<0 for x in counts.values())
            or type(seed) is not int or not 0<=seed<2**64):
        raise ValueError("Invalid split sizes or seed")
    identity,ordered = population(files)
    for f in ordered:
        x = labels_by_sha[f["sha256"]]
        if x.shape!=(f["rows"],) or x.dtype!=np.int8 or np.any((x<-1)|(x>=len(audit.NAMES))):
            raise ValueError("Invalid population labels")
    labels = np.concatenate([labels_by_sha[f["sha256"]] for f in ordered])
    remaining = np.bincount(labels[labels>=0], minlength=len(audit.NAMES))
    if sum(counts.values())>int(remaining.sum()):
        raise ValueError("Split budgets exceed eligible population")
    quotas = {}
    for role in ALLOCATION_ORDER:
        quotas[role] = apportion(counts[role],remaining)
        remaining -= quotas[role]
    quotas["unused"] = remaining
    roles = np.full(len(labels),EXCLUDED,np.uint8)
    for cls in range(len(audit.NAMES)):
        key = canonical_sha256(dict(domain=PREFIX+"CLASS_PERMUTATION/v1",population=identity,
                                    seed=seed,class_id=cls))
        rng = np.random.Generator(np.random.PCG64(int(key,16)))
        indices = rng.permutation(np.flatnonzero(labels==cls))
        offset = 0
        for role in (*ALLOCATION_ORDER,"unused"):
            end = offset+int(quotas[role][cls])
            roles[indices[offset:end]] = ROLES.index(role)
            offset = end
        if offset!=len(indices):
            raise ValueError("Incomplete assignment")
    result,offset = {},0
    for f in ordered:
        result[f["sha256"]] = roles[offset:offset+f["rows"]]
        offset += f["rows"]
    return result,{r:q.tolist() for r,q in quotas.items()}


def source(project):
    release = json.loads(checked_path(project,"release_manifest.json").read_bytes())
    validate_content_hash(release,expected_contract=PREFIX+"SOURCE/v1")
    for ref in release["files"]:
        p = checked_path(project,ref["path"])
        if p.stat().st_size!=ref["bytes"] or sha256_file(p)!=ref["sha256"]:
            raise ValueError("Membership source snapshot changed")
    return release["content_hash"]


def register(audit_root, output, project, *, counts=None, seed=SEED, expected_audit_spec=None):
    counts = COUNTS if counts is None else counts
    s,r,rows = authenticate_audit(audit_root,expected_spec=expected_audit_spec)
    files = [dict(**row["payload"],rows=row["flow"]["raw"],tree=row["tree"])
             for row in rows.values()]
    identity,files = population(files)
    # Validate all budgets and materialize exact class quotas before publication.
    remaining = np.array([r["totals"]["six_class_counts"][n] for n in audit.NAMES],np.int64)
    if (set(counts)!=set(COUNTS) or any(type(x) is not int or x<0 for x in counts.values())
            or type(seed) is not int or not 0<=seed<2**64):
        raise ValueError("Invalid split sizes or seed")
    for role in ALLOCATION_ORDER:
        remaining -= apportion(counts[role],remaining)
    policy = record("POLICY",parents=dict(audit_spec=s["content_hash"],audit_report=r["content_hash"]),
                    population=identity,counts=counts,seed=seed,classes=list(audit.NAMES),
                    raw_to_six={str(k):v for k,v in audit.RAW_TO_SIX.items()},
                    algorithm="class_PCG64_permutation_sequential_Hamilton_v1",
                    allocation_order=list(ALLOCATION_ORDER),roles=list(ROLES),excluded=EXCLUDED,
                    numpy_version=np.__version__,pt_selection=None,class_resampling=False,
                    event_independence_verified=False,final_test_inference_sealed=True)
    output,project = Path(output).absolute(),Path(project).absolute()
    checked_path(output,"policy.json")
    release = source(project)
    if project!=checked_path(output,"attempts/"+release+"/tools"):
        raise ValueError("Source must live in its canonical isolated attempt")
    write_immutable_json(output/"policy.json",policy)
    spec = record("SPEC",parents=dict(policy=policy["content_hash"],source=release),
                  policy=policy,files=files,input_contract=s["input_contract"],audit_root=str(Path(audit_root).absolute()),
                  audit_spec_sha256=sha256_file(Path(audit_root)/"audit_spec.json"),
                  audit_report_sha256=sha256_file(Path(audit_root)/"report.json"),
                  raw=s["inventory"]["raw"],project=str(project),output=str(output),
                  scalar_branches=list(SCALARS),particle_reads=False,model_inference=False)
    path = project.parent/"freeze_spec.json"
    write_immutable_json(path,spec)
    return path,spec


def scan_scalars(spec, audit_rows):
    result = {}
    for i,ref in enumerate(spec["files"],1):
        path = checked_path(spec["raw"],ref["path"])
        before = path.stat()
        if before.st_size!=ref["bytes"] or sha256_file(path)!=ref["sha256"]:
            raise ValueError("ROOT payload checksum differs: "+ref["path"])
        with uproot.open(path,num_workers=1) as f:
            tree = f[ref["tree"]]
            if tree.num_entries!=ref["rows"]:
                raise ValueError("ROOT entry count changed")
            arrays = tree.arrays(list(SCALARS),library="np")
        labels = class_labels(arrays)
        row = audit_rows[ref["path"]]
        if ({n:int(np.count_nonzero(labels==j)) for j,n in enumerate(audit.NAMES)}!=row["six_class_counts"]
                or audit._counter(arrays["jet_label"])!=row["raw_label_counts"]):
            raise ValueError("Scalar population differs from completed input audit")
        now = path.stat()
        if (before.st_size,before.st_mtime_ns)!=(now.st_size,now.st_mtime_ns):
            raise ValueError("ROOT payload changed during scalar scan")
        result[ref["sha256"]] = {k:np.asarray(arrays[k],dtype=DTYPES[k]) for k in SCALARS}
        result[ref["sha256"]]["labels"] = labels
        print(f"Authenticated scalar membership {i}/{len(spec['files'])}: {ref['path']}",flush=True)
    return result


def identity_hashes(files, arrays):
    digests = {r:hashlib.sha256((PREFIX+"IDENTITY_SEQUENCE/v1\0"+r+"\0").encode()) for r in ROLES}
    for ref in sorted(files,key=lambda r:r["sha256"]):
        roles = arrays[ref["sha256"]]["roles"]
        for i,role in enumerate(ROLES):
            # Fixed 40-byte identity: 32 payload-hash bytes + uint64 little-endian entry.
            indices = np.flatnonzero(roles==i).astype("<u8")
            packed = np.empty(len(indices),dtype=[("payload","V32"),("entry","<u8")])
            packed["payload"] = np.void(bytes.fromhex(ref["sha256"]))
            packed["entry"] = indices
            digests[role].update(packed.tobytes())
    return {r:h.hexdigest() for r,h in digests.items()}


def verify(root):
    """Authenticate saved metadata; no ROOT or final-test particle access."""
    root = Path(root).absolute()
    m = read(checked_path(root,"membership_manifest.json"),"MANIFEST")
    p = read(checked_path(root,"policy.json"),"POLICY")
    if m["parents"]["policy"]!=p["content_hash"] or m["policy"]!=p:
        raise ValueError("Membership policy binding differs")
    execution = m["execution"]
    path = checked_path(root,execution["path"])
    if path.stat().st_size!=execution["bytes"] or sha256_file(path)!=execution["sha256"]:
        raise ValueError("Membership execution metadata checksum differs")
    s = read(path,"SPEC")
    if (s["content_hash"]!=m["parents"]["execution"] or s["policy"]!=p
            or s["input_contract"]!=m["input_contract"]
            or s["parents"]["source"]!=m["source_release"]
            or source(s["project"])!=m["source_release"]
            or [{k:v for k,v in f.items() if k!="membership"} for f in m["files"]]!=s["files"]):
        raise ValueError("Membership execution/source binding differs")
    if (not m["final_test_inference_sealed"] or m["particle_reads"] or m["model_inference"]
            or m["event_independence_verified"] or m["training_ready"]):
        raise ValueError("Unexpected scientific access or release claims")
    arrays = {}
    for ref in m["files"]:
        path = checked_path(root,ref["membership"]["path"])
        if path.stat().st_size!=ref["membership"]["bytes"] or sha256_file(path)!=ref["membership"]["sha256"]:
            raise ValueError("Membership payload checksum differs")
        a = load_npz_arrays(path)
        if set(a)!=set(DTYPES) or any(a[k].shape!=(ref["rows"],) or a[k].dtype!=v for k,v in DTYPES.items()):
            raise ValueError("Membership array schema differs")
        if not np.array_equal(class_labels(a),a["labels"]):
            raise ValueError("Saved eligibility differs")
        arrays[ref["sha256"]] = a
    if population(m["files"])[0]!=p["population"] or np.__version__!=p["numpy_version"]:
        raise ValueError("Population or numerical environment differs")
    expected,quotas = partition(m["files"],{k:a["labels"] for k,a in arrays.items()},p["counts"],p["seed"])
    if quotas!=m["class_quotas"] or any(not np.array_equal(a["roles"],expected[k]) for k,a in arrays.items()):
        raise ValueError("Deterministic assignment replay differs")
    if identity_hashes(m["files"],arrays)!=m["identity_sha256"]:
        raise ValueError("Split identity sequence differs")
    for role,count in m["counts"].items():
        actual = sum(np.count_nonzero(a["roles"]==ROLES.index(role)) for a in arrays.values())
        if int(actual)!=count:
            raise ValueError("Saved role count differs")
    if (m["raw_rows"]!=sum(r["rows"] for r in m["files"])
            or m["eligible_rows"]!=sum(m["counts"].values())
            or m["excluded_rows"]!=m["raw_rows"]-m["eligible_rows"]
            or any(m["counts"][r]!=n for r,n in p["counts"].items())):
        raise ValueError("Saved population totals differ")
    return m


def ordinary_indices(arrays, role):
    if role not in ("train","validation"):
        raise PermissionError("Final-test membership requires a separate locked evaluation path")
    return np.flatnonzero(arrays["roles"]==ROLES.index(role))


def run(spec_path, *, expected_hash):
    spec = read(spec_path,"SPEC")
    p = spec["policy"]
    validate_content_hash(p,expected_contract=PREFIX+"POLICY/v1")
    if (spec["content_hash"]!=expected_hash or source(spec["project"])!=spec["parents"]["source"]
            or not Path(__file__).resolve().is_relative_to(Path(spec["project"]).resolve())
            or np.__version__!=p["numpy_version"]):
        raise ValueError("Execution source/spec/environment binding differs")
    root = Path(spec["output"])
    if read(root/"policy.json","POLICY")!=p:
        raise ValueError("Canonical frozen policy differs")
    for filename,key in (("audit_spec.json","audit_spec_sha256"),("report.json","audit_report_sha256")):
        if sha256_file(Path(spec["audit_root"])/filename)!=spec[key]:
            raise ValueError("Parent audit metadata changed")
    s,r,rows = authenticate_audit(spec["audit_root"],expected_spec=p["parents"]["audit_spec"])
    if (r["content_hash"]!=p["parents"]["audit_report"] or s["input_contract"]!=spec["input_contract"]
            or s["inventory"]["raw"]!=spec["raw"]):
        raise ValueError("Parent audit binding differs")
    if (root/"membership_manifest.json").exists():
        existing = verify(root)
        summarize(root,existing)
        return existing
    arrays = scan_scalars(spec,rows)
    roles,quotas = partition(spec["files"],{k:a["labels"] for k,a in arrays.items()},p["counts"],p["seed"])
    files = []
    for ref in spec["files"]:
        a = arrays[ref["sha256"]]
        a["roles"] = roles[ref["sha256"]]
        relative = "members/"+ref["sha256"]+".npz"
        path = checked_path(root,relative)
        atomic_publish_bytes(path,deterministic_npz_bytes(a))
        files.append(dict(**ref,membership=dict(path=relative,bytes=path.stat().st_size,sha256=sha256_file(path))))
    if source(spec["project"])!=spec["parents"]["source"]:
        raise ValueError("Source changed while freezing")
    counts = {role:sum(quotas[role]) for role in ROLES}
    m = record("MANIFEST",parents=dict(policy=p["content_hash"],execution=spec["content_hash"],
                                      input_audit=r["content_hash"]),policy=p,files=files,
               execution=dict(path=Path(spec_path).relative_to(root).as_posix(),
                              bytes=Path(spec_path).stat().st_size,sha256=sha256_file(spec_path)),
               counts=counts,class_quotas=quotas,identity_sha256=identity_hashes(files,arrays),
               raw_rows=sum(f["rows"] for f in files),eligible_rows=sum(counts.values()),
               excluded_rows=sum(int(np.count_nonzero(a["roles"]==EXCLUDED)) for a in arrays.values()),
               input_contract=spec["input_contract"],source_release=spec["parents"]["source"],
               environment=dict(python=sys.version,numpy=np.__version__,uproot=uproot.__version__),
               particle_reads=False,model_inference=False,training_ready=False,
               event_independence_verified=False,final_test_inference_sealed=True)
    write_immutable_json(root/"membership_manifest.json",m)
    del arrays,roles
    verify(root)
    summarize(root,m)
    return m


def summarize(root, m):
    quotas,counts = m["class_quotas"],m["counts"]
    lines = ["Frozen Run 2 six-class membership",f"Manifest: {m['content_hash']}",
             f"Raw rows: {m['raw_rows']:,}; eligible: {m['eligible_rows']:,}; excluded: {m['excluded_rows']:,}",
             "",f"{'Class':<8} {'TRAIN':>12} {'VALIDATION':>12} {'FINAL TEST':>12}"]
    lines += [f"{n:<8} {quotas['train'][i]:>12,} {quotas['validation'][i]:>12,} {quotas['final_test'][i]:>12,}"
              for i,n in enumerate(audit.NAMES)]
    lines += ["","Counts: "+json.dumps(counts,sort_keys=True),"Natural class proportions; no pT cut or resampling.",
              "Jet identities are disjoint. Event-level independence remains unverified (no event IDs).",
              "Only scalar metadata read; final-test inference remains sealed. No training or inference."]
    atomic_publish_bytes(Path(root)/"results.txt",("\n".join(lines)+"\n").encode())
    print("\n".join(lines),flush=True)
