"""Two-file CERN development sample and a local Run 2 extra-feature audit."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import zlib

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import (
    atomic_publish_bytes, sha256_file, validate_content_hash, with_content_hash, write_immutable_json,
)
from ..jetclass2_delphes.inventory import latest_tree
from .luka_lowpt_qcd import _paths, _receive

HOST = "ryang@lxplus.cern.ch"
SOURCE = "/eos/user/l/llambrec/jetclass/output_20261214_extrafeatures"
MEMBERS = (
    "jetclass2/train_higgs2p/merged/ntuple_merged_0.root",
    "jetclass2sb/QCD_PT-170to300/merged/ntuple_merged_0.root",
)
TRANSFER = "LUKA_RUN2_EXTRA_FEATURES_DEV_TRANSFER/v1"
AUDIT = "LUKA_RUN2_EXTRA_FEATURES_DEV_AUDIT/v1"
GIB = 2**30


def _send(directory, members):
    """Self-contained read-only sender with exact selection and source-change detection."""
    import hashlib
    import json
    from pathlib import Path
    import sys

    root = Path(directory)
    def listing():
        records = []
        for name in members:
            path = root / name
            if not path.is_file():
                raise FileNotFoundError("CERN sample is not a readable regular file: " + str(path))
            # EOS may expose the same source through a mounted namespace alias.
            # Track its resolved target without requiring identical path spelling.
            stat = path.stat()
            records.append((name, stat.st_size, stat.st_mtime_ns, str(path.resolve())))
        return records

    before = listing()
    out = sys.stdout.buffer
    out.write(json.dumps([(name, size) for name, size, _, _ in before]).encode()+b"\n")
    out.flush()
    line = sys.stdin.buffer.readline()
    if not line:
        raise EOFError("No local transfer request")
    skip = json.loads(line)
    if not isinstance(skip, list) or len(set(skip)) != len(skip) or not set(skip) <= set(members):
        raise ValueError("Unexpected skip inventory")
    for name, size, _, _ in before:
        digest = hashlib.sha256()
        with (root/name).open("rb") as f:
            remaining = size
            while remaining:
                block = f.read(min(1024**2, remaining))
                if not block:
                    raise EOFError("CERN file shortened: " + name)
                remaining -= len(block)
                digest.update(block)
                if name not in skip:
                    out.write(block)
            if f.read(1):
                raise ValueError("CERN file grew: " + name)
        out.write(digest.digest())
        out.flush()
    if listing() != before:
        raise ValueError("CERN source changed during transfer")


def _command():
    program = inspect.getsource(_send) + f"\n_send({SOURCE!r},{MEMBERS!r})"
    payload = base64.b64encode(zlib.compress(program.encode())).decode()
    run = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{payload}')))"
    return ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6", HOST,
            shlex.join(["/usr/bin/python3", "-I", "-u", "-B", "-c", run])]


def download(folder):
    folder = Path(folder).resolve()
    raw = folder/"raw"
    raw.mkdir(parents=True, exist_ok=True)
    if raw.resolve() != raw:
        raise ValueError("Unexpected linked destination")
    print("Sign in to CERN in this window. Downloading exactly one Higgs and one low-pT QCD file.",
          flush=True)
    with subprocess.Popen(_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            line = proc.stdout.readline(1024**2)
            if not line.endswith(b"\n"):
                raise RuntimeError("CERN did not send an inventory. Check sign-in messages.")
            listing = json.loads(line)
            if [r[0] for r in listing] != list(MEMBERS):
                raise ValueError("Unregistered development sample")
            paths = _paths(raw, listing)
            skip = [name for name in MEMBERS if paths[name].exists()]
            size = sum(n for _, n in listing)
            needed = sum(n for name,n in listing if name not in skip)
            if shutil.disk_usage(raw).free < needed + 2*GIB:
                raise OSError("Insufficient local free space")
            print(f"Source lists two files, {size/GIB:.2f} GiB. Copying {needed/GIB:.2f} GiB.", flush=True)
            proc.stdin.write(json.dumps(skip).encode()+b"\n")
            proc.stdin.close()
            files = []
            for name,n in listing:
                sha = _receive(proc.stdout, paths[name], n, name in skip)
                files.append(dict(path=name, bytes=n, sha256=sha))
                print("VERIFIED " + name, flush=True)
            if proc.stdout.read(1) or proc.wait() != 0:
                raise RuntimeError("CERN transfer did not finish cleanly")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
    result = with_content_hash(dict(contract=TRANSFER, schema_version=1, source=SOURCE,
                                    host=HOST, files=files, bytes=size, purpose="development_schema_inspection"))
    atomic_publish_bytes(folder/"source.txt", (HOST+":"+SOURCE+"\n").encode())
    atomic_publish_bytes(folder/"source.sha256",
                         "".join(r["sha256"]+"  "+r["path"]+"\n" for r in files).encode())
    write_immutable_json(folder/"transfer.json", result)
    print("Two-file transfer complete.", flush=True)
    return result


def _quantiles(values):
    a = np.asarray(values)
    return dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max())) if len(a) else None


def _collections(arrays):
    groups = {}
    for prefix in ("part_", "pfcand_", "hlt_part_", "hlt_pfcand_", "scoutpfcand_",
                   "losttrack_", "losttracks_", "sv_", "hlt_sv_"):
        columns = {k[len(prefix):]: v for k,v in arrays.items() if k.startswith(prefix) and v.ndim == 2}
        if not columns:
            continue
        length = ak.to_numpy(ak.num(next(iter(columns.values())), axis=1))
        mismatch, nonfinite = [], {}
        for name,a in columns.items():
            if not np.array_equal(length, ak.to_numpy(ak.num(a, axis=1))):
                mismatch.append(name)
            flat = ak.to_numpy(ak.flatten(a, axis=1))
            if flat.dtype.kind in "fciu":
                nbad = int(np.count_nonzero(~np.isfinite(flat)))
                if nbad:
                    nonfinite[name] = nbad
        groups[prefix] = dict(fields=sorted(columns), lengths=_quantiles(length),
                               empty_jets=int((length==0).sum()), inconsistent_lengths=mismatch,
                               nonfinite=nonfinite)
    return groups


def _merge_probe(arrays, groups):
    """Verify a candidate merge on all shared fields, without inventing missing features."""
    pf = [p for p in ("pfcand_", "part_") if p in groups and p+"charge" in arrays]
    lt = [p for p in ("losttracks_", "losttrack_") if p in groups]
    if len(pf) != 1 or len(lt) != 1:
        return dict(status="needs_branch_mapping", pf_candidates=pf, losttrack_candidates=lt)
    pf, lt = pf[0], lt[0]
    if groups[pf]["inconsistent_lengths"] or groups[lt]["inconsistent_lengths"]:
        return dict(status="inconsistent_collection_lengths")
    common = sorted(set(groups[pf]["fields"]) & set(groups[lt]["fields"]))
    if not {"px","py"} <= set(common):
        return dict(status="needs_vector_mapping", shared_fields=common)
    mask = arrays[pf+"charge"] != 0
    joined = {k:ak.concatenate([arrays[pf+k][mask], arrays[lt+k]], axis=1) for k in common}
    marks = ak.concatenate([ak.zeros_like(arrays[pf+"charge"][mask], dtype=np.int8),
                            ak.ones_like(next(arrays[lt+k] for k in common), dtype=np.int8)], axis=1)
    pt = np.hypot(joined["px"], joined["py"])
    index = ak.argsort(pt, axis=-1, ascending=False, stable=True)
    sorted_fields = {k:a[index] for k,a in joined.items()}
    expected = ak.num(arrays[pf+"charge"][mask]) + ak.num(arrays[lt+common[0]])
    if (not bool(ak.all(ak.num(sorted_fields["px"]) == expected))
            or not bool(ak.all(ak.sum(marks[index],axis=1) == ak.num(arrays[lt+common[0]])))
            or not bool(ak.all(pt[index][:,1:] <= pt[index][:,:-1]))):
        raise ValueError("Candidate Offline merge failed alignment or pT order")
    return dict(status="shared_field_merge_passed", pf_prefix=pf, losttrack_prefix=lt,
                shared_fields=common, missing_in_losttracks=sorted(set(groups[pf]["fields"])-set(common)),
                charged_lengths=_quantiles(ak.to_numpy(ak.num(pt))),
                losttracks_retained_in_first_90=int(ak.sum(marks[index][:,:90])),
                losttracks_total=int(ak.sum(marks)),
                neutral_lengths=_quantiles(ak.to_numpy(ak.sum(~mask,axis=1))),
                scope="All shared fields only. Missing model features still require a mapping.")


def inspect_local(folder, sample_rows=2048):
    folder = Path(folder).resolve()
    manifest = json.loads((folder/"transfer.json").read_bytes())
    validate_content_hash(manifest, expected_contract=TRANSFER)
    if (manifest["source"] != SOURCE or manifest["host"] != HOST
            or tuple(r["path"] for r in manifest["files"]) != MEMBERS):
        raise ValueError("Unexpected CERN development source")
    reports = []
    for row in manifest["files"]:
        path = folder/"raw"/row["path"]
        if (path.is_symlink() or path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]):
            raise ValueError("Local ROOT payload differs")
        with uproot.open(path) as f:
            cycle, tree = latest_tree(f)
            names = tree.typenames()
            arrays = tree.arrays(entry_stop=sample_rows, library="ak", how=dict)
            groups = _collections(arrays)
            scalars = [k for k in ("jet_label", "hlt_matched", "jet_nparticles", "hlt_jet_nparticles",
                                   "jet_pt", "jet_eta") if k in names]
            labels = Counter()
            matched = 0
            counted = 0
            if scalars:
                for a in tree.iterate(scalars, step_size=100_000, library="np", how=dict):
                    counted += len(next(iter(a.values())))
                    if "jet_label" in a:
                        labels.update(map(int, a["jet_label"]))
                    if "hlt_matched" in a:
                        matched += int(np.count_nonzero(a["hlt_matched"]))
            reports.append(dict(path=row["path"], tree=cycle, entries=int(tree.num_entries),
                                branches=names, sample_rows=len(next(iter(arrays.values()))),
                                collections=groups, offline_merge=_merge_probe(arrays, groups),
                                raw_label_counts={str(k):v for k,v in sorted(labels.items())},
                                scalar_rows_counted=counted, hlt_matched=matched if "hlt_matched" in scalars else None))
        print(f"{row['path']} has {reports[-1]['entries']:,} rows and {len(names)} branches.", flush=True)
        print("Offline merge probe", reports[-1]["offline_merge"]["status"], flush=True)
    result = with_content_hash(dict(contract=AUDIT, schema_version=1,
                                    parents=dict(transfer=manifest["content_hash"]),
                                    files=reports, limitations=["Two files only.", "Units and label mapping not authenticated."],
                                    model_inference=False, split_assigned=False))
    write_immutable_json(folder/"inspection.json", result)
    print("Local inspection saved to", folder/"inspection.json", flush=True)
    return result
