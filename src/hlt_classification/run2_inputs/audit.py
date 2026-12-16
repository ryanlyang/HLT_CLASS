"""Stream both local development files through the explicit native input builders."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import sha256_file, validate_content_hash, with_content_hash, write_immutable_json
from ..jetclass2_delphes.inventory import latest_tree
from ..operations import run2_extra_features as source
from . import contracts as c, inputs


def _check(groups, rows, diagnostics, name):
    if not np.logical_or.reduce([g.mask.any(axis=(1,2)) for g in groups]).all():
        raise ValueError("No valid objects for a selected "+name+" jet")
    for i,g in enumerate(groups):
        if (len(g.features) != rows or g.mask.dtype != bool or g.vectors.shape[1] != 4
                or not np.isfinite(g.features).all() or not np.isfinite(g.vectors).all()):
            raise ValueError("Invalid packed "+name+" tensors")
        diagnostics[f"{name}_objects_{i}"] += int(g.mask.sum())


def _source():
    package = Path(__file__).resolve().parents[1]
    return [dict(path="src/hlt_classification/"+path.relative_to(package).as_posix(),
                 bytes=path.stat().st_size, sha256=sha256_file(path))
            for path in (Path(c.__file__), Path(inputs.__file__), Path(__file__))]


def inspect(folder, *, step_size=1024, output=None):
    folder = Path(folder)
    source_files = _source()
    manifest = json.loads((folder/"transfer.json").read_bytes())
    validate_content_hash(manifest, expected_contract=source.TRANSFER)
    if (manifest["source"] != source.SOURCE or manifest["host"] != source.HOST
            or [r["path"] for r in manifest["files"]] != list(source.MEMBERS)):
        raise ValueError("Unknown development source")
    if not 1 <= step_size <= 8192:
        raise ValueError("Use a bounded chunk size")
    rows = []
    for ref in manifest["files"]:
        path = folder/"raw"/ref["path"]
        if (path.is_symlink() or path.stat().st_size != ref["bytes"] or sha256_file(path) != ref["sha256"]):
            raise ValueError("Changed ROOT development file")
        diagnostics = Counter()
        flow = Counter()
        nonfinite = Counter()
        with uproot.open(path) as f:
            _,tree = latest_tree(f)
            for a in tree.iterate(step_size=step_size,library="ak",how=dict):
                n = len(a["hlt_matched"])
                for key,value in a.items():
                    if key.startswith(("part_","losttrack_","hlt_part_","sv_")):
                        count = int((~np.isfinite(ak.to_numpy(ak.flatten(value)))).sum())
                        if count:
                            nonfinite[key] += count
                matched = ak.to_numpy(a["hlt_matched"])
                if matched.dtype != bool:
                    raise ValueError("Expected a boolean HLT-match flag")
                populated = (ak.to_numpy(a["jet_nparticles"])>0)&(ak.to_numpy(a["hlt_jet_nparticles"])>0)
                keep = matched&populated
                flow["raw"] += n
                flow["excluded_unmatched"] += int((~matched).sum())
                flow["excluded_empty"] += int((matched&~populated).sum())
                flow["built"] += int(keep.sum())
                if not keep.any():
                    continue
                b = {k:v[keep] for k,v in a.items()}
                h = inputs.hlt(b,diagnostics)
                o = inputs.offline(b,diagnostics)
                _check(h,int(keep.sum()),diagnostics,"HLT")
                _check(o,int(keep.sum()),diagnostics,"OFFLINE")
                if flow["raw"] % 51200 < n:
                    print(ref["path"],f"{flow['raw']:,} raw rows checked",flush=True)
            if flow["raw"] != tree.num_entries:
                raise ValueError("Incomplete file scan")
        rows.append(dict(path=ref["path"],flow=dict(flow),diagnostics=dict(diagnostics),
                         raw_nonfinite_counts=dict(nonfinite)))
        print("Checked",ref["path"],dict(flow),flush=True)
    contract = c.contract()
    if source_files != _source():
        raise ValueError("Input builder source changed during the audit")
    result = with_content_hash(dict(contract="RUN2_EXTRA_FEATURES_INPUT_AUDIT/v1",schema_version=1,
                                    parents=dict(transfer=manifest["content_hash"],inputs=contract["content_hash"]),
                                    source=dict(kind="working_tree_file_hashes",files=source_files),
                                    input_contract=contract,files=rows,exact_producer_revision_verified=False,
                                    model_inference=False,split_assigned=False))
    write_immutable_json(folder/"inputs_audit.json" if output is None else Path(output),result)
    return result
