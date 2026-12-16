"""CPU-only dense preparation timing using unchanged production source workers.

Probe artifacts are technical evidence, never a training population or qualification.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import platform
from time import monotonic

import numpy as np

from . import contracts as c, data

PARENT_COMMIT="1c5b3dd5873dd6752b3093a8729966195c504db2"
WINDOWS_PER_CLASS=2
WORKERS=4
SUPPORTED_WORKERS=(4,8)


def parallelism(workers):
    if type(workers) is not int or workers not in SUPPORTED_WORKERS:
        raise ValueError("Preparation probe workers must be 4 or 8")
    return dict(workers=workers,cpus=workers*3//2,memory_mib=workers*8000)


def workers_for(spec):
    workers=spec.get("policy",{}).get("workers",WORKERS)
    parallelism(workers)
    return workers


def hardware():
    cpu=platform.processor()
    info=Path("/proc/cpuinfo")
    if info.is_file():
        cpu=next((line.partition(":")[2].strip() for line in info.read_text().splitlines()
                  if line.startswith("model name")),cpu)
    return dict(node=os.environ.get("SLURMD_NODENAME",platform.node()),cpu_model=cpu,
                machine=platform.machine(),allocated_cpus=os.environ.get("SLURM_CPUS_PER_TASK"),
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                timing_clock="monotonic_wall_per_worker")


def describe(plan):
    return {k:plan[k] for k in ("starts","full_counts","sample_counts","batch_sizes")}


def window_plan(members,source_sha):
    """Choose dense, deterministic raw windows stratified by every present class."""
    roles=members["roles"]
    ordinary=(roles==data.frozen.ROLES.index("train"))|(roles==data.frozen.ROLES.index("validation"))
    labels=members["labels"]
    if np.any((labels[ordinary]<0)|(labels[ordinary]>=6)):
        raise ValueError("Invalid ordinary six-class membership")
    raw=np.flatnonzero(ordinary)
    bins=math.ceil(len(roles)/data.READ_ROWS)
    occupancy=np.bincount(raw//data.READ_ROWS,minlength=bins)
    chosen=set()
    for cls in range(6):
        entries=np.flatnonzero(ordinary&(labels==cls))
        if not len(entries):
            continue
        counts=np.bincount(entries//data.READ_ROWS,minlength=bins)
        candidates=np.flatnonzero((counts>0)&(occupancy>=2*data.BUILD_ROWS))
        if not len(candidates):
            candidates=np.flatnonzero(counts>0)
        # Prefer windows with enough jets of the stratum, without cutting pT or
        # dropping any ordinary row inside the selected raw windows.
        threshold=min(64,int(counts[candidates].max()))
        candidates=candidates[counts[candidates]>=threshold]
        rng=np.random.default_rng([12345,int(source_sha[:8],16),cls,122615])
        selected=rng.choice(candidates,min(WINDOWS_PER_CLASS,len(candidates)),replace=False)
        chosen.update(int(x)*data.READ_ROWS for x in selected)
    starts=sorted(chosen)
    keep=np.isin(raw//data.READ_ROWS,np.asarray(starts,dtype=np.int64)//data.READ_ROWS)
    raw=raw[keep]
    selected={role:raw[roles[raw]==data.frozen.ROLES.index(role)] for role in ("train","validation")}
    sizes=[]
    for start in starts:
        n=int(occupancy[start//data.READ_ROWS])
        sizes.extend(min(data.BUILD_ROWS,n-offset) for offset in range(0,n,data.BUILD_ROWS))
    return dict(starts=starts,selected=selected,batch_sizes=sizes,
                full_counts=np.bincount(labels[ordinary],minlength=6).tolist(),
                sample_counts=np.bincount(labels[raw],minlength=6).tolist())


def _source(args):
    spec,ref=args
    folder=Path(spec["root"])/"sources"
    path=folder/(ref["sha256"]+".json")
    members=data.membership_arrays(spec["foundation"],ref)
    plan=window_plan(members,ref["sha256"])
    if "selections" in spec and describe(plan)!=spec["selections"].get(ref["sha256"]):
        raise ValueError("Registered preparation probe selection differs")
    if path.exists():
        saved=c.read(path,"PREP_PROBE_SOURCE",dict(spec=spec["content_hash"]))
        if (saved["source"]!=ref["sha256"] or saved["raw_path"]!=ref["path"] or saved["raw_bytes"]!=ref["bytes"]
                or {k:saved[k] for k in describe(plan)}!=describe(plan)):
            raise ValueError("Preparation probe source plan changed")
        for shard in saved["shards"]:
            data.verify_shard(spec,shard)
        return saved
    start=monotonic()
    # This authenticates the entire raw payload, applies the frozen role cut
    # before particle builders, and uses exactly the production READ/BUILD_ROWS.
    shards=data._source_task((spec,ref,plan["selected"]))
    observed=np.sum([r["counts"] for sh in shards for r in sh["roles"]],axis=0).tolist() if shards else [0]*6
    if observed!=plan["sample_counts"]:
        raise ValueError("Preparation probe source coverage differs")
    return c.publish(path,"PREP_PROBE_SOURCE",dict(spec=spec["content_hash"]),source=ref["sha256"],
                     raw_path=ref["path"],raw_bytes=ref["bytes"],starts=plan["starts"],
                     full_counts=plan["full_counts"],sample_counts=plan["sample_counts"],
                     batch_sizes=plan["batch_sizes"],shards=shards,seconds=monotonic()-start,hardware=hardware())


def estimate(sources, *, fixed_seconds=600.,workers=WORKERS):
    """Conservative source-stratified timing; retain all per-source measurements."""
    if not math.isfinite(fixed_seconds) or fixed_seconds<600.:
        raise ValueError("Invalid preparation fixed-cost allowance")
    parallelism(workers)
    total_seconds=0.;view_bytes={k:0. for k in c.LAYOUTS};rows=0;sample_rows=0;details=[]
    batches=[];empty=[]
    for source in sources:
        full=np.asarray(source["full_counts"])
        sampled=np.asarray(source["sample_counts"])
        rates=[]
        for shard in source["shards"]:
            n=sum(row["rows"] for row in shard["roles"])
            if n:
                rates.append(shard["builder_seconds"]/n)
        if (np.any((full>0)&(sampled==0)) or int(full.sum())>0 and not rates):
            raise ValueError("Probe did not cover every populated source/class")
        if not rates:
            empty.append(source["source"])
            continue
        rate=max(rates)
        if not math.isfinite(rate) or rate<=0:
            raise ValueError("Invalid measured production builder time")
        projected=rate*int(full.sum())
        total_seconds+=projected;rows+=int(full.sum());sample_rows+=int(sampled.sum())
        batches.extend(source["batch_sizes"])
        for view in c.LAYOUTS:
            measured=np.sum([row["view_class_bytes"][view] for sh in source["shards"] for row in sh["roles"]],axis=0)
            view_bytes[view]+=sum(float(measured[k])*int(full[k])/int(sampled[k]) for k in range(6) if full[k])
        details.append(dict(source=source["source"],rows=int(full.sum()),sample_rows=int(sampled.sum()),
                            worst_builder_seconds_per_row=rate,projected_builder_seconds=projected))
    if rows<=0 or not batches:
        raise ValueError("Empty dense preparation benchmark")
    # Retain the existing conservative builder and scheduling margins. Raw-file
    # authentication and packed writes are explicit volume-based allowances.
    io_seconds=(sum(s["raw_bytes"] for s in sources)+sum(view_bytes.values()))/(50*1024**2)
    seconds=fixed_seconds+1.5*total_seconds/workers+io_seconds
    scheduled=1.3*seconds+1200.
    full_batch_rows=sum(n for n in batches if n==data.BUILD_ROWS)
    return dict(ordinary_rows=rows,sample_rows=sample_rows,sources=details,empty_sources=empty,
                build_rows=data.BUILD_ROWS,read_rows=data.READ_ROWS,
                builder_batch_count=len(batches),full_batch_row_fraction=full_batch_rows/sum(batches),
                median_builder_batch_rows=float(np.median(batches)),predicted_view_bytes=view_bytes,
                batching_representative=bool(np.median(batches)==data.BUILD_ROWS and full_batch_rows>=sum(batches)/2),
                projected_builder_worker_seconds=total_seconds,workers=workers,
                fixed_seconds=fixed_seconds,io_allowance_seconds=io_seconds,
                projected_prepare_seconds=seconds,projected_scheduled_seconds=scheduled,
                fits_24h=scheduled<=24*3600,qualification_granted=False)


def run(spec,job):
    start=monotonic()
    workers=workers_for(spec)
    m=data.foundation(spec["foundation"],spec["parents"]["membership"])
    tasks=[(spec,ref) for ref in m["files"]]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        sources=[]
        for result in pool.map(_source,tasks):
            sources.append(result)
            print(f"Dense preparation sources {len(sources)}/{len(tasks)}; "
                  f"sample ordinary rows {sum(result['sample_counts']):,}",flush=True)
    measured=estimate(sources,fixed_seconds=spec.get("fixed_seconds",600.),workers=workers)
    if measured["ordinary_rows"]!=sum(sum(q) for q in c.QUOTAS.values()):
        raise ValueError("Dense probe does not cover the registered ordinary population")
    root=Path(spec["root"])
    result=c.publish(root/"report.json","PREP_PROBE_REPORT",dict(spec=spec["content_hash"]),
                     job=job,sources=sources,estimate=measured,seconds=monotonic()-start,hardware=hardware(),
                     final_test_accessed=False,training_performed=False,inference_performed=False)
    text=("Run2 dense CPU preparation benchmark; technical evidence only\n"
          f"Ordinary population: {measured['ordinary_rows']:,}; sampled: {measured['sample_rows']:,}\n"
          f"Median builder batch: {measured['median_builder_batch_rows']:g}; "
          f"rows in full 128-jet batches: {100*measured['full_batch_row_fraction']:.1f}%\n"
          f"Projected preparation: {measured['projected_prepare_seconds']/3600:.2f} hours\n"
          f"With scheduling margin: {measured['projected_scheduled_seconds']/3600:.2f} hours\n"
          f"Fits existing 24-hour allocation: {measured['fits_24h']}\n"
          f"Worst observed shard builder rate within each source; {workers} workers; existing margins retained.\n"
          "No training, inference, final-test particles, full registration or qualification.\n")
    c.atomic_publish_bytes(root/"results.txt",text.encode())
    print(text,flush=True)
    return result
