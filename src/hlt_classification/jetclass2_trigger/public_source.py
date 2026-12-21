"""Reproducible, bounded public JetClass-II download. Keep official file roles."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..data.cache_contracts import atomic_publish_bytes, sha256_file

REVISION = "0701417bfdb1659e2206e958e07870ab74cc2283"
INDEX_SHA = "088b28a9248c7c5bca8d628a76dc082585fce23a7299366835db80c6d9895824"
DATASET = "jet-universe/jetclass2"
ROOT = Path("artifacts/jetclass2_public_v1")
# Official file ranges (start inclusive, stop exclusive), number to fetch.
PLAN = {
    "train": {"QCD": (0, 280, 24), "Res2P": (0, 200, 17)},
    "validation": {"QCD": (280, 350, 9), "Res2P": (200, 250, 6)},
    "final_test": {"QCD": (350, 420, 9), "Res2P": (250, 300, 6)},
}
SIZES = dict(train=3_000_000, validation=1_000_000, final_test=1_000_000)
SEED = 12345


def inventory(root):
    path = root / "inventory.json"
    meta = json.loads(path.read_bytes())
    return plan(meta)


def plan(meta):
    if meta["sha"] != REVISION or meta["id"] != DATASET:
        raise ValueError("Unexpected release")
    refs = {x["rfilename"]: x for x in meta["siblings"]}
    rows = []
    for ri, (role, sources) in enumerate(PLAN.items()):
        for si, (kind, (lo, hi, n)) in enumerate(sources.items()):
            rng = np.random.default_rng([SEED, ri, si])
            # Include the two initial schema probes in TRAIN.
            ids = ([0] if lo == 0 else [])
            ids.extend(rng.choice(np.arange(max(1, lo), hi), n-len(ids), replace=False))
            for i in sorted(ids):
                name = f"{kind}_{i:04d}.parquet"
                ref = refs["data/"+name]
                rows.append(dict(role=role, kind=kind, name=name, bytes=ref["size"],
                                 sha256=ref["lfs"]["sha256"], entries=100_000))
    # The API's download counter is mutable. Authenticate the selected file metadata.
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != INDEX_SHA:
        raise ValueError("Selected public inventory differs")
    if len({x["sha256"] for x in rows}) != len(rows):
        raise ValueError("Duplicate public shard")
    return rows


def verify(path, row):
    if (path.is_symlink() or path.stat().st_size != row["bytes"]
            or sha256_file(path) != row["sha256"]):
        raise ValueError(f"Public shard differs: {path}")
    return path


def fetch(root=ROOT, workers=4):
    import requests
    root.mkdir(exist_ok=True, parents=True)
    index = root / "inventory.json"
    if not index.exists():
        r = requests.get(f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}?blobs=true",
                         timeout=60)
        r.raise_for_status()
        plan(r.json())
        atomic_publish_bytes(index, r.content)
    rows = inventory(root)
    folder = root / "parquet"
    folder.mkdir(exist_ok=True)
    needed = sum(r["bytes"] for r in rows if not (folder/r["name"]).exists())
    if shutil.disk_usage(folder).free < needed + 2**30:
        raise OSError("Insufficient space for public subset")
    print(f"Checking {len(rows)} shards, up to {needed/2**30:.2f} GiB to fetch", flush=True)

    def one(row):
        dest = folder / row["name"]
        if dest.exists():
            return verify(dest, row)
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{dest.name}"
        for attempt in range(5):
            try:
                with requests.get(url, stream=True, timeout=(20, 120)) as resp:
                    resp.raise_for_status()
                    with tmp.open("xb") as out:
                        for block in resp.iter_content(1024**2):
                            out.write(block)
                            if out.tell() > row["bytes"]:
                                raise ValueError("Download larger than registered size")
                verify(tmp, row)
                os.link(tmp, dest)
                return dest
            except requests.RequestException as e:
                print(dest.name, type(e).__name__, attempt+1, flush=True)
                if attempt == 4:
                    raise RuntimeError(f"Download failed for {dest.name}") from None
                time.sleep(3 * (attempt+1))
            finally:
                tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, path in enumerate(ex.map(one, rows), 1):
            print(f"Verified {i}/{len(rows)} {path.name}", flush=True)
