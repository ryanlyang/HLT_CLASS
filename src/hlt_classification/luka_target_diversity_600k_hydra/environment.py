"""Installed runtime bytes, without installing or updating anything."""
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import sys
import json
import zlib
import site
import sysconfig

from hlt_classification.data.cache_contracts import canonical_sha256,sha256_file
from . import contracts as c,transport


INVENTORY = "TD600K_INTERPRETER_INSTALLATION_INVENTORY/v2"


def _inventory(weaver_root,torch_root):
    # sys.path is mutable: optimizer imports can expose bundled dist-info
    # directories. Inventory installation roots, never those import side effects.
    paths = [sysconfig.get_path("purelib"),sysconfig.get_path("platlib"),
             *site.getsitepackages(),str(weaver_root.parent),str(torch_root.parent)]
    roots = sorted({str(Path(path).resolve()) for path in paths if path})
    records = {}
    for dist in importlib.metadata.distributions(path=roots):
        name = dist.metadata["Name"]
        if not name: continue
        location = str(Path(dist.locate_file("")).resolve())
        if location not in roots: continue
        key = (name.lower().replace("_","-"),dist.version,location)
        records.setdefault(key,dist)
    if not records: raise ValueError("Installed distribution inventory is empty")
    def core(name,root):
        found = [(key,dist) for key,dist in records.items() if key[0]==name]
        direct = [(key,dist) for key,dist in found if key[2]==str(root.parent)]
        candidates = direct if direct else found
        if len(candidates)!=1: raise ValueError("Missing or ambiguous installed core distribution: "+name)
        return candidates[0][1]
    origins = [dict(name=name,version=version,root=location) for name,version,location in sorted(records)]
    versions = sorted((name,version) for name,version,_ in records)
    return roots,origins,versions,dict(torch=core("torch",torch_root),weaver=core("weaver-core",weaver_root))


def _changed(expected,observed,path=""):
    if isinstance(expected,dict) and isinstance(observed,dict):
        for name in sorted(set(expected)|set(observed)):
            if name=="content_hash": continue
            yield from _changed(expected.get(name),observed.get(name),path+"/"+name)
    elif expected!=observed:
        yield dict(path=path,expected=expected,observed=observed)


class RuntimeDriftError(ValueError):
    def __init__(self,expected,observed):
        self.expected = expected
        self.observed = observed
        self.changes = list(_changed(expected,observed))
        super().__init__("Qualified installed runtime drift: "+", ".join(value["path"] for value in self.changes[:12]))

    def diagnostic(self):
        return dict(changed_fields=self.changes,expected_environment=self.expected,observed_environment=self.observed)


def capture(*, source_hash, technical=False):
    import torch
    spec = importlib.util.find_spec("weaver")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Qualified installed Weaver is required")
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    files = {p.relative_to(root).as_posix():sha256_file(p) for p in sorted(root.rglob("*.py"))}
    if not files: raise ValueError("Weaver source inventory is empty")
    torch_root=Path(torch.__file__).resolve().parent
    binaries={str(Path(torch._C.__file__).resolve()):sha256_file(torch._C.__file__)}
    for path in sorted((torch_root/"lib").glob("*")):
        if path.is_file() and (path.suffix in (".dll",".dylib") or ".so" in path.name):
            binaries[str(path.resolve())]=sha256_file(path)
    roots,origins,distributions,core = _inventory(root,torch_root)
    def licenses(name,dist):
        found={str(path):sha256_file(dist.locate_file(path)) for path in dist.files or []
               if Path(str(path)).name.upper() in ("LICENSE","LICENSE.TXT","COPYING") and dist.locate_file(path).is_file()}
        # Conda builds can omit license files from Python's installed manifest.
        # Use the exact installed package's linked cache, not another version's
        # license or an unverified copy fetched from the internet.
        if not found and name=="torch":
            for record_path in sorted((Path(sys.prefix)/"conda-meta").glob("pytorch-*.json")):
                record=json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("name")!="pytorch" or record.get("version")!=torch.__version__.split("+")[0]: continue
                cache=Path(record.get("link",{}).get("source",""))
                index_path=cache/"info/index.json"
                if not index_path.is_file(): continue
                index=json.loads(index_path.read_text(encoding="utf-8"))
                if any(index.get(k)!=record.get(k) for k in ("name","version","build")): continue
                for path in sorted((cache/"info/licenses").rglob("*")):
                    if path.is_file(): found[str(path.resolve())]=sha256_file(path)
                if found:
                    found["installed_conda_record:"+str(record_path.resolve())]=sha256_file(record_path)
                    found["linked_conda_index:"+str(index_path.resolve())]=sha256_file(index_path)
                    break
        if not found: raise ValueError("Installed runtime license inventory missing for "+name)
        return found
    return c.artifact("ENVIRONMENT",parents=dict(source=source_hash),technical=technical,
        python=dict(executable=os.path.abspath(sys.executable),real_executable=str(Path(sys.executable).resolve()),version=platform.python_version(),
                    prefix=sys.prefix,base_prefix=sys.base_prefix),
        torch=dict(version=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),licenses=licenses("torch",core["torch"]),
            python_init_sha256=sha256_file(torch.__file__),binaries=binaries),
        weaver=dict(version=core["weaver"].version,files=files,licenses=licenses("weaver-core",core["weaver"])),
        inventory_contract=INVENTORY,distribution_roots=roots,distribution_origins=origins,
        transport_environment={name:os.environ.get(name) for name in transport.ENVIRONMENT},
        distributions=distributions,distributions_hash=canonical_sha256(distributions),
        library_directory=str(Path(sys.base_prefix)/("Library/bin" if os.name == "nt" else "lib")),
        lossless_arrays=dict(encoding="NPY_BYTESHUFFLE4_ZLIB/v1",zlib_compile=zlib.ZLIB_VERSION,zlib_runtime=zlib.ZLIB_RUNTIME_VERSION,level=6),
        user_site_disabled=bool(sys.flags.no_user_site),isolated=bool(sys.flags.isolated))


def verify(value, *, source_hash, technical=False):
    c.validate(value,"ENVIRONMENT",dict(source=source_hash),technical=technical)
    current = capture(source_hash=source_hash,technical=technical)
    # JSON round-tripping converts tuples; compare canonical content, not Python containers.
    if canonical_sha256(current) != canonical_sha256(value):
        raise RuntimeDriftError(value,current)
    if not technical and (not value["isolated"] or not value["user_site_disabled"]):
        raise PermissionError("Scientific workers require isolated Python with user site disabled")
    if not technical: transport.require_environment()
    return value


def preflight(value,*,source_hash,technical=False):
    """Exercise the previously failing import boundary before any particle reads."""
    import torch
    from . import native
    from .runtime_state import rng_state,restore_rng
    state = rng_state()
    try:
        model = native.Native()
        optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)
        verify(value,source_hash=source_hash,technical=technical)
        del optimizer,model
    finally: restore_rng(state)
    return value
