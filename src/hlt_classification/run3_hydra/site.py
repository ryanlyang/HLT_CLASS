"""Release only from the reviewed, clean, detached source and pinned compute runtime."""
import importlib.metadata
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys

from . import contracts as c

ROOT = Path(__file__).resolve().parents[3]
ENV = Path('/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1')
PY = ENV/'venv/bin/python'
WEAVER = '44979aea4f53e48246eb1ada35be39d504e44f94b9f0bb69b946a79b4d14ae1d'
PINS = {'torch':'2.5.1+cu118','weaver-core':'0.5.3','scipy':'1.15.3','numpy':'2.2.6',
        'scikit-learn':'1.7.2'}


def git(project,*args):
    return subprocess.check_output(['git','-C',str(project),*args],text=True).strip()


def source(project,commit):
    project = c.plain(project)
    c.require(ROOT==project and re.fullmatch('[0-9a-f]{40}',commit) and git(project,'rev-parse','HEAD')==commit
              and git(project,'rev-parse','--abbrev-ref','HEAD')=='HEAD' and
              not git(project,'status','--porcelain','--untracked-files=all'),'Require exact clean detached project')
    git(project,'merge-base','--is-ancestor',commit,'origin/main')
    entries = git(project,'ls-files','--','src','scripts/run3_hydra.py','sbatch/run3_hydra_worker.sh',
                  'sbatch/run3_hydra_environment.sh','scripts/launch_run3_hydra.sh').splitlines()
    files = {k:c.sha256_file(c.plain(project/k)) for k in entries}
    for k in ('scripts/run3_hydra.py','scripts/launch_run3_hydra.sh','sbatch/run3_hydra_environment.sh',
              'sbatch/run3_hydra_worker.sh','src/hlt_classification/run3_hydra/registry.json'):
        c.require(k in files,'Missing runtime file '+k)
    for f in (project/'src').rglob('*.py'):
        c.require(f.relative_to(project).as_posix() in files,'Untracked import '+str(f))
    return dict(project=str(project),commit=commit,tree=git(project,'rev-parse','HEAD^{tree}'),files=files)


def environment():
    import torch
    import scipy.optimize._lsap as lsap
    import numpy._core._multiarray_umath as np_core
    from weaver.nn.model import ParticleTransformer as weaver
    from ..models.scouting_particle_transformer import scouting_particle_transformer_config
    versions = {name:importlib.metadata.version(name) for name in (*PINS,'uproot','awkward','threadpoolctl')}
    c.require(all(versions[k]==pin for k,pin in PINS.items()) and sys.version_info[:3]==(3,10,21)
              and Path(sys.executable)==PY and Path(sys.base_prefix).is_relative_to(ENV)
              and torch.version.cuda=='11.8','Hydra Python/runtime drift')
    files = [Path(m.__file__).resolve() for m in (weaver,torch._C,lsap,np_core)]
    c.require(all(p.is_relative_to(ENV) for p in files) and c.sha256_file(files[0])==WEAVER,
              'Unexpected installation or Weaver file')
    return dict(versions=versions,python=sys.version,abi=sys.implementation.cache_tag,
                base=sys.base_prefix,executable=sys.executable,
                binaries={str(p):c.sha256_file(p) for p in (*files,PY.resolve())},
                weaver_signature=str(inspect.signature(weaver.ParticleTransformer)),
                configuration=scouting_particle_transformer_config())


def deterministic():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)


def qualify_devices(family,pool):
    import torch
    from . import parallel, placement
    for k,v in dict(NCCL_P2P_DISABLE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONNOUSERSITE='1',
                    PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                    MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1').items():
        c.require(os.getenv(k)==v,'Worker environment differs '+k)
    c.require(os.environ['LD_LIBRARY_PATH'].split(':')[0]==str(Path(sys.base_prefix)/'lib'),
              'Managed Python library root differs')
    deterministic()
    model,capability = placement.DEVICES[family]
    c.require(torch.cuda.device_count()==4 and all(
              torch.cuda.get_device_name(i) in (model,'NVIDIA '+model)
              and torch.cuda.get_device_capability(i)==capability for i in range(4)),
              'Expected four '+model+' GPUs')
    profile = dict(family=family,capability=list(capability),names=[torch.cuda.get_device_name(i) for i in range(4)],
                   driver=sorted(set(subprocess.check_output(
                       ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines())),
                   runtime=torch.version.cuda,transport=parallel.transport_test())
    placement.verify_hardware(profile,family,pool)
    for i in range(4):
        with torch.cuda.device(i):
            x = torch.ones(16,16,device='cuda')
            c.require(torch.equal(x@x,16*x),'GPU kernel failed')
    return profile
