"""Host evidence for one Run 3 Slurm allocation. No ML imports are needed."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path, PurePosixPath
import re
import sys


JOB_MEMORY = 'SCOUTING_RUN3_HYDRA_JOB_MEMORY/v1'
PROCESS_BOUND = 'SCOUTING_RUN3_HYDRA_PROCESS_BOUND/v2'
SERVICE = '/system.slice/slurmd.service'
WORKERS = 4
# Mechanics runs one replay, three parity checks and train + validation for
# continuation. Profiles run three trials, each with train + validation.
QUALIFICATION_POOLS = 6
_POOLS = ContextVar('hydra_loader_pools',default=None)
GIB = 1 << 30
# Bundle, technical banks, other retained banks, checkpoints and OS/runtime.
RESERVE = dict(bundle=6,benchmarks=7,banks=2,checkpoints=9,runtime=8)


def policy():
    return dict(primary=JOB_MEMORY,hydra_shared_v1=PROCESS_BOUND,workers=WORKERS,
                loader_source='/proc/self/status:VmHWM at worker shutdown',
                qualification_pools=QUALIFICATION_POOLS,
                rss_kib='max(self,children) + workers * max(loader_VmHWM)',
                reserve_gib=dict(RESERVE),replay_bytes=2*GIB)


def _identity():
    if not sys.platform.startswith('linux'):
        raise ValueError('The Hydra process bound requires Linux RSS units')
    return os.uname().nodename.split('.')[0], os.getuid()


def _rss():
    import resource
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def _freezer(node,uid,job):
    if not (isinstance(node,str) and re.fullmatch(r'gpu[0-9]+',node)
            and type(uid) is int and uid>0):
        raise ValueError('Invalid Hydra node or user')
    return f'/slurm_{node}/uid_{uid}/job_{job}/step_batch'


def _vmhwm(path=Path('/proc/self/status')):
    rows = [line.split() for line in path.read_text().splitlines() if line.startswith('VmHWM:')]
    if (len(rows)!=1 or len(rows[0])!=3 or rows[0][2]!='kB'
            or not re.fullmatch('[1-9][0-9]*',rows[0][1])):
        raise ValueError('Missing or invalid loader VmHWM')
    return int(rows[0][1])


def _finish_loader(slots,index):
    # Run after the process pool sends its last pickled result. A failed
    # finalizer leaves zero evidence and is rejected after the parent joins.
    slots[index+1] = _vmhwm()


def _init_loader(slots):
    from multiprocessing.util import Finalize
    with slots.get_lock():
        raw = slots.get_obj()
        index = next(i for i in range(0,len(raw),2) if raw[i]==0)
        raw[index] = os.getpid()
    Finalize(None,_finish_loader,args=(raw,index),exitpriority=100)


def _loader_peak(pools,*,startup=False):
    if type(pools) is not list or (not startup and not pools):
        raise ValueError('Missing loader process memory evidence')
    peak = 0
    for pool in pools:
        if type(pool) is not list or not 1<=len(pool)<=WORKERS:
            raise ValueError('Invalid loader pool size')
        pids = set()
        for item in pool:
            if (type(item) is not dict or set(item)!={'pid','vmhwm_kib'}
                    or any(type(x) is not int or x<=0 for x in item.values())
                    or item['pid'] in pids):
                raise ValueError('Invalid loader process memory evidence')
            pids.add(item['pid'])
            peak = max(peak,item['vmhwm_kib'])
    return peak


@contextmanager
def capture_loaders():
    """Scope joined pool receipts to one worker invocation, including cold builds."""
    token = _POOLS.set([])
    try:
        yield
    finally:
        _POOLS.reset(token)


@contextmanager
def loader_options(ctx,workers):
    """Wrap the executor lifetime. Each initialized loader must report on exit."""
    pools = _POOLS.get()
    if pools is None or read()['contract']==JOB_MEMORY:
        yield {}
        return
    if workers!=WORKERS or ctx.get_start_method()!='spawn':
        raise ValueError('Unqualified loader process configuration')
    slots = ctx.Array('q',2*workers)
    yield dict(initializer=_init_loader,initargs=(slots,))
    # One writer per slot, all joined. Read without an interprocess lock
    # so a terminated child cannot leave the parent waiting for its lock.
    raw = slots.get_obj()
    pool = [dict(pid=raw[i],vmhwm_kib=raw[i+1]) for i in range(0,len(raw),2)
            if raw[i] or raw[i+1]]
    _loader_peak([pool])
    pools.append(pool)


def _bound(parent,child,loader):
    # RUSAGE_CHILDREN spans every child and may include the parent's RSS
    # before exec. Keep that high-water mark as a floor, once. Charge all
    # concurrent slots at the largest actual post-exec loader high-water.
    return (max(parent,child)+WORKERS*loader)*1024+sum(RESERVE.values())*GIB


def read(membership=Path('/proc/self/cgroup'),mount=Path('/sys/fs/cgroup')):
    """Prefer hierarchical job counters. Only the observed Hydra v1 layout may substitute."""
    job = os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch('[1-9][0-9]*',job):
        raise ValueError('Missing Slurm job ID for memory peak')
    marker = 'job_'+job
    paths,freezers,memory,unified = [],[],[],[]
    lines = membership.read_text().splitlines()
    for line in lines:
        index,controllers,path = line.split(':',2)
        if 'freezer' in controllers.split(','):
            freezers.append(path)
        v2 = index=='0' and not controllers
        if v2:
            unified.append(path)
        elif 'memory' in controllers.split(','):
            memory.append(path)
        else:
            continue
        parts = PurePosixPath(path).parts
        if not parts or parts[0]!='/' or '..' in parts:
            raise ValueError('Invalid memory hierarchy')
        if marker not in parts:
            continue
        if [p for p in parts if p.startswith('job_')]!=[marker]:
            raise ValueError('Ambiguous Slurm cgroup')
        group = parts[1:parts.index(marker)+1]
        paths.append(mount.joinpath(*group,'memory.peak') if v2 else
                     mount.joinpath('memory',*group,'memory.max_usage_in_bytes'))
    if len(memory)>1 or len(unified)>1 or len(paths)>1:
        raise ValueError('Ambiguous memory controllers')
    if paths and paths[0].is_file():
        peak = paths[0]
        if peak.name=='memory.max_usage_in_bytes':
            hierarchy = peak.with_name('memory.use_hierarchy')
            if not hierarchy.is_file() or hierarchy.read_text().strip()!='1':
                raise ValueError('Need a hierarchical v1 memory counter (memory.use_hierarchy=1)')
        value = int(peak.read_text())
        if value<=0:
            raise ValueError(f'Invalid memory peak at {peak}')
        return dict(contract=JOB_MEMORY,job=job,path=peak.as_posix(),peak_bytes=value)
    # A missing or broken job counter must never be reinterpreted as this site layout.
    if not paths and memory==[SERVICE] and unified==[SERVICE] and len(freezers)==1:
        node,uid = _identity()
        if freezers[0]==_freezer(node,uid,job):
            parent,child = _rss()
            pools = list(_POOLS.get() or ())
            loader = _loader_peak(pools,startup=True)
            return dict(contract=PROCESS_BOUND,job=job,node=node,uid=uid,path=freezers[0],
                        memory_group=SERVICE,self_kib=parent,largest_child_kib=child,
                        loader_pools=pools,loader_peak_kib=loader,workers=WORKERS,
                        reserve_gib=dict(RESERVE),bound_bytes=_bound(parent,child,loader))
    raise ValueError(f'No qualified job-scoped memory evidence for {job}. Worker cgroups {lines}')


def verified_bytes(row,job,*,startup=False,qualification=False):
    """Recompute the bound from recorded inputs. Only startup can precede child exits."""
    if not (isinstance(row,dict) and isinstance(job,str) and re.fullmatch('[1-9][0-9]*',job)
            and row.get('job')==job and isinstance(row.get('path'),str)):
        raise ValueError('Missing or foreign job memory evidence')
    if row.get('contract')==PROCESS_BOUND:
        parent,child = row.get('self_kib'),row.get('largest_child_kib')
        loader = _loader_peak(row.get('loader_pools'),startup=startup)
        if qualification and len(row['loader_pools'])!=QUALIFICATION_POOLS:
            raise ValueError('Incomplete qualification loader pool evidence')
        if not (row['path']==_freezer(row.get('node'),row.get('uid'),job)
                and row.get('memory_group')==SERVICE and row.get('workers')==WORKERS
                and row.get('reserve_gib')==RESERVE and type(parent) is int and parent>0
                and type(child) is int and child>=(0 if startup else 1)
                and type(row.get('loader_peak_kib')) is int and row['loader_peak_kib']==loader
                and type(row.get('bound_bytes')) is int and row['bound_bytes']==_bound(parent,child,loader)
                and 'peak_bytes' not in row):
            raise ValueError('Invalid Hydra process memory evidence')
        return row['bound_bytes']
    if (row.get('contract')!=JOB_MEMORY or type(row.get('peak_bytes')) is not int
            or row['peak_bytes']<=0 or 'bound_bytes' in row):
        raise ValueError('Missing or foreign job memory evidence')
    path = PurePosixPath(row['path'])
    root = PurePosixPath('/sys/fs/cgroup')
    if path.name=='memory.max_usage_in_bytes':
        root /= 'memory'
    if not (path.name in ('memory.peak','memory.max_usage_in_bytes') and path.is_relative_to(root)
            and path.parent.name=='job_'+job and '..' not in path.parts
            and [p for p in path.parts if p.startswith('job_')]==['job_'+job]):
        raise ValueError('Memory counter outside the Slurm job')
    return row['peak_bytes']


def final(initial):
    row = read()
    job = os.environ['SLURM_JOB_ID']
    before = verified_bytes(initial,job,startup=True)
    after = verified_bytes(row,job,qualification=True)
    if (row['contract']!=initial['contract'] or row['path']!=initial['path'] or after<before
            or row.get('loader_pools',[])[:len(initial.get('loader_pools',[]))]!=initial.get('loader_pools',[])
            or any(row.get(k,0)<initial.get(k,0) for k in ('self_kib','largest_child_kib'))):
        raise ValueError('Host memory evidence changed scope or reset')
    return row
