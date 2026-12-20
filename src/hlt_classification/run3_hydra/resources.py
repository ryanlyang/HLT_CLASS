"""Admission uses measured upper bounds. No estimated resource profile can authorize science."""
from __future__ import annotations

from itertools import combinations
import math
import os
import re
from pathlib import Path
import shutil

from . import host_memory, placement
from .contracts import require
from .registry import FITS,CORE,FROZEN

GIB = 1<<30
MIB = 1<<20
BENCHMARKS = 7*GIB
# Loss-only variants and the detached control have the same layout. Measure C03 separately.
PROFILES = tuple(k for k in FITS if '_W' not in k or k.startswith(('Q','T')))
CPU_TASKS = ('release','report','accept')


def profile(key):
    return key.split('_')[0] if key.startswith(('R06_','R07_','R08_')) else key


def quota(free_bytes,free_inodes,writers,site_minutes,host_mib,cpu_partition):
    require(all(type(v)==int and v>0 for v in (free_bytes,free_inodes,writers,site_minutes,host_mib))
            and writers<=2*placement.PER_FAMILY and host_mib<=placement.MAX_MIB
            and free_inodes>=10000 and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]*',cpu_partition),
            'Invalid operator quota or site limits')
    return dict(free_bytes=free_bytes,free_inodes=free_inodes,writers=writers,
                site_minutes=min(2880,site_minutes),host_mib=host_mib,cpu_partition=cpu_partition,
                reserve=max(4*GIB,math.ceil(.15*free_bytes)))


def headroom(folder,limits,required,*,inodes=10000):
    """Free headroom measured after staging. Charge incremental writes once."""
    folder = Path(folder)
    # Directory is campaign-owned and fresh at registration. Hard links only during transactions.
    used,count = 0,0
    if folder.exists():
        for p in folder.rglob('*'):
            require(not p.is_symlink(),'Link inside campaign')
            count += 1
            try:
                if p.is_file():
                    used += p.stat().st_size
            except FileNotFoundError:
                # Another approved writer can retire its state during this scan.
                continue
    free = min(limits['free_bytes']-used,shutil.disk_usage(folder.parent).free)
    inode = limits['free_inodes']-count
    if hasattr(os,'statvfs'):
        fs = os.statvfs(folder.parent)
        if fs.f_files:
            inode = min(inode,fs.f_favail)
    require(free>=required+limits['reserve'] and inode>=inodes,'Insufficient unreserved disk quota')
    return dict(available=free,inodes=inode,occupied=used,remaining=required)


def memory(peak):
    require(type(peak) is int and peak>0,'Missing host memory evidence')
    # Integer ceiling avoids rounding the first byte over 85% down to the previous tier.
    unit = 85*placement.STEP_MIB*MIB
    return max(placement.TARGET_MIB,((100*peak+unit-1)//unit)*placement.STEP_MIB)


def check_host_budget(counter,job,limits,*,startup=False):
    """Reconcile measured inputs and job identity before any sizing decision."""
    peak = host_memory.verified_bytes(counter,job,startup=startup,qualification=not startup)
    peak += host_memory.policy()['replay_bytes']
    requested = memory(peak)
    require(requested<=limits['host_mib'],
            f'Job {job} memory plus replay allowance requires {requested} MiB, '
            f'limit {limits["host_mib"]} MiB. Source {counter["path"]}')
    return peak


def duration(seconds):
    require(seconds>0 and math.isfinite(seconds),'Invalid runtime')
    return math.ceil((1.25*seconds+900)/60)


def forecast(sample,*,epochs=15,resume=False):
    runs = sample['runs']
    require(len(runs)==3 and all(len(r['blocks'])==4 and r['warmup']==16 and
            math.isfinite(r['export']) and r['export']>=0 and
            all(math.isfinite(v) and v>0 for v in (*r['blocks'],r['tail'],r['validation'],r['commit'],r['replay'],r['probe'],
                              r['startup'],r['build'],r['teardown'])) for r in runs),'Invalid timing record')
    # Charge each allocation for all fixed costs, even export on the first leg.
    # For restart charge an extra full build and four checkpoint transactions
    # (two live generations, verification, restore) before applying headroom.
    return max(r['startup']+r['build']+epochs*(4687*max(r['blocks'])+r['tail']+r['validation']+r['commit'])
               +4*r['probe']+r['replay']+r['export']+r['teardown']
               +(r['build']+4*r['commit'] if resume else 0) for r in runs)


def consumers(key):
    return tuple(p for p in FITS[key].parents if p not in CORE and
                 not (key in FROZEN and p=='COMMON'))


def choose_cache(candidates,warm_times,budget=2*GIB):
    """M0HLT is retained, conservatively charged throughout. Include simultaneous writes."""
    mandatory = {'M0HLT'}
    costs = {}
    for p,rec in candidates.items():
        n = sum(p in consumers(k) for k in FITS)
        require(all(math.isfinite(rec[k]) and rec[k]>0 for k in ('cold','warm','write','peak_bytes')),
                'Missing cache measurements')
        costs[p] = n*(rec['cold']-rec['warm'])-rec['write']
    optional = sorted(k for k,v in costs.items() if k not in mandatory and v>0)
    best = None
    for r in range(len(optional)+1):
        for keys in combinations(optional,r):
            active = set(keys)|mandatory
            used = sum(candidates[k]['peak_bytes'] for k in active)
            if used>budget:
                continue
            overhead = {k:sum(max(0,candidates[p]['cold']-candidates[p]['warm'])
                               for p in consumers(k) if p not in active)/warm_times[k]
                        for k in FITS if FITS[k].student}
            if max(overhead.values())>.15:
                continue
            score = (-sum(costs[k] for k in keys),used,keys)
            if best is None or score<best[0]:
                best = score,sorted(active),overhead
    require(best is not None,'Cache cannot satisfy 15% overhead and pool limits. Remeasure before release.')
    return best[1],best[2]


def admit(samples,limits,burst,*,split_concat=False):
    require(set(samples)==set(PROFILES) and burst>=limits['writers'],'Unqualified read concurrency')
    warm_times,results,cache = {},{},{}
    for key in FITS:
        s = samples[profile(key)]
        require(len(s['devices'])==4 and all(0<d['peak']<=.90*d['total'] and
                0<d['allocated']<=d['reserved']<=d['peak'] for d in s['devices']), 'Device budget exceeded')
        ram = memory(s['host_peak'])
        require(ram<=limits['host_mib'],f'No qualified host request for {key} at {ram} MiB')
        warm_times[key] = forecast(s)
        if s['cache'] is not None:
            cache[key] = s['cache']
        state,selected,output = (s[k] for k in ('state','selected','unpublished'))
        require(min(state,selected,output)>0,'Missing output bound')
        results[key] = dict(memory_mib=ram, live=3*state+3*selected+output+64*MIB,
                            durable=selected+output+64*MIB)
    active,overhead = choose_cache(cache,warm_times)
    placement.verify_cache([*CORE,*active])
    require(sum(samples[p]['benchmark']['ref']['bytes'] for p in FITS if not FITS[p].student)
            <=BENCHMARKS,'Technical export pool exceeds its reservation')
    paths = {}
    for k,info in results.items():
        # Cold inference runs before the consumer builds its own training populations.
        # Allow room for the other banks retained in host memory during that pass.
        rebuild = [p for p in consumers(k) if p not in active]
        held = cold = 0
        if rebuild:
            held = sum(samples[p]['benchmark']['ref']['bytes'] for p in FITS[k].parents)
            cold = max(samples[p]['host_peak'] for p in rebuild)+held
            info['memory_mib'] = max(info['memory_mib'],memory(cold))
            require(info['memory_mib']<=limits['host_mib'],'Cold rebuild exceeds host budget for '+k)
        info['host_sizing'] = dict(profile=profile(k),profile_bytes=samples[profile(k)]['host_peak'],
                                   cold_producers=rebuild,held_bank_bytes=held,cold_bytes=cold)
        seconds = warm_times[k]+sum(max(0,cache[p]['cold']-cache[p]['warm'])
                                    for p in consumers(k) if p not in active)
        minutes = duration(seconds)
        if split_concat and k=='CONCAT':
            require(not rebuild,'Unexpected CONCAT rebuild')
            legs = []
            for first,last in ((1,8),(9,15)):
                estimate = forecast(samples[k],epochs=last-first+1,resume=first>1)
                legs.append(dict(first=first,last=last,seconds=estimate,minutes=duration(estimate)))
                require(legs[-1]['minutes']<=limits['site_minutes'],
                        f'CONCAT epochs {first}-{last} exceed walltime limit')
            info['segments'] = legs
            seconds = sum(x['seconds'] for x in legs)
            minutes = sum(x['minutes'] for x in legs)
        else:
            require(minutes<=limits['site_minutes'],f'{k} exceeds walltime limit, qualified segments needed')
        predecessors = FITS[k].parents
        if split_concat and k=='C03':
            predecessors = (*predecessors,'R00')
        paths[k] = seconds+max((paths[p] for p in predecessors),default=0)
        info.update(seconds=seconds,minutes=minutes,extra_fraction=overhead.get(k,0.))
    cache_bytes = sum(cache[k]['peak_bytes'] for k in active)
    return dict(fits=results,cache=list(CORE)+active,cache_bytes=cache_bytes,
                critical_seconds=max(paths.values()),gpu_hours=sum(r['minutes'] for r in results.values())/15,
                helpers=2*GIB)


def technical(limits):
    require(limits['host_mib']>=placement.PROFILE_MIB,'Need room for full-layout profiling')
    # Bounds are deliberately higher than the miniature payloads. No science reuse.
    return dict(fits={k:dict(memory_mib=placement.TARGET_MIB,minutes=limits['site_minutes'],live=GIB,durable=96*MIB)
                      for k in FITS},cache=[*CORE,'M0HLT'],cache_bytes=128*MIB,helpers=2*GIB)


def outstanding(resources,finished,active):
    sizes = resources['fits']
    missing = set(sizes)-set(finished)
    # M0HLT and three core publishers retain one bank each. Cache peak is reserved once.
    return (sum(sizes[k]['durable'] for k in missing) + resources['helpers']+
            (resources['cache_bytes'] if missing.intersection(resources['cache']) else 0)+
            sum(sizes[k]['live'] for k in active if k in missing))
