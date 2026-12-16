"""Choose one driver per hardware block before registration. Never rediscover it in a worker."""
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess

from .contracts import require
from .registry import FITS, FROZEN, LADDER, PLACEMENT_CONTRACT, SLOTS

PASCAL, TURING = '1080ti', '2080ti'
MECHANICS = {'mechanics':PASCAL, 'mechanics_2080':TURING}
GRES = {PASCAL:'gpu:geforce_gtx_1080_ti:4', TURING:'gpu:geforce_gtx_2080_ti:4'}
DEVICES = {PASCAL:('GeForce GTX 1080 Ti',(6,1)), TURING:('GeForce RTX 2080 Ti',(7,5))}
# Slurm exposes the GPU type but no driver feature. Only a subset can
# accommodate every memory tier. A request above 112 GiB needs >=131072 MiB.
INVENTORY = {PASCAL:tuple(f'gpu{i}' for i in (*range(1701,1709),1801,1802,1905,1906)),
             TURING:tuple(f'gpu{i}' for i in (1901,1902,1903,1904,2002,2003))}
LARGE = frozenset([*INVENTORY[PASCAL][:8],'gpu2002','gpu2003'])
BUILDS = {PASCAL:('580.196.07','580.178.04'), TURING:('620.73.04','615.71.09')}
# Mechanics 366598/366599 and the subsequent December 16 nvidia-smi survey.
# A later reading supersedes the observation on that exact host.
OBSERVED = {'gpu1703':'580.196.07','gpu1708':'580.196.07','gpu1801':'580.196.07',
            'gpu1802':'580.196.07','gpu1901':'620.73.04','gpu2003':'615.71.09'}
SURVEY = 'SCOUTING_RUN3_HYDRA_DRIVER_SURVEY/v1'
PER_FAMILY = 3
TARGET_MIB = 96*1024
PROFILE_MIB = 112*1024
MAX_MIB = 192*1024
STEP_MIB = 16*1024
TIERS = range(TARGET_MIB,MAX_MIB+1,STEP_MIB)
TURING_FITS = frozenset("""
    COMMON FROZEN MULTI CONTEXT T02 T06 Q07
    R04 R06 R06_W0p5 R06_W05 R06_W10 R06_W30
    R10 R12 R13 R14 R15 R16 R17 C02
    T02_W10 T06_W10 Q07_W10 M01 M03 M06 M08 M13 M15
""".split())


def family(key):
    if key in MECHANICS:
        return MECHANICS[key]
    fit = key.removeprefix('profile-')
    require(fit in FITS,'Unknown GPU task '+key)
    return TURING if fit in TURING_FITS else PASCAL


def mechanics(key):
    return next(k for k,f in MECHANICS.items() if f==family(key))


def pools(survey=None):
    """Return the immutable node/driver decisions, including any busy-host fallback."""
    readings = {}
    if survey is not None:
        require(isinstance(survey,dict) and set(survey)=={'contract','readings'}
                and survey['contract']==SURVEY and isinstance(survey['readings'],dict)
                and set(survey['readings'])==set().union(*INVENTORY.values()),'Invalid driver survey')
        readings = survey['readings']
        require(all(isinstance(v,str) and (v in ('busy','unavailable') or
                    re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+',v)) for v in readings.values()),
                'Malformed driver reading')
    drivers,allowed,excluded,prior = {},{},{},{}
    for f,nodes in INVENTORY.items():
        groups = {}
        for node in nodes:
            value = readings.get(node,'busy')
            if value=='busy':
                value = OBSERVED.get(node)
            if value in BUILDS[f]:
                groups.setdefault(value,[]).append(node)
        # If a fresh group covers all tiers we can avoid busy-host assumptions
        # altogether. Never retain an old reading for a changed host.
        if any(n in LARGE and readings.get(n)==v for v,g in groups.items() for n in g):
            groups = {v:[n for n in g if readings.get(n)==v] for v,g in groups.items()}
        def score(version):
            group = set(groups[version])
            fresh = {n for n in group if readings.get(n)==version}
            return (len(fresh),len(group),len(group & LARGE),-BUILDS[f].index(version))
        options = [v for v,group in groups.items() if LARGE.intersection(group)]
        require(options,f'No reviewed {f} driver group covers 192 GiB. Review the survey.')
        drivers[f] = max(options,key=score)
        allowed[f] = groups[drivers[f]]
        excluded[f] = [n for n in nodes if n not in allowed[f]]
        prior[f] = [n for n in allowed[f] if readings.get(n)!=drivers[f]]
    return dict(drivers=drivers,nodes=allowed,excluded=excluded,prior_observations=prior)


def gpu_args(family,pool=None):
    """Identical placement for probes, mechanics, profiles, fits and retries."""
    if pool is None:
        pool = pools()
    excluded = pool['excluded'][family]
    return ['--gres='+GRES[family]]+(['--exclude='+','.join(excluded)] if excluded else [])


def verify_inventory(text):
    """Check sinfo -N -h -p gpus -o '%N|%G' before relying on exclusions."""
    seen = {f:set() for f in GRES}
    for line in text.splitlines():
        node,sep,resources = line.partition('|')
        require(sep and node.strip() and resources.strip(),'Malformed GPU inventory')
        for family,gres in GRES.items():
            prefix = gres.rsplit(':',1)[0]+':'
            if any(item.strip().startswith(prefix) for item in resources.split(',')):
                seen[family].add(node.strip())
    for family,nodes in seen.items():
        expected = set(INVENTORY[family])
        require(nodes==expected,
                f'Hydra {family} inventory changed, review placement. '
                f'Added {sorted(nodes-expected)}, missing {sorted(expected-nodes)}')


def _read_driver(node,family):
    """One bounded Slurm allocation on one known host, no model or CUDA workload."""
    typed = GRES[family].rsplit(':',1)[0]+':1'
    argv = ['srun','--immediate=15','-p','gpus','-A','default','--qos=normal','-N1','-n1','-c1',
            '--mem=512M','--time=00:01:00','--gres='+typed,'-w',node,'-J','r3driver',
            'bash','-ec','hostname -s && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader']
    try:
        result = subprocess.run(argv,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=90)
    except subprocess.TimeoutExpired:
        return 'unavailable'
    if result.returncode:
        print(node,'survey failed',result.stderr.strip()[-240:],flush=True)
        return 'busy' if 'Requested nodes are busy' in result.stderr else 'unavailable'
    lines = result.stdout.strip().splitlines()
    require(len(lines)>1 and lines[0]==node,'Unexpected survey host for '+node)
    rows = {tuple(x.strip() for x in row.split(',')) for row in lines[1:]}
    require(len(rows)==1,'Mixed survey results on '+node)
    row, = rows
    model = DEVICES[family][0]
    require(len(row)==2 and row[0] in (model,'NVIDIA '+model)
            and re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+',row[1]),'Invalid GPU survey on '+node)
    return row[1]


def survey_drivers():
    """Explicit operator action on the login node. Never called by a campaign worker."""
    require(not os.getenv('SLURM_JOB_ID'),'Run driver survey outside an allocation')
    text = subprocess.check_output(['sinfo','-N','-h','-p','gpus','-o','%N|%G|%t|%m|%c'],
                                   text=True,timeout=60)
    rows = [line.split('|') for line in text.splitlines()]
    require(all(len(row)==5 for row in rows),'Malformed survey inventory')
    verify_inventory('\n'.join(n+'|'+gres for n,gres,*_ in rows))
    hosts = {n:f for f,nodes in INVENTORY.items() for n in nodes}
    readings,candidates = {},[]
    for node,gres,state,ram,cpus in rows:
        if node not in hosts:
            continue
        require(node not in readings,'Duplicate survey host '+node)
        family = hosts[node]
        prefix = GRES[family].rsplit(':',1)[0]+':'
        counts = [int(x[len(prefix):].partition('(')[0]) for x in gres.split(',') if x.startswith(prefix)]
        require(len(counts)==1 and counts[0]>=4 and int(cpus)>=8
                and int(ram)>=(MAX_MIB if node in LARGE else PROFILE_MIB),
                'Hydra node capacity changed on '+node)
        readings[node] = 'busy' if state=='alloc' else 'unavailable'
        if state in ('idle','mix'):
            candidates.append(node)
    # Interleave long waits on busy hosts with the two high-memory Turing hosts.
    candidates.sort(key=lambda n:(n not in LARGE,hosts[n]!=TURING,n))
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = {node:executor.submit(_read_driver,node,hosts[node]) for node in candidates}
        for node,job in jobs.items():
            readings[node] = job.result()
    survey = dict(contract=SURVEY,readings=readings)
    print('Driver survey',readings,flush=True)
    print('Proposed placement',pools(survey),flush=True)
    return survey


def probe_commands(pool=None):
    """Test every resource shape allowed by the unattended Hydra release."""
    shapes = [('compute',32768,1440,[])]
    shapes.extend(('gpus',ram,2880,gpu_args(family,pool)) for family in GRES for ram in TIERS)
    return [['sbatch','--test-only','--partition='+part,'--account=default','--qos=normal',
             '--nodes=1','--ntasks=1','--cpus-per-task=8',f'--mem={ram}M',f'--time={minutes}',
             '--export=NONE',*extra,'--wrap=true'] for part,ram,minutes,extra in shapes]


def verify_probes(records,pool=None):
    commands = probe_commands(pool)
    require(isinstance(records,list) and len(records)==len(commands) and all(
            type(item.get('code')) is int and item['code']==0 and item.get('command')==expected
            for item,expected in zip(records,commands)), 'Missing or changed Slurm request test')


def policy(survey=None):
    assignment = {k:family(k) for k in FITS}
    require(TURING_FITS<=FITS.keys() and all(list(assignment.values()).count(f)==30 for f in GRES),
            'Expected two blocks of 30 fits')
    for key,spec in FITS.items():
        require(all(family(p)==family(key) or p in LADDER for p in spec.parents),
                'Non-core dependency crosses hardware blocks '+key)
        if key.startswith(('R06_','R07_','R08_')):
            require(family(key)==family(key.split('_')[0]),'Split weight sweep '+key)
    require(len({family(k) for k in ('R00','C03','R08','M0HLT','OFFLINE')})==1,
            'Split reference or detached control')
    return dict(contract=PLACEMENT_CONTRACT,family=assignment,**pools(survey),
                driver_survey=survey,
                gres=dict(GRES),mechanics=dict(MECHANICS),max_per_family=PER_FAMILY,
                target_mib=TARGET_MIB,profile_mib=PROFILE_MIB,ceiling_mib=MAX_MIB,step_mib=STEP_MIB)


def verify_cache(active):
    """Cross-family consumers must open the producer's signed arrays, never run its model."""
    require(len(active)==len(set(active)) and set(active)<=SLOTS.keys(),'Invalid teacher cache')
    require(set(LADDER)<=set(active),'Missing persistent ladder bank')
    for key,spec in FITS.items():
        for parent in spec.parents:
            if parent=='COMMON' and key in FROZEN:
                continue
            require(parent in active or family(parent)==family(key),'Cross-family cold regeneration')


def verify_hardware(profile,expected,pool):
    model,capability = DEVICES[expected]
    driver = pool['drivers'][expected]
    require(driver in BUILDS[expected] and isinstance(profile,dict) and profile.get('driver')==[driver],
            f'Hydra {expected} driver mismatch on {os.getenv("SLURMD_NODENAME","unknown node")}. Expected {driver}, '
            f'received {profile.get("driver") if isinstance(profile,dict) else None}')
    require(isinstance(profile,dict) and profile.get('family')==expected
            and profile.get('capability')==list(capability)
            and profile.get('names') in ([model]*4,['NVIDIA '+model]*4)
            and profile.get('runtime')=='11.8' and profile.get('transport')==dict(
                devices=[f'cuda:{i}' for i in range(4)],reduction='0+1+2+3',peer_copy=False),
            'Unexpected four-card hardware for '+expected)
