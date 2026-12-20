"""Use typed Slurm allocations and compare real FP32 behavior within each family."""
import math
import re

from .contracts import require
from .registry import FITS, FROZEN, LADDER, PLACEMENT_CONTRACT, SLOTS

PASCAL, TURING = '1080ti', '2080ti'
MECHANICS = {'mechanics':PASCAL, 'mechanics_2080':TURING}
GRES = {PASCAL:'gpu:geforce_gtx_1080_ti:4', TURING:'gpu:geforce_gtx_2080_ti:4'}
DEVICES = {PASCAL:('GeForce GTX 1080 Ti',(6,1)), TURING:('GeForce RTX 2080 Ti',(7,5))}
PROBE = 'SCOUTING_RUN3_HYDRA_NUMERICAL_CHECK/v1'
ATOL, RTOL = 1e-5, 1e-4
# 24 logits, 16 encoder coordinates, 24 classifier gradients, CE and three gradient norms.
WIDTH = 68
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
    if key in ('paired','CONCAT_first'):
        return PASCAL
    if key in MECHANICS:
        return MECHANICS[key]
    fit = key.removeprefix('profile-')
    require(fit in FITS,'Unknown GPU task '+key)
    return TURING if fit in TURING_FITS else PASCAL


def mechanics(key):
    return next(k for k,f in MECHANICS.items() if f==family(key))


def gpu_args(family):
    """Use the same typed request for probes, mechanics, profiles, fits and retries."""
    return ['--gres='+GRES[family]]


def verify_inventory(text):
    """Check the typed capacity in sinfo -N -h -p gpus -o '%N|%G'."""
    found = set()
    for line in text.splitlines():
        node,sep,resources = line.partition('|')
        require(sep and node.strip() and resources.strip(),'Malformed GPU inventory')
        for item in resources.split(','):
            kind,_,count = item.strip().partition('(')[0].rpartition(':')
            for family,gres in GRES.items():
                if kind==gres.rsplit(':',1)[0] and count.isdecimal() and int(count)>=4:
                    found.add(family)
    require(found==set(GRES),'Missing four-card GPU capacity for '+str(sorted(set(GRES)-found)))


def probe_commands():
    """Test every resource shape allowed by the unattended Hydra release."""
    shapes = [('compute',32768,1440,[])]
    shapes.extend(('gpus',ram,2880,gpu_args(family)) for family in GRES for ram in TIERS)
    return [['sbatch','--test-only','--partition='+part,'--account=default','--qos=normal',
             '--nodes=1','--ntasks=1','--cpus-per-task=8',f'--mem={ram}M',f'--time={minutes}',
             '--export=NONE',*extra,'--wrap=true'] for part,ram,minutes,extra in shapes]


def verify_probes(records):
    commands = probe_commands()
    require(isinstance(records,list) and len(records)==len(commands) and all(
            isinstance(item,dict) and type(item.get('code')) is int and item['code']==0 and item.get('command')==expected
            for item,expected in zip(records,commands)), 'Missing or changed Slurm request test')


def policy():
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
    return dict(contract=PLACEMENT_CONTRACT,family=assignment,driver='recorded',
                numerical=dict(contract=PROBE,atol=ATOL,rtol=RTOL,width=WIDTH),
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


def _compare(actual,reference,where):
    for i,(x,y) in enumerate(zip(actual,reference)):
        if abs(x-y)>ATOL+RTOL*abs(y):
            raise ValueError(f'GPU numerical check failed for {where}, coordinate {i}, '
                             f'observed {x:.9g}, reference {y:.9g}')


def verify_probe(probe):
    require(isinstance(probe,dict) and set(probe)=={'contract','values'}
            and probe['contract']==PROBE and isinstance(probe['values'],list)
            and len(probe['values'])==4,'Missing four-card numerical check')
    for i,row in enumerate(probe['values']):
        require(isinstance(row,list) and len(row)==WIDTH
                and all(type(x) is float and math.isfinite(x) for x in row)
                and all(x>0 for x in row[-4:]) and any(row[:24]) and any(row[24:40])
                and any(row[40:64]),'Invalid GPU numerical evidence on card '+str(i))
        _compare(row,probe['values'][0],f'card {i} vs card 0')


def verify_hardware(profile,expected):
    model,capability = DEVICES[expected]
    require(isinstance(profile,dict) and set(profile)=={
            'family','capability','names','driver','runtime','transport','numerical'},
            'Incomplete or unknown GPU profile')
    driver = profile['driver']
    require(isinstance(driver,list) and len(driver)==1 and isinstance(driver[0],str)
            and re.fullmatch(r'[0-9]+(?:\.[0-9]+)+',driver[0]),'Invalid NVIDIA driver record')
    require(profile.get('family')==expected
            and profile.get('capability')==list(capability)
            and profile.get('names') in ([model]*4,['NVIDIA '+model]*4)
            and profile.get('runtime')=='11.8' and profile.get('transport')==dict(
                devices=[f'cuda:{i}' for i in range(4)],reduction='0+1+2+3',peer_copy=False),
            'Unexpected four-card hardware for '+expected)
    verify_probe(profile['numerical'])


def check_compatibility(profile,reference,family,key):
    """No chaining across drivers. Always compare to the original family mechanics."""
    verify_hardware(reference,family)
    verify_hardware(profile,family)
    for i,row in enumerate(profile['numerical']['values']):
        _compare(row,reference['numerical']['values'][i],f'{key} {family} card {i}')
