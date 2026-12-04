"""Measured tensor inventory; HOME admission is registration-only."""
import math,shutil
from pathlib import Path
from . import contracts as c,model


def estimate(maximum):
    net=model.fresh('B5_ON_s10_r1',maximum);state=net.state_dict()
    native=sum(v.numel()*v.element_size() for k,v in state.items() if k.startswith('mod.'))
    all_state=sum(v.numel()*v.element_size() for v in state.values());params=sum(p.numel()*p.element_size() for p in net.parameters())
    restart=all_state+2*params+6*native+8*2**20;del net
    retained=4*sum(c.cell(t)['block']=='B5' for t in c.FITS)
    predictions=len(c.FITS)*len(c.READOUTS)*c.COUNTS['validation']*(32+8+6*4)
    selected=len(c.FITS)*len(c.READOUTS)*native
    estimated=int(1.15*((2*len(c.FITS)+retained)*restart+predictions+selected)+2*2**30)
    allowance=math.ceil(estimated/2**30)*2**30
    return dict(native_bytes=native,maximum_restart_bytes=restart,retained_milestone_states=retained,
        conservative_output_bytes=estimated,allowance_bytes=allowance,reserve_bytes=2*2**30,
        persistent_particle_cache=False,automatic_home_rechecks=False)


def check(root,inventory,available_gib):
    anchor=Path(root)
    while not anchor.exists():anchor=anchor.parent
    if type(available_gib)!=int or available_gib<0:raise ValueError('Declare available whole GiB')
    free=min(shutil.disk_usage(anchor).free,available_gib*2**30)
    needed=inventory['allowance_bytes']+inventory['reserve_bytes']
    if free<needed:raise OSError(f'Need {math.ceil(needed/2**30)} GiB initially for26 fits and retained diagnostic states')
    return dict(available_bytes=free,required_bytes=needed,registration_only=True)
