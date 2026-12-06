"""Measured serializer inventory; HOME headroom is checked only at registration."""
import io
import math
import shutil
from pathlib import Path
import torch
from . import contracts as c,model


def serialized_bytes(value):
    buffer=io.BytesIO();torch.save(value,buffer)
    return buffer.getbuffer().nbytes


def estimate(maximum):
    net=model.fresh(c.FITS[0],maximum)
    state=net.state_dict()
    native={k:v.detach().clone() for k,v in state.items() if k.startswith('mod.')}
    native_bytes=serialized_bytes(native)
    # Allocate independent storages as real model/moments/EMA/selected snapshots
    # do; sharing one placeholder would undercount torch.save's tensor payloads.
    moments={i:dict(step=torch.tensor(1.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
             for i,p in enumerate(net.parameters())}
    snapshot=dict(model=state,optimizer=dict(state=moments),
        averages={name:{k:v.clone() for k,v in native.items()} for name in ('EMA05','EMA10',*c.DELAYED_READOUTS)},
        best={name:{k:v.clone() for k,v in native.items()} for name in c.READOUTS},
        controller_state={},rng=[dict(cpu=torch.get_rng_state()) for _ in range(4)])
    restart=serialized_bytes(snapshot)+8*2**20
    del snapshot,moments,net,state,native
    predictions=len(c.FITS)*len(c.READOUTS)*c.COUNTS['validation']*(32+8+6*4)
    selected=len(c.FITS)*len(c.READOUTS)*native_bytes
    # One IDs/labels payload and 50 probability matrices per mixing job.
    mixing=len(c.MIX_TASKS)*c.COUNTS['validation']*(32+8+50*6*4)
    estimated=int(1.15*(2*len(c.FITS)*restart+predictions+selected+mixing)+2*2**30)
    allowance=math.ceil(estimated/2**30)*2**30
    return dict(native_bytes=native_bytes,maximum_restart_bytes=restart,retained_milestone_states=0,
        mixing_prediction_bytes=mixing,conservative_output_bytes=estimated,allowance_bytes=allowance,
        reserve_bytes=2*2**30,persistent_particle_cache=False,automatic_home_rechecks=False,
        serializer='actual_initialized_torch_save_with_independent_optimizer_EMA_selected_storages')


def check(root,inventory,available_gib):
    anchor=Path(root)
    while not anchor.exists():anchor=anchor.parent
    if type(available_gib)!=int or available_gib<0:raise ValueError('Declare available whole GiB')
    free=min(shutil.disk_usage(anchor).free,available_gib*2**30)
    needed=inventory['allowance_bytes']+inventory['reserve_bytes']
    if free<needed:raise OSError(f'Need {math.ceil(needed/2**30)} GiB initially for26 fits and two evaluations')
    return dict(available_bytes=free,required_bytes=needed,registration_only=True)
