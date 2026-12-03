"""Three fresh CE+reconstruction fits; no embedding, teachers or segmentation."""
from copy import deepcopy
import math
from hlt_classification.data.cache_contracts import with_content_hash,validate_content_hash
from hlt_classification.luka_d20_full_hydra import contracts as donor

PREFIX='LUKA_D20_EMB0_HYDRA'
FLAGS=dict(donor.FLAGS)
SEEDS=(20,21,22)
BASE_ARMS=ARMS=('D20_EMB0',)
FITS=GPU_TASKS=tuple(f'D20_EMB0_s{s}' for s in SEEDS)
READOUTS=('RAW','EMA05')
COUNTS=dict(donor.COUNTS)
BATCH,EPOCHS,BN_ROWS=256,20,8192
CLASS_NAMES,EDGES,POPULATION_HASH=donor.CLASS_NAMES,donor.EDGES,donor.POPULATION_HASH
BASE,DATASET,SITE=donor.BASE,donor.DATASET,dict(donor.SITE)
PARENT=BASE+'/runs/d20_full_5af66449_r1'
PARENT_COMMIT='5af66449d2b56ae37b01a642c7246027db94b097'
AUTH='AUTHORIZE_D20_EMB0_THREE_SEED_SINGLE_JOB_V1'
RESOURCES=dict(donor.RESOURCES,minutes=7*24*60)
RESULT_BYTES,RESERVE_BYTES=4*2**30,2*2**30
population_parent=donor.population_parent

def artifact(kind,*,parents=None,**fields):
    if kind=='TARGET_NORMALIZATION':return donor.artifact(kind,parents=parents,**fields)
    if set(fields)&{'contract','schema_version','parents',*FLAGS}:raise ValueError('Reserved artifact fields')
    return with_content_hash(dict(contract=PREFIX+'_'+kind+'/v1',schema_version=1,
        parents=dict(parents or {}),**FLAGS,**fields))

def validate(value,kind,parents=None):
    if kind=='TARGET_NORMALIZATION':return donor.validate(value,kind,parents)
    validate_content_hash(value,expected_contract=PREFIX+'_'+kind+'/v1',expected_schema_version=1)
    if any(value.get(k)!=v for k,v in FLAGS.items()) or (parents is not None and value.get('parents')!=parents):
        raise ValueError('EMB0 scope/parents differ')
    return value

def base_task(task):
    if task not in FITS:raise ValueError('Unregistered EMB0 fit')
    return task.replace('D20_EMB0_','D20_',1)

def cell(task):
    return dict(donor.cell(base_task(task)),arm='D20_EMB0',embedding_weight=0.,teacher=None,
                main_kd_weight=0.,ce_weight=1.)

def seeds(task):return donor.seeds(base_task(task))
def seeds_for(arm):return SEEDS if arm=='D20_EMB0' else ()
def readouts(task):cell(task);return READOUTS
def weights(task,position):return donor.weights(base_task(task),position)
def learning_rate(position):return donor.learning_rate(position)
def decoder_config(task):return donor.decoder_config(base_task(task))

def tasks():
    return dict(prepare=[],**{task:['prepare'] for task in FITS},report=list(FITS))

def fit_minutes(measured):
    """Project all20 epochs from authenticated full-D20 timings, with EMA."""
    keys=('train_step_seconds','validation_pass_seconds','bn_seconds','input_build_seconds')
    if any(not isinstance(measured.get(k),(int,float)) or not math.isfinite(measured[k]) or measured[k]<0 for k in keys):
        raise ValueError('Missing finite parent resource timings')
    seconds=1.5*(measured['input_build_seconds']+20*(9720*measured['train_step_seconds']+
        2*measured['validation_pass_seconds']+measured['bn_seconds'])+2*measured['validation_pass_seconds'])+3600
    minutes=max(60,60*math.ceil(seconds/3600)+60)
    if minutes>RESOURCES['minutes']:raise ValueError('Projected full fit exceeds seven-day envelope')
    return minutes

def recipe():
    parent=deepcopy(donor.recipe())
    body={k:v for k,v in parent.items() if k not in ('contract','schema_version','parents','content_hash',*FLAGS)}
    body.update(fits=list(FITS),nodes={t:cell(t) for t in FITS},readouts={t:list(READOUTS) for t in FITS},
        primary='RAW',segments=1,epochs_per_segment=20,teacher_readout=None,teacher_temperature=None,
        bank_standardization=None,resume='completion_last_epoch_full_model_optimizer_native_EMA_selected_states_rank_RNG',
        embedding='disabled_from_first_update',teacher_bank='forbidden',
        capture='native_jet_and_block8_tokens_for_reconstruction_independent_of_embedding',
        parent_recipe_sha256=parent['content_hash'])
    return artifact('RECIPE',**body)
