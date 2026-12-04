"""Two-seed mechanistic controls; repeats never change scientific RNG seeds."""
import math,re
from hlt_classification.data.cache_contracts import with_content_hash,validate_content_hash
from hlt_classification.luka_balanced_reconstruction_hydra import contracts as original
from hlt_classification.luka_fullstat.recipe import learning_rate as original_lr

PREFIX='LUKA_D20_600K_REPLAY_HYDRA'
FLAGS=dict(original.FLAGS)
BASE=original.BASE;DATASET=original.DATASET
PARENT=BASE+'/runs/balanced_reco_600k_dc5920f0_r1'
PARENT_COMMIT='dc5920f0ed95beeb288816276beb36c485332561'
POPULATION_HASH=original.POPULATION_HASH
NORMALIZATION_HASH='c06fa2b1d349e0a8615d0ef14132975bd6f1b543a46d3df3ebe2c455da9ffc59'
COUNTS=dict(original.COUNTS);BATCH=128;EPOCHS=20;BN_ROWS=8192
SEEDS=(10,11);TEACHERS=(10,11);READOUTS=original.READOUTS;CLASS_NAMES=original.CLASS_NAMES
RESOURCES=dict(original.RESOURCES,memory_mb=96000)
AUTH='AUTHORIZE_D20_600K_CONTROLLED_REPLAY_V1'


def artifact(kind,*,parents=None,**fields):
    if set(fields)&{'contract','schema_version','parents','content_hash',*FLAGS}:raise ValueError('Reserved replay fields')
    return with_content_hash(dict(contract=PREFIX+'_'+kind+'/v1',schema_version=1,parents=dict(parents or {}),**FLAGS,**fields))


def validate(value,kind,parents=None):
    validate_content_hash(value,expected_contract=PREFIX+'_'+kind+'/v1',expected_schema_version=1)
    if any(value.get(k)!=v for k,v in FLAGS.items()) or parents is not None and value['parents']!=parents:raise ValueError('Replay scope/parents differ')
    return value


def fits():
    out=[]
    for s in SEEDS:
        for block in ('B5','E0','E25','LR1'):
            out += [f'{block}_{switch}_s{s}_r1' for switch in ('ON','OFF')]
        out += [f'B5_{switch}_s{s}_r2' for switch in ('ON','OFF')]
        out += [f'{block}_ON_s{s}_r1' for block in ('EARLY','STRONG','SHUFFLE')]
    return tuple(out)


FITS=fits()


def cell(task):
    if task not in FITS:raise ValueError('Unregistered replay fit')
    match=re.fullmatch(r'(B5|E0|E25|LR1|EARLY|STRONG|SHUFFLE)_(ON|OFF)_s(10|11)_r([12])',task)
    block,switch,s,repeat=match.groups();s,repeat=map(int,(s,repeat));t=s
    embedding={'E0':0.,'E25':2.5}.get(block,5.)
    return dict(arm='D20',block=block,seed=s,teacher_seed=t,repeat=repeat,encoder_enabled=switch=='ON',
        coordinate='D000',embedding_weight=embedding,main_kd_weight=0.,ce_weight=1.,reconstruction=True,
        delay=0. if block=='EARLY' else 3.,ramp=3. if block=='EARLY' else 6.,shape='cosine',
        maximum=1. if block=='STRONG' else .3,decoder_maximum=.3,decoder_warm=True,token_layers=[8],
        teacher=None if embedding==0 else f'U100_s{t}',peak_lr=1e-4 if block=='LR1' else 3e-4,
        target_assignment='within_class_pt_derangement' if block=='SHUFFLE' else 'paired',
        exact_original=block=='B5' and switch=='ON' and s==t and s in (10,11))


def seeds(task):
    index=cell(task)['seed']
    return dict(native=2026111911+1000003*index,predictor=2026111913+1000003*index,
        dropout=2026111917+1000003*index,sampler=2026111921+1000003*index,
        decoder_dropout=2026111923+1000003*index,bn=2026111927)


def weights(task,position):
    if not math.isfinite(position) or not 0<=position<=EPOCHS:raise ValueError('Invalid draw clock')
    x=cell(task);f=min(1.,max(0.,(position-x['delay'])/x['ramp']));f=.5*(1-math.cos(math.pi*f));enc=x['maximum']*f
    return enc if x['encoder_enabled'] else 0.,.3


def learning_rate(task,position):
    if not math.isfinite(position) or not 0<position<=20:raise ValueError('Invalid draw clock')
    return original_lr(position) if cell(task)['peak_lr']==3e-4 else original_lr(position)/3


def decoder_config(task):
    return dict(family='R',source='OFFLINE',memory='tokens',seed_index=cell(task)['seed'],token_layers=[8],field_weights=(1.,1.,1.))


def recipe():
    return artifact('RECIPE',original=original.recipe(),optimizer=original.recipe()['optimizer'],counts=COUNTS,
        batch=BATCH,epochs=EPOCHS,draws=COUNTS['train'],student_seeds=list(SEEDS),teacher_banks=list(TEACHERS),
        readouts=list(READOUTS),primary='RAW',repeats='same_model_dropout_sampler_decoder_rng',
        intervention='encoder_reconstruction_VJP_only_decoder_training_preserved',
        mechanisms=['embedding0','embedding2.5','lower_peak_LR1e-4','earlier_reconstruction',
            'stronger_encoder_only_reconstruction','within_class_pt_TRAIN_target_derangement'],
        inference='HLT_only',final_test_policy='sealed',late_epochs=list(range(16,21)))
