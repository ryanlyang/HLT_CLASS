"""Bounded observational probe; no scientific training or holdout access."""
from hlt_classification.data.cache_contracts import with_content_hash,validate_content_hash
from hlt_classification.luka_d20_full_hydra import contracts as science

PREFIX='LUKA_D20_ENCODER_UPDATES_HYDRA'
FLAGS=dict(final_test_accessed=False,final_test_sealed=True,
    event_independence_verified=False,old_trial_overlap_verified=False,
    evaluation_scope='train_gradient_diagnostic',diagnostic_updates_discarded=True)
BASE=science.BASE
PARENT=BASE+'/runs/d20_full_5af66449_r1'
DEFAULT_TASKS=('D20_s20','D20_EMB25_s20','D20_s22')
ALLOWED=tuple(t for t in science.FITS if science.cell(t)['reconstruction'])
BATCH=256
BATCHES=4
SAMPLER_SEED=2026120301
EMBEDDING_WEIGHTS=(0.,2.5,5.)
AUTH='AUTHORIZE_D20_ENCODER_UPDATE_DIAGNOSTIC_V1'
RESOURCES=dict(cpus=12,memory_mb=96000,gpus=4,minutes=60,gpu_type='geforce_gtx_1080_ti')
TOLERANCE=5e-4

def artifact(kind,*,parents=None,**fields):
    if set(fields)&{'contract','schema_version','parents','content_hash',*FLAGS}:raise ValueError('Reserved probe fields')
    return with_content_hash(dict(contract=PREFIX+'_'+kind+'/v1',schema_version=1,
        parents=dict(parents or {}),**FLAGS,**fields))

def validate(value,kind,parents=None):
    validate_content_hash(value,expected_contract=PREFIX+'_'+kind+'/v1',expected_schema_version=1)
    if any(value.get(k)!=v for k,v in FLAGS.items()) or parents is not None and value['parents']!=parents:
        raise ValueError('Diagnostic scope/parents differ')
    return value

def task(value):
    if value not in ALLOWED:raise PermissionError('Registered reconstruction task required')
    return science.cell(value)

def recipe():
    return artifact('POLICY',tasks=list(DEFAULT_TASKS),allowed=list(ALLOWED),batch=BATCH,batches=BATCHES,
        sampler_seed=SAMPLER_SEED,embedding_weights=list(EMBEDDING_WEIGHTS),position='next_update_after_committed_epoch',
        restore='full_model_AdamW_and_recorded_rank_RNG_before_each_alternative_next_batch',
        scope='same_checkpoint_counterfactual_updates_not_trained_model_performance',
        encoder='mod_parameters_except_mod.fc',normalization='production_SyncBN',precision='FP32_TF32_off',
        parity_relative_l2=TOLERANCE,resources=RESOURCES,science_fits=0)
