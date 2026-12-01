"""Fresh six-fit cap50k population and matched raw/EMA protocol, version one."""
import math
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_wide_b256_oscar import contracts as original

PREFIX='LUKA_SIXCLASS_CAP50K_OSCAR'
SCHEMA_VERSION=1
FLAGS=dict(original.FLAGS)
STAGES,COORDINATES,TEACHERS=original.STAGES,original.COORDINATES,original.TEACHERS
CLASS_NAMES,EDGES,BINS=original.CLASS_NAMES,original.EDGES,original.BINS
CAP,CAP_SEED=50000,50000
ORIGINAL_ELIGIBLE=original.ELIGIBLE
ELIGIBLE=DRAWS=1598978
EPOCHS,BATCH,EVAL_BATCH,EXPORT_BATCH=20,256,256,128
STEPS=math.ceil(DRAWS/BATCH)
COUNTS=dict(original.COUNTS,train=ELIGIBLE)
OUTSIDE,UNUSED=dict(original.OUTSIDE),original.UNUSED
PARENT_HASH,ROLE_POPULATION_HASH=original.PARENT_HASH,original.ROLE_POPULATION_HASH
POPULATION_HASH='bf26882a6fb1895f42cb126440ca539b460bc0deac78748587e82cdae65fff69'
GPUS,SITE,DATASET,TRANSFER_HASH=original.GPUS,original.SITE,original.DATASET,original.TRANSFER_HASH
SAMPLER_SEED,NEGATIVE_SEED,BLOCK=original.SAMPLER_SEED,original.NEGATIVE_SEED,original.BLOCK
AUTH='AUTHORIZE_SIXCLASS_CAP50K_OSCAR_V1'
RESULT_GIB=18
LONG_CONCAT_MINUTES=4320
EMA_DECAY=.999
learning_rate,coefficient,main_policy,node=original.learning_rate,original.coefficient,original.main_policy,original.node


def artifact(kind,*,parents=None,**fields):
    if set(fields).intersection(('contract','schema_version','parents',*FLAGS)):
        raise ValueError('Reserved artifact fields')
    return with_content_hash(dict(contract=f'{PREFIX}_{kind}/v1',schema_version=1,
                                  parents=dict(parents or {}),**FLAGS,**fields))


def validate(value,kind,parents=None):
    validate_content_hash(value,expected_contract=f'{PREFIX}_{kind}/v1',expected_schema_version=1)
    if any(value.get(k)!=v for k,v in FLAGS.items()):raise ValueError('Scientific scope differs')
    if parents is not None and value.get('parents')!=parents:raise ValueError('Parent bindings differ')
    return value


def cap_policy():
    return dict(maximum_per_class_bin=CAP,seed=CAP_SEED,
        algorithm='PCG64_SeedSequence_seed_class_bin_choice_without_replacement_v1',
        input_order='canonical_extended_TRAIN_rows',output_order='original_canonical_order',
        subset='fixed_across_models_and_epochs',excluded_rows='retain_TRAIN_role_never_reassign',
        original_eligible=ORIGINAL_ELIGIBLE,retained=ELIGIBLE,
        application='before_particle_materialization_and_all_training_target_construction')


def population_policy():
    return dict(original.population_policy(),counts=COUNTS,cap=cap_policy())


def ema_policy():
    return dict(decay=EMA_DECAY,clock='optimizer_step',start='first_post_optimizer_state',
        parameters='native_encoder_and_classifier_only',floating_buffers='exponential_average',
        integer_buffers='copy_latest',batchnorm_recalibration=False,training_feedback=False,
        evaluation_parameters_require_grad=False,selection='independent_in_range_macro_auc',
        evaluation='every_epoch',anchors='same_campaign_matching_readout_M0HLT_OFFLINE',
        matched_ema_anchors=True,teacher_readout='normal_only')


def recipe():
    old=original.recipe()
    fields={k:v for k,v in old.items() if k not in ('content_hash','contract','schema_version','parents',*FLAGS)}
    fields.update(base_recipe_sha256=old['content_hash'],eligible_train_rows=ELIGIBLE,
        draws_per_epoch=DRAWS,updates_per_epoch=STEPS,last_batch_size=DRAWS%BATCH,
        evaluation_batch_size=EVAL_BATCH,population_policy=population_policy(),cap=cap_policy(),
        total_training_draws=EPOCHS*DRAWS,schedule_units='twenty_capped_epochs_not_matched_processed_jets',
        ema=ema_policy(),teacher_readout='normal_only')
    return artifact('RECIPE',parents=dict(base_recipe=old['content_hash']),**fields)


def tasks(version=1):
    if version!=1:raise ValueError('Unsupported cap50k spec')
    return original.tasks()


def task_stage(task):
    if task not in tasks():raise PermissionError('Unregistered task')
    return task.removeprefix('train_')


def epoch_window(spec,task):
    task_stage(task)
    return 1,EPOCHS


def valid_minutes(version,minutes):
    return (version==1 and set(minutes)==set(tasks()) and minutes['train_CONCAT']==LONG_CONCAT_MINUTES
            and all(type(v)==int and (60<=v<=2880 if k!='train_CONCAT' else v==LONG_CONCAT_MINUTES)
                    for k,v in minutes.items()))
