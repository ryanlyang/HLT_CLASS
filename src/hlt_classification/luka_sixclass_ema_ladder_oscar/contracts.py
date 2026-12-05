"""Uncapped six-fit EMA teacher ladder with forty validation checks, version one."""
import math
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_wide_b256_oscar import contracts as original

PREFIX='LUKA_SIXCLASS_EMA_LADDER_OSCAR'
SCHEMA_VERSION=1
FLAGS=dict(original.FLAGS)
STAGES,COORDINATES,TEACHERS=original.STAGES,original.COORDINATES,original.TEACHERS
CLASS_NAMES,EDGES,BINS=original.CLASS_NAMES,original.EDGES,original.BINS
ELIGIBLE=DRAWS=2488148
EPOCHS,BATCH,EVAL_BATCH,EXPORT_BATCH=20,256,256,128
STEPS=math.ceil(DRAWS/BATCH)
CHECKS=2*EPOCHS
COUNTS=dict(original.COUNTS,train=ELIGIBLE)
OUTSIDE,UNUSED=dict(original.OUTSIDE),original.UNUSED
PARENT_HASH,ROLE_POPULATION_HASH=original.PARENT_HASH,original.ROLE_POPULATION_HASH
POPULATION_HASH=original.POPULATION_HASH
GPUS,SITE,DATASET,TRANSFER_HASH=original.GPUS,original.SITE,original.DATASET,original.TRANSFER_HASH
SAMPLER_SEED,NEGATIVE_SEED,BLOCK=original.SAMPLER_SEED,original.NEGATIVE_SEED,original.BLOCK
AUTH='AUTHORIZE_SIXCLASS_EMA_LADDER_OSCAR_V1'
RESULT_GIB=24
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


def population_policy():
    return original.population_policy()


def cursor(check_index):
    if type(check_index)!=int or not 1<=check_index<=CHECKS:
        raise ValueError('Validation check index must be in 1..40')
    epoch=(check_index+1)//2
    batch=(STEPS+1)//2 if check_index%2 else STEPS
    consumed=min(DRAWS,batch*BATCH)
    return dict(check_index=check_index,epoch=epoch,epoch_fraction=check_index/2,
        batch=batch,update=(epoch-1)*STEPS+batch,draws_consumed=consumed,
        total_draws=(epoch-1)*DRAWS+consumed)


def validation_policy():
    return dict(checks_per_epoch=2,total_checks=CHECKS,
        first_check_batch=(STEPS+1)//2,first_check_draws=cursor(1)['draws_consumed'],
        selection='independent_raw_ema_in_range_macro_auc_existing_ties',
        primary_readout='ema',checkpoint_unit='validation_check',
        full_epochs=EPOCHS,loss_means='since_previous_check',
        sampling_evidence='consumed_prefix_of_current_full_epoch')


def ema_policy():
    return dict(decay=EMA_DECAY,clock='optimizer_step',start='first_post_optimizer_state',
        parameters='native_encoder_and_classifier_only',floating_buffers='exponential_average',
        integer_buffers='copy_latest',batchnorm_recalibration=False,training_feedback=False,
        evaluation_parameters_require_grad=False,selection='independent_in_range_macro_auc',
        evaluation='twice_per_full_epoch',anchors='same_campaign_matching_readout_M0HLT_OFFLINE',
        matched_ema_anchors=True,teacher_readout='selected_ema_only')


def recipe():
    old=original.recipe()
    fields={k:v for k,v in old.items() if k not in ('content_hash','contract','schema_version','parents',*FLAGS)}
    fields.update(base_recipe_sha256=old['content_hash'],eligible_train_rows=ELIGIBLE,
        draws_per_epoch=DRAWS,updates_per_epoch=STEPS,last_batch_size=DRAWS%BATCH,
        evaluation_batch_size=EVAL_BATCH,population_policy=population_policy(),
        total_training_draws=EPOCHS*DRAWS,schedule_units='twenty_full_uncapped_epochs',
        validation_policy=validation_policy(),outside_validation='twice_per_full_epoch_diagnostic_only',
        full_hbb_selection='max_binary_auc_then_earliest_check_diagnostic_only',
        ema=ema_policy(),teacher_readout='selected_ema_only',
        contrastive_teacher_readout='same_selected_ema_OFFLINE_bank')
    return artifact('RECIPE',parents=dict(base_recipe=old['content_hash']),**fields)


def tasks(version=1):
    if version!=1:raise ValueError('Unsupported EMA ladder spec')
    return original.tasks()


def task_stage(task):
    if task not in tasks():raise PermissionError('Unregistered task')
    return task.removeprefix('train_')


def epoch_window(spec,task):
    task_stage(task)
    return 1,CHECKS


def valid_minutes(version,minutes):
    return (version==1 and set(minutes)==set(tasks()) and minutes['train_CONCAT']==LONG_CONCAT_MINUTES
            and all(type(v)==int and (60<=v<=2880 if k!='train_CONCAT' else v==LONG_CONCAT_MINUTES)
                    for k,v in minutes.items()))
