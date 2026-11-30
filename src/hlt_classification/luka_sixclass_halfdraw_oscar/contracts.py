"""One fresh half-draw B256 fit; full population and historical teachers retained."""
import math
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_wide_b256_oscar import contracts as original
from hlt_classification.luka_sixclass_b128_oscar import contracts as reference

PREFIX = 'LUKA_SIXCLASS_HALFDRAW_OSCAR'
SCHEMA_VERSION = 2
FLAGS = dict(original.FLAGS)
STAGES = ('DE000',)
EXTERNAL = ('OFFLINE', 'M0HLT', 'CONCAT', 'UE100', 'DE050')
REFERENCES = (*EXTERNAL, 'DE000')
TEACHERS = {'DE000': original.TEACHERS['DE000']}
COORDINATES = {'DE000': original.COORDINATES['DE000']}
CLASS_NAMES, EDGES, BINS = original.CLASS_NAMES, original.EDGES, original.BINS
ELIGIBLE = REFERENCE_DRAWS = original.DRAWS
DRAWS = REFERENCE_DRAWS // 2
EPOCHS, BATCH = 20, 256
STEPS = math.ceil(DRAWS / BATCH)
# User revision: TRAIN batch 256, with the same half-draw budget and 20 epochs.
EVAL_BATCH, EXPORT_BATCH = 256, original.EXPORT_BATCH
COUNTS, OUTSIDE, UNUSED = dict(original.COUNTS), dict(original.OUTSIDE), original.UNUSED
PARENT_HASH, ROLE_POPULATION_HASH, POPULATION_HASH = original.PARENT_HASH, original.ROLE_POPULATION_HASH, original.POPULATION_HASH
GPUS, SITE, DATASET, TRANSFER_HASH = dict(original.GPUS), dict(original.SITE), original.DATASET, original.TRANSFER_HASH
SAMPLER_SEED, NEGATIVE_SEED = original.SAMPLER_SEED, original.NEGATIVE_SEED
AUTH = 'AUTHORIZE_SIXCLASS_HALFDRAW_OSCAR_V2'
RESULT_GIB = 5
EMA_DECAY = 0.999
REFERENCE_COMMIT = 'c29d73ea90b517661f5bc3a24ca1115b0a9adf3a'
REFERENCE_JOB = '9771555'
REFERENCE_SEARCH_ROOT = '/oscar/home/rlyang/hlt_classification/checkpoints'
PARENT_ROOT = '/oscar/home/rlyang/hlt_classification/checkpoints/luka_sixclass_wide_long_b94cb3d2_r1'
PARENT_SPEC = PARENT_ROOT + '/campaign_spec.json'
PARENT_COMMIT = 'b94cb3d23c4fee6c05dbf6d1401d44474366e119'
JOBS = dict(OFFLINE='9544070', M0HLT='9544071', CONCAT='9636337',
            UE100='9636338', DE050='9636339', DE000='9636340')
learning_rate, coefficient, population_policy = original.learning_rate, original.coefficient, original.population_policy


def artifact(kind, *, parents=None, **fields):
    if set(fields).intersection(('contract', 'schema_version', 'parents', *FLAGS)):
        raise ValueError('Reserved artifact fields')
    return with_content_hash(dict(contract=f'{PREFIX}_{kind}/v{SCHEMA_VERSION}', schema_version=SCHEMA_VERSION,
                                  parents=dict(parents or {}), **FLAGS, **fields))


def validate(value, kind, parents=None):
    validate_content_hash(value, expected_contract=f'{PREFIX}_{kind}/v{SCHEMA_VERSION}', expected_schema_version=SCHEMA_VERSION)
    if any(value.get(k) != v for k, v in FLAGS.items()):
        raise ValueError('Scientific scope differs')
    if parents is not None and value.get('parents') != parents:
        raise ValueError('Parent bindings differ')
    return value


def main_policy(stage):
    if stage not in STAGES:
        raise PermissionError('Only fresh DE000 is registered')
    return original.main_policy(stage)


def node(stage):
    main_policy(stage)
    return original.node(stage)


def ema_policy():
    return dict(decay=EMA_DECAY, clock='optimizer_step', start='first_post_optimizer_state',
                parameters='native_encoder_and_classifier_only',
                floating_buffers='exponential_average', integer_buffers='copy_latest',
                batchnorm_recalibration=False, training_feedback=False,
                evaluation_parameters_require_grad=False,
                selection='independent_in_range_macro_auc', evaluation='every_epoch',
                anchors='historical_non_ema_M0HLT_OFFLINE', matched_ema_anchors=False)


def recipe():
    old = reference.recipe()
    fields = {k:v for k,v in old.items() if k not in ('content_hash','contract','schema_version','parents',*FLAGS)}
    fields.update(base_recipe_sha256=old['content_hash'], batch_size=BATCH,
                  eligible_train_rows=ELIGIBLE, draws_per_epoch=DRAWS,
                  updates_per_epoch=STEPS, last_batch_size=DRAWS % BATCH,
                  evaluation_batch_size=EVAL_BATCH, teacher_source='frozen_completed_wide_b256',
                  exported_banks=[], scientific_stages=list(STAGES),
                  controlled_change='half_draws_B256_twenty_epoch_schedule',
                  primary_comparison='completed_full_draw_B256_DE000',
                  sampling_sequence='prefix_of_full_B128_epoch_draws_v1',
                  reference_draws_per_epoch=REFERENCE_DRAWS,
                  schedule_units='shortened_epochs_not_matched_processed_jets',
                  total_training_draws=EPOCHS*DRAWS, ema=ema_policy())
    return artifact('RECIPE', parents=dict(reference_recipe=old['content_hash']), **fields)


def tasks(version=SCHEMA_VERSION):
    if version != SCHEMA_VERSION:
        raise ValueError('Unsupported half-draw spec')
    return {'train_DE000': []}


def task_stage(task):
    if task not in tasks():
        raise PermissionError('Only train_DE000 may run')
    return 'DE000'


def epoch_window(spec, task):
    task_stage(task)
    return 1, EPOCHS
