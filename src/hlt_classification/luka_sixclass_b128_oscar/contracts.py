"""One fresh B128 fit; immutable B256 teacher and anchor provenance."""
import math
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_wide_b256_oscar import contracts as original

PREFIX = 'LUKA_SIXCLASS_B128_OSCAR'
FLAGS = dict(original.FLAGS)
STAGES = ('DE000',)
EXTERNAL = ('OFFLINE', 'M0HLT', 'CONCAT', 'UE100', 'DE050')
REFERENCES = (*EXTERNAL, 'DE000')
TEACHERS = {'DE000': original.TEACHERS['DE000']}
COORDINATES = {'DE000': original.COORDINATES['DE000']}
CLASS_NAMES, EDGES, BINS = original.CLASS_NAMES, original.EDGES, original.BINS
ELIGIBLE = DRAWS = original.DRAWS
EPOCHS, BATCH, STEPS = 20, 128, math.ceil(DRAWS / 128)
# Only the TRAIN batch changes. Preserve validation/export batching.
EVAL_BATCH, EXPORT_BATCH = 256, original.EXPORT_BATCH
COUNTS, OUTSIDE, UNUSED = dict(original.COUNTS), dict(original.OUTSIDE), original.UNUSED
PARENT_HASH, ROLE_POPULATION_HASH, POPULATION_HASH = original.PARENT_HASH, original.ROLE_POPULATION_HASH, original.POPULATION_HASH
GPUS, SITE, DATASET, TRANSFER_HASH = dict(original.GPUS), dict(original.SITE), original.DATASET, original.TRANSFER_HASH
SAMPLER_SEED, NEGATIVE_SEED = original.SAMPLER_SEED, original.NEGATIVE_SEED
AUTH = 'AUTHORIZE_SIXCLASS_B128_OSCAR_V1'
RESULT_GIB = 4
PARENT_ROOT = '/oscar/home/rlyang/hlt_classification/checkpoints/luka_sixclass_wide_long_b94cb3d2_r1'
PARENT_SPEC = PARENT_ROOT + '/campaign_spec.json'
PARENT_COMMIT = 'b94cb3d23c4fee6c05dbf6d1401d44474366e119'
JOBS = dict(OFFLINE='9544070', M0HLT='9544071', CONCAT='9636337',
            UE100='9636338', DE050='9636339', DE000='9636340')
learning_rate, coefficient, population_policy = original.learning_rate, original.coefficient, original.population_policy


def artifact(kind, *, parents=None, **fields):
    if set(fields).intersection(('contract', 'schema_version', 'parents', *FLAGS)):
        raise ValueError('Reserved artifact fields')
    return with_content_hash(dict(contract=f'{PREFIX}_{kind}/v1', schema_version=1,
                                  parents=dict(parents or {}), **FLAGS, **fields))


def validate(value, kind, parents=None):
    validate_content_hash(value, expected_contract=f'{PREFIX}_{kind}/v1', expected_schema_version=1)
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


def recipe():
    old = original.recipe()
    fields = {k:v for k,v in old.items() if k not in ('content_hash','contract','schema_version','parents',*FLAGS)}
    fields.update(base_recipe_sha256=old['content_hash'], batch_size=BATCH,
                  updates_per_epoch=STEPS, last_batch_size=DRAWS % BATCH,
                  evaluation_batch_size=EVAL_BATCH, teacher_source='frozen_completed_wide_b256',
                  exported_banks=[], scientific_stages=list(STAGES),
                  controlled_change='training_batch_256_to_128_fixed_draw_epochs')
    return artifact('RECIPE', parents=dict(reference_recipe=old['content_hash']), **fields)


def tasks(version=1):
    if version != 1:
        raise ValueError('Unsupported B128 spec')
    return {'train_DE000': []}


def task_stage(task):
    if task not in tasks():
        raise PermissionError('Only train_DE000 may run')
    return 'DE000'


def epoch_window(spec, task):
    task_stage(task)
    return 1, EPOCHS
