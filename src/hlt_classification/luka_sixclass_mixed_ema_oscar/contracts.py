"""Separate identities for manually shortened students and pending-job upgrade."""
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as original

PREFIX = 'LUKA_SIXCLASS_MIXED_EMA_OSCAR'
AUTH = 'AUTHORIZE_SIXCLASS_MIXED_EMA_UPGRADE_V1'
PARENT_COMMIT = 'a033d715df31d9d58c98f60b6656a1526509ea33'
STUDENTS = ('DE000',)
NEW_ANCHORS = ('OFFLINE', 'M0HLT', 'CONCAT')
RAW_TEACHERS = ('UE100', 'DE050')
REUSED = (*NEW_ANCHORS, *RAW_TEACHERS)
STAGES = ('OFFLINE', 'M0HLT', 'CONCAT', 'DE000')
TEACHERS = {'DE000': original.TEACHERS['DE000']}
REPLACED_TASKS = ('train_UE100', 'train_DE050', 'train_DE000')
RESULT_GIB = 6
RAW_ROOT = '/oscar/home/rlyang/hlt_classification/checkpoints/luka_sixclass_wide_long_b94cb3d2_r1'
RAW_SPEC = RAW_ROOT+'/campaign_spec.json'
RAW_COMMIT = 'b94cb3d23c4fee6c05dbf6d1401d44474366e119'
RAW_SCHEMA = 5
RAW_JOBS = dict(UE100='9636338', DE050='9636339')
RAW_EPOCHS = dict(UE100=7, DE050=7)


def teacher_readouts():
    return dict(OFFLINE='ema', CONCAT='ema', UE100='raw', DE050='raw')


def ema_policy():
    return dict(original.ema_policy(), teacher_readout=teacher_readouts(),
        anchors='reused_new_EMA_ladder_matching_readout_M0HLT_OFFLINE')


def recipe():
    base = original.recipe()
    fields = {k:v for k,v in base.items() if k not in
              ('content_hash', 'contract', 'schema_version', 'parents', *original.FLAGS)}
    fields.update(scientific_stages=list(STUDENTS), exported_banks=[],
        teacher_readout=teacher_readouts(), ema=ema_policy(),
        teacher_source='new_ema_OFFLINE_CONCAT_and_frozen_uncapped_raw_UE100_DE050',
        contrastive_teacher_readout='same_selected_ema_OFFLINE_bank')
    return artifact('RECIPE', parents=dict(numerical_recipe=base['content_hash']), **fields)


def artifact(kind, *, parents=None, **fields):
    if set(fields).intersection(('contract', 'schema_version', 'parents', *original.FLAGS)):
        raise ValueError('Reserved manual campaign fields')
    return with_content_hash(dict(contract=f'{PREFIX}_{kind}/v1', schema_version=1,
        parents=dict(parents or {}), **original.FLAGS, **fields))


def validate(value, kind, parents=None):
    validate_content_hash(value, expected_contract=f'{PREFIX}_{kind}/v1', expected_schema_version=1)
    if any(value.get(k) != v for k, v in original.FLAGS.items()):
        raise ValueError('Manual campaign scope differs')
    if parents is not None and value['parents'] != parents:
        raise ValueError('Manual campaign parents differ')


def policy():
    return dict(manual_finish=True, automatic_patience=False, max_full_epochs=20,
        finish_boundary='next_committed_half_epoch_check', selection=original.validation_policy()['selection'],
        learning_rate_schedule='original_absolute_update_clock', teacher_readout=teacher_readouts(),
        finish_request='immutable_stage_request_with_accepted_job_and_after_check',
        finish_ack='durable_before_export_reused_on_retry', upstream_finalizer='preserve_existing_job')


def tasks():
    return dict(train_DE000=['finalize_CONCAT'])


def task_stage(task):
    if task not in tasks(): raise PermissionError('Unknown manual student task')
    return task.split('_', 1)[1]


def minutes():
    return {task: 2880 for task in tasks()}
