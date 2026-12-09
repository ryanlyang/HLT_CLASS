"""Independent all-EMA tail, reusing completed anchors without job mutation."""
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as original

PREFIX = 'LUKA_SIXCLASS_EMA_TAIL_OSCAR'
AUTH = 'AUTHORIZE_SIXCLASS_EMA_TAIL_V1'
PARENT_COMMIT = 'ac354a14189541c9eaa6d368e3a064444c57c8a4'
STUDENTS = ('UE100', 'DE050', 'DE000')
REUSED = ('OFFLINE', 'M0HLT', 'CONCAT')
STAGES, TEACHERS = original.STAGES, original.TEACHERS
RESULT_GIB = 16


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
        learning_rate_schedule='original_absolute_update_clock', teacher_readout='selected_ema',
        finish_request='immutable_stage_request_with_accepted_job_and_after_check',
        finish_ack='durable_before_export_reused_on_retry',
        upstream='authenticated_completed_OFFLINE_M0HLT_CONCAT',
        student_initialization='fresh', existing_jobs='preserve_all')


def tasks():
    return dict(train_UE100=[], train_DE050=['train_UE100'], train_DE000=['train_DE050'])


def task_stage(task):
    if task not in tasks(): raise PermissionError('Unknown manual student task')
    return task.split('_', 1)[1]


def minutes():
    return {task: 2880 for task in tasks()}
