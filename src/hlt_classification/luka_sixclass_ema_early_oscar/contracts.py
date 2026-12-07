"""A separate recovery identity; never relabel a partial fit as twenty epochs."""
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as original

PREFIX = 'LUKA_SIXCLASS_EMA_EARLY_OSCAR'
AUTH = 'AUTHORIZE_SIXCLASS_EMA_EARLY_RECOVERY_V1'
FLAGS = dict(original.FLAGS)
ANCHORS = ('OFFLINE', 'M0HLT')
STAGES = original.STAGES
TEACHERS = original.TEACHERS
RESULT_GIB = 16
COUNTS, OUTSIDE = original.COUNTS, original.OUTSIDE
REQUIRED_PARENT_COMMIT = '82b10fb026c913523469447cd812e7376414a66d'


def artifact(kind, *, parents=None, **fields):
    if set(fields).intersection(('contract', 'schema_version', 'parents', *FLAGS)):
        raise ValueError('Reserved recovery fields')
    return with_content_hash(dict(contract=f'{PREFIX}_{kind}/v1', schema_version=1,
                                  parents=dict(parents or {}), **FLAGS, **fields))


def validate(value, kind, parents=None):
    validate_content_hash(value, expected_contract=f'{PREFIX}_{kind}/v1', expected_schema_version=1)
    if any(value.get(k) != v for k, v in FLAGS.items()):
        raise ValueError('Recovery scientific scope differs')
    if parents is not None and value['parents'] != parents:
        raise ValueError('Recovery parents differ')


def policy():
    return dict(reason='operator_requested_earlier_results', stage='CONCAT',
                cut='all_committed_checks_at_registration', automatic_early_stopping=False,
                selection=original.validation_policy()['selection'],
                parent_results='reuse_completed_OFFLINE_M0HLT', teacher_readout='selected_ema_only',
                new_student_epochs=20, original_schedule_preserved=True,
                later_parent_commits='retained_excluded_from_locked_selection')


def tasks():
    return dict(finalize_CONCAT=[], train_UE100=['finalize_CONCAT'],
                train_DE050=['train_UE100'], train_DE000=['train_DE050'])


def task_stage(task):
    if task not in tasks():
        raise PermissionError('Unregistered recovery task')
    return task.split('_', 1)[1]


def minutes():
    return {task: 1440 if task == 'finalize_CONCAT' else 2880 for task in tasks()}
