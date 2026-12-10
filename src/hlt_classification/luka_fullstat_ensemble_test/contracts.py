"""Frozen comparison and immutable evaluation records, separate from training."""
from pathlib import Path

from hlt_classification.data.cache_contracts import (
    load_json, validate_content_hash, with_content_hash,
)
from hlt_classification.jetclass2_delphes.schema import CLASS_NAMES
from hlt_classification.scouting.hcwdl_recovery import validate_submission_ledger

PREFIX = 'LUKA_FULLSTAT_ENSEMBLE_TEST_'
MODELS = ('M0HLT', 'OFFLINE', 'MULTI3_C', 'SIX_TEACHER')
ALL_MODELS = MODELS + ('ENSEMBLE',)
EXPECTED = dict(zip(MODELS, ((14, .96552387), (14, .96980545),
                           (17, .96700391), (17, .96701898))))
AUTHORIZE = 'AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1'
ROOT_NAME = 'luka_fullstat_six_teacher_memory_2fb09f38_r1'


def protocol():
    return dict(models=list(MODELS), ensemble=dict(MULTI3_C=.5, SIX_TEACHER=.5),
                pooling='mean_logits_then_softmax', class_names=list(CLASS_NAMES),
                role='final_test', expected_rows=1500000, pT='offline jet_pt GeV',
                edges=list(range(200, 3001, 400)), efficiencies=[.5, .3],
                recovery='linear_test_anchors', resamples=2000, bootstrap_seed=20261209,
                confidence_levels=[.68, .95], shard_rows=4096, test_batch_size=128,
                probe_absolute_tolerance=2e-5, probe_relative_tolerance=2e-5,
                rejection_uncertainty='paired_class_stratified_jet_percentile_bootstrap',
                summary_uncertainty='paired_class_stratified_influence_normal_delta',
                event_independence_verified=False, old_trial_overlap_verified=False,
                seed_variability_measured=False, selection_uncertainty_included=False)


def artifact(kind, *, parents, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+'/v1', schema_version=1,
                                  parents=parents, **fields))


def read(path, kind=None):
    obj = load_json(path)
    validate_content_hash(obj, expected_contract=obj['contract'] if kind is None else PREFIX+kind+'/v1')
    return obj


def read_historical_ledger(path):
    """The original training/admission ledgers use HCWDL v2, not evaluator v1."""
    obj = load_json(path)
    validate_submission_ledger(obj)
    return obj


def check_finalist(lock):
    validate_content_hash(lock, expected_contract=PREFIX+'FINALIST/v1')
    if (lock['protocol'] != protocol() or set(lock['models']) != set(MODELS)
            or lock['final_test_accessed'] is not False):
        raise ValueError('Changed frozen ensemble protocol')
    for name, (epoch, auc) in EXPECTED.items():
        item = lock['models'][name]
        if item['epoch'] != epoch or abs(item['validation_auc']-auc) > 5.1e-9:
            raise ValueError('Wrong historical selection: '+name)
    return lock


def check_execution(lock, execution):
    check_finalist(lock)
    validate_content_hash(execution, expected_contract=PREFIX+'EXECUTION/v1')
    if (execution['parents'] != dict(finalist=lock['content_hash'])
            or execution['authorization'] != AUTHORIZE
            or execution['source'] != lock['source']
            or execution['root'] != lock['root']):
        raise PermissionError('Missing/mismatched final-test execution authorization')


def locks(root):
    root = Path(root).resolve(strict=True)
    lock, execution = read(root/'finalist_lock.json', 'FINALIST'), read(root/'execution_lock.json', 'EXECUTION')
    check_execution(lock, execution)
    if lock['root'] != str(root):
        raise PermissionError('Evaluation root moved')
    return lock, execution


def require_access(lock, execution, acceptance):
    check_execution(lock, execution)
    validate_content_hash(acceptance, expected_contract=PREFIX+'ACCEPTANCE/v1')
    if (acceptance['parents'] != dict(finalist=lock['content_hash'], execution=execution['content_hash'])
            or acceptance['final_test_accessed'] is not False or acceptance['passed'] is not True):
        raise PermissionError('Validation-only acceptance required before test particles')
