"""Separate execution identities for repetitions of the two frozen methods."""
import hashlib
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json, validate_content_hash, with_content_hash
from hlt_classification.luka_fullstat.contracts import COUNTS
from hlt_classification.luka_fullstat_six_teacher import contracts as six
from hlt_classification.luka_fullstat_multi3_contrastive import contracts as multi

PREFIX = 'LUKA_FULLSTAT_SEED_REPEATS_'
AUTHORIZE = 'AUTHORIZE_FULLSTAT_SEED_REPEATS_V1'
SEEDS = (1101, 1102)
KINDS = ('six', 'multi3')
TEACHERS = ('OFFLINE', 'U100', 'CONCAT', 'FUSION', 'UE100', 'DE066', 'DE033')
FLAGS = dict(final_test_accessed=False, final_test_sealed=True,
             evaluation_scope='development_validation', event_independence_verified=False,
             old_trial_overlap_verified=False)
FITS = {f'{kind}_{seed}': dict(kind=kind, seed=seed) for seed in SEEDS for kind in KINDS}
TASKS = ('prepare', *FITS)


def artifact(kind, *, parents=None, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+'/v1', schema_version=1,
                                  parents=dict(parents or {}), **FLAGS, **fields))


def validate(obj, kind):
    validate_content_hash(obj, expected_contract=PREFIX+kind+'/v1')
    if any(obj.get(k) != v for k, v in FLAGS.items()):
        raise PermissionError('Seed-repeat scope changed')
    return obj


def read(path, kind=None):
    obj = load_json(path)
    if kind is None:
        validate_content_hash(obj, expected_contract=obj['contract'])
        return obj
    return validate(obj, kind)


def read_multiview_owner(path):
    """Only the two original teacher-owner contracts, with their own versions.

    CONCAT's owner is SPEC/v2; recovered FUSION's owner is RECOVERY_SPEC/v1.
    Bank manifests and new repeat records remain schema 1. Do not infer an
    arbitrary accepted schema from the file's self-reported version.
    """
    from hlt_classification.luka_fullstat_multiview import contracts as original
    obj = load_json(path)
    kinds = {'LUKA_FULLSTAT_MULTIVIEW_SPEC/v2': 'SPEC',
             'LUKA_FULLSTAT_MULTIVIEW_RECOVERY_SPEC/v1': 'RECOVERY_SPEC'}
    kind = kinds.get(obj.get('contract'))
    if kind is None:
        raise ValueError('Unsupported historical multiview owner: '+str(path))
    original.validate(obj, kind)
    if Path(obj['root']).resolve() != Path(path).resolve().parent:
        raise ValueError('Historical multiview owner root differs: '+str(path))
    return obj


def seed_streams(seed):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Unregistered repetition seed')
    names = ['native', 'order', 'matching', 'subclass', 'candidates']
    names += ['embedding/'+t for t in TEACHERS] + ['logits/'+t for t in six.TEACHERS]
    return {name: int.from_bytes(hashlib.sha256(
        f'FULLSTAT_STUDENT_SEED/v1:{seed}:{name}'.encode()).digest()[:4], 'little') for name in names}


def recipe():
    return artifact('RECIPE', methods=dict(six=six.recipe(), multi3=multi.recipe()),
        seeds={str(seed): seed_streams(seed) for seed in SEEDS}, fits=FITS,
        epochs=20, batch_size=128, teachers='fixed_original', initialization='fresh',
        sampling='natural_full_TRAIN_permutation', paired_ensemble_weights=[.5, .5],
        seed_scope='student_randomness_conditional_on_fixed_teachers', teacher_fits=0,
        scientific_fits=4, setup_jobs=1, preflight_jobs=0)


def node(parent, kind, seed):
    if kind not in KINDS:
        raise ValueError('Unregistered method')
    task = six.TASK if kind == 'six' else multi.TASK
    streams = seed_streams(seed)
    value = dict(parent['nodes'][task], node_id=f'{kind}_{seed}',
                 initialization_seed=streams['native'], sampler_seed=streams['order'])
    if value['coordinate'] != 'D000' or value['context_coordinate'] is not None:
        raise PermissionError('Only native HLT students')
    return value


def check_spec(spec):
    validate(spec, 'SPEC')
    if spec['counts'] != COUNTS or spec['recipe'] != recipe() or set(spec['nodes']) != set(FITS):
        raise ValueError('Frozen repeats or original split differ')
    for task, fit in FITS.items():
        expected = node(spec['parents_data'][fit['kind']], **fit)
        if spec['nodes'][task] != expected:
            raise ValueError('Student seed/node changed')
    for kind, module in (('six', six), ('multi3', multi)):
        module.validate(spec['parents_data'][kind], 'SPEC')
        if spec['parents'][kind] != spec['parents_data'][kind]['content_hash']:
            raise ValueError('Original recipe parent changed')
    return spec


def load(root):
    root = Path(root).resolve(strict=True)
    spec = check_spec(read(root/'campaign_spec.json', 'SPEC'))
    if spec['root'] != str(root):
        raise ValueError('Result root moved')
    return spec
