"""Historical U000 KD test, then paired pure OFFLINE KD with a second test lock."""
from pathlib import Path

from hlt_classification.data.cache_contracts import load_json, validate_content_hash, with_content_hash
from hlt_classification.jetclass2_delphes.schema import CLASS_NAMES
from hlt_classification.luka_fullstat.contracts import COUNTS
from hlt_classification.luka_fullstat.recipe import recipe as kernel_recipe
from hlt_classification.luka_fullstat_seed_repeats import contracts as repeats

PREFIX = 'LUKA_FULLSTAT_OFFLINE_KD_'
AUTHORIZE = 'AUTHORIZE_FULLSTAT_DIRECT_TEST_THEN_OFFLINE_KD_V2'
PARENT_NAME = 'luka_fullstat_seed_repeats_86022c5d_r1'
FITS = {f'{head}_{seed}': (head, seed)
        for head in ('aux', 'main') for seed in repeats.SEEDS}
GATES = ('direct_test', 'preflight')
TASKS = (*GATES, *FITS, 'test')
ANCHORS = ('M0HLT', 'OFFLINE')
DIRECT = 'DIRECT_D000'
DIRECT_AUC = .96602829
HISTORICAL = (*ANCHORS, DIRECT)
MODELS = (*HISTORICAL, *FITS)
EVALUATIONS = {'direct_test': HISTORICAL, 'test': tuple(FITS)}
TEST_KINDS = {'SHARD', 'TEST_REPORT'}


def artifact(kind, *, parents, **fields):
    accessed = kind in TEST_KINDS
    return with_content_hash(dict(
        contract=PREFIX+kind+'/v2', schema_version=2, parents=parents,
        final_test_accessed=accessed, final_test_sealed=not accessed, event_independence_verified=False,
        old_trial_overlap_verified=False, **fields))


def validate(obj, kind):
    validate_content_hash(obj, expected_contract=PREFIX+kind+'/v2', expected_schema_version=2)
    if (obj['final_test_accessed'] is not (kind in TEST_KINDS)
            or obj['final_test_sealed'] is not (kind not in TEST_KINDS)
            or obj['event_independence_verified'] is not False
            or obj['old_trial_overlap_verified'] is not False):
        raise PermissionError('Unexpected evaluation scope')
    return obj


def read(path, kind):
    return validate(load_json(path), kind)


def node(task):
    head, seed = FITS[task]
    streams = repeats.seed_streams(seed)
    return dict(node_id=task, coordinate='D000', context_coordinate=None, deployable=True,
                teacher='OFFLINE', kd_head=head, seed=seed,
                initialization_seed=streams['native'], sampler_seed=streams['order'],
                auxiliary_seed=streams['logits/OFFLINE'] if head == 'aux' else None)


def recipe():
    return dict(base=kernel_recipe(128), tasks=list(TASKS), teacher='frozen_original_OFFLINE_epoch14',
                objective='0.25 CE(main) + 0.75 T^2 KL(teacher || registered_head)',
                temperature=2, auxiliary='Linear(128,11) on shared native representation',
                sampling='unweighted natural TRAIN permutation', ema=False, extra_losses=[],
                selection='validation macro AUC, negative CE, log R50, earliest update',
                restart='fresh incomplete fit', preflight=['aux_1101','main_1101'],
                historical=dict(model=DIRECT,teacher='U000',epoch=20,validation_auc=DIRECT_AUC),
                test_protocol={task:dict(
                    task=task, models=list(names), role='final_test', rows=COUNTS['final_test'],
                    classes=list(CLASS_NAMES), cuts=None, efficiencies=[.5, .3],
                    recovery='linear original anchors on the same population',
                    prior_use='previously evaluated for original fixed ensemble',
                    test_batch_size=128, shard_rows=4096, validation_atol_rtol=2e-5)
                    for task,names in EVALUATIONS.items()})


def check_spec(spec):
    validate(spec, 'SPEC')
    p = repeats.check_spec(spec['parent'])
    if (spec['authorization'] != AUTHORIZE or spec['recipe'] != recipe()
            or spec['direct']['epoch'] != 20 or spec['direct']['teacher'] != 'U000'
            or spec['direct']['coordinate'] != 'D000'
            or not abs(spec['direct']['validation_auc']-DIRECT_AUC) <= 5.1e-9
            or spec['parents'] != dict(repeats=p['content_hash'])
            or spec['nodes'] != {k:node(k) for k in FITS} or spec['counts'] != COUNTS
            or Path(p['root']).name != PARENT_NAME
            or spec['source']['commit'] != spec['source_commit']
            or any(spec[k] != p[k] for k in ('prepared_hash','environment','runtime','cudnn_v8_disabled'))
            or spec['home_gib'] < 4):
        raise ValueError('Frozen KD specification differs')
    return spec


def load(root):
    root = Path(root).resolve(strict=True)
    spec = check_spec(read(root/'campaign_spec.json', 'SPEC'))
    if spec['root'] != str(root):
        raise ValueError('KD campaign root moved')
    return spec
