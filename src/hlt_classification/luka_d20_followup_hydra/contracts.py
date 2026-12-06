"""Frozen 26-fit strength/timing/solution extension of the original 600k study."""
import math
import re
from hlt_classification.data.cache_contracts import with_content_hash, validate_content_hash
from hlt_classification.luka_balanced_reconstruction_hydra import contracts as original
from hlt_classification.luka_fullstat.recipe import learning_rate as original_lr

PREFIX = 'LUKA_D20_600K_FOLLOWUP_HYDRA'
FLAGS = dict(original.FLAGS)
BASE, DATASET = original.BASE, original.DATASET
PARENT = BASE + '/runs/balanced_reco_600k_dc5920f0_r1'
PARENT_COMMIT = 'dc5920f0ed95beeb288816276beb36c485332561'
REPLAY_PARENT = BASE + '/runs/d20_replay600k_c4889444_r1'
REPLAY_COMMIT = 'c488944490fbd169e2d8b000745553e9655f0e8a'
POPULATION_HASH = original.POPULATION_HASH
NORMALIZATION_HASH = 'c06fa2b1d349e0a8615d0ef14132975bd6f1b543a46d3df3ebe2c455da9ffc59'
COUNTS = dict(original.COUNTS)
BATCH, EPOCHS, BN_ROWS = 128, 20, 8192
SEEDS = TEACHERS = (10, 11)
BASE_READOUTS = ('RAW', 'RAW_BN', 'EMA05', 'EMA10')
DELAYED_READOUTS = ('EMA05_START9', 'EMA10_START9')
READOUTS = BASE_READOUTS + DELAYED_READOUTS
CLASS_NAMES = original.CLASS_NAMES
CELLS = ('W003', 'W010', 'STOP9', 'FADE9_15', 'DELAY6', 'DELAY9', 'SLOW12',
         'BAL10', 'BAL30', 'ELR33_ON', 'ELR33_OFF', 'BAL30_PROJ', 'CATCH2')
FITS = tuple(f'{name}_s{seed}' for seed in SEEDS for name in CELLS)
REFERENCE_CELLS = ('B5_OFF','B5_ON','STRONG_ON','EARLY_ON','SHUFFLE_ON',
                   'LR1_ON','LR1_OFF','E0_ON','E0_OFF','E25_ON','E25_OFF')
MIX_TASKS = tuple(f'MIX_s{seed}' for seed in SEEDS)
MIX_PREPARE_TASKS = tuple(f'MIX_PREPARE_s{seed}' for seed in SEEDS)
MIX_EPOCHS, MIX_PAIRS = (3, 7, 9), ((3, 7), (7, 9))
MIX_ALPHAS = (0., .25, .5, .75, 1.)
PROBE_EPOCHS = (1, 4, 8, 10, 16, 20)
AUTH = 'AUTHORIZE_D20_600K_STRENGTH_TIMING_SOLUTIONS_V1'
RESOURCES = dict(original.RESOURCES, memory_mb=96000, minutes=7*24*60)
MIX_RESOURCES = dict(cpus=12, memory_mb=64000, gpus=4, minutes=12*60)


def artifact(kind, *, parents=None, **fields):
    if set(fields) & {'contract', 'schema_version', 'parents', 'content_hash', *FLAGS}:
        raise ValueError('Reserved follow-up artifact fields')
    return with_content_hash(dict(contract=PREFIX+'_'+kind+'/v1', schema_version=1,
                                  parents=dict(parents or {}), **FLAGS, **fields))


def validate(value, kind, parents=None):
    validate_content_hash(value, expected_contract=PREFIX+'_'+kind+'/v1', expected_schema_version=1)
    if any(value.get(k) != v for k, v in FLAGS.items()) or (parents is not None and value['parents'] != parents):
        raise ValueError('Follow-up scope or parents differ')
    return value


def cell(task):
    if task not in FITS:
        raise ValueError('Unregistered follow-up fit')
    name, seed = task.rsplit('_s', 1)
    seed = int(seed)
    adaptive = name in ('BAL10', 'BAL30', 'BAL30_PROJ')
    return dict(arm='D20', block=name, seed=seed, teacher_seed=seed, repeat=1,
                coordinate='D000', embedding_weight=5., main_kd_weight=0., ce_weight=1.,
                reconstruction=True, teacher=f'U100_s{seed}', target_assignment='paired',
                encoder_enabled=name != 'ELR33_OFF', delay=6. if name == 'DELAY6' else 9. if name == 'DELAY9' else 3.,
                ramp=12. if name == 'SLOW12' else 6., shape='cosine',
                maximum={'W003': .03, 'W010': .1}.get(name, 1. if adaptive else .3),
                decoder_maximum=.3, decoder_warm=True, token_layers=[8], peak_lr=3e-4,
                adaptive=adaptive, ratio=.1 if name == 'BAL10' else .3 if adaptive else None,
                projection=name == 'BAL30_PROJ', encoder_lr=name.startswith('ELR33_'),
                decoder_extra_steps=2 if name == 'CATCH2' else 0, exact_original=False)


def seeds(task):
    index = cell(task)['seed']
    return dict(native=2026111911+1000003*index, predictor=2026111913+1000003*index,
                dropout=2026111917+1000003*index, sampler=2026111921+1000003*index,
                decoder_dropout=2026111923+1000003*index, bn=2026111927)


def cosine(value):
    return .5*(1.-math.cos(math.pi*min(1., max(0., value))))


def weights(task, position):
    if not math.isfinite(position) or not 0 <= position <= EPOCHS:
        raise ValueError('Invalid continuous draw-epoch position')
    x = cell(task)
    weight = x['maximum']*cosine((position-x['delay'])/x['ramp'])
    if x['block'] == 'STOP9' and position > 9:
        weight = 0.
    if x['block'] == 'FADE9_15':
        weight *= 1.-cosine((position-9.)/6.)
    return weight if x['encoder_enabled'] else 0., .3


def learning_rate(task, position):
    cell(task)
    if not math.isfinite(position) or not 0 < position <= EPOCHS:
        raise ValueError('Invalid learning-rate clock')
    return original_lr(position)


def encoder_multiplier(task, position):
    return 1.-(2./3.)*min(1., max(0., position-3.)) if cell(task)['encoder_lr'] else 1.


def eligible(name, epoch, *, common_window=False):
    if name not in READOUTS:
        raise ValueError('Unknown follow-up readout')
    return epoch >= 10 if name in DELAYED_READOUTS or common_window else epoch >= 3 if name.startswith('EMA') else True


def expected_readouts(epoch):
    return {'RAW', 'RAW_BN'} | (set(BASE_READOUTS[2:]) if epoch >= 3 else set()) | (set(DELAYED_READOUTS) if epoch >= 9 else set())


def decoder_config(task):
    return dict(family='R', source='OFFLINE', memory='tokens', seed_index=cell(task)['seed'],
                token_layers=[8], field_weights=(1., 1., 1.))


def mix_seed(task):
    match = re.fullmatch(r'MIX(?:_PREPARE)?_s(10|11)', task)
    if match is None:
        raise ValueError('Unregistered checkpoint-mixing task')
    return int(match[1])


def reference_tasks():
    """Existing first executions only; repeats never count as extra seeds."""
    return tuple(f'{name}_s{seed}_r1' for seed in SEEDS for name in REFERENCE_CELLS)


def queue_order():
    """Submit the planned adaptive/LR comparisons first; Slurm retains scheduling authority."""
    priority=('BAL10','BAL30','ELR33_ON','ELR33_OFF','BAL30_PROJ','CATCH2')
    cells=(*priority,*(name for name in CELLS if name not in priority))
    return tuple(f'{name}_s{seed}' for name in cells for seed in SEEDS)


def recipe():
    return artifact('RECIPE', original=original.recipe(), optimizer=original.recipe()['optimizer'],
                    counts=COUNTS, batch=BATCH, epochs=EPOCHS, draws=COUNTS['train'], cells={t:cell(t) for t in FITS},
                    student_seeds=list(SEEDS), teacher_banks=list(TEACHERS), readouts=list(READOUTS), primary='RAW',
                    delayed_ema=dict(start=9., eligible_epochs=list(range(10,21)), half_lives=[.5,1.]),
                    gradient_controller=dict(half_life_epochs=.1, epsilon=1e-12, ceiling=1., instantaneous_guard=True,
                                             norm_scope='global_encoder_parameters_except_mod.fc', up_and_down=True),
                    projection=dict(base='CE_plus_5_embedding', zero_squared_norm=1e-20, renormalize=False),
                    catchup=dict(steps=2, interval=[3.,9.], decoder_weight=.3, native_advances=False),
                    gradient_probe_epochs=list(PROBE_EPOCHS), gradient_probe_updates_discarded=True,
                    inference='HLT_only', final_test_policy='sealed', late_epochs=list(range(16,21)),
                    scientific_quality_gates=False, segments=1, checkpoint_mixing=dict(seed_tasks=list(MIX_TASKS),
                        parent=REPLAY_PARENT, epochs=list(MIX_EPOCHS), pairs=[list(p) for p in MIX_PAIRS], alphas=list(MIX_ALPHAS),
                        bn_rows=BN_ROWS, ensemble_role='diagnostic_only'))
