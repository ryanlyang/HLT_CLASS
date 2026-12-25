"""Closed scientific policy and immutable Run2 T02 artifacts."""
from pathlib import Path
import math

from ..run2_campaign import contracts as base
from ..data.cache_contracts import (with_content_hash, validate_content_hash,
    load_json, write_immutable_json, canonical_json_bytes, sha256_file)

ref, verified = base.ref, base.verified
save_arrays, save_state, load_state = base.save_arrays, base.save_state, base.load_state
PREFIX = 'RUN2_T02_'
WEIGHTS = (1, 5, 10, 20, 50)
FITS = ('T02',) + tuple('W'+str(w) for w in WEIGHTS)
DONOR = '7712c601ae424c11f8009f82ff481529ca6c8e61'
BASE_DONOR = 'bb942c6362d2d9f36d77a00946a43a24bc538c99'


def policy():
    return dict(graph='run3_hydra.graphs.GraphTeacher(tree=True)',
        leaves='ordinary_part_p4_only_exclude_losttracks_SV_before_caps',
        caps=[90, 60], sorting='stable_descending_FP32_vector_pt_both_groups',
        clustering='exclusive_CA_rapidity_phi_Escheme_canonical_physical_ties_FP64',
        node_statistics='valid_TRAIN_splits_canonical_FP64_population_merge_floor_0.001',
        target_statistics='unique_TRAIN_E128_canonical_FP64_population_merge_floor_0.001',
        teacher_precision='FP32_no_TF32', teacher_readout='AUC_selected_RAW_eval',
        graph_loss='mean_SmoothL1_beta1_FP32', ramp_epochs=3,
        head='128_128_GELU_128_bias_no_dropout_no_output_norm',
        initializer='r3h-v1_12345_graph_T02_128_and_student_T02.E_128',
        base_objective='unchanged_Run2_DE000', graph_logit_kd=False,
        deployable='native_HLT_19_7_only', weights=list(WEIGHTS),
        test_access=False, quality_acceptance_threshold=None)


def record(kind, parents=None, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+'/v1', schema_version=1,
        parents={} if parents is None else parents, **fields))


def read(path, kind, parents=None):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Linked T02 metadata')
    obj = load_json(path)
    validate_content_hash(obj, expected_contract=PREFIX+kind+'/v1')
    if parents is not None and obj['parents'] != parents:
        raise ValueError('T02 parent binding differs: '+str(path))
    return obj


def publish(path, kind, parents=None, **fields):
    obj = record(kind, parents, **fields)
    write_immutable_json(Path(path), obj)
    return obj


def recipe(mode):
    return base.recipe('mini' if mode == 'mini' else 'full')


def weight(task):
    if task not in FITS[1:]:
        raise ValueError('Unknown graph-weight fit')
    return int(task[1:])


def coefficient(task, update, steps):
    if not (type(update) is int and update > 0 and type(steps) is int and steps > 0):
        raise ValueError('Expected a positive global update clock')
    return weight(task)*min(1., update/(3*steps))


def steps(recipe):
    return math.ceil(recipe['draws_per_epoch']/recipe['batch'])


def file_set(directory, refs, mmap=False):
    import numpy as np
    return {k: np.load(verified(Path(directory), r, k+'.npy'), allow_pickle=False,
                       mmap_mode='r' if mmap else None) for k, r in refs.items()}
