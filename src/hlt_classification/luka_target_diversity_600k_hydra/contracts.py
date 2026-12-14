"""Independent scientific identities; historical artifacts are never upgraded."""
from __future__ import annotations

import math
import json
from collections.abc import Mapping

from hlt_classification.data.cache_contracts import (
    require_sha256, validate_content_hash, with_content_hash,
)

PREFIX = "LUKA_TARGET_DIVERSITY_600K_HYDRA"
VERSIONS = {"ENVIRONMENT": 3,"RECIPE":2,"RESOURCES":3,"SPEC":2}
KINDS = frozenset("""RECIPE SCIENCE_REGISTRY ARCHITECTURE INPUTS POPULATION_BINDING
CONVENTIONS SOURCE ENVIRONMENT UPSTREAM_PROVENANCE INITIALIZATION DRAW_ORDER
PHYSICAL_CACHE TREE_CACHE BANK BANK_RECIPE BANK_ALIAS NORMALIZATION TECHNICAL_SPEC
TECHNICAL_RECEIPT RESOURCES STORAGE ACCEPTANCE SPEC COMMAND_PLAN SUBMISSION_CLAIM
SUBMISSION_LEDGER EPOCH TRAINING_REPORT FIT TASK PROGRESS RESULTS BOOTSTRAP
RESUME_PLAN RETENTION_PLAN RETENTION_RECEIPT""".split())
FLAGS = dict(final_test_accessed=False, final_test_sealed=True,
             event_independence_verified=False, old_trial_overlap_verified=False,
             evaluation_scope="development_validation")
COUNTS = dict(train=600000, validation=150000)
MECHANICS_TASKS=("all","B00_s10","teacher_OFFLINE_s10","teacher_CONCAT_s10","teacher_FUSION_s10")
CLASS_NAMES = ("QCD", "X_bb", "X_cc", "X_ss", "X_qq", "X_gg")
EDGES = tuple(range(600, 2601, 100))
POPULATION_HASH = "21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1"
PARENT_POPULATION_HASH = "5092ce94a5e32fac10bdbd5b91b1becddc3fe9123affc41a93a0b312db2ea616"
SEEDS = (10, 11)
BATCH, EPOCHS, DRAWS, BN_ROWS = 128, 20, 600000, 8192
BASE = "/cs/home/rlyang/hlt_u100_pairs"
DATASET = BASE + "/datasets/luka_qcdrun2com_higgs2p_sb_v1"
SITE = dict(cluster="hydra", partition="gpus", account="default", qos="normal")
AUTH = "AUTHORIZE_TD600K_122_SCIENTIFIC_FITS_V1"


def _parents(parents):
    if not isinstance(parents, Mapping):
        raise ValueError("Parent bindings must be a mapping")
    for key, value in parents.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Invalid parent name")
        require_sha256(value, name=key)
    return dict(parents)


def artifact(kind, *, parents=None, technical=False, **fields):
    if kind not in KINDS or type(technical) is not bool:
        raise ValueError("Unknown TD600K kind or invalid scope")
    reserved = {"contract", "schema_version", "content_hash", "parents", "scope", *FLAGS}
    if reserved.intersection(fields):
        raise ValueError("Reserved TD600K artifact fields")
    version = VERSIONS.get(kind,1)
    value = dict(contract=f"{PREFIX}_{kind}/v{version}", schema_version=version,
        parents=_parents({} if parents is None else parents), **FLAGS,
        scope="technical_disposable" if technical else "scientific", **fields)
    # Reusable contracts use JSON types in memory as well as on disk. Tuple/list
    # asymmetry otherwise breaks exact alias and command-plan revalidation.
    return with_content_hash(json.loads(json.dumps(value,allow_nan=False)))


def validate(value, kind, parents=None, *, technical=False):
    if kind not in KINDS or type(technical) is not bool:
        raise ValueError("Unknown TD600K kind or invalid scope")
    version = VERSIONS.get(kind,1)
    validate_content_hash(value, expected_contract=f"{PREFIX}_{kind}/v{version}", expected_schema_version=version)
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in FLAGS.items()):
        raise ValueError("Scientific scope flags differ")
    if value.get("scope") != ("technical_disposable" if technical else "scientific"):
        raise ValueError("Technical and scientific artifacts are not interchangeable")
    actual = _parents(value.get("parents"))
    if parents is not None and actual != _parents(parents):
        raise ValueError("Parent lineage differs")
    return value


def role(value):
    if value not in ("train", "validation"):
        raise PermissionError("TD600K test and unused roles are sealed")
    return value


def position(draws):
    if type(draws) is not int or not 0 < draws <= DRAWS * EPOCHS:
        raise ValueError("Expected completed draw endpoint within the science budget")
    return draws / DRAWS


def learning_rate(t):
    if not math.isfinite(t) or not 0 < t <= EPOCHS:
        raise ValueError("Draw position must be in (0,20]")
    if t <= 2:
        return 3e-4 * t / 2
    return 1.5e-5 + .5 * (3e-4 - 1.5e-5) * (1 + math.cos(math.pi * (t - 2) / 18))


def ramp(t):
    if not math.isfinite(t) or not 0 <= t <= EPOCHS:
        raise ValueError("Invalid ramp draw position")
    return min(1., t / 3)


def execution_profile():
    from .activation_storage import POLICY
    return dict(contract="TD600K_FOUR_PASCAL_EXECUTION/v3",gpu_type="geforce_gtx_1080_ti",gpu_count=4,
        host_processes=1,master="cuda:0",parallelism="four_replica_autograd_broadcast_reduce",
        global_batch=128,local_batch=32,global_tail=64,local_tail=16,
        loss_reduction="gather_rows_then_original_global_objective",
        gradient_reduction="flat_FP32_fixed_device_order_0_1_2_3",
        transport=dict(environment={"NCCL_P2P_DISABLE":"1"},broadcast="nccl_no_p2p_known_bytes_checked",
            point_to_point="blocking_host_staged_autograd_copy",automatic_fallback=False),
        normalization="replica_local_BN_master_replica_running_buffers",
        padding="task_collation_per_replica_full_constituent_support",
        ema_bn_rows=BN_ROWS,ema_bn_batch=32,validation_export_global_batch=128,
        rng="independent_CUDA_stream_per_replica_restored_in_full",precision="FP32_TF32_off",
        saved_activations=POLICY,nonpersistent_buffer_restore="copy_into_existing_device_buffer")


def recipe():
    from .registry import registry
    return artifact("RECIPE", parents=dict(registry=registry()["content_hash"]),
        counts=COUNTS, classes=list(CLASS_NAMES), edges=list(EDGES),
        population=POPULATION_HASH, batch=BATCH, epochs=EPOCHS, draws_per_epoch=DRAWS,
        precision="FP32_TF32_off", trim=False, full_constituents=True,execution_profile=execution_profile(),
        deterministic_algorithms=True,cudnn_benchmark=False,cublas_workspace=":4096:8",
        optimizer=dict(name="AdamW", betas=[.9, .999], eps=1e-8, weight_decay=.01),
        clock="step_endpoint_actual_draws_over_600000", warmup=2, cosine_end=20,
        peak_lr=3e-4, minimum_lr=1.5e-5, ramp_epochs=3,
        primary="RAW", companion="EMA05", teacher_bank_readout="RAW",
        ema_start=3, ema_half_life=.5, bn_rows=BN_ROWS,
        selector=["macro_ovr_auc_max", "ce_min", "macro_log_r50_max", "update_min"],
        normalization=dict(role="train_unique_once", dtype="float64", floor=.001),
        contrastive=dict(classes=6, negative_count=1024, proposals=4096,
                         temperature=.1, broad=512, same=256, hard=256),
        early_stopping=False, final_test_reader=False)
