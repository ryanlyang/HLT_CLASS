"""Standalone authenticated metadata; importing this module loads no science."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

PREFIX='LUKA_D20_INPUT_RECOVERY'
PARENT_COMMIT='5af66449d2b56ae37b01a642c7246027db94b097'
BASE=Path('/cs/home/rlyang/hlt_u100_pairs')
PARENT=BASE/'runs/d20_full_5af66449_r1'
AUTH='AUTHORIZE_D20_TARGETED_INPUT_RECOVERY_V4'
VERSIONS={'SPEC':4,'POLICY':4,'PROBE_POLICY':2,'READER_PARITY':2}
BAD_FILES=(
    'raw/qcd/jetclass2sb/QCD_PT-2400to3200/261028_082640/0000/ntuple_382.root',
    'raw/qcd/jetclass2sb/QCD_PT-600to800/261028_081756/0000/ntuple_18.root',
    'raw/qcd/jetclass2sb/QCD_PT-1400to1800/261028_082321/0000/ntuple_487.root',
    'raw/qcd/jetclass2sb/QCD_PT-470to600/261028_081612/0000/ntuple_490.root',
)
BAD_FILE=BAD_FILES[0]
RECOVERY_TASKS=('M0HLT_s20_p03','U100_s20_p03','OFFLINE_s21_p03','M0HLT_s22_p01','U100_s22_p03')
FLAGS=dict(final_test_accessed=False,final_test_sealed=True,evaluation_scope='development_validation')


def require(ok,message):
    if not ok:raise ValueError(message)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def artifact(kind,*,parents=None,**fields):
    version=VERSIONS.get(kind,1)
    value=dict(contract=PREFIX+'_'+kind+'/v'+str(version),schema_version=version,parents=dict(parents or {}),**FLAGS,**fields)
    if kind.startswith('EMA_'):value.update(event_independence_verified=False,old_trial_overlap_verified=False)
    return dict(value,content_hash=hashlib.sha256(canonical(value)).hexdigest())


def read(path):
    value=json.loads(Path(path).read_bytes());body={k:v for k,v in value.items() if k!='content_hash'}
    require(value.get('content_hash')==hashlib.sha256(canonical(body)).hexdigest(),'Content hash differs: '+str(path))
    return value


def validate(value,kind,*,version=None):
    version=VERSIONS.get(kind,1) if version is None else version
    require(value.get('contract')==PREFIX+'_'+kind+'/v'+str(version) and value.get('schema_version')==version
        and all(value.get(k)==v for k,v in FLAGS.items()),'Unexpected repair schema/scope')
    require(value.get('content_hash')==hashlib.sha256(canonical({k:v for k,v in value.items() if k!='content_hash'})).hexdigest(),
        'Repair content hash differs')
    if kind.startswith('EMA_'):
        require(value.get('event_independence_verified') is False and value.get('old_trial_overlap_verified') is False,
            'EMA independence/overlap status differs')
    return value


def ref(path):
    path=Path(path).resolve(strict=True)
    return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)


def referenced(row):
    path=Path(row['path'])
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==row['bytes']
        and digest(path)==row['sha256'],'Referenced payload differs: '+str(path))
    return path


def bootstrap_receipt(spec,phase):
    folder=Path(spec['root'])/'submission/bootstrap'
    row=validate(read(folder/(phase+'.submitted.json')),'SUBMITTED')
    intent=validate(read(folder/(phase+'.intent.json')),'SUBMISSION_INTENT')
    plan=validate(read(folder/'plan.json'),'PLAN')
    expected=dict(repair=spec['content_hash'])
    require(row['parents']==intent['parents']==plan['parents']==expected
        and row['task']==intent['task']==phase and row['plan']==intent['plan']==plan['content_hash']
        and row['execution_recovery']==intent['execution_recovery']==plan['execution_recovery']==spec['content_hash']
        and row['execution_spec']==intent['execution_spec']==ref(Path(spec['root'])/'repair_spec.json')
        and row['command']==intent['command'],'Bootstrap submission provenance differs')
    choices=[r for r in plan['commands'] if r['task']==phase]
    require(len(choices)==1,'Bootstrap phase absent or duplicated in plan')
    command=choices[0]['command']
    if phase=='release' and not spec.get('previous_repair'):
        probe=bootstrap_receipt(spec,'probe')
        command=[v.replace('{probe}',probe['job']) for v in command]
    require(row['command']==command,'Bootstrap accepted command differs from plan')
    return row


def publish(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(canonical(value)+b'\n');stream.flush();os.fsync(stream.fileno())
        os.link(name,path)
    finally:Path(name).unlink(missing_ok=True)


def policy():
    return artifact('POLICY',reader='uproot.MultithreadedFileSource',reader_threads=False,reader_handles=1,
        temporary_cache_bytes=128*2**20,logical_spans='original_authorized_role_spans',
        retry='fresh_owned_pool_replay_unaccepted_batches_in_original_order',max_pool_restarts=2,
        task_timeout_seconds=600,cleanup_timeout_seconds=15,retry_errno=[5,110,116,104,103,113,100,101],
        retry_checksum='worker_before_each_replayed_batch',source_final_checksum='original_unchanged',
        invalid_inputs='fail_without_retry',science_source='original_immutable_parent',
        qualification='reuse_only_after_actual_reader_equivalence_probe',
        dependencies='authenticate_terminal_prerequisites_keep_active_and_replacement_edges',
        rejected_submission='explicit_prior_repair_reference_exact_dependency_rejection_only',
        prior_probe='reuse_authenticated_v2_proof_without_rehashing_or_relabeling',
        future_readouts=ema_policy(),
        running_jobs='preserve',completed_segments='preserve',
        cancel='exact_bound_pending_descendants_only_with_state_filter',
        restart_state='original_authenticated_last_committed_epoch',persistent_particle_cache=False,
        probe=probe_policy())


def ema_policy():
    return artifact('EMA_POLICY',readout='EMA05',primary='RAW',eligibility='frozen_zero_epoch_non_teacher_fits_only',
        parameters='native_floating_parameters_only',start_position=3.,half_life_draw_epochs=.5,
        bn='copy_only_fixed8192_balanced_TRAIN_draws',selection='independent_existing_AUC_CE_logR50_earliest_rule',
        restart='original_epoch_state_future_ema_field_completion_last',
        publication='recovery_owned_companion_before_final_RAW_result_and_restart_retirement',
        qualification='unchanged_training_and_reader_plus_actual_companion_acceptance_each_allocation',
        missing_ema_anchor='matched_recovery_unavailable_RAW_anchor_comparison_separately_labelled',
        training_feedback=False,partial_history_backfill=False)


def probe_policy():
    return artifact('PROBE_POLICY',required_qcd_train_files=list(BAD_FILES),
        coverage='QCD_and_signal_each_TRAIN_and_validation',
        role_selection='independent_files_allowed_preserve_original_role_spans',
        coordinates=['D000','OFFLINE','U100'],maximum_rows_per_span=4,
        reconstruction_targets='D000_TRAIN_only',full_scalar_population_replay=True,
        missing_required_role='fail_globally_without_particle_reads',minimum_cases=21,maximum_cases=30)
