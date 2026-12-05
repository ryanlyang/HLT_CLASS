"""Completion-last check receipts/results and explicit attempt recovery."""
from pathlib import Path
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_fullstat_balanced_ladder.artifacts import save_state
from . import contracts as c, training


def fit_parents(spec,stage,dependencies):
    return dict(spec=spec['content_hash'],population=spec['population']['content_hash'],
                **{'teacher_'+t:r['receipt']['content_hash'] for t,r in dependencies.items()})


def save_epoch(root,folder,stage,epoch,row,state,parents,job):
    target=Path(folder)/'checks'/f'{epoch:02d}'
    target.mkdir(parents=True,exist_ok=False)
    save_state(target/'state.pt',state)
    receipt=c.artifact('CHECK_COMMIT',parents=parents,stage=stage,check_index=epoch,job_id=job,
                       row=row,state=file_ref(target/'state.pt'))
    # This marker is written last, after the complete state. Uncommitted attempts
    # remain preserved under their job folder and never look like reusable checks.
    write_immutable_json(Path(root)/('train_'+stage)/'checks'/f'{epoch:02d}.json',receipt)


def history(spec,stage,parents,*,sampler=None,states=True):
    paths=sorted((Path(spec['root'])/('train_'+stage)/'checks').glob('*.json'))
    rows=[];receipts=[]
    if len(paths)>c.CHECKS:raise ValueError('Excess epoch commits')
    from . import campaign
    accepted=campaign.accepted_jobs(spec)
    valid_jobs={r['job']:r['task'] for r in accepted if c.task_stage(r['task'])==stage}
    for epoch,path in enumerate(paths,1):
        r=load_json(path);c.validate(r,'CHECK_COMMIT',parents)
        if path.name!=f'{epoch:02d}.json' or r['stage']!=stage or r['check_index']!=epoch or r['job_id'] not in valid_jobs:
            raise ValueError('Epoch cursor/stage/job differs')
        first,last=c.epoch_window(spec,valid_jobs[r['job_id']])
        if not first<=epoch<=last:raise ValueError('Epoch outside registered allocation window')
        training.check_row(r['row'],epoch,stage,c.COUNTS['validation'],sampler)
        if states:validate_file_ref(r['state'])
        rows.append(r['row']);receipts.append(r)
    return rows,receipts


def restore(spec,stage,parents,sampler):
    rows,receipts=history(spec,stage,parents,sampler=sampler)
    if not rows:return None
    selected=max(rows,key=lambda r:selection_key(r['validation'],r['update']))['pass_number']
    state=torch.load(validate_file_ref(receipts[-1]['state']),map_location='cpu',weights_only=True)
    best=state if selected==len(rows) else torch.load(validate_file_ref(receipts[selected-1]['state']),map_location='cpu',weights_only=True)
    ema_selected=max(rows,key=lambda r:selection_key(r['ema']['validation'],r['update']))['pass_number']
    best_ema=state if ema_selected==len(rows) else (best if ema_selected==selected else
        torch.load(validate_file_ref(receipts[ema_selected-1]['state']),map_location='cpu',weights_only=True))
    for saved,epoch in ((state,len(rows)),(best,selected),(best_ema,ema_selected)):
        if (saved['cursor']!=c.cursor(epoch) or saved['ema']['policy']!=c.ema_policy()
                or saved['ema']['updates']!=rows[epoch-1]['update']):
            raise ValueError('EMA saved-state cursor/policy differs')
    return dict(history=rows,state=state,best=best,best_ema=best_ema)


def startup_evidence(spec,stage,ref):
    r=load_json(validate_file_ref(ref));c.validate(r,'STARTUP',dict(spec=spec['content_hash']))
    required=('installed_weaver_parity','finite_connected_gradients','classifier_objective_verified',
              'native_deployment_parity','full_support','probe_discarded','integrated_two_epoch_miniature',
              'ema_reload_verified')
    if (r.get('matching_serial_parity')!=(stage=='DE000') or r['stage']!=stage or r['main_head']!=c.main_policy(stage)
            or any(r.get(k) is not True for k in required)
            or r.get('ema_policy')!=c.ema_policy() or r.get('miniature_checks')!=4
            or r.get('validation_policy')!=c.validation_policy()
            or r.get('training_batch_size')!=c.BATCH or r.get('evaluation_batch_size')!=c.EVAL_BATCH):
        raise ValueError('EMA ladder integrated acceptance differs')
    early=load_json(validate_file_ref(r['early_memory']));c.validate(early,'EARLY_MEMORY',dict(spec=spec['content_hash']))
    if (early['stage']!=stage or early['passed'] is not True or early['batch_size']!=c.BATCH
            or early['evaluation_batch_size']!=c.EVAL_BATCH):
        raise ValueError('Early memory acceptance differs')
    if stage=='CONCAT':
        from .pair_storage import validate_storage_stats
        from .pair_convolution import POLICY,validate_stats,validate_parities
        for evidence in (early,r):
            stats=evidence['pair_storage'];validate_storage_stats(stats,calls=stats['calls'])
            if evidence.get('pointwise_policy')!=POLICY:raise ValueError('Pointwise gradient policy differs')
            validate_stats(evidence['pointwise_statistics'],require_fallback=True)
        validate_parities(early['parity'])
    from .startup import estimate
    t=r['timing'];before=r['committed_checks_before']
    if type(before)!=int or not 0<=before<=c.CHECKS or t['remaining_checks']!=c.CHECKS-before:
        raise ValueError('Startup continuation cursor differs')
    expected=estimate(stage,t['train_step'],t['val_step'],t['export_step'],t['elapsed'],t['remaining_checks'])
    if any(t.get(k)!=v for k,v in expected.items()) or t['conservative_minutes']>spec['minutes']['train_'+stage]:
        raise ValueError('Startup timing budget differs')
    return r


def completed(spec,stage,*,recurse=True,memo=None):
    from . import campaign
    c.main_policy(stage)
    memo={} if memo is None else memo
    if stage in memo:return memo[stage]
    folder=Path(spec['root'])/('train_'+stage)
    receipt=load_json(folder/'result.json');c.validate(receipt,'RESULT')
    if receipt['stage']!=stage or receipt['parents'].get('spec')!=spec['content_hash']:
        raise ValueError('Completed EMA ladder result/spec differs')
    if not any(r['job']==receipt['job_id'] and r['task']=='train_'+stage for r in campaign.accepted_jobs(spec)):
        raise ValueError('Result scheduler binding differs')
    deps={t:completed(spec,t,memo=memo) for t in c.TEACHERS[stage]}
    if receipt['fit_parents']!=fit_parents(spec,stage,deps):
        raise ValueError('Frozen teacher lineage differs')
    if set(receipt['files'])!={'checkpoint','report','predictions','outside_predictions','metrics','startup','view',
            'ema_checkpoint','ema_predictions','ema_outside_predictions','ema_metrics'}|({'bank'} if stage!='DE000' else set()):
        raise ValueError('Published result inventory differs')
    for ref in receipt['files'].values():validate_file_ref(ref)
    report=load_json(receipt['files']['report']['path'])
    training.validate_report(report,stage,receipt['fit_parents'],c.COUNTS['validation'])
    if receipt['parents']['report']!=report['content_hash'] or receipt['selected_epoch']!=report['selected_epoch']:
        raise ValueError('Selected report binding differs')
    if receipt['ema_selected_epoch']!=report['ema_selected_epoch']:
        raise ValueError('Selected EMA report binding differs')
    ema_state=torch.load(receipt['files']['ema_checkpoint']['path'],map_location='cpu',weights_only=True)
    if training.state_hash(ema_state)!=report['ema_selected_state_sha256']:
        raise ValueError('Published EMA state differs from selected check')
    rows,_=history(spec,stage,receipt['fit_parents'])
    if rows!=report['validation_history']:
        raise ValueError('Published history differs from committed epochs')
    for name,key,epoch in [('normal','metrics',report['selected_pass']),('ema','ema_metrics',report['ema_selected_pass'])]:
        metric=load_json(receipt['files'][key]['path']);c.validate(metric,'METRICS',dict(report=report['content_hash']))
        selected=rows[epoch-1] if name=='normal' else rows[epoch-1]['ema']
        if (metric['readout']!=name or metric['populations']['in_range']['summary']!=selected['validation']
                or metric['populations']['full_validation']['summary']!=selected['full_validation']):
            raise ValueError('Published normal/EMA metrics binding differs')
    startup_evidence(spec,stage,receipt['files']['startup'])
    result=dict(spec=spec,folder=Path(receipt['files']['report']['path']).parent,receipt=receipt,report=report,
                refs=dict(checkpoint=receipt['files']['ema_checkpoint'],report=receipt['files']['report']))
    memo[stage]=result
    return result
