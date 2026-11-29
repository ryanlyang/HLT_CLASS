"""Completion-last epochs/results, explicit attempt recovery, no overwritten payloads."""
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
    target=Path(folder)/'epochs'/f'{epoch:02d}'
    target.mkdir(parents=True,exist_ok=False)
    save_state(target/'state.pt',state)
    receipt=c.artifact('EPOCH_COMMIT',parents=parents,stage=stage,epoch=epoch,job_id=job,
                       row=row,state=file_ref(target/'state.pt'))
    # This marker is written last, after the complete state. Uncommitted attempts
    # remain preserved under their job folder and never look like reusable epochs.
    write_immutable_json(Path(root)/('train_'+stage)/'epochs'/f'{epoch:02d}.json',receipt)


def history(spec,stage,parents,*,sampler=None,states=True):
    paths=sorted((Path(spec['root'])/('train_'+stage)/'epochs').glob('*.json'))
    rows=[];receipts=[]
    if len(paths)>c.EPOCHS:raise ValueError('Excess epoch commits')
    from . import campaign
    accepted=campaign.accepted_jobs(spec)
    valid_jobs={r['job']:r['task'] for r in accepted if c.task_stage(r['task'])==stage}
    for epoch,path in enumerate(paths,1):
        r=load_json(path);c.validate(r,'EPOCH_COMMIT',parents)
        if path.name!=f'{epoch:02d}.json' or r['stage']!=stage or r['epoch']!=epoch or r['job_id'] not in valid_jobs:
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
    return dict(history=rows,state=state,best=best)


def startup_evidence(spec,stage,ref):
    r=load_json(validate_file_ref(ref));c.validate(r,'STARTUP',dict(spec=spec['content_hash']))
    required=('installed_weaver_parity','finite_connected_gradients','classifier_objective_verified',
              'native_deployment_parity','full_support','probe_discarded','integrated_two_epoch_miniature',
              'matching_serial_parity')
    if (stage!='DE000' or r['stage']!=stage or r['main_head']!=c.main_policy(stage)
            or any(r.get(k) is not True for k in required)
            or r.get('training_batch_size')!=c.BATCH or r.get('evaluation_batch_size')!=c.EVAL_BATCH):
        raise ValueError('B128 integrated acceptance differs')
    early=load_json(validate_file_ref(r['early_memory']));c.validate(early,'EARLY_MEMORY',dict(spec=spec['content_hash']))
    if (early['stage']!=stage or early['passed'] is not True or early['batch_size']!=c.BATCH
            or early['evaluation_batch_size']!=c.EVAL_BATCH):
        raise ValueError('Early memory acceptance differs')
    from .startup import estimate
    t=r['timing'];before=r['committed_epochs_before']
    if type(before)!=int or not 0<=before<=c.EPOCHS or t['remaining_epochs']!=c.EPOCHS-before:
        raise ValueError('Startup continuation cursor differs')
    expected=estimate(stage,t['train_step'],t['val_step'],t['export_step'],t['elapsed'],t['remaining_epochs'])
    if any(t.get(k)!=v for k,v in expected.items()) or t['conservative_minutes']>spec['minutes']['train_DE000']:
        raise ValueError('Startup timing budget differs')
    return r


def completed(spec,stage,*,recurse=True,memo=None):
    from . import campaign,reuse
    if stage in c.EXTERNAL:
        return reuse.result(spec,stage,memo)
    c.main_policy(stage)
    folder=Path(spec['root'])/'train_DE000'
    receipt=load_json(folder/'result.json');c.validate(receipt,'RESULT')
    if receipt['stage']!=stage or receipt['parents'].get('spec')!=spec['content_hash']:
        raise ValueError('Completed B128 result/spec differs')
    if not any(r['job']==receipt['job_id'] and r['task']=='train_DE000' for r in campaign.accepted_jobs(spec)):
        raise ValueError('Result scheduler binding differs')
    deps={t:reuse.result(spec,t,memo) for t in c.TEACHERS[stage]}
    if receipt['fit_parents']!=fit_parents(spec,stage,deps):
        raise ValueError('Frozen teacher lineage differs')
    if set(receipt['files'])!={'checkpoint','report','predictions','outside_predictions','metrics','startup','view'}:
        raise ValueError('Published result inventory differs')
    for ref in receipt['files'].values():validate_file_ref(ref)
    report=load_json(receipt['files']['report']['path'])
    training.validate_report(report,stage,receipt['fit_parents'],c.COUNTS['validation'])
    if receipt['parents']['report']!=report['content_hash'] or receipt['selected_epoch']!=report['selected_pass']:
        raise ValueError('Selected report binding differs')
    rows,_=history(spec,stage,receipt['fit_parents'])
    if rows!=report['validation_history']:
        raise ValueError('Published history differs from committed epochs')
    startup_evidence(spec,stage,receipt['files']['startup'])
    return dict(spec=spec,folder=Path(receipt['files']['report']['path']).parent,receipt=receipt,report=report,
                refs={k:receipt['files'][k] for k in ('checkpoint','report')})
