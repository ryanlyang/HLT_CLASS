"""Authenticate reused anchors, partial teacher publication and full student fits."""
from pathlib import Path
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    contracts as old, training, artifacts as original)
from . import contracts as c, campaign, cut, submission

save_state = original.save_state


def fit_parents(spec, stage, dependencies):
    parents = dict(spec=spec['content_hash'], population=spec['population']['content_hash'],
        **{'teacher_'+t: r['receipt']['content_hash'] for t, r in dependencies.items()})
    if stage == 'CONCAT':
        parents['concat_cut'] = spec['cut']['content_hash']
    return parents


def save_epoch(root, folder, stage, check, row, state, parents, job):
    if stage not in ('UE100', 'DE050', 'DE000'):
        raise PermissionError('No new CONCAT training checks are authorized')
    target = Path(folder)/'checks'/f'{check:02d}'
    target.mkdir(parents=True, exist_ok=False)
    save_state(target/'state.pt', state)
    receipt = c.artifact('CHECK_COMMIT', parents=parents, stage=stage, check_index=check,
        job_id=job, row=row, state=file_ref(target/'state.pt'))
    write_immutable_json(Path(root)/('train_'+stage)/'checks'/f'{check:02d}.json', receipt)


def history(spec, stage, parents, *, sampler=None, states=True):
    if stage not in ('UE100', 'DE050', 'DE000'):
        raise PermissionError('Only new full-duration students have recovery histories')
    paths = sorted((Path(spec['root'])/('train_'+stage)/'checks').glob('*.json'))
    jobs = {r['job'] for r in submission.accepted_jobs(spec) if r['task'] == 'train_'+stage}
    if len(paths) > old.CHECKS:
        raise ValueError('Excess student checks')
    rows, receipts = [], []
    for i, path in enumerate(paths, 1):
        r = load_json(path); c.validate(r, 'CHECK_COMMIT', parents)
        expected = Path(spec['root'])/('train_'+stage)/'runs'/r['job_id']/'checks'/f'{i:02d}'/'state.pt'
        if (path.name != f'{i:02d}.json' or r['check_index'] != i or r['stage'] != stage
                or r['job_id'] not in jobs or Path(r['state']['path']) != expected):
            raise ValueError('Recovery check/state/job identity differs')
        training.check_row(r['row'], i, stage, old.COUNTS['validation'], sampler)
        if states:
            validate_file_ref(r['state'])
        rows.append(r['row']); receipts.append(r)
    return rows, receipts


def restore(spec, stage, parents, sampler):
    rows, receipts = history(spec, stage, parents, sampler=sampler)
    if not rows:
        return None
    chosen, ema_chosen = cut.select(rows), cut.select(rows, True)
    last = cut.state(receipts[-1]); best = cut.state(receipts[chosen-1])
    best_ema = cut.state(receipts[ema_chosen-1])
    return dict(history=rows, state=last, best=best, best_ema=best_ema)


def metadata(spec, stage, memo=None, *, payloads=False):
    memo = {} if memo is None else memo
    if stage in memo:
        return memo[stage]
    if stage in c.ANCHORS:
        result = campaign.anchor(spec, stage, payloads=payloads)
        if payloads:
            from hlt_classification.luka_sixclass_ema_ladder_oscar import inspect
            result['metrics'] = inspect.completed_metadata(result['spec'], stage, {})['metrics']
        memo[stage] = result
        return result
    if stage not in ('CONCAT', 'UE100', 'DE050', 'DE000'):
        raise PermissionError('Unknown recovery stage')
    receipt = load_json(Path(spec['root'])/('train_'+stage)/'result.json')
    c.validate(receipt, 'RESULT')
    task = 'finalize_CONCAT' if stage == 'CONCAT' else 'train_'+stage
    if (receipt['stage'] != stage or receipt['parents']['spec'] != spec['content_hash']
            or not any(r['task'] == task and r['job'] == receipt['job_id'] for r in submission.accepted_jobs(spec))):
        raise ValueError('Recovery result publisher differs')
    dependencies = {t: metadata(spec, t, memo, payloads=payloads) for t in c.TEACHERS[stage]}
    parents = fit_parents(spec, stage, dependencies)
    if receipt['fit_parents'] != parents:
        raise ValueError('Recovery teacher lineage differs')
    folder = Path(spec['root'])/('train_'+stage)/'runs'/receipt['job_id']
    names = dict(checkpoint='selected.pt', report='training_report.json',
        predictions='validation_predictions.npz', outside_predictions='outside_validation_predictions.npz',
        metrics='validation_metrics.json', startup='startup.json', view='view_build.json',
        ema_checkpoint='selected_ema.pt', ema_predictions='ema_validation_predictions.npz',
        ema_outside_predictions='ema_outside_validation_predictions.npz', ema_metrics='ema_validation_metrics.json')
    if stage != 'DE000':
        names['bank'] = 'bank/manifest.json'
    if set(receipt['files']) != set(names):
        raise ValueError('Recovery result inventory differs')
    for name, path in names.items():
        ref = receipt['files'][name]
        if Path(ref['path']) != folder/path:
            raise ValueError('Recovery output escaped its accepted attempt')
        if payloads or name in ('report', 'metrics', 'ema_metrics'):
            validate_file_ref(ref)
    report = load_json(receipt['files']['report']['path'])
    cut.validate_report(report, stage, parents, old.COUNTS['validation'])
    if stage == 'CONCAT':
        rows, records = cut.validate(spec['cut'], campaign.parent(spec), payloads=payloads)
        if report['cut'] != spec['cut']:
            raise ValueError('Early report used another cut')
    else:
        rows, records = history(spec, stage, parents, states=payloads)
    if (report['validation_history'] != rows or receipt['parents']['report'] != report['content_hash']
            or receipt['selected_epoch'] != report['selected_epoch']
            or receipt['ema_selected_epoch'] != report['ema_selected_epoch']):
        raise ValueError('Published selection/history differs')
    metrics = {}
    for kind, key, chosen in [('normal', 'metrics', report['selected_pass']),
                               ('ema', 'ema_metrics', report['ema_selected_pass'])]:
        m = load_json(receipt['files'][key]['path']); old.validate(m, 'METRICS', dict(report=report['content_hash']))
        row = rows[chosen-1] if kind == 'normal' else rows[chosen-1]['ema']
        if (m['readout'] != kind or m['populations']['in_range']['summary'] != row['validation']
                or m['populations']['full_validation']['summary'] != row['full_validation']):
            raise ValueError('Recovery metrics/readout selection differs')
        metrics[kind] = m['populations']
    if payloads:
        raw = torch.load(receipt['files']['checkpoint']['path'], map_location='cpu', weights_only=True)
        selected = cut.state(records[report['selected_pass']-1])['student']
        selected = {k: v for k, v in selected.items() if not k.startswith(('predictors.', 'logit_heads.', 'matching.'))}
        ema = torch.load(receipt['files']['ema_checkpoint']['path'], map_location='cpu', weights_only=True)
        expected_ema = cut.state(records[report['ema_selected_pass']-1])['ema']['model']
        if (training.state_hash(raw) != training.state_hash(selected)
                or training.state_hash(ema) != training.state_hash(expected_ema)
                or training.state_hash(ema) != report['ema_selected_state_sha256']):
            raise ValueError('Published raw/EMA weights differ from selected checks')
        proof = load_json(receipt['files']['startup']['path'])
        if stage == 'CONCAT':
            from .worker import validate_export_acceptance
            validate_export_acceptance(spec, proof)
        else:
            original.startup_evidence(spec, stage, receipt['files']['startup'])
    result = dict(spec=spec, folder=folder, receipt=receipt, report=report, metrics=metrics,
        refs=dict(checkpoint=receipt['files']['ema_checkpoint'], report=receipt['files']['report']))
    memo[stage] = result
    return result


def completed(spec, stage, memo=None):
    return metadata(spec, stage, memo, payloads=True)
