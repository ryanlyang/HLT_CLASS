"""Authenticate a frozen parent prefix and select its raw/EMA states independently."""
from pathlib import Path
import torch
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    contracts as old, artifacts as original, campaign as parent_campaign, training)
from . import contracts as c


def select(rows, ema=False):
    return max(rows, key=lambda r: selection_key(
        r['ema']['validation'] if ema else r['validation'], r['update']))['pass_number']


def state(receipt):
    value = torch.load(validate_file_ref(receipt['state']), map_location='cpu', weights_only=True)
    row = receipt['row']
    if (value['cursor'] != row['cursor'] or value['update'] != row['update']
            or value['draw_order_sha256'] != row['sampling']['order_sha256']
            or value['ema']['policy'] != old.ema_policy() or value['ema']['updates'] != row['update']):
        raise ValueError('Frozen state cursor/EMA/draw identity differs')
    for values in (value['student'], value['ema']['model']):
        if not values or any(not torch.isfinite(t).all() for t in values.values()):
            raise ValueError('Nonfinite frozen selected state')
    return value


def capture(parent, job):
    parents = original.fit_parents(parent, 'CONCAT', {})
    rows, receipts = original.history(parent, 'CONCAT', parents, states=True)
    if not 1 <= len(rows) < old.CHECKS or any(r['job_id'] != job for r in receipts):
        raise ValueError('Need an unfinished, nonempty CONCAT prefix from the bound job')
    if (Path(parent['root'])/'train_CONCAT/result.json').exists():
        raise ValueError('CONCAT is already published; early recovery is unnecessary')
    chosen, ema_chosen = select(rows), select(rows, True)
    raw = state(receipts[chosen-1])['student']
    ema = state(receipts[ema_chosen-1])['ema']['model']
    state(receipts[-1])
    return c.artifact('CUT', parents=dict(parent=parent['content_hash']), job_id=job,
        stage='CONCAT', policy=c.policy(), checks=len(rows), completed_epochs=len(rows)/2,
        cursor=old.cursor(len(rows)), planned_checks=old.CHECKS,
        receipts=[file_ref(Path(parent['root'])/'train_CONCAT/checks'/f'{i:02d}.json')
                  for i in range(1, len(rows)+1)],
        selected_pass=chosen, ema_selected_pass=ema_chosen,
        raw_state_sha256=training.state_hash(raw), ema_state_sha256=training.state_hash(ema))


def validate(cut, parent, *, payloads=False):
    c.validate(cut, 'CUT', dict(parent=parent['content_hash']))
    n = cut['checks']
    if (type(n) is not int or not 1 <= n < old.CHECKS or cut['stage'] != 'CONCAT'
            or cut['policy'] != c.policy() or cut['planned_checks'] != old.CHECKS
            or cut['completed_epochs'] != n/2 or cut['cursor'] != old.cursor(n)
            or len(cut['receipts']) != n):
        raise ValueError('Invalid manual CONCAT cut')
    jobs = parent_campaign.accepted_jobs(parent)
    if not any(r['job'] == cut['job_id'] and r['task'] == 'train_CONCAT' for r in jobs):
        raise ValueError('Cut job is not the registered CONCAT job')
    parents = original.fit_parents(parent, 'CONCAT', {})
    rows, receipts = [], []
    for i, ref in enumerate(cut['receipts'], 1):
        expected = Path(parent['root'])/'train_CONCAT/checks'/f'{i:02d}.json'
        if Path(ref['path']) != expected:
            raise ValueError('Cut receipt escaped canonical parent check path')
        receipt = load_json(validate_file_ref(ref))
        old.validate(receipt, 'CHECK_COMMIT', parents)
        state_path = (Path(parent['root'])/'train_CONCAT/runs'/cut['job_id']/'checks'/f'{i:02d}'/'state.pt')
        if (receipt['stage'] != 'CONCAT' or receipt['job_id'] != cut['job_id']
                or receipt['check_index'] != i or Path(receipt['state']['path']) != state_path):
            raise ValueError('Cut state/check/job binding differs')
        training.check_row(receipt['row'], i, 'CONCAT', old.COUNTS['validation'])
        if payloads:
            validate_file_ref(receipt['state'])
        rows.append(receipt['row']); receipts.append(receipt)
    if cut['selected_pass'] != select(rows) or cut['ema_selected_pass'] != select(rows, True):
        raise ValueError('Independent raw/EMA cut selection differs')
    if payloads:
        raw = state(receipts[cut['selected_pass']-1])['student']
        ema = state(receipts[cut['ema_selected_pass']-1])['ema']['model']
        if (training.state_hash(raw) != cut['raw_state_sha256']
                or training.state_hash(ema) != cut['ema_state_sha256']):
            raise ValueError('Frozen selected tensor hash differs')
        state(receipts[-1])
    return rows, receipts


def make_report(cut, rows, parents):
    chosen, ema = rows[cut['selected_pass']-1], rows[cut['ema_selected_pass']-1]
    return c.artifact('EARLY_TRAINING_REPORT', parents=dict(parents, recipe=old.recipe()['content_hash']),
        stage='CONCAT', node=old.node('CONCAT'), passes=len(rows), full_epochs=len(rows)/2,
        planned_full_epochs=20, original_validation_policy=old.validation_policy(),
        cut=cut, validation_history=rows, selected_pass=cut['selected_pass'],
        selected_epoch=chosen['cursor']['epoch_fraction'], validation=chosen['validation'],
        ema_selected_pass=cut['ema_selected_pass'], ema_selected_epoch=ema['cursor']['epoch_fraction'],
        ema_validation=ema['ema']['validation'], ema_policy=old.ema_policy(),
        raw_selected_state_sha256=cut['raw_state_sha256'],
        ema_selected_state_sha256=cut['ema_state_sha256'], selected_weights_restored=True,
        scientific_fit=True, deployed_graph='privileged_native', finalization_optimizer_updates=0)


def validate_report(report, stage, parents, validation_rows, sampler=None):
    if stage != 'CONCAT':
        return training.validate_report(report, stage, parents, validation_rows, sampler)
    c.validate(report, 'EARLY_TRAINING_REPORT', dict(parents, recipe=old.recipe()['content_hash']))
    cut = report['cut']
    c.validate(cut, 'CUT')
    rows = report['validation_history']
    if (parents.get('concat_cut') != cut['content_hash'] or not 1 <= len(rows) < old.CHECKS
            or len(rows) != cut['checks'] or validation_rows != old.COUNTS['validation']):
        raise ValueError('Early report cut/population differs')
    for i, row in enumerate(rows, 1):
        training.check_row(row, i, stage, validation_rows, sampler)
    if select(rows) != cut['selected_pass'] or select(rows, True) != cut['ema_selected_pass']:
        raise ValueError('Early report best check differs')
    if report != make_report(cut, rows, parents):
        raise ValueError('Early report semantics differ')
