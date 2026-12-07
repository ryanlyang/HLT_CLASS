"""Partial student reports and selected states, without changing the optimizer loop."""
import re
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old, training, model, execution
from hlt_classification.luka_sixclass_ema_early_oscar.cut import select, state
from . import contracts as c, controls


class FinishAtBoundary(Exception):
    """Raised only after a durable checkpoint and training endpoint are published."""


def make_report(stage, rows, parents, endpoint, raw_hash, ema_hash):
    chosen, ema = select(rows), select(rows, True)
    return c.artifact('TRAINING_REPORT', parents=dict(parents, recipe=c.recipe()['content_hash']),
        stage=stage, node=old.node(stage), passes=len(rows), full_epochs=len(rows)/2,
        planned_full_epochs=old.EPOCHS, validation_policy=old.validation_policy(),
        termination=endpoint, validation_history=rows, selected_pass=chosen,
        selected_epoch=rows[chosen-1]['cursor']['epoch_fraction'], validation=rows[chosen-1]['validation'],
        ema_selected_pass=ema, ema_selected_epoch=rows[ema-1]['cursor']['epoch_fraction'],
        ema_validation=rows[ema-1]['ema']['validation'], ema_policy=c.ema_policy(),
        teacher_readouts=c.teacher_readouts(),
        raw_selected_state_sha256=raw_hash, ema_selected_state_sha256=ema_hash,
        selected_weights_restored=True, scientific_fit=True,
        deployed_graph='native_HLT' if stage == 'DE000' else 'privileged_native',
        finalization_optimizer_updates=0)


def validate_report(report, stage, parents, validation_rows, sampler=None):
    c.validate(report, 'TRAINING_REPORT', dict(parents, recipe=c.recipe()['content_hash']))
    rows = report['validation_history']; end = report['termination']
    c.validate(end, 'TRAINING_END', dict(spec=parents['spec']))
    if (stage not in c.STUDENTS or not 1 <= len(rows) <= old.CHECKS
            or validation_rows != old.COUNTS['validation'] or end['stage'] != stage
            or end['checks'] != len(rows) or end['cursor'] != old.cursor(len(rows))
            or end['policy'] != c.policy()):
        raise ValueError('Manual report endpoint differs')
    for i, row in enumerate(rows, 1): training.check_row(row, i, stage, validation_rows, sampler)
    req = end['request']
    if req:
        c.validate(req, 'FINISH_REQUEST', dict(spec=parents['spec']))
        if (end['reason'] != 'operator_request' or req['stage'] != stage
                or req['after_check'] != len(rows)-1 or req['policy'] != c.policy()):
            raise ValueError('Report manual request differs')
    elif end['reason'] != 'budget_complete' or len(rows) != old.CHECKS:
        raise ValueError('Unrequested shortened training')
    for key in ('raw_selected_state_sha256', 'ema_selected_state_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', report[key]): raise ValueError('Invalid selected state hash')
    if report != make_report(stage, rows, parents, end, report['raw_selected_state_sha256'], report['ema_selected_state_sha256']):
        raise ValueError('Manual report semantics/selection differ')


def restore_selected(spec, stage, parents, sampler, folder, device):
    from . import artifacts
    rows, records = artifacts.history(spec, stage, parents, sampler=sampler, states=True)
    end = controls.read_end(spec, stage, rows, records)
    if not end: raise ValueError('Cannot publish before durable training endpoint')
    raw = state(records[select(rows)-1])['student']
    net = model.new_model(stage, **execution.model_options(spec, stage)).to(device)
    net.load_state_dict(raw, strict=True)
    native = net.deployed().to(device).eval(); del net, raw
    raw = {k:v.cpu().clone() for k,v in native.state_dict().items()}
    ema = state(records[select(rows, True)-1])['ema']['model']
    artifacts.save_state(folder/'selected.pt', raw)
    artifacts.save_state(folder/'selected_ema.pt', ema)
    report = make_report(stage, rows, parents, end, training.state_hash(raw), training.state_hash(ema))
    validate_report(report, stage, parents, old.COUNTS['validation'], sampler)
    return native, report
