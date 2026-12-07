"""Serialized, durable requests to finish at a committed validation boundary."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
from hlt_classification.data.cache_contracts import load_json, write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old
from . import contracts as c, campaign, submission


def directory(spec, stage):
    if stage not in c.STUDENTS: raise PermissionError('Only new students support manual finish')
    return Path(spec['root'])/'controls'/stage


@contextmanager
def lock(spec, stage):
    # The shared lock is nonblocking: wait for a checkpoint writer, without
    # treating normal operator/checkpoint overlap as a failed scientific fit.
    deadline = time.monotonic()+180
    while True:
        manager = campaign.submission_lock(directory(spec, stage))
        try:
            manager.__enter__(); break
        except (BlockingIOError, PermissionError):
            if time.monotonic() >= deadline: raise TimeoutError('Control lock busy; retry')
            time.sleep(.1)
    try:
        yield
    finally:
        manager.__exit__(None, None, None)


def history(spec, stage):
    from . import artifacts
    dependencies = {t: artifacts.metadata(spec, t) for t in c.TEACHERS[stage]}
    parents = artifacts.fit_parents(spec, stage, dependencies)
    rows, records = artifacts.history(spec, stage, parents, states=False)
    return parents, rows, records


def request_record(spec, stage, records):
    path = directory(spec, stage)/'request.json'
    if not path.exists(): return None
    value = load_json(path); c.validate(value, 'FINISH_REQUEST', dict(spec=spec['content_hash']))
    n = value['after_check']
    jobs = {r['job'] for r in submission.accepted_jobs(spec) if r['task'] == 'train_'+stage}
    if (value['stage'] != stage or value['job_id'] not in jobs or value['policy'] != c.policy()
            or type(n) is not int or not 0 <= n < old.CHECKS or n > len(records)
            or value['after_commit'] != (records[n-1]['content_hash'] if n else None)
            or not isinstance(value['reason'], str) or not 1 <= len(value['reason']) <= 1000):
        raise ValueError('Manual request binding/boundary differs')
    return value


def finish(spec, stage, *, job=None, reason='Operator requested completion'):
    campaign.check(spec)
    directory(spec, stage)
    if not isinstance(reason, str) or not 1 <= len(reason) <= 1000:
        raise ValueError('Provide a brief nonempty reason (up to 1000 characters)')
    with lock(spec, stage):
        parents, rows, records = history(spec, stage)
        existing = request_record(spec, stage, records)
        if existing:
            if job is not None and existing['job_id'] != job: raise ValueError('Request belongs to another job')
            return existing
        if (directory(spec, stage)/'end.json').exists() or len(rows) == old.CHECKS or (
                Path(spec['root'])/('train_'+stage)/'result.json').exists():
            raise ValueError('Training already finished; no new request accepted')
        accepted = [r for r in submission.accepted_jobs(spec) if r['task'] == 'train_'+stage]
        if not accepted: raise ValueError('Student has not been submitted')
        current = accepted[-1]['job']
        if job is not None and job != current: raise ValueError('Requested job is not the latest accepted student')
        fields = submission.scheduler(current)
        expected = dict(JobId=current, JobState='RUNNING', JobName='luka6mx_train_'+stage,
            Account='default', QOS='norm-gpu', Partition='gpu', WorkDir=spec['project'],
            Comment=spec['content_hash']+':train_'+stage)
        if any(fields.get(k) != v for k,v in expected.items()):
            raise ValueError('Manual finish requires the bound running student')
        fit = load_json(Path(spec['root'])/('train_'+stage)/'runs'/current/'fit_binding.json')
        c.validate(fit, 'FIT_BINDING', parents)
        if fit['stage'] != stage or fit['job_id'] != current: raise ValueError('Fit binding differs')
        value = c.artifact('FINISH_REQUEST', parents=dict(spec=spec['content_hash']), stage=stage,
            job_id=current, after_check=len(rows), after_commit=records[-1]['content_hash'] if rows else None,
            policy=c.policy(), reason=reason)
        write_immutable_json(directory(spec, stage)/'request.json', value)
        return value


def read_end(spec, stage, rows, records):
    path = directory(spec, stage)/'end.json'
    if not path.exists(): return None
    value = load_json(path); c.validate(value, 'TRAINING_END', dict(spec=spec['content_hash']))
    n = len(rows)
    if (not 1 <= n <= old.CHECKS or value['stage'] != stage or value['checks'] != n
            or value['cursor'] != old.cursor(n) or value['policy'] != c.policy()
            or value['boundary_commit'] != records[-1]['content_hash']
            or value['job_id'] != records[-1]['job_id']):
        raise ValueError('Durable endpoint/history differs; no further training allowed')
    req = request_record(spec, stage, records)
    expected_reason = 'operator_request' if req else 'budget_complete'
    if (value['reason'] != expected_reason or value['request'] != req
            or (req and n != req['after_check']+1) or (not req and n != old.CHECKS)):
        raise ValueError('Endpoint reason/request differs')
    return value


def reconcile(spec, stage, parents, sampler=None, *, locked=False):
    from . import artifacts
    with nullcontext() if locked else lock(spec, stage):
        # Replay sampling at restore/final publication, not every half epoch.
        rows, records = artifacts.history(spec, stage, parents, states=False)
        end = read_end(spec, stage, rows, records)
        if end: return end
        req = request_record(spec, stage, records)
        target = req['after_check']+1 if req else old.CHECKS
        if len(rows) > target: raise ValueError('History exceeded requested boundary')
        if len(rows) != target: return None
        # Checkpoint commit precedes acknowledgment; replay this after a crash.
        validate_file_ref(records[-1]['state'])
        end = c.artifact('TRAINING_END', parents=dict(spec=spec['content_hash']), stage=stage,
            checks=target, cursor=old.cursor(target), boundary_commit=records[-1]['content_hash'],
            job_id=records[-1]['job_id'], reason='operator_request' if req else 'budget_complete',
            policy=c.policy(), request=req)
        write_immutable_json(directory(spec, stage)/'end.json', end)
        print(f"MANUAL endpoint stage={stage} epoch={target/2:g} reason={end['reason']}; finalizing selected RAW/EMA", flush=True)
        return end


def status(spec, stage):
    campaign.check(spec, live=False)
    _, rows, records = history(spec, stage)
    req = request_record(spec, stage, records); end = read_end(spec, stage, rows, records)
    return dict(stage=stage, committed_checks=len(rows), full_epochs=len(rows)/2,
        request=req, endpoint=end, result_published=(Path(spec['root'])/('train_'+stage)/'result.json').is_file())
