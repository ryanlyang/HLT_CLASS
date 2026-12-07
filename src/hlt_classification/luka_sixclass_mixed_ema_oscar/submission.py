"""Review first, exact-ID cancellation second, journaled replacement jobs last."""
from contextlib import nullcontext
from pathlib import Path
import json
import re
import subprocess
import time
from hlt_classification.data.cache_contracts import load_json, write_immutable_json
from . import contracts as c, campaign


def accepted_jobs(spec, *, require_unambiguous=True):
    rows = []
    for intent in sorted((Path(spec['root'])/'submission').glob('attempt_*/*.intent.json')):
        value = load_json(intent); c.validate(value, 'SUBMISSION_INTENT', dict(spec=spec['content_hash']))
        receipt = intent.with_name(intent.name.replace('.intent.json', '.submitted.json'))
        if not receipt.exists():
            if require_unambiguous:
                raise ValueError('Ambiguous sbatch submission; reconcile journal before retry')
            continue
        row = load_json(receipt); c.validate(row, 'SUBMITTED', dict(spec=spec['content_hash']))
        if (any(row[k] != value[k] for k in ('task', 'command', 'plan'))
                or row['task'] not in c.tasks() or not re.fullmatch('[1-9][0-9]*', row['job'])):
            raise ValueError('Recovery submission binding differs')
        rows.append(row)
    if len({r['job'] for r in rows}) != len(rows):
        raise ValueError('Duplicate recovery job IDs')
    return rows


def binding(spec, task, job):
    for _ in range(12):
        rows = [r for r in accepted_jobs(spec, require_unambiguous=False)
                if r['task'] == task and r['job'] == job]
        if len(rows) == 1:
            return rows[0]
        time.sleep(1)
    raise ValueError('No accepted recovery job binding')


def scheduler(job):
    proc = subprocess.run(['scontrol', 'show', 'job', '-o', job], env=campaign.clean_env(),
                          check=False, capture_output=True, text=True)
    if proc.returncode:
        row = campaign.terminal(job)
        return dict(JobId=row[0], JobState=row[1].split()[0], ExitCode=row[2])
    fields = dict(x.split('=', 1) for x in proc.stdout.split() if '=' in x)
    if fields.get('JobId') != job:
        raise ValueError('Scheduler job identity differs')
    return fields


def parent_binding(spec, task, fields):
    finalizer = task == 'finalize_CONCAT'
    p = campaign.finalizer_parent(spec) if finalizer else campaign.parent(spec)
    expected = dict(JobId=spec['parent_jobs'][task], JobName=('luka6ef_' if finalizer else 'luka6mf_')+task,
        WorkDir=p['project'], Account='default', Partition='gpu', QOS='norm-gpu',
        Comment=p['content_hash']+':'+task)
    if any(fields.get(k) != v for k, v in expected.items()):
        raise ValueError('Exact original scheduler binding differs: '+task)


def no_descendant_outputs(spec):
    p = campaign.parent(spec)
    for stage in ('UE100', 'DE050', 'DE000'):
        folder = Path(p['root'])/('train_'+stage)
        if (folder/'result.json').exists() or any((folder/'checks').glob('*.json')) or any((folder/'runs').glob('*')):
            raise ValueError('A parent descendant has started; preserve it and review: '+stage)


def upstream(spec):
    task = 'finalize_CONCAT'; job = spec['parent_jobs'][task]
    fields = scheduler(job)
    if fields['JobState'] in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING'):
        parent_binding(spec, task, fields)
        return {task: job}
    if fields['JobState'] != 'COMPLETED' or campaign.terminal(job)[2] != '0:0':
        raise ValueError('Upstream CONCAT finalizer did not succeed; preserve and inspect it')
    result = campaign.anchor(spec, 'CONCAT')
    if result['receipt']['job_id'] != job: raise ValueError('Finalizer publisher differs')
    return {}


def verify_parent_ready(spec):
    no_descendant_outputs(spec); upstream(spec)
    for task in c.REPLACED_TASKS:
        fields = scheduler(spec['parent_jobs'][task]); parent_binding(spec, task, fields)
        if fields['JobState'] != 'PENDING':
            raise ValueError('Only pending unstarted students can be upgraded: '+task)


def await_terminal(job):
    for _ in range(90):
        try:
            return campaign.terminal(job)
        except ValueError:
            time.sleep(2)
    raise ValueError('Terminal accounting pending; resume this recovery after sacct settles: '+job)


def cancellation_intent(spec, task):
    job = spec['parent_jobs'][task]
    path = Path(spec['root'])/'parent_stop'/(task+'.cancel.json')
    value = load_json(path); c.validate(value, 'CANCEL_INTENT', dict(spec=spec['content_hash']))
    if value['job'] != job or value['task'] != task or value['command'] != ['scancel', job]:
        raise ValueError('Cancellation intent differs')
    return value


def stop_parent(spec):
    folder = Path(spec['root'])/'parent_stop'
    complete = folder/'complete.json'
    parents = dict(spec=spec['content_hash'])
    if complete.exists():
        validate_stop(spec)
        return
    folder.mkdir(exist_ok=True)
    intent = folder/'intent.json'
    tasks = c.REPLACED_TASKS
    jobs = {t: spec['parent_jobs'][t] for t in tasks}
    if not intent.exists():
        verify_parent_ready(spec)
        write_immutable_json(intent, c.artifact('STOP_INTENT', parents=parents, jobs=jobs,
            upstream_job=spec['parent_jobs']['finalize_CONCAT']))
    else:
        value = load_json(intent); c.validate(value, 'STOP_INTENT', parents)
        if value['jobs'] != jobs or value['upstream_job'] != spec['parent_jobs']['finalize_CONCAT']:
            raise ValueError('Stop intent differs')
    no_descendant_outputs(spec)
    # Hold pending descendants before cancelling any allocation. A running child
    # is never cancelled. An interrupted hold is harmless and auditable.
    for task in tasks:
        fields = scheduler(jobs[task])
        if fields['JobState'] == 'PENDING':
            parent_binding(spec, task, fields)
            hold = folder/(task+'.hold.json')
            if not hold.exists():
                write_immutable_json(hold, c.artifact('HOLD_INTENT', parents=parents, task=task, job=jobs[task]))
            value = load_json(hold); c.validate(value, 'HOLD_INTENT', parents)
            if value['task'] != task or value['job'] != jobs[task]:
                raise ValueError('Hold intent differs')
            subprocess.run(['scontrol', 'hold', jobs[task]], env=campaign.clean_env(), check=True)
            fields = scheduler(jobs[task]); parent_binding(spec, task, fields)
            if fields['JobState'] != 'PENDING':
                raise ValueError('Child changed state during hold; no running child will be cancelled')
        elif fields['JobState'] != 'CANCELLED':
            raise ValueError('Unexpected descendant state: '+task)
    no_descendant_outputs(spec)
    # Cancelling UE100 can automatically cancel its afterok descendants. Record
    # all intended cancellations first so that this expected outcome is resumable.
    for task in tasks:
        record = folder/(task+'.cancel.json')
        if not record.exists():
            fields = scheduler(jobs[task]); parent_binding(spec, task, fields)
            if fields['JobState'] not in {'PENDING'}:
                raise ValueError('Original job ended before cancellation was requested')
            write_immutable_json(record, c.artifact('CANCEL_INTENT', parents=parents,
                task=task, job=jobs[task], command=['scancel', jobs[task]]))
        cancellation_intent(spec, task)
    states = {}
    for task in tasks:
        job = jobs[task]; record = folder/(task+'.cancel.json')
        fields = scheduler(job)
        if fields['JobState'] in ('RUNNING', 'PENDING'):
            parent_binding(spec, task, fields)
            if fields['JobState'] != 'PENDING':
                raise ValueError('Refusing to cancel a running descendant')
            subprocess.run(['scancel', job], env=campaign.clean_env(), check=True)
        elif fields['JobState'] != 'CANCELLED' or not record.exists():
            raise ValueError('Original job ended unexpectedly; inspect before resuming: '+job)
        states[task] = await_terminal(job)
        if states[task][1].split()[0] != 'CANCELLED':
            raise ValueError('Original job was not cancelled as requested')
    no_descendant_outputs(spec)
    write_immutable_json(complete, c.artifact('STOP_COMPLETE', parents=parents, jobs=jobs,
        terminal_states=states, upstream_job=spec['parent_jobs']['finalize_CONCAT']))


def validate_stop(spec):
    value = load_json(Path(spec['root'])/'parent_stop/complete.json')
    c.validate(value, 'STOP_COMPLETE', dict(spec=spec['content_hash']))
    expected = {t: spec['parent_jobs'][t] for t in c.REPLACED_TASKS}
    if value['jobs'] != expected or value['upstream_job'] != spec['parent_jobs']['finalize_CONCAT']:
        raise ValueError('Parent stop receipt differs')
    for task, job in expected.items():
        cancellation_intent(spec, task)
        saved = value['terminal_states'][task]
        if saved[0] != job or saved[1].split()[0] != 'CANCELLED':
            raise ValueError('Original termination evidence differs')
        if campaign.terminal(job)[1].split()[0] != 'CANCELLED':
            raise ValueError('Original job is no longer terminal/cancelled')
    no_descendant_outputs(spec)
    return value


def queue(spec, *, execute=False, authorization=None, retry=False, available_gib=None):
    if execute and authorization != c.AUTH:
        raise PermissionError('Explicit stop-and-requeue authorization required')
    campaign.check(spec)
    p = campaign.parent(spec)
    with campaign.submission_lock(p['root']) if execute else nullcontext():
        with campaign.submission_lock(spec['root']) if execute else nullcontext():
            return _queue(spec, execute=execute, retry=retry, available_gib=available_gib)


def _queue(spec, *, execute, retry, available_gib):
    from . import artifacts
    root = Path(spec['root']); accepted = accepted_jobs(spec)
    budget = spec['storage']['declared_available_gib'] if available_gib is None else available_gib
    campaign.storage(root, budget)
    known = upstream(spec); done = set()
    if retry:
        for row in accepted:
            campaign.terminal(row['job'])
    for task in c.tasks():
        stage = c.task_stage(task)
        if (root/('train_'+stage)/'result.json').exists():
            result = artifacts.completed(spec, stage)
            row = campaign.terminal(result['receipt']['job_id'])
            if row[1] != 'COMPLETED' or row[2] != '0:0':
                raise ValueError('Published recovery task did not complete successfully')
            done.add(task)
        elif not retry:
            previous = [r for r in accepted if r['task'] == task]
            if previous:
                job = previous[-1]['job']; status = scheduler(job)['JobState']
                if status not in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING'):
                    raise ValueError('Recovery job is terminal without result; use explicit --retry: '+job)
                known[task] = job
    todo = [t for t in c.tasks() if t not in done and t not in known]
    plan = c.artifact('PLAN', parents=dict(spec=spec['content_hash']), commands=campaign.commands(spec, todo, known),
        reuse_jobs=known, completed=sorted(done), retry=retry, upstream_job_preserved=spec['parent_jobs']['finalize_CONCAT'],
        original_jobs_to_stop={k: v for k, v in spec['parent_jobs'].items() if k in c.REPLACED_TASKS})
    print(json.dumps(plan, indent=2), flush=True)
    campaign.site(plan['commands'])
    # Reauthenticate reusable weights/banks before any destructive action.
    for stage in ('OFFLINE', 'M0HLT'):
        campaign.anchor(spec, stage)
    from . import reuse
    reuse.check(spec['raw_reuse'], spec, payloads=True)
    if not execute:
        return plan
    if not (root/'parent_stop/intent.json').exists():
        verify_parent_ready(spec)
    claim = Path(campaign.parent(spec)['root'])/'mixed_ema_de000_claim_v1.json'
    identity = c.artifact('CLAIM', parents=dict(parent=spec['parents']['parent']),
                          spec=spec['content_hash'], root=spec['root'])
    if claim.exists():
        if load_json(claim) != identity:
            raise ValueError('Another mixed-teacher recovery already claimed this parent')
    else:
        write_immutable_json(claim, identity)
    stop_parent(spec)
    if not todo:
        return known
    attempts = sorted((root/'submission').glob('attempt_*'))
    attempt = root/'submission'/f'attempt_{len(attempts)+1:03d}'
    attempt.mkdir(parents=True, exist_ok=False)
    write_immutable_json(attempt/'plan.json', plan)
    jobs = dict(known)
    for row in plan['commands']:
        args = list(row['command'])
        for task, job in jobs.items():
            args = [x.replace('{'+task+'}', job) for x in args]
        if any('{' in x or '}' in x for x in args):
            raise ValueError('Unresolved recovery dependency')
        task = row['task']
        fields = dict(parents=dict(spec=spec['content_hash']), task=task, plan=plan['content_hash'], command=args)
        write_immutable_json(attempt/(task+'.intent.json'), c.artifact('SUBMISSION_INTENT', **fields))
        proc = subprocess.run(args, env=campaign.clean_env(), capture_output=True, text=True, check=False)
        job = proc.stdout.strip().split(';')[0]
        if proc.returncode or not re.fullmatch('[1-9][0-9]*', job):
            print(proc.stdout+proc.stderr, flush=True)
            raise RuntimeError('Uncertain submission; preserve journal and reconcile exact job ID')
        write_immutable_json(attempt/(task+'.submitted.json'), c.artifact('SUBMITTED', job=job, **fields))
        jobs[task] = job
        print(f'SUBMITTED {task}: {job}', flush=True)
    return jobs
