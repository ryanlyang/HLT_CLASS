"""Independent three-stage submission; no mutation of upstream jobs."""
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


def running_binding(spec, task, job):
    fields = scheduler(job)
    expected = dict(JobId=job, JobName='luka6et_'+task, WorkDir=spec['project'],
        Account='default', Partition='gpu', QOS='norm-gpu',
        Comment=spec['content_hash']+':'+task)
    if any(fields.get(k) != v for k, v in expected.items()):
        raise ValueError('Existing tail job identity differs: '+job)
    if fields['JobState'] not in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING'):
        raise ValueError('Tail job is terminal without result; inspect before --retry: '+job)


def queue(spec, *, execute=False, authorization=None, retry=False, available_gib=None):
    if execute and authorization != c.AUTH:
        raise PermissionError('Explicit EMA tail submission authorization required')
    campaign.check(spec)
    with campaign.submission_lock(spec['root']) if execute else nullcontext():
        return _queue(spec, execute=execute, retry=retry, available_gib=available_gib)


def _queue(spec, *, execute, retry, available_gib):
    from . import artifacts
    root = Path(spec['root'])
    accepted = accepted_jobs(spec)
    budget = spec['storage']['declared_available_gib'] if available_gib is None else available_gib
    campaign.storage(root, budget)
    # All external inputs must already be published. Never cancel or depend on
    # historical jobs, and never substitute the mixed student's RAW targets.
    for stage in c.REUSED:
        campaign.anchor(spec, stage, payloads=True)
    if retry:
        for row in accepted:
            campaign.terminal(row['job'])
    known, done = {}, set()
    for task in c.tasks():
        stage = c.task_stage(task)
        if (root/('train_'+stage)/'result.json').exists():
            result = artifacts.completed(spec, stage)
            terminal = campaign.terminal(result['receipt']['job_id'])
            if terminal[1] != 'COMPLETED' or terminal[2] != '0:0':
                raise ValueError('Published tail stage did not exit successfully')
            done.add(task)
        elif not retry:
            previous = [r for r in accepted if r['task'] == task]
            if previous:
                job = previous[-1]['job']
                running_binding(spec, task, job)
                known[task] = job
    todo = [t for t in c.tasks() if t not in done and t not in known]
    plan = c.artifact('PLAN', parents=dict(spec=spec['content_hash']),
        commands=campaign.commands(spec, todo, known), reuse_jobs=known,
        completed=sorted(done), retry=retry, existing_jobs_preserved=True,
        teacher_readout='selected_ema')
    print(json.dumps(plan, indent=2), flush=True)
    campaign.site(plan['commands'])
    if not execute:
        return plan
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
            raise ValueError('Unresolved tail dependency')
        task = row['task']
        fields = dict(parents=dict(spec=spec['content_hash']), task=task,
                      plan=plan['content_hash'], command=args)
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


