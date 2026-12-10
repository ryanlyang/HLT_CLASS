"""Two-job bounded submission with durable intents and explicit terminal retry."""
from pathlib import Path
import os
import re
import subprocess
import time

from hlt_classification.data.cache_contracts import write_immutable_json
from . import contracts as c, registration


def command_templates(root, project, runtime):
    root, project = Path(root), str(Path(project))
    out = {}
    for task in ('infer', 'report'):
        gpu = task == 'infer'
        args = ['sbatch', '--parsable', '--no-requeue', '--nodes=1', '--ntasks=1', '--export=NONE',
                '--account=default', '--partition='+('gpu' if gpu else 'batch'), '--cpus-per-task=6',
                '--mem='+('64000M' if gpu else '32000M'), '--time='+('48:00:00' if gpu else '24:00:00'),
                '--job-name=lukafset_'+task, '--chdir='+project, '--output='+str(root/(task+'-%j.out'))]
        if gpu:
            args += ['--gres=gpu:l40s:1', '--qos=norm-gpu']
        args += [project+'/sbatch/run_luka_fullstat_ensemble_test.sh', project, str(root), str(runtime), task]
        out[task] = args
    return out


def environment():
    return {k: v for k, v in os.environ.items() if not k.startswith(('SBATCH_', 'SLURM_'))}


def check_commands(lock, execution):
    expected = command_templates(lock['root'], lock['source']['project'], execution['runtime'])
    if execution['commands'] != expected:
        raise ValueError('Frozen scheduler resources/commands changed')
    return expected


def attempts(root):
    return sorted((Path(root)/'submissions').glob('[0-9][0-9][0-9][0-9]'))


def submit(root, *, authorization, resume=False):
    root = Path(root).resolve(strict=True)
    lock, execution = c.locks(root)
    if authorization != c.AUTHORIZE:
        raise PermissionError('Explicit final-test authorization required')
    registration.check_inputs(lock)
    commands = check_commands(lock, execution)
    env = environment()
    site = subprocess.run(['scontrol', 'show', 'config'], env=env, check=True, capture_output=True, text=True).stdout
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$', site):
        raise PermissionError('Submit this evaluation on Oscar only')
    previous = attempts(root)
    if previous and not resume:
        raise FileExistsError('Already attempted submission; use explicit resume after inspection')
    if resume and not previous:
        raise ValueError('No previous submission to resume')
    for folder in previous:
        if not (folder/'ledger.json').exists():
            raise ValueError('Ambiguous partial submission: inspect durable intent/accepted files; do not resubmit')
        ledger = c.read(folder/'ledger.json', 'SUBMISSION')
        if ledger['parents'] != dict(execution=execution['content_hash']) or ledger.get('dry_run') is not False:
            raise ValueError('Previous submission belongs to another execution')
        for task, job in ledger['jobs'].items():
            run = subprocess.run(['sacct', '-S', 'now-30days', '-X', '-n', '-P', '-j', job,
                '-o', 'JobIDRaw,JobName%80,User,State%40,ExitCode'], env=env, check=True, capture_output=True, text=True)
            rows = [r.split('|')[:5] for r in run.stdout.splitlines() if r.strip()]
            if (len(rows) != 1 or rows[0][:3] != [job, 'lukafset_'+task, os.environ['USER']]
                    or rows[0][3].split(' by ')[0] not in
                    ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED')):
                raise ValueError('Resume requires every prior bound job terminal; never duplicate a running/pending job')
    if (root/'report.json').exists():
        raise FileExistsError('Final report already exists; do not evaluate again')
    tasks = ['report'] if (root/'prediction_manifest.json').exists() else ['infer', 'report']
    # Scheduler test-only is a real dry review, not a separate compute job.
    for task in tasks:
        cmd = [commands[task][0], '--test-only', *commands[task][1:]]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout+result.stderr, flush=True)
        if result.returncode:
            raise RuntimeError('Scheduler dry review failed: '+task)
    folder = root/'submissions'/f'{len(previous):04d}'
    folder.mkdir(parents=True, exist_ok=False)
    write_immutable_json(folder/'review.json', c.artifact('REVIEW', parents=dict(execution=execution['content_hash']),
        tasks=tasks, templates=commands, report_dependency='afterok:infer', final_test_accessed=False))
    jobs = {}
    for task in tasks:
        cmd = list(commands[task])
        if task == 'report' and 'infer' in jobs:
            cmd.insert(1, '--dependency=afterok:'+jobs['infer'])
        write_immutable_json(folder/(task+'_intent.json'), c.artifact('SUBMISSION_INTENT',
            parents=dict(execution=execution['content_hash']), command=cmd, task=task, final_test_accessed=False))
        run = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if run.returncode or not re.fullmatch(r'[1-9][0-9]*(;[A-Za-z0-9_-]+)?\s*', run.stdout):
            raise RuntimeError('Ambiguous/failed sbatch; retain journal and inspect: '+run.stdout+run.stderr)
        job = run.stdout.strip().split(';')[0]
        jobs[task] = job
        write_immutable_json(folder/(task+'_accepted.json'), c.artifact('JOB',
            parents=dict(execution=execution['content_hash']), command=cmd, task=task, job_id=job, final_test_accessed=False))
        print('SUBMITTED '+task+' '+job, flush=True)
    ledger = c.artifact('SUBMISSION', parents=dict(execution=execution['content_hash']), jobs=jobs,
                        dry_run=False, final_test_accessed=False)
    write_immutable_json(folder/'ledger.json', ledger)
    return ledger


def worker_identity(root, task):
    lock, execution = c.locks(root)
    check_commands(lock, execution)
    job = os.environ.get('SLURM_JOB_ID', '')
    records = []
    # A fast scheduler may start the worker before sbatch returns to its caller.
    # Wait only for a bound acceptance receipt, never accept an intent as a job ID.
    deadline = time.monotonic()+60
    while job and not records:
        for folder in attempts(root):
            path = folder/(task+'_accepted.json')
            if path.exists():
                row = c.read(path, 'JOB')
                if row['job_id'] == job:
                    records.append(row)
        if records or time.monotonic() >= deadline:
            break
        time.sleep(1)
    if (len(records) != 1 or records[0]['parents'] != dict(execution=execution['content_hash'])
            or records[0]['task'] != task or os.environ.get('SLURM_CLUSTER_NAME') != 'slurmctld'
            or os.environ.get('SLURM_CPUS_PER_TASK') != '6'
            or os.environ.get('SLURM_MEM_PER_NODE') != ('64000' if task == 'infer' else '32000')):
        raise PermissionError('Worker is not the exact accepted Oscar allocation')
    accepted = [a for a in records[0]['command'] if not a.startswith('--dependency=')]
    if accepted != execution['commands'][task]:
        raise PermissionError('Accepted worker command differs from execution lock')
    import sys
    if (Path(sys.prefix).resolve() != Path(execution['runtime']).resolve()
            or os.environ.get('PYTHONNOUSERSITE') != '1'
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'):
        raise PermissionError('Wrong worker environment')
    registration.check_source(lock['source'])
    return job
