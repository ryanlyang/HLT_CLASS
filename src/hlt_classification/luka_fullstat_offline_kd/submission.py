"""Serial, journaled Oscar submission; retry only after all bound jobs terminate."""
from pathlib import Path
import os
import re
import subprocess
import sys
import time
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.luka_fullstat_ensemble_test.submission import environment, attempts
from . import contracts as c, registration

TERMINAL = ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED')


def commands(spec):
    project, root = spec['source']['project'], Path(spec['root'])
    result = {}
    for task in c.TASKS:
        args = ['sbatch', '--parsable', '--no-requeue', '--nodes=1', '--ntasks=1', '--export=NONE',
            '--account=default', '--partition=gpu', '--cpus-per-task=6',
            '--mem='+('192000M' if task != 'test' else '64000M'),
            '--time='+('04:00:00' if task == 'preflight' else '48:00:00'),
            '--job-name=lukafskd_'+task, '--chdir='+project, '--output='+str(root/(task+'-%j.out'))]
        args += ['--gres=gpu:l40s:1', '--qos=norm-gpu']
        result[task] = args+[project+'/sbatch/run_luka_fullstat_offline_kd.sh', project, str(root), spec['runtime'], task]
    return result


def accepted(spec, task, job=None):
    matches = []
    for folder in attempts(spec['root']):
        path = folder/(task+'_accepted.json')
        if not path.exists():
            continue
        row = c.read(path, 'JOB')
        if (row['parents'] != dict(spec=spec['content_hash']) or row['task'] != task
                or not re.fullmatch('[1-9][0-9]*', row['job_id'])
                or [v for v in row['command'] if not v.startswith('--dependency=')] != commands(spec)[task]):
            raise ValueError('Saved accepted job differs')
        review = c.read(folder/'review.json','REVIEW')
        tasks = review['tasks']
        if (tasks != (['preflight'] if task=='preflight' else list(c.TASKS[-len(tasks):]))
                or task not in tasks or ('preflight' in tasks and len(tasks) != 1)
                or review['dry_tasks'] != (list(c.TASKS) if task=='preflight' else tasks)
                or review['dependencies'] != 'serial_afterok'
                or review['templates'] != commands(spec) or review['parents'] != row['parents']):
            raise ValueError('KD task order differs')
        expected = commands(spec)[task]
        if tasks.index(task):
            prev = tasks[tasks.index(task)-1]
            pred = c.read(folder/(prev+'_accepted.json'),'JOB')
            if pred['task'] != prev or pred['parents'] != row['parents']:
                raise ValueError('KD dependency binding differs')
            expected.insert(1,'--dependency=afterok:'+pred['job_id'])
        intent = c.read(folder/(task+'_intent.json'),'SUBMISSION_INTENT')
        if (row['command'] != expected or intent['command'] != expected
                or intent['parents'] != row['parents'] or intent['task'] != task):
            raise ValueError('KD command/dependency differs')
        if (folder/'ledger.json').is_file():
            ledger = c.read(folder/'ledger.json','SUBMISSION')
            if (ledger['parents'] != row['parents'] or ledger['dry_run'] is not False
                    or set(ledger['jobs']) != set(tasks) or ledger['jobs'][task] != row['job_id']):
                raise ValueError('Accepted job differs from submission ledger')
        if job is None or row['job_id'] == job:
            matches.append(row)
    if job is not None and len(matches) != 1:
        raise ValueError('Exact accepted job not found')
    return matches


def accounting(task, job):
    run = subprocess.run(['sacct', '-S', 'now-30days', '-X', '-n', '-P', '-j', job,
        '-o', 'JobIDRaw,JobName%80,User,State%40,ExitCode'], env=environment(), check=True, capture_output=True, text=True)
    rows = [r.split('|')[:5] for r in run.stdout.splitlines() if r.strip()]
    if not rows:
        return None
    if len(rows) != 1 or rows[0][:3] != [job, 'lukafskd_'+task, os.environ['USER']]:
        raise ValueError('Scheduler binding differs')
    return rows[0][3].split(' by ')[0], rows[0][4]


def submit(root, *, authorization, resume=False):
    spec = c.load(root)
    if authorization != c.AUTHORIZE:
        raise PermissionError('Explicit four-fit and locked-test authorization required')
    registration.check_inputs(spec,training=any(not (Path(root)/t/'task_receipt.json').exists() for t in c.FITS))
    templates = commands(spec)
    env = environment()
    site = subprocess.run(['scontrol', 'show', 'config'], env=env, check=True, capture_output=True, text=True).stdout
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$', site):
        raise PermissionError('Oscar submission only')
    previous = attempts(root)
    if bool(previous) != resume:
        raise ValueError('Use submit once; explicit resume only for an existing terminal attempt')
    for folder in previous:
        if not (folder/'ledger.json').exists():
            raise ValueError('Ambiguous partial submission; inspect journals, do not resubmit')
        ledger = c.read(folder/'ledger.json', 'SUBMISSION')
        if ledger['parents'] != dict(spec=spec['content_hash']) or ledger['dry_run'] is not False:
            raise ValueError('Submission belongs to another campaign')
        review = c.read(folder/'review.json', 'REVIEW')
        if (review['templates'] != templates or review['parents'] != ledger['parents']
                or set(ledger['jobs']) != set(review['tasks'])):
            raise ValueError('Attempt ledger and review differ')
        for task, job in ledger['jobs'].items():
            accepted(spec, task, job)
            state = accounting(task,job)
            if state is None or state[0] not in TERMINAL:
                raise ValueError('Every prior bound job must be terminal before retry')
            if task == 'preflight' and (Path(root)/task/'task_receipt.json').is_file():
                rec = c.read(Path(root)/task/'task_receipt.json','TASK')
                if rec['job_id'] == job and state != ('COMPLETED','0:0'):
                    raise ValueError('Published preflight did not finish successfully')
    from .worker import completed
    tasks = []
    for task in c.TASKS:
        if (Path(root)/task/'task_receipt.json').exists():
            completed(spec, task)
            if tasks:
                raise ValueError('Noncontiguous published task sequence')
        else:
            tasks.append(task)
    if not tasks:
        raise FileExistsError('KD and test already published')
    if tasks[0] != 'preflight' and not previous:
        raise PermissionError('Missing preflight submission history')
    for task in tasks:
        cmd = [templates[task][0], '--test-only', *templates[task][1:]]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout+result.stderr, flush=True)
        if result.returncode:
            raise RuntimeError('Scheduler dry review failed: '+task)
    dry_tasks = list(tasks)
    if tasks[0] == 'preflight':
        tasks = ['preflight']
    folder = Path(root)/'submissions'/f'{len(previous):04d}'
    folder.mkdir(parents=True, exist_ok=False)
    write_immutable_json(folder/'review.json', c.artifact('REVIEW', parents=dict(spec=spec['content_hash']),
        tasks=tasks, dry_tasks=dry_tasks, templates=templates, dependencies='serial_afterok', teacher_fits=0,
        preflight_jobs=int(tasks==['preflight'])))
    jobs = {}
    for task in tasks:
        cmd = list(templates[task])
        if jobs:
            cmd.insert(1, '--dependency=afterok:'+list(jobs.values())[-1])
        write_immutable_json(folder/(task+'_intent.json'), c.artifact('SUBMISSION_INTENT',
            parents=dict(spec=spec['content_hash']), task=task, command=cmd))
        run = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if run.returncode or not re.fullmatch(r'[1-9][0-9]*(;[A-Za-z0-9_-]+)?\s*', run.stdout):
            raise RuntimeError('Failed/ambiguous sbatch; keep journals and inspect: '+run.stdout+run.stderr)
        job = run.stdout.strip().split(';')[0]
        jobs[task] = job
        write_immutable_json(folder/(task+'_accepted.json'), c.artifact('JOB',
            parents=dict(spec=spec['content_hash']), task=task, command=cmd, job_id=job))
        print('SUBMITTED '+task+' '+job, flush=True)
    ledger = c.artifact('SUBMISSION', parents=dict(spec=spec['content_hash']), jobs=jobs, dry_run=False)
    write_immutable_json(folder/'ledger.json', ledger)
    return ledger


def launch(root, *, authorization, resume=False):
    """Detached login-side launcher. Never submit the science chain on a failed probe."""
    ledger = submit(root,authorization=authorization,resume=resume)
    if 'preflight' not in ledger['jobs']:
        return ledger
    job = ledger['jobs']['preflight']
    print('Waiting for Oscar preflight '+job+' before submitting the four fits and test.',flush=True)
    unavailable = 0
    while True:
        try:
            state = accounting('preflight',job)
        except subprocess.CalledProcessError:
            state = None
        unavailable = unavailable+1 if state is None else 0
        if unavailable >= 15:
            raise RuntimeError('Cannot confirm preflight accounting. Inspect the exact job before resume.')
        if state is not None and state[0] in TERMINAL:
            if state != ('COMPLETED','0:0') or not (Path(root)/'preflight/task_receipt.json').is_file():
                raise RuntimeError('Preflight did not pass. No full jobs submitted.')
            return submit(root,authorization=authorization,resume=True)
        time.sleep(60)


def execution(spec, task):
    if task not in c.TASKS:
        raise ValueError('Unknown worker')
    job = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch('[1-9][0-9]*',job):
        raise PermissionError('Missing Slurm binding')
    deadline = time.monotonic()+60
    while job:
        matches = accepted(spec, task)
        if any(r['job_id'] == job for r in matches) or time.monotonic() >= deadline:
            break
        time.sleep(1)
    accepted(spec, task, job)
    out = subprocess.run(['scontrol','show','job','-o',job], check=True, capture_output=True, text=True).stdout
    fields = dict(x.split('=',1) for x in out.split() if '=' in x)
    from hlt_classification.luka_fullstat_multiview.execution import allocation_minutes
    expected = dict(Account='default', Partition='gpu', NumNodes='1', NumTasks='1', NumCPUs='6',
                    JobName='lukafskd_'+task, JobId=job)
    expected['QOS'] = 'norm-gpu'
    if (any(fields.get(k) != v for k,v in expected.items())
            or allocation_minutes(fields.get('TimeLimit','')) != (240 if task == 'preflight' else 2880)
            or os.environ.get('SLURM_CLUSTER_NAME') != 'slurmctld'
            or os.environ.get('SLURM_CPUS_PER_TASK') != '6'
            or os.environ.get('SLURM_MEM_PER_NODE') != ('192000' if task != 'test' else '64000')
            or Path(sys.prefix).resolve() != Path(spec['runtime']).resolve()
            or os.environ.get('PYTHONNOUSERSITE') != '1'
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'
            or os.environ.get('TORCH_CUDNN_V8_API_DISABLED','unset') != spec['cudnn_v8_disabled']):
        raise PermissionError('Wrong accepted Oscar allocation/runtime/backend')
    from hlt_classification.jetclass2_delphes.model import installed_environment
    if installed_environment() != spec['environment']:
        raise PermissionError('Registered numerical environment changed')
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or 'L40S' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported()):
        raise PermissionError('One L40S with BF16 required')
    return job
