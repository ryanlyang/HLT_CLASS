"""Fresh recovery registration with immutable parent and selected-prefix bindings."""
from pathlib import Path
import math
import re
import shutil
import subprocess
import sys
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, sha256_file
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.provenance import capture_source_snapshot
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    campaign as original, contracts as old, artifacts as parent_artifacts)
from . import contracts as c, cut

HOME = Path('/oscar/home/rlyang/hlt_classification')
clean_env, runtime, backend = original.clean_env, original.runtime, original.backend
submission_lock, terminal, site = original.submission_lock, original.terminal, original.site


def source(project, commit):
    project = Path(project).resolve(strict=True)
    if Path(__file__).resolve() != project/'src/hlt_classification/luka_sixclass_ema_early_oscar/campaign.py':
        raise ValueError('Recovery imported outside its pinned source')
    snapshot = capture_source_snapshot(project, require_clean=True)
    if snapshot['git_commit'] != commit or not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Recovery source commit differs')
    subprocess.run(['git', '-C', str(project), 'merge-base', '--is-ancestor', commit, 'origin/main'],
                   check=True, capture_output=True)
    donors = load_json(Path(__file__).with_name('donors.json'))
    for name, digest in donors['files'].items():
        if sha256_file(project/name) != digest:
            raise ValueError('Frozen recovery donor differs: '+name)
    required = {p.relative_to(project).as_posix() for p in Path(__file__).parent.iterdir()
                if p.suffix in ('.py', '.json')}
    required |= set(donors['files'])
    required |= {'scripts/luka_sixclass_ema_early_oscar.py',
        'scripts/queue_luka_sixclass_ema_early_oscar.sh', 'scripts/launch_luka_sixclass_ema_early_oscar.sh',
        'sbatch/run_luka_sixclass_ema_early_oscar.sh', 'tests/test_luka_sixclass_ema_early_oscar.py',
        'docs/plans/LUKA_SIXCLASS_EMA_EARLY_OSCAR_PLAN.md',
        'docs/contracts/LUKA_SIXCLASS_EMA_EARLY_OSCAR.md', 'docs/LUKA_SIXCLASS_EMA_EARLY_OSCAR_RUNBOOK.md'}
    tracked = set(subprocess.check_output(['git', '-C', str(project), 'ls-files'], text=True).splitlines())
    if not required <= tracked:
        raise ValueError('Commit all recovery implementation/acceptance files first')
    return snapshot


def parent(spec, *, live=False):
    value = load_json(validate_file_ref(spec['parent_spec']))
    original.check(value, live=False)
    if (value['content_hash'] != spec['parents']['parent'] or value['commit'] != c.REQUIRED_PARENT_COMMIT
            or Path(spec['parent_spec']['path']) != Path(value['root'])/'campaign_spec.json'):
        raise ValueError('Unexpected immutable parent execution')
    if live and capture_source_snapshot(value['project'], require_clean=True) != value['source']:
        raise ValueError('Original source changed')
    return value


def parent_jobs(parent):
    jobs = original.accepted_jobs(parent)
    if len(jobs) != len(old.STAGES) or {j['task'] for j in jobs} != set(old.tasks()):
        raise ValueError('Expected the original six-job parent execution without retries')
    return {j['task']: j['job'] for j in jobs}


def anchor(spec, stage, *, payloads=True):
    if stage not in c.ANCHORS:
        raise PermissionError('Only completed parent anchors may be reused')
    p = parent(spec)
    ref = spec['anchors'][stage]
    expected = Path(p['root'])/('train_'+stage)/'result.json'
    if Path(ref['path']) != expected:
        raise ValueError('Anchor escaped parent stage')
    validate_file_ref(ref)
    if payloads:
        result = parent_artifacts.completed(p, stage)
        from hlt_classification.luka_sixclass_ema_ladder_oscar import banks
        manifest_path = validate_file_ref(result['receipt']['files']['bank'])
        manifest = load_json(manifest_path)
        old.validate(manifest, 'BANK', banks.parents(p, stage, result['refs']))
        if manifest['teacher_readout'] != 'ema' or manifest['selection'] != banks.selected_teacher(p, stage, result['refs']):
            raise ValueError('Parent anchor teacher selection differs')
        for ref in manifest['payloads'].values():
            validate_file_ref(ref, root=Path(manifest_path).parent)
        return result
    from hlt_classification.luka_sixclass_ema_ladder_oscar import inspect
    return inspect.completed_metadata(p, stage, {})


def committed_bytes(root):
    """Credit only committed recovery payloads; abandoned attempts consume free quota."""
    root = Path(root).resolve(); paths = set()
    def add(ref, relative=None):
        path = (Path(relative)/ref['path'] if relative else Path(ref['path'])).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != ref['bytes']:
            raise ValueError('Committed quota payload path/size differs')
        paths.add(path); return path
    for marker in root.glob('train_*/checks/*.json'):
        row = load_json(marker); c.validate(row, 'CHECK_COMMIT'); add(row['state'])
    for marker in root.glob('train_*/result.json'):
        row = load_json(marker); c.validate(row, 'RESULT')
        for ref in row['files'].values(): add(ref)
        if 'bank' in row['files']:
            path = add(row['files']['bank']); bank = load_json(path); c.validate(bank, 'BANK')
            for ref in bank['payloads'].values(): add(ref, path.parent)
    return sum(p.stat().st_size for p in paths)


def storage(root, available_gib):
    if type(available_gib) is not int or available_gib < 0:
        raise ValueError('Declare free HOME quota in whole GiB')
    root = Path(root)
    own = committed_bytes(root)
    need = max(0, c.RESULT_GIB*2**30-own)
    point = root
    while not point.exists():
        point = point.parent
    if min(shutil.disk_usage(point).free, available_gib*2**30) < need:
        raise OSError(f'Need at least {math.ceil(need/2**30)} GiB currently free HOME')
    return dict(reservation_gib=c.RESULT_GIB, declared_available_gib=available_gib)


def create(parent_path, root, project, commit, *, concat_job, available_gib):
    root, project, parent_path = map(lambda p: Path(p).resolve(), (root, project, parent_path))
    if root.exists() or root.is_symlink():
        raise FileExistsError('Use a fresh recovery root; resume existing registration explicitly')
    p = load_json(parent_path); original.check(p, live=False)
    if p['commit'] != c.REQUIRED_PARENT_COMMIT or parent_path != Path(p['root'])/'campaign_spec.json':
        raise ValueError('Wrong EMA parent campaign')
    if (not root.is_relative_to(HOME/'checkpoints') or not project.is_relative_to(HOME/'source')
            or root.is_relative_to(Path(p['root'])) or Path(p['root']).is_relative_to(root)
            or root.is_relative_to(project) or project.is_relative_to(root)):
        raise ValueError('Use separate Oscar recovery source/results roots')
    src = source(project, commit)
    if capture_source_snapshot(p['project'], require_clean=True) != p['source']:
        raise ValueError('Parent source differs')
    if (Path(sys.prefix).resolve() != Path(p['environment_dir']).resolve()
            or runtime() != p['environment'] or backend() != p['backend']):
        raise ValueError('Use the exact parent runtime/backend')
    # Import health and transfer/population authentication occur before any stop.
    from weaver.nn.model.ParticleTransformer import ParticleTransformer  # Runtime import-health check.
    from hlt_classification.luka_sixclass_ema_ladder_oscar import population
    if original.lineage.verify(p['dataset'], project, old.PARENT_HASH) != p['foundation_producer']:
        raise ValueError('Foundation producer differs')
    loaded = population.load(p['dataset'], p['population_root'])
    if loaded[0] != p['population']:
        raise ValueError('Parent population differs')
    del loaded
    jobs = parent_jobs(p)
    if jobs['train_CONCAT'] != str(concat_job):
        raise ValueError('Requested CONCAT job differs from parent binding')
    anchors = {}
    for stage in c.ANCHORS:
        result = parent_artifacts.completed(p, stage)
        status = terminal(jobs['train_'+stage])
        if status[1] != 'COMPLETED' or status[2] != '0:0' or result['receipt']['job_id'] != jobs['train_'+stage]:
            raise ValueError('Parent anchor must be completed successfully')
        anchors[stage] = file_ref(Path(p['root'])/('train_'+stage)/'result.json')
    frozen = cut.capture(p, str(concat_job))
    quota = storage(root, available_gib)
    fields = {k: p[k] for k in ('dataset', 'environment_dir', 'environment', 'backend',
        'foundation_producer', 'population', 'population_root', 'counts', 'cpus', 'memory_mb',
        'preparation_workers', 'candidate_workers', 'gpu', 'execution_site', 'transfer_manifest_sha256')}
    spec = c.artifact('SPEC', parents=dict(parent=p['content_hash']), root=str(root), project=str(project),
        commit=commit, source=src, parent_spec=file_ref(parent_path), parent_jobs=jobs, anchors=anchors,
        cut=frozen, policy=c.policy(), recipe=old.recipe(), tasks=c.tasks(), minutes=c.minutes(),
        storage=quota, **fields)
    check(spec, live=False)
    root.mkdir(parents=True, exist_ok=False)
    write_immutable_json(root/'campaign_spec.json', spec)
    return spec


def check(spec, *, live=True):
    c.validate(spec, 'SPEC')
    p = parent(spec, live=live)
    same = ('dataset', 'environment_dir', 'environment', 'backend', 'foundation_producer',
        'population', 'population_root', 'counts', 'cpus', 'memory_mb', 'preparation_workers',
        'candidate_workers', 'gpu', 'execution_site', 'transfer_manifest_sha256')
    if (any(spec[k] != p[k] for k in same) or spec['policy'] != c.policy()
            or spec['recipe'] != old.recipe() or spec['tasks'] != c.tasks()
            or spec['minutes'] != c.minutes() or spec['parent_jobs'] != parent_jobs(p)
            or set(spec['anchors']) != set(c.ANCHORS)
            or spec['cut']['job_id'] != spec['parent_jobs']['train_CONCAT']
            or spec['storage']['reservation_gib'] != c.RESULT_GIB):
        raise ValueError('Recovery science/resources/parent jobs differ')
    cut.validate(spec['cut'], p, payloads=False)
    for stage in c.ANCHORS:
        expected = Path(p['root'])/('train_'+stage)/'result.json'
        if Path(spec['anchors'][stage]['path']) != expected:
            raise ValueError('Unexpected recovery anchor')
        validate_file_ref(spec['anchors'][stage])
    if live:
        root, project = Path(spec['root']).resolve(), Path(spec['project']).resolve()
        if (not root.is_relative_to(HOME/'checkpoints')
                or not project.is_relative_to(HOME/'source')
                or root.is_relative_to(Path(p['root'])) or Path(p['root']).is_relative_to(root)
                or root.is_relative_to(project) or project.is_relative_to(root)
                or source(spec['project'], spec['commit']) != spec['source']
                or Path(sys.prefix).resolve() != Path(spec['environment_dir']).resolve()
                or runtime() != spec['environment'] or backend() != spec['backend']):
            raise ValueError('Recovery execution source/runtime differs')


def commands(spec, tasks, known_jobs=None):
    known_jobs = dict(known_jobs or {})
    rows = []; root = Path(spec['root'])
    script = str(Path(spec['project'])/'sbatch/run_luka_sixclass_ema_early_oscar.sh')
    for task in tasks:
        args = ['sbatch', '--parsable', '--partition=gpu', '--account=default', '--qos=norm-gpu',
            '--nodes=1', '--ntasks=1', '--cpus-per-task=6', '--mem=192000M', '--gres=gpu:l40s:1',
            '--time='+str(spec['minutes'][task]), '--job-name=luka6ef_'+task,
            f'--output={root}/{task}-%j.out', '--chdir='+spec['project'], '--export=NONE',
            '--kill-on-invalid-dep=yes', '--comment='+spec['content_hash']+':'+task]
        deps = [t for t in c.tasks()[task] if t in tasks or t in known_jobs]
        if deps:
            args += ['--dependency=afterok:'+':'.join(known_jobs.get(t, '{'+t+'}') for t in deps)]
        args += [script, spec['project'], str(root/'campaign_spec.json'), task]
        rows.append(dict(task=task, dependencies=deps, command=args))
    return rows
