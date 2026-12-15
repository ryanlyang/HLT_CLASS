#!/usr/bin/env python3
"""Retire only the 32 operator-approved B5 diagnostic states; no Torch or jet reads."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

BASE = Path('/cs/home/rlyang/hlt_u100_pairs')
ROOT_NAME = 'd20_replay600k_c4889444_r1'
ORIGINAL_COMMIT = 'c488944490fbd169e2d8b000745553e9655f0e8a'
OPERATION = 'd20_replay_b5_diagnostic_states_v1'
AUTH = 'RETIRE_EXACT_32_B5_DIAGNOSTIC_STATES_V1'
PREFIX = 'LUKA_D20_B5_DIAGNOSTIC_RETIREMENT'
OLD = 'LUKA_D20_600K_REPLAY_HYDRA'
READOUTS = ('RAW', 'RAW_BN', 'EMA05', 'EMA10')
EPOCHS = (3, 7, 9, 20)
JOBS = dict(B5_OFF_s10_r1='297960', B5_OFF_s10_r2='297968',
            B5_OFF_s11_r1='297973', B5_OFF_s11_r2='297981',
            B5_ON_s10_r1='297958', B5_ON_s10_r2='297967',
            B5_ON_s11_r1='297972', B5_ON_s11_r2='297980')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def artifact(kind, **fields):
    value = dict(contract=PREFIX+'_'+kind+'/v1', schema_version=1,
                 final_test_accessed=False, **fields)
    return dict(value, content_hash=digest(value))


def regular(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    require(path.is_relative_to(root) and path == path.resolve(), 'Redirected or escaped path: '+str(path))
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'Symlink path: '+str(path))
    require(stat.S_ISREG(path.lstat().st_mode), 'Not a regular file: '+str(path))
    return path


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024**2), b''):
            value.update(block)
    return value.hexdigest()


def reference(path, root):
    path = regular(path, root)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def checked(ref, root):
    require(reference(ref['path'], root) == ref, 'File differs from recorded hash: '+str(ref['path']))


def read(path, root, contract):
    value = json.loads(regular(path, root).read_text(encoding='utf-8'))
    require(value.get('contract') == contract and value.get('schema_version') == 1,
            'Unexpected contract: '+str(path))
    require(value.get('content_hash') == digest({k:v for k,v in value.items() if k != 'content_hash'}),
            'Metadata content hash differs: '+str(path))
    return value


def publish(path, value):
    """Exclusive, durable publication; never replace any existing evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(path.parent == path.parent.resolve(), 'Redirected journal directory')
    if path.exists():
        require(json.loads(regular(path, path.parent).read_text()) == value, 'Existing journal differs')
        return
    payload=(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.publish_', delete=False) as handle:
            temporary=Path(handle.name);handle.write(payload);handle.flush();os.fsync(handle.fileno())
        try: os.link(temporary, path)
        except FileExistsError:
            require(json.loads(regular(path, path.parent).read_text()) == value, 'Concurrent journal differs')
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


@contextmanager
def lock(folder):
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    require(folder == folder.resolve(), 'Redirected retirement namespace')
    if (folder/'lock').exists(): regular(folder/'lock',folder)
    require(not (folder/'lock').is_symlink(), 'Redirected retirement lock')
    with (folder/'lock').open('a+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def queue_guard(root, runner=subprocess.run):
    result = runner(['squeue', '-h', '-u', 'rlyang', '-o', '%i|%Z|%o'],
                    check=True, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        require(len(line.split('|', 2)) == 3, 'Unexpected scheduler response')
        require(ROOT_NAME not in line and 'code_d20_replay600k_c4889444' not in line,
                'A queued/running job references the old replay: '+line.split('|')[0])
    return dict(queue_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
                check='fresh_squeue_workdir_and_command', arbitrary_external_input_dependency_proof=False)


def plan(base):
    base = Path(base).absolute(); root = base/'runs'/ROOT_NAME
    require(base == base.resolve() and root == root.resolve(), 'Redirected owned root')
    spec_path = root/'campaign_spec.json'; spec = read(spec_path, root, OLD+'_SPEC/v1')
    require(spec.get('root') == str(root) and spec.get('commit') == ORIGINAL_COMMIT, 'Wrong original replay')
    rows=[]; retained=[]
    for task, job in sorted(JOBS.items()):
        fit = root/'fits'/task; result_path = fit/'result.json'
        result = read(result_path, fit, OLD+'_RESULT/v1')
        require(result.get('task') == task and str(result.get('job_id')) == job
                and result['parents'].get('spec') == spec['content_hash'], 'Missing completed fit: '+task)
        expected = {'report', 'initialization'} | {r+'_'+k for r in READOUTS for k in ('checkpoint','predictions','metrics')}
        require(set(result['files']) == expected, 'Incomplete selected outputs: '+task)
        for ref in result['files'].values():
            checked(ref, fit); retained.append(ref)
        print('Verified retained selected outputs: '+task, flush=True)
        report = read(result['files']['report']['path'], fit, OLD+'_TRAINING_REPORT/v1')
        require(report.get('task') == task and report.get('epochs') == 20
                and report.get('native_reload') is True and set(report['selected']) == set(READOUTS),
                'Incomplete published readouts: '+task)
        retained.append(reference(result_path, fit))
        for epoch in EPOCHS:
            epoch_path = fit/'epochs'/f'{epoch:02d}.json'
            commit = read(epoch_path, fit, OLD+'_EPOCH/v1')
            target = fit/'runs'/job/'fit'/f'state_{epoch:02d}.pt'
            require(commit.get('task') == task and commit.get('epoch') == epoch
                    and str(commit.get('job_id')) == job and commit['parents'] == result['fit_parents']
                    and commit['state']['path'] == str(target), 'Unexpected epoch target')
            require(target not in {Path(r['path']) for r in result['files'].values()}, 'Target is a published selected output')
            rows.append(dict(task=task, epoch=epoch, job=job, state=commit['state'],
                             epoch_metadata=reference(epoch_path, fit)))
    require(len(rows) == 32 and len({r['state']['path'] for r in rows}) == 32, 'Expected exact 32-file allowlist')
    return artifact('PLAN', root=str(root), spec=reference(spec_path, root), targets=rows,
                    retained=retained, helper_sha256=sha(__file__), authorization=AUTH,
                    lost_capability='full_optimizer_decoder_RNG_replay_at_retired_diagnostic_epochs',
                    recursive_deletion=False, selected_outputs_retained=True)


def execute(base, *, apply=False, authorization=None, guard=queue_guard, after_unlink=None, locker=lock):
    require(not apply or authorization == AUTH, 'Explicit 32-snapshot authorization required')
    base = Path(base).absolute(); root = base/'runs'/ROOT_NAME
    folder = base/'retired_campaigns'/OPERATION
    value = plan(base); guard(root)
    if not apply:
        for row in value['targets']: checked(row['state'], root)
        return dict(preview=True, files=32, bytes=sum(r['state']['bytes'] for r in value['targets']))
    with locker(folder):
        publish(folder/'plan.json', value)
        result = artifact('COMPLETE', plan=value['content_hash'], files=32,
                          file_bytes=sum(r['state']['bytes'] for r in value['targets']),
                          selected_outputs_verified=True, dataset_or_population_modified=False)
        if (folder/'complete.json').exists():
            require(read(folder/'complete.json', folder, PREFIX+'_COMPLETE/v1') == result,
                    'Completion record differs')
        # Check every remaining target before any deletion, including on resume.
        for index, row in enumerate(value['targets']):
            target = Path(row['state']['path']); intent = folder/f'{index:02d}.intent.json'
            expected = artifact('INTENT', plan=value['content_hash'], index=index, target=row)
            if intent.exists(): require(read(intent, folder, PREFIX+'_INTENT/v1') == expected, 'Retirement intent differs')
            done=folder/f'{index:02d}.done.json'
            if done.exists():
                require(read(done, folder, PREFIX+'_DELETED/v1') == artifact('DELETED', plan=value['content_hash'], index=index, target=row),
                        'Deletion record differs')
            if target.exists():
                require(not (folder/f'{index:02d}.done.json').exists(), 'Retired file reappeared')
                checked(row['state'], root)
                require(target.stat().st_nlink == 1, 'Snapshot hard-link count changed')
            else: require(intent.exists(), 'Missing snapshot without prior deletion intent')
            print(f'Checked approved snapshot {index+1}/32', flush=True)
        for index, row in enumerate(value['targets']):
            target = Path(row['state']['path'])
            guard(root)  # Never require an empty queue; refuse only old-replay jobs.
            publish(folder/f'{index:02d}.intent.json', artifact('INTENT', plan=value['content_hash'], index=index, target=row))
            if target.exists():
                checked(row['state'], root)
                require(target.stat().st_nlink == 1, 'Snapshot hard-link count changed')
                target.unlink()  # Exact regular file only; no recursive filesystem operation.
                if after_unlink: after_unlink(index)
            publish(folder/f'{index:02d}.done.json', artifact('DELETED', plan=value['content_hash'], index=index, target=row))
            print(f'Retirement recorded {index+1}/32', flush=True)
        for ref in value['retained']: checked(ref, root)
        require(all(not Path(r['state']['path']).exists() for r in value['targets']), 'Some targets remain')
        publish(folder/'complete.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true'); parser.add_argument('--authorization')
    args = parser.parse_args()
    result = execute(BASE, apply=args.apply, authorization=args.authorization)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__': main()
