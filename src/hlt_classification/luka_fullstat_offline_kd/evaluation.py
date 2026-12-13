"""Two locked evaluations on the same jets, with no repeated model inference."""
import time
from pathlib import Path

import numpy as np
import torch

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, load_npz_arrays, write_immutable_json)
from hlt_classification.jetclass2_delphes.runner import _forward
from hlt_classification.literature_context.transform import build_inputs
from hlt_classification.luka_fullsim.particles import FIELDS, _matrix, _ranges, physical
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_fullstat.contracts import identity
from hlt_classification.luka_fullstat_ensemble_test.inference import collate, probe_groups, expected_shards
from hlt_classification.luka_fullstat_fine_tail.kd_banks import validate_probabilities
from . import contracts as c, reporting, registration, submission, worker


def finalists(spec, task):
    models = {}
    previous = None
    if task == 'test':
        published(spec,'direct_test')
        previous = file_ref(Path(spec['root'])/'direct_test/task_receipt.json')
    for name in c.EVALUATIONS[task]:
        if name in c.HISTORICAL:
            item = registration.reference(spec,name)
            for ref in item['refs'].values():
                validate_file_ref(ref)
            models[name] = dict(epoch=item['epoch'], refs=item['refs'], batch_size=item['batch_size'])
            continue
        rec = worker.completed(spec,name)
        refs = rec['outputs']
        report = c.read(validate_file_ref(refs['training_report.json']),'TRAINING_REPORT')
        models[name] = dict(epoch=report['selected_pass'], batch_size=128,
            refs=dict(checkpoint=refs['selected.pt'], predictions=refs['validation_predictions.npz'],
                      report=refs['training_report.json'],
                      receipt=file_ref(Path(spec['root'])/name/'task_receipt.json')))
    return c.artifact('FINALIST', parents=dict(spec=spec['content_hash']),
                      task=task,models=models, protocol=spec['recipe']['test_protocol'][task],
                      reference_report=previous,
                      foundation=spec['parent']['foundation'], raw=spec['parent']['raw_source_binding'])


def execution(spec, lock):
    return c.artifact('EXECUTION', parents=dict(finalist=lock['content_hash']),
        authorization=spec['authorization'], source=spec['source'], environment=spec['environment'],
        runtime=spec['runtime'], command=submission.commands(spec)[lock['task']], root=spec['root'])


def locks(spec, task, *, create=False):
    expected = finalists(spec,task)
    path = Path(spec['root'])/task
    if create:
        write_immutable_json(path/'finalist_lock.json',expected)
        write_immutable_json(path/'execution_lock.json',execution(spec,expected))
    f = c.read(path/'finalist_lock.json','FINALIST')
    x = c.read(path/'execution_lock.json','EXECUTION')
    if f != expected or x != execution(spec,f) or x['authorization'] != c.AUTHORIZE:
        raise PermissionError('Changed finalist or execution lock')
    return f,x


def parents(f,x):
    return dict(finalist=f['content_hash'],execution=x['content_hash'])


def require_access(f,x,proof):
    c.validate(f,'FINALIST')
    c.validate(x,'EXECUTION')
    c.validate(proof,'ACCEPTANCE')
    task = f['task']
    if (task not in c.EVALUATIONS or x['command'][-1] != task
            or x['parents'] != dict(finalist=f['content_hash']) or x['authorization'] != c.AUTHORIZE
            or f['protocol'] != c.recipe()['test_protocol'][task] or set(f['models']) != set(c.EVALUATIONS[task])
            or (f['reference_report'] is None) != (task == 'direct_test')
            or proof['parents'] != parents(f,x) or proof['passed'] is not True
            or proof['validation_rows'] <= 0 or set(proof['errors']) != set(f['models'])
            or any(not 0 <= error <= 4e-5 for error in proof['errors'].values())
            or not 0 < proof['projected_seconds'] <= 46*3600):
        raise PermissionError('Both frozen locks and successful validation replay are required')
    base = Path(x['root'])/task
    if (c.read(base/'finalist_lock.json','FINALIST') != f
            or c.read(base/'execution_lock.json','EXECUTION') != x
            or c.read(base/'acceptance'/(proof['job_id']+'.json'),'ACCEPTANCE') != proof):
        raise PermissionError('On-disk authorization changed')


def decode_entries(path, record, member, entries, convention, *, role, permission=None, offline=True):
    # All permission and entry checks precede uproot.open or tree.arrays.
    if role == 2:
        if permission is None:
            raise PermissionError('Final-test decoder needs both locks and acceptance')
        require_access(*permission)
        offline = 'OFFLINE' in permission[0]['models']
    elif role != 1:
        raise PermissionError('Only validation acceptance or locked final test is supported')
    entries = np.asarray(entries, dtype=np.int64)
    if (not len(entries) or np.any(entries < 0) or np.any(entries >= len(member['roles']))
            or np.any(np.diff(entries) <= 0) or np.any(member['roles'][entries] != role)):
        raise PermissionError('Requested entries differ from the authorized role')
    import uproot
    sides = [('hlt','hlt_part_','hlt_jet_nparticles')]
    if offline:
        sides.append(('offline','part_','jet_nparticles'))
    branches = [count for _,_,count in sides]+[prefix+field for _,prefix,_ in sides for field in FIELDS]
    with uproot.open(path, array_cache=None) as handle:
        tree = handle[record['tree_key']]
        for lo, hi in _ranges(entries.tolist(), 2048):
            arrays = tree.arrays(branches, entry_start=lo, entry_stop=hi, library='ak', how=dict)
            for offset, entry in enumerate(range(lo, hi)):
                values = {}
                for side, prefix, count_key in sides:
                    n = int(arrays[count_key][offset])
                    if n != int(member[count_key][entry]):
                        raise ValueError('Scalar/particle cardinality changed')
                    values[side] = build_inputs(physical(_matrix(arrays, prefix, offset, n), convention, side), capacity=512)
                yield dict(values, identity=np.frombuffer(bytes.fromhex(identity(record, entry)), np.uint8),
                           label=int(member['labels'][entry]), pt=float(member['jet_pt'][entry]))


def predict(models, rows, batches, device):
    out = {}
    with torch.inference_mode():
        for side in ('hlt','offline'):
            # Validation can have a different historic batch for an anchor.
            names = [n for n in models if (n == 'OFFLINE') == (side == 'offline')]
            for size in sorted({batches[n] for n in names}):
                if size not in (128,256):
                    raise ValueError('Unexpected inference batch size')
                for start in range(0,len(rows),size):
                    raw = collate(rows[start:start+size],side)
                    for name in names:
                        if batches[name] != size:
                            continue
                        logits = _forward(models[name],raw,device,bf16=torch.device(device).type=='cuda')
                        out.setdefault(name,[]).append(logits.float().softmax(1).cpu().numpy())
    for name in models:
        out[name] = np.concatenate(out[name])
        validate_probabilities(out[name],len(rows))
    return dict(identities=np.stack([r['identity'] for r in rows]), labels=np.array([r['label'] for r in rows],np.int64),
                offline_pt=np.array([r['pt'] for r in rows],np.float64), **out)


def accept(f,x,foundation,members,paths,models,device,job):
    refs = {n:load_npz_arrays(validate_file_ref(m['refs']['predictions'])) for n,m in f['models'].items()}
    errors = dict.fromkeys(f['models'],0.)
    probes = 0
    t = time.monotonic()
    for indices,files,entries in probe_groups(foundation,members):
        rows = []
        for fi in np.unique(files):
            rows.extend(decode_entries(paths[fi],foundation['files'][fi],members[fi],entries[files==fi],
                        conventions(foundation['content_hash']),role=1,offline='OFFLINE' in models))
        a = predict(models,rows,{n:m['batch_size'] for n,m in f['models'].items()},device)
        for n,ref in refs.items():
            if any(not np.array_equal(a[k],ref[k][indices]) for k in ('identities','labels')):
                raise ValueError('Validation replay membership mismatch')
            target = ref['probabilities'][indices]
            np.testing.assert_allclose(a[n],target,atol=2e-5,rtol=2e-5)
            errors[n] = max(errors[n],float(np.abs(a[n]-target).max()))
        probes += len(indices)
    projected = 3600+2*(time.monotonic()-t)*f['protocol']['rows']/probes
    mem = memory_snapshot(torch)
    if (projected > 46*3600 or mem['peak_rss_bytes'] >= .8*64000*2**20
            or mem['gpu_peak_bytes'] >= .9*torch.cuda.get_device_properties(0).total_memory):
        raise RuntimeError('Validation-only resource acceptance failed')
    return c.artifact('ACCEPTANCE',parents=parents(f,x),job_id=job,passed=True,
                      validation_rows=probes,errors=errors,projected_seconds=projected,memory=mem)


def check_shard(spec,f,x,key,record,member,entries):
    base = Path(spec['root'])/f['task']
    folder = base/'predictions'/key
    receipt = c.read(folder/'receipt.json','SHARD')
    if (receipt['parents'] != parents(f,x) or receipt['key'] != key
            or receipt['payload']['path'] != str(folder/'predictions.npz')):
        raise ValueError('Prediction shard binding changed')
    proof = c.read(validate_file_ref(receipt['acceptance']),'ACCEPTANCE')
    require_access(f,x,proof)
    if Path(receipt['acceptance']['path']) != base/'acceptance'/(proof['job_id']+'.json'):
        raise ValueError('Acceptance location changed')
    submission.accepted(spec,f['task'],proof['job_id'])
    a = load_npz_arrays(validate_file_ref(receipt['payload']))
    ids = np.frombuffer(b''.join(bytes.fromhex(identity(record,int(e))) for e in entries),np.uint8).reshape(-1,32)
    if (np.any(member['roles'][entries] != 2) or set(a) != {'labels','identities','offline_pt',*f['models']}
            or not np.array_equal(a['identities'],ids) or not np.array_equal(a['labels'],member['labels'][entries])
            or not np.array_equal(a['offline_pt'],member['jet_pt'][entries])):
        raise ValueError('Test coverage, order or labels differ')
    for n in f['models']:
        validate_probabilities(a[n],len(entries))
    return a


def evaluate(spec,job,device,task):
    if task not in c.EVALUATIONS or submission.execution(spec,task) != job:
        raise PermissionError('Wrong test allocation')
    base = Path(spec['root'])/task
    foundation,members = registration.check_inputs(spec,training=False)
    f,x = locks(spec,task,create=True)
    paths = [data.authenticate_source(spec['parent']['raw_container'],r) for r in foundation['files']]
    models = {n:worker.native(validate_file_ref(m['refs']['checkpoint']),device) for n,m in f['models'].items()}
    proof = accept(f,x,foundation,members,paths,models,device,job)
    proof_path = base/'acceptance'/(job+'.json')
    write_immutable_json(proof_path,proof)
    require_access(f,x,c.read(proof_path,'ACCEPTANCE'))
    if submission.execution(spec,task) != job:
        raise PermissionError('Test allocation differs')
    shards, refs, total = [], [], 0
    batches = dict.fromkeys(models,f['protocol']['test_batch_size'])
    for key,fi,entries in expected_shards(foundation,members,f['protocol']['shard_rows']):
        folder = base/'predictions'/key
        record,member = foundation['files'][fi],members[fi]
        if not (folder/'receipt.json').exists():
            rows = list(decode_entries(paths[fi],record,member,entries,conventions(foundation['content_hash']),
                                       role=2,permission=(f,x,proof)))
            a = predict(models,rows,batches,device)
            atomic_publish_bytes(folder/'predictions.npz',deterministic_npz_bytes(a))
            write_immutable_json(folder/'receipt.json',c.artifact('SHARD',parents=parents(f,x),
                key=key,acceptance=file_ref(proof_path),payload=file_ref(folder/'predictions.npz')))
        shards.append(check_shard(spec,f,x,key,record,member,entries))
        refs.append(file_ref(folder/'receipt.json'))
        total += len(entries)
        print(f'KD test {key} rows={total:,}',flush=True)
    if total != c.COUNTS['final_test']:
        raise ValueError('Test population incomplete')
    labels = np.concatenate([a['labels'] for a in shards])
    results = {n:reporting.metrics(labels,np.concatenate([a[n] for a in shards]),
                                   f['models'][n]['epoch']) for n in models}
    if task == 'test':
        old = c.read(validate_file_ref(f['reference_report']),'TEST_REPORT')
        results.update(old['results'])
    reporting.compare(results)
    registration.check_inputs(spec,training=False)
    if locks(spec,task) != (f,x) or submission.execution(spec,task) != job:
        raise ValueError('Execution changed')
    for record in foundation['files']:
        data.authenticate_source(spec['parent']['raw_container'],record)
    report = c.artifact('TEST_REPORT',parents=parents(f,x),job_id=job,task=task,shards=refs,rows=total,
                        results=results,protocol=f['protocol'])
    summary = reporting.render(results,'TEST')
    atomic_publish_bytes(base/'results.txt',(summary+'\n').encode())
    write_immutable_json(base/'task_receipt.json',report)
    print(summary,flush=True)
    return report


def published(spec,task):
    f,x = locks(spec,task)
    base = Path(spec['root'])/task
    report = c.read(base/'task_receipt.json','TEST_REPORT')
    submission.accepted(spec,task,report['job_id'])
    if (report['parents'] != parents(f,x) or report['task'] != task
            or set(report['results']) != set(c.MODELS if task=='test' else c.HISTORICAL)
            or report['protocol'] != f['protocol'] or report['rows'] != c.COUNTS['final_test']
            or any(report['results'][n]['epoch'] != f['models'][n]['epoch'] for n in f['models'])):
        raise ValueError('Test result binding differs')
    if task == 'test':
        old = c.read(validate_file_ref(f['reference_report']),'TEST_REPORT')
        if any(report['results'][n] != old['results'][n] for n in c.HISTORICAL):
            raise ValueError('Historical results changed')
    if (base/'results.txt').read_bytes() != (reporting.render(report['results'],'TEST')+'\n').encode():
        raise ValueError('Published summary changed')
    if not report['shards'] or len({r['path'] for r in report['shards']}) != len(report['shards']):
        raise ValueError('Missing or duplicate test shard references')
    for ref in report['shards']:
        shard = c.read(validate_file_ref(ref),'SHARD')
        folder = base/'predictions'/shard['key']
        if (shard['parents'] != parents(f,x) or Path(ref['path']) != folder/'receipt.json'
                or validate_file_ref(shard['payload']) != folder/'predictions.npz'):
            raise ValueError('Published test shard changed')
    return report
