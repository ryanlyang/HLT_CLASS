"""Read-only parent evidence and copied scalar setup, never parent model weights."""
from pathlib import Path
import os
import re
from hlt_classification.data.cache_contracts import load_json,validate_content_hash,write_immutable_json,atomic_publish_bytes
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.luka_d20_full_hydra import contracts as parent
from . import contracts as c,normalization

def checked_ref(ref,root):
    root=Path(root).absolute()
    path=Path(ref['path'])
    if not path.is_absolute():path=root/path
    if (not path.is_relative_to(root) or path!=path.resolve(strict=True)
            or any(p.is_symlink() for p in (path,*path.parents))):
        raise PermissionError('Parent evidence escapes exact read-only root')
    return validate_file_ref(dict(ref,path=str(path)))

def parent_evidence(path):
    root=Path(path)
    spec=load_json(root/'campaign_spec.json');parent.validate(spec,'SPEC')
    if (spec['root']!=str(root) or spec['commit']!=c.PARENT_COMMIT or spec['recipe']!=parent.recipe()
            or spec['population']['content_hash']!=c.POPULATION_HASH
            or any(spec['population']['counts'].get(r)!=n for r,n in c.COUNTS.items())
            or spec['maximum']!=316 or spec['transfer_manifest_sha256']!=c.population_parent.TRANSFER_HASH):
        raise ValueError('Wrong full-wide parent campaign')
    q=load_json(root/'qualification.json');parent.validate(q,'QUALIFICATION',dict(spec=spec['content_hash']))
    arm=load_json(checked_ref(q['files']['D20'],root));parent.validate(arm,'QUALIFIED_ARM',dict(spec=spec['content_hash']))
    if (q['passed'] is not True or q['world']!=4 or arm['passed'] is not True
            or q['arms']['D20']!=arm['content_hash'] or arm['measured']['full_support'] is not True):
        raise ValueError('Missing authenticated full-D20 resource measurements')
    norm=load_json(checked_ref(q['target_normalization'],root))
    normalization.validate(norm,spec,expected_hash=q['target_normalization_sha256'])
    starts=load_json(root/'starts/manifest.json');parent.validate(starts,'STARTS',dict(spec=spec['content_hash']))
    if set(starts['seeds'])!={str(s) for s in c.SEEDS} or any(r['untrained'] is not True for r in starts['seeds'].values()):
        raise ValueError('Parent canonical starts differ')
    # Freeze every scalar setup file before copying. No particle cache/model/result is copied.
    files=[]
    for p in sorted((root/'population').rglob('*')):
        if p.is_symlink():raise PermissionError('Symlink in parent scalar setup')
        if p.is_file():files.append(file_ref(p,root=root/'population'))
    if not files or sum(r['bytes'] for r in files)>2**30:raise ValueError('Unexpected scalar setup size')
    return dict(spec=file_ref(root/'campaign_spec.json'),qualification=file_ref(root/'qualification.json'),
        measured=file_ref(checked_ref(q['files']['D20'],root)),starts=file_ref(root/'starts/manifest.json'),
        normalization=dict(file_ref(checked_ref(q['target_normalization'],root)),sha256_content=norm['content_hash']),
        population=spec['population'],maximum=spec['maximum'],environment=spec['environment'],
        components={s:r['components'] for s,r in starts['seeds'].items()},files=files,
        minutes=c.fit_minutes(arm['measured']))

def copy_setup(spec):
    """Own writes only; validate parent bytes immediately before each copy."""
    root=Path(spec['root']);parent_root=Path(spec['parent_spec']['path']).parent
    for ref in spec['setup_files']:
        source=checked_ref(ref,parent_root/'population');target=root/'population'/ref['path']
        if not target.is_relative_to(root/'population'):raise PermissionError('Setup path escaped')
        if target.exists():
            checked_ref(dict(ref,path=str(target)),root);continue
        atomic_publish_bytes(target,source.read_bytes())
        checked_ref(dict(ref,path=str(target)),root)
    record=load_json(checked_ref(spec['normalization_parent'],parent_root))
    normalization.publish(spec,normalization.validate(record,spec,
        expected_hash=spec['normalization_parent']['sha256_content']))
    return c.artifact('SETUP',parents=dict(spec=spec['content_hash']),
        files=spec['setup_files'],normalization=record['content_hash'],parent_read_only=True)

def compare_starts(spec,starts):
    if {s:r['components'] for s,r in starts['seeds'].items()}!=spec['starting_components']:
        raise ValueError('Fresh native/predictor/decoder components differ from matching parent seeds')
    return starts

def anchor_metrics(root,task,readout):
    """Authenticate saved parent metrics without model loading or inference."""
    root=Path(root);path=root/'fits'/task/'result.json'
    if not path.exists():return None
    science=load_json(root/'campaign_spec.json');parent.validate(science,'SPEC')
    result=load_json(path);parent.validate(result,'RESULT')
    if result['task']!=task or result['parents']['spec']!=science['content_hash']:raise ValueError('Parent result binding differs')
    key=readout+'_metrics'
    if key not in result['files']:
        return companion_metric(root,task) if readout=='EMA05' else None
    report=load_json(checked_ref(result['files']['report'],root));parent.validate(report,'TRAINING_REPORT',result['fit_parents'])
    metric_path=checked_ref(result['files'][key],root);metric=load_json(metric_path)
    parent.validate(metric,'METRICS',result['fit_parents'])
    if (metric['task']!=task or metric['readout']!=readout or result['parents']['report']!=report['content_hash']
            or metric['selected']!=report['selected'][readout]
            or metric['measurements']['summary']['rows']!=c.COUNTS['validation']):raise ValueError('Parent metric scope differs')
    return dict(selected=metric['selected'],measurements=metric['measurements'],lineage=file_ref(metric_path))

def companion_metric(root,task):
    """Read an existing complete parent EMA companion, never backfill it."""
    parent.cell(task)
    root=Path(root);logs=list(root.parent.glob('d20_input_recovery_*/release-250332.out'))
    if len(logs)>1:raise ValueError('Ambiguous EMA anchor recovery')
    if not logs:return None
    from hlt_classification.luka_d20_input_recovery import contracts as repair
    folder=logs[0].parent;path=folder/'ema'/task/'result.json'
    if not path.exists():return None
    rs=repair.read(folder/'repair_spec.json');repair.validate(rs,'SPEC')
    science_path=checked_ref(rs['parent_spec'],root)
    if science_path!=root/'campaign_spec.json':raise ValueError('EMA anchor science differs')
    result=repair.read(path);repair.validate(result,'EMA_RESULT')
    raw=load_json(root/'fits'/task/'result.json');parent.validate(raw,'RESULT')
    science=load_json(science_path);parent.validate(science,'SPEC')
    if (result['task']!=task or result['readout']!='EMA05' or raw['task']!=task
            or raw['parents']['spec']!=science['content_hash']
            or result['parents']['repair']!=rs['content_hash'] or result['parents']['science']!=raw['parents']['spec']
            or result['parents']['fit']!=raw['fit_parents'] or result['raw_report']!=raw['parents']['report']):
        raise ValueError('EMA companion anchor binding differs')
    job=result.get('job')
    if not isinstance(job,str) or not re.fullmatch('[1-9][0-9]*',job):raise ValueError('EMA publisher job differs')
    # Companion.finish owns the recovery RESULT but publishes payloads in the
    # original worker's job-local fit folder. Allow only that exact task/job.
    payload_root=root/'fits'/task/'runs'/job/'fit/EMA05'
    source=checked_ref(result['files']['metrics'],payload_root)
    if source!=payload_root/'metrics.json':raise PermissionError('Unexpected EMA metric filename')
    m=repair.read(source);repair.validate(m,'EMA_METRICS')
    if (m['task']!=task or m['readout']!='EMA05' or m['parents']!=result['parents'] or m['selected']!=result['selected']
            or m['measurements']['summary']['rows']!=c.COUNTS['validation']):
        raise ValueError('EMA companion anchor binding differs')
    return dict(selected=m['selected'],measurements=m['measurements'],lineage=file_ref(source))

def anchors(root):
    root=Path(root);values={}
    for seed in c.SEEDS:
        for arm in ('M0HLT','OFFLINE'):
            task=f'{arm}_s{seed}';values[task]={}
            for name in c.READOUTS:
                row=anchor_metrics(root,task,name)
                if row is not None:values[task][name]=row
            if 'RAW' not in values[task]:raise ValueError('Missing completed same-seed RAW anchor: '+task)
    return c.artifact('ANCHORS',parents=dict(science=load_json(root/'campaign_spec.json')['content_hash']),models=values,
        selection='independent_AUC_selected_same_seed_readout',copied_metrics_only=True)
