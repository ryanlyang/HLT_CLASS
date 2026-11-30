"""Reuse original teacher artifacts and bind the completed full-draw B128 control."""
import json
import os
from pathlib import Path
import subprocess
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.luka_sixclass_b128_oscar import (
    campaign as reference_campaign, inspect as reference_inspect, reuse as teacher_reuse)
from . import contracts as c


def discover_reference():
    matches = list(Path(c.REFERENCE_SEARCH_ROOT).glob(
        f'luka_sixclass_b128_oscar_*/train_DE000-{c.REFERENCE_JOB}.out'))
    if len(matches) != 1:
        raise ValueError('Expected one B128 campaign bound to job '+c.REFERENCE_JOB+'; pass --reference-spec explicitly')
    return matches[0].parent/'campaign_spec.json'


def reference(path):
    path = Path(path)
    spec = load_json(path)
    reference_campaign.check(spec, live=False)
    if path != Path(spec['root'])/'campaign_spec.json' or spec['commit'] != c.REFERENCE_COMMIT:
        raise ValueError('Wrong full-draw B128 reference spec/source')
    result = reference_inspect.new_metadata(spec)
    if result is None or result['receipt']['job_id'] != c.REFERENCE_JOB:
        raise ValueError('Expected the completed B128 reference job')
    return spec, result


REPLAY = r'''
import json,sys
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_b128_oscar import campaign,artifacts
s=load_json(sys.argv[1]);campaign.check(s)
r=artifacts.completed(s,'DE000')
if r['receipt']['job_id']!=sys.argv[2]:raise ValueError('B128 reference job differs')
state=campaign.terminal(sys.argv[2])
if state[1].split()[0]!='COMPLETED' or state[2]!='0:0':raise ValueError('B128 reference not completed')
print('HALFDRAW_REFERENCE='+json.dumps(dict(spec=file_ref(sys.argv[1]),
    result=file_ref(Path(s['root'])/'train_DE000/result.json'),
    receipt_sha256=r['receipt']['content_hash'],report_sha256=r['report']['content_hash']),sort_keys=True))
'''


def authenticate(path=c.PARENT_SPEC, *, reference_spec=None):
    reference_spec = discover_reference() if reference_spec is None else Path(reference_spec)
    ref, _ = reference(reference_spec)
    wide = teacher_reuse.authenticate(path)
    if wide != ref['reuse']:
        raise ValueError('B128 control uses different frozen teachers')
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONHOME','PYTHONPATH','LD_PRELOAD')}
    env.update(PYTHONPATH=str(Path(ref['project'])/'src'), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', LD_LIBRARY_PATH=str(Path(ref['environment_dir'])/'lib'))
    proc = subprocess.run([str(Path(ref['environment_dir'])/'bin/python'), '-B', '-s', '-c',
        REPLAY, str(reference_spec), c.REFERENCE_JOB], cwd=ref['project'], env=env,
        check=True, capture_output=True, text=True)
    lines = [x.removeprefix('HALFDRAW_REFERENCE=') for x in proc.stdout.splitlines() if x.startswith('HALFDRAW_REFERENCE=')]
    if len(lines) != 1:
        raise ValueError('No unique B128 reference authentication receipt')
    value = c.artifact('REUSE', parents=dict(teacher_reuse=wide['content_hash'], reference_spec=ref['content_hash']),
        wide=wide, reference=json.loads(lines[0]), models=wide['models'])
    check(value)
    return value


def check(value, *, payloads=False):
    old = teacher_reuse.check(value['wide'])
    path = validate_file_ref(value['reference']['spec'])
    ref, result = reference(path)
    c.validate(value, 'REUSE', dict(teacher_reuse=value['wide']['content_hash'], reference_spec=ref['content_hash']))
    if value['models'] != value['wide']['models'] or ref['reuse'] != value['wide']:
        raise ValueError('Frozen teacher/reference binding differs')
    for key in ('population','dataset','population_root','environment_dir','environment','foundation_producer','backend'):
        if ref[key] != old[key]:
            raise ValueError('Full-draw control binding differs: '+key)
    record = value['reference']
    if (record['result'] != file_ref(Path(ref['root'])/'train_DE000/result.json')
            or record['receipt_sha256'] != result['receipt']['content_hash']
            or record['report_sha256'] != result['report']['content_hash']):
        raise ValueError('B128 control result/report differs')
    if payloads and authenticate(value['wide']['spec']['path'], reference_spec=path) != value:
        raise ValueError('Frozen payload/source authentication changed')
    return old


def result(spec, stage, memo=None):
    check(spec['reuse'])
    return teacher_reuse.result(dict(reuse=spec['reuse']['wide']), stage, memo)


def full_draw_result(spec):
    check(spec['reuse'])
    return reference(validate_file_ref(spec['reuse']['reference']['spec']))[1]
