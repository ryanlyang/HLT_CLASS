"""Authenticate the completed wide ladder without modifying any parent artifact."""
import json
import os
from pathlib import Path
import subprocess
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.luka_sixclass_wide_b256_oscar import (
    campaign as original_campaign, contracts as original, recovery as original_recovery,
    inspect as original_inspect)
from . import contracts as c


def parent(path):
    path = Path(path)
    value = load_json(path)
    original_campaign.check(value, live=False)
    if (str(path) != c.PARENT_SPEC or value['root'] != c.PARENT_ROOT
            or value['commit'] != c.PARENT_COMMIT or value['schema_version'] != 5
            or path != Path(value['root'])/'campaign_spec.json'):
        raise ValueError('Wrong completed wide-range reference')
    return value


REPLAY = r'''
import json,sys
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.provenance import capture_source_snapshot
from hlt_classification.luka_sixclass_wide_b256_oscar import campaign,artifacts,contracts,banks,recovery
s=load_json(sys.argv[1]); campaign.check(s)
expected=json.loads(sys.argv[2]); memo={}; result={}; sources=set()
for stage,job in expected.items():
    r=artifacts.completed(s,stage,memo=memo); origin=r['spec']
    if r['receipt']['job_id']!=job:raise ValueError('Wrong selected reference job: '+stage)
    state=campaign.terminal(job)
    if state[1].split()[0]!='COMPLETED' or state[2]!='0:0':raise ValueError('Reference job did not complete')
    if origin['project'] not in sources:
        if capture_source_snapshot(Path(origin['project']),require_clean=True)!=origin['source']:
            raise ValueError('Origin source drift')
        sources.add(origin['project'])
    if origin['population']!=s['population'] or origin['recipe']!=s['recipe']:
        raise ValueError('Reference population/recipe mismatch')
    bank_hash=None
    if stage!='DE000':
        path=validate_file_ref(r['receipt']['files']['bank']); bank=load_json(path)
        contracts.validate(bank,'BANK',banks.parents(origin,stage,r['refs']))
        if bank['stage']!=stage or bank['role']!='train' or bank['rows']!=contracts.COUNTS['train']:
            raise ValueError('Reference bank scope differs')
        for ref in bank['payloads'].values():validate_file_ref(ref,root=Path(path).parent)
        bank_hash=bank['content_hash']
    result[stage]=dict(origin_spec=file_ref(Path(origin['root'])/'campaign_spec.json'),
        result=file_ref(Path(origin['root'])/('train_'+stage)/'result.json'),
        receipt_sha256=r['receipt']['content_hash'],bank_sha256=bank_hash)
print('B128_REUSE='+json.dumps(result,sort_keys=True,allow_nan=False))
'''


def authenticate(path):
    old = parent(path)
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONHOME','PYTHONPATH','LD_PRELOAD')}
    env.update(PYTHONPATH=str(Path(old['project'])/'src'), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', LD_LIBRARY_PATH=str(Path(old['environment_dir'])/'lib'))
    proc = subprocess.run([str(Path(old['environment_dir'])/'bin/python'), '-B', '-s', '-c',
                           REPLAY, str(path), json.dumps(c.JOBS)],
                          cwd=old['project'], env=env, check=True, capture_output=True, text=True)
    lines = [x.removeprefix('B128_REUSE=') for x in proc.stdout.splitlines() if x.startswith('B128_REUSE=')]
    if len(lines) != 1:
        raise ValueError('Reference authentication returned no unique receipt')
    value = c.artifact('REUSE', parents=dict(reference_spec=old['content_hash']),
                       spec=file_ref(path), source=old['source'], models=json.loads(lines[0]))
    check(value)
    return value


def check(value, *, payloads=False):
    old = parent(validate_file_ref(value['spec']))
    c.validate(value, 'REUSE', dict(reference_spec=old['content_hash']))
    if value['source'] != old['source'] or set(value['models']) != set(c.REFERENCES):
        raise ValueError('Frozen reference inventory/source differs')
    for stage, record in value['models'].items():
        origin = original_recovery.origin(old, stage)
        if (record['origin_spec'] != file_ref(Path(origin['root'])/'campaign_spec.json')
                or Path(record['result']['path']) != Path(origin['root'])/('train_'+stage)/'result.json'):
            raise ValueError('Reference origin path differs')
        receipt = load_json(validate_file_ref(record['result'])); original.validate(receipt, 'RESULT')
        if (receipt['content_hash'] != record['receipt_sha256'] or receipt['stage'] != stage
                or receipt['parents']['spec'] != origin['content_hash'] or receipt['job_id'] != c.JOBS[stage]):
            raise ValueError('Frozen reference result/job differs')
        if stage != 'DE000':
            bank = load_json(validate_file_ref(receipt['files']['bank'])); original.validate(bank, 'BANK')
            if bank['content_hash'] != record['bank_sha256']:
                raise ValueError('Frozen reference bank differs')
        elif record['bank_sha256'] is not None:
            raise ValueError('Reference DE000 has no outgoing teacher bank')
    if payloads and authenticate(c.PARENT_SPEC) != value:
        raise ValueError('Reference payload/source authentication changed')
    return old


def result(spec, stage, memo=None):
    """Metadata resolution after full authentication; Bank still checks row joins."""
    if stage not in c.REFERENCES:
        raise PermissionError('Unregistered reference')
    old = check(spec['reuse'])
    r = original_inspect.completed_metadata(old, stage, {} if memo is None else memo)
    if r['receipt']['content_hash'] != spec['reuse']['models'][stage]['receipt_sha256']:
        raise ValueError('Reference changed after registration')
    origin = original_recovery.origin(old, stage)
    return dict(r, spec=origin, folder=Path(r['receipt']['files']['report']['path']).parent,
                refs={k:r['receipt']['files'][k] for k in ('checkpoint','report')})
