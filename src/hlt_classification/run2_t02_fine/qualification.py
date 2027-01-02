"""Certified reuse of real e3a0d70f GPU qualification for unchanged math."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

from ..data.cache_contracts import load_json,validate_content_hash
from ..run2_campaign import dense_execution
from ..run2_t02_refinement import contracts as prior, oscar as prior_site
from ..operations import run2_t02_fine_pivot as pivot
from . import contracts as c

COMMIT=pivot.COMMIT
PRIOR_ROOT=pivot.ROOT


def original(root):
    root=Path(root);s=prior.read(root/'campaign_spec.json','SPEC')
    if root!=PRIOR_ROOT or s['root']!=str(root) or s['source']['commit']!=COMMIT or s['mode']!='full':
        raise ValueError('Unexpected retained high-weight campaign')
    return s


def strip_contract(record):return {k:v for k,v in record.items() if k not in ('contract','schema_version','content_hash')}


def helper_hashes():
    path=Path(pivot.__file__)
    prefix="import sys\nsys.path.insert(0, '/oscar/home/rlyang/hlt_classification/source/HLT_Classification_run2_t02_high_weights_e3a0d70f/src')\n"
    staged=hashlib.sha256((prefix+path.read_text(encoding='utf-8-sig')).encode()).hexdigest()
    return {c.sha256_file(path),staged}


def compatibility(old_source,new_project):
    pinned=dense_execution._checkout(old_source);new_project=Path(new_project);checks={}
    for name,digest in old_source['refinement_files'].items():
        if name.endswith(('.py','.sh')):
            if c.sha256_file(new_project/name)!=digest:raise ValueError('Prior high-weight code changed: '+name)
            checks[name]=digest
    for name in ('training.py','inputs.py'):
        donor='src/hlt_classification/run2_t02_refinement/'+name
        new='src/hlt_classification/run2_t02_fine/'+name
        if c.sha256_file(pinned/donor)!=c.sha256_file(new_project/new):raise ValueError('Fine numerical code differs: '+name)
        checks[new]=c.sha256_file(new_project/new)
    def normalized(path):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        tree.body=[n for n in tree.body if not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name)
            and t.id in ('PREFIX','VERSION','WEIGHTS') for t in n.targets))]
        return ast.dump(tree)
    oldpath=pinned/'src/hlt_classification/run2_t02_refinement/contracts.py'
    newpath=new_project/'src/hlt_classification/run2_t02_fine/contracts.py'
    if normalized(oldpath)!=normalized(newpath):raise ValueError('Fine numerical contract code differs')
    if c.recipe('full')!=prior.recipe('full') or not all(0<w<=max(prior.WEIGHTS) for w in c.WEIGHTS):
        raise ValueError('Fine recipe/weight outside qualified envelope')
    p=c.policy();p['weights']=list(prior.WEIGHTS)
    if p!=prior.policy():raise ValueError('Fine policy changes more than weights')
    return dict(pinned=old_source,files=checks,numerical_contract_ast=c.canonical_sha256(normalized(newpath)),
        qualified_maximum=200,new_weights=list(c.WEIGHTS))


def amendment(old):
    ledger=prior.read(Path(old['root'])/'submit_1/ledger.json','LEDGER',dict(spec=old['content_hash']))
    if ledger['jobs']!=pivot.JOBS:raise ValueError('Retained ledger IDs differ')
    folder=Path(old['root'])/'control/fine_weight_pivot_v1'
    done=load_json(folder/'complete.json');validate_content_hash(done,expected_contract=pivot.PREFIX+'COMPLETE/v1')
    plan=load_json(folder/'plan.json');validate_content_hash(plan,expected_contract=pivot.PREFIX+'PLAN/v1')
    parents=dict(spec=old['content_hash'],ledger=ledger['content_hash'])
    if (done['parents']!=parents or plan['parents']!=parents or done['plan']!=plan['content_hash']
            or done['jobs']!=pivot.JOBS or done['cancel_requested']!=['W125','W200']
            or done['retained']!=['W100','W150'] or done['old_report_held'] is not True
            or plan['cancel']!=['W125','W200'] or plan['keep']!=['W100','W150']
            or plan['helper_sha256'] not in helper_hashes()):
        raise ValueError('Queue amendment scope differs')
    expected=[['scontrol','hold','11694031'],['scontrol','hold','11694029'],
        ['scontrol','update','JobId=11694029','Dependency=afterok:11694027'],
        ['scontrol','update','JobId=11694031','Dependency=afterok:11694029'],
        ['scancel','11694028'],['scancel','11694030'],['scontrol','release','11694029']]
    for i,args in enumerate(expected,1):
        for kind in ('request','complete'):
            a=load_json(folder/f'action_{i:02d}.{kind}.json')
            validate_content_hash(a,expected_contract=pivot.PREFIX+'ACTION_'+('REQUEST' if kind=='request' else 'COMPLETE')+'/v1')
            if a['parents']!={'plan':plan['content_hash']} or a['command']!=args:raise ValueError('Queue action journal differs')
    return dict(spec=old['content_hash'],ledger=ledger['content_hash'],amendment=done['content_hash'])


def replay(old):
    code=("import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]+'/src');"
          "from hlt_classification.run2_t02_refinement import contracts as c,oscar;"
          "s=c.read(Path(sys.argv[2])/'campaign_spec.json','SPEC');oscar.validate(s);"
          "print(json.dumps(s['qualification']))")
    result=subprocess.run([str(prior_site.oldsite.site.RUNTIME/'bin/python'),'-I','-u','-B','-c',code,
        old['source']['project'],old['root']],capture_output=True,text=True)
    if result.returncode:raise RuntimeError('Pinned GPU qualification replay failed:\n'+result.stderr[-6000:])
    if json.loads(result.stdout.splitlines()[-1])!=old['qualification']:raise ValueError('Replayed qualification changed')


def proof(root,source,environment,reuse,maps,*,full_check=True):
    old=original(root);compat=compatibility(old['source'],source['project']);amended=amendment(old)
    if (environment!=old['environment'] or strip_contract(reuse)!=strip_contract(old['reuse'])
            or maps['roles']!=old['role_maps']['roles']):raise ValueError('Runtime/banks/role maps differ from qualified full run')
    if full_check:replay(old)
    q=old['qualification'];hours=max(q['fit_hours'].values())
    if not 26<=hours<=48:raise ValueError('Prior whole-fit allocation outside qualified range')
    return c.record('QUALIFICATION',dict(prior=old['content_hash'],gpu_qualification=q['content_hash'],amendment=amended['amendment']),
        original_root=str(root),compatibility=compat,retained=amended,reuse=reuse['content_hash'],roles=maps['content_hash'],
        fit_hours={task:hours for task in c.FITS},projected_gpu_bytes=q['projected_gpu_bytes'],
        projected_host_bytes=q['projected_host_bytes'],real_gpu_evidence_reused=True,new_gpu_run_claimed=False,
        quality_gate=False,final_test_accessed=False)
