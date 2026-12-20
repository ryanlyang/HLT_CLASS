"""Narrow qualification amendment for the closed bb97dc556a56 Hydra run.

Read the previous root strictly as evidence. Neither its locks nor its weights
can initialize a science fit. Only the current release can issue a new approval.
"""
from pathlib import Path
import re
import subprocess

from . import (campaign as cp, contracts as c, placement, registry, resources as r,
               scheduler as s, site, stage, workflow)

CONTRACT = c.PREFIX+'PAIRED_RECOVERY/v1'
COMMIT = 'bb97dc556a5637290e6986b6a66ea8f2f1b522ba'
ROOT = Path(stage.HOME)/'campaigns/tech_0a8b1b0a5fb6_r1'
PROJECT = Path(stage.HOME).parent/'code_run3_hydra_bb97dc556a56'
JOBS = {'accept':'368670','R00':'366703','C03':'366719','profile-CONCAT':'366960'}
# No changes to training mathematics, data, environment, job wrappers, restart,
# teacher export, model implementations or performance measurement are allowed.
AMENDMENTS = {'src/hlt_classification/run3_hydra/'+name+'.py' for name in (
    'artifacts','campaign','cli','paired','placement','recovery','resources',
    'scheduler','segments','site','workflow')}
AMENDMENTS.add('src/hlt_classification/run2_campaign/whole_recovery.py')


def changed_files(previous,current):
    before,after = previous['files'],current['files']
    changed = sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    c.require(before.keys()<=after.keys() and set(changed)<=AMENDMENTS,
              'Archive is ineligible. Unexpected source changes '+str(sorted(set(changed)-AMENDMENTS)))
    return changed


def inspect(sources,environment,limits):
    """Reconstruct the exact old commands, approvals and scheduler closure."""
    previous = site.snapshot(PROJECT,COMMIT)
    changes = changed_files(previous,sources)
    old = cp.validate(c.plain(ROOT),previous,environment)
    c.require(old['scope']==cp.TECH and old['data']['root']==str(ROOT)
              and 'recovery' not in old['data']['resources'] and not (ROOT/'accepted.json').exists(),
              'Expected the original unaccepted qualification')
    prior = old['data']['limits']
    c.require(all(prior[k]==limits[k] for k in ('cpu_partition','host_mib','site_minutes'))
              and prior['writers']>=limits['writers'],'Changed Hydra site limits')
    original = c.parse(ROOT/'evidence.json')
    burst = c.parse(original['read_burst']['file'])
    parity = c.parse(original['installed_weaver']['file'])
    c.require(burst['commit']==parity['commit']==COMMIT and burst['job']=='366642'
              and burst['cross_host_lock_and_link'] is True and burst['overlap_seconds']>0
              and burst['concurrent']==6 and burst['manifest']==c.sha256_file(Path(stage.DEST)/'manifest.json')
              and parity['passed'] is True and c.encode(parity['runtime'])==c.encode(environment),
              'Original site or parity evidence changed')
    s.approved(old)
    rows = s.state(old)
    c.require(all(rows[k].get('job')==v for k,v in JOBS.items())
              and rows['accept']['state']=='failed' and rows['accept']['slurm']=='FAILED'
              and rows['release']['state']=='done','Wrong historical attempts or unfinished release')
    log = s.path_for(old,rows,'accept')/'slurm-368670.out'
    message = c.plain(log).read_text(errors='replace')
    c.require("('R00','C03')" in message and 'ValueError: Replica or continuation differs' in message,
              'Unexpected archived failure')
    keys = cp.tasks(cp.TECH)['accept']
    records = workflow.outputs(old,rows,keys)
    workflow.check_hardware(records)
    samples = workflow.measurements(old,rows,records,limits)
    projection = r.admit(samples,limits,limits['writers'],split_concat=True)
    receipts = {k:c.parse(s.path_for(old,rows,k)/'result.json')['content_hash'] for k in keys}
    c.require(len(receipts)==110 and all(rows[k]['attempt']==1 for k in keys),
              'Incomplete or retried archived qualification')
    print('Verified 60 miniature receipts and 48 profiles. CONCAT budgets',
          projection['fits']['CONCAT']['segments'],flush=True)
    archive = dict(contract=CONTRACT,root=str(ROOT),commit=COMMIT,spec=old['content_hash'],
                   results=receipts,failure=c.ref(log),amendments=changes,projection=projection)
    return old,rows,records,archive


def preflight():
    from ..models.particle_transformer import validate_weaver_fp32_parity
    from ..models.scouting_particle_transformer import (validate_scouting_weaver_fp32_parity,
                                                       validate_native_offline_weaver_fp32_parity)
    checks = [fn() for fn in (validate_weaver_fp32_parity,validate_scouting_weaver_fp32_parity,
                              validate_native_offline_weaver_fp32_parity)]
    c.require(all(x['passed'] is True for x in checks),'Installed Weaver parity failed')
    capacity = subprocess.check_output(['sinfo','-N','-h','-p','gpus','-o','%N|%G'],text=True,timeout=45)
    placement.verify_inventory(capacity)
    requests = []
    for command in placement.probe_commands():
        result = subprocess.run(command,capture_output=True,text=True,timeout=90,check=True)
        requests.append(dict(command=command,code=result.returncode))
    return dict(inventory=capacity,requests=requests,parity=[x['passed'] for x in checks])


def probe_pinned(spec):
    """Test pinned science resource shapes before registration. Never enqueue."""
    for key in ('CONCAT_first','CONCAT','R00','C03'):
        argv = cp.command(spec,key,1)
        request = [v for v in argv if v.startswith(('--partition=','--account=','--qos=','--nodes=',
                   '--ntasks=','--cpus-per-task=','--mem=','--time=','--export=','--gres=','--nodelist='))]
        c.require(len(request)==11 and '--nodelist='+spec['data']['resources']['recovery']['node'] in request,
                  'Incomplete control node resource request')
        subprocess.run(['sbatch','--test-only',*request,'--wrap=true'],timeout=90,check=True)


def inventory(sources,environment,limits):
    archive = inspect(sources,environment,limits)[3]
    return dict(archive=archive,preflight=preflight())


def budget(evidence,limits):
    archive = evidence['archive']
    c.require(archive['contract']==CONTRACT and archive['commit']==COMMIT
              and archive['root']==str(ROOT) and set(archive['results'])==set(cp.tasks(cp.TECH)['accept']),
              'Wrong evidence for qualification recovery')
    checks = evidence['preflight']
    placement.verify_inventory(checks['inventory'])
    placement.verify_probes(checks['requests'])
    c.require(c.encode(checks['parity'])==c.encode([True]*3),'Missing Weaver parity')
    # The diagnostic node must be large enough for all four pinned job requests.
    fits = archive['projection']['fits']
    ram = max(placement.PROFILE_MIB,*(fits[k]['memory_mib'] for k in ('R00','C03','CONCAT')))
    c.require(ram in placement.TIERS and ram<=limits['host_mib'],'Unqualified control node memory')
    policy = dict(contract=CONTRACT,archive=c.digest(archive),memory_mib=ram,
                  previous_root=str(ROOT),segments=fits['CONCAT']['segments'])
    return dict(r.technical(limits),recovery=policy)


def reopen(spec):
    src = c.parse(s.root(spec)/'source.json')
    env = c.parse(s.root(spec)/'environment.json')
    old,rows,records,archive = inspect(src,env,spec['data']['limits'])
    c.require(c.digest(archive)==spec['data']['resources']['recovery']['archive']
              and old['data']['population']==spec['data']['population'],'Archived evidence changed')
    return old,rows,records,archive


def audit(old,rows,records,run):
    """Verify each original publication and document the failed cross-node comparison."""
    from . import paired
    archive = type(run)(ROOT,old,run.pop,workers=run.workers)
    checked = workflow.audit_fits(old,rows,archive)
    for k in registry.SLOTS:
        key = cp.TASK+k
        c.verify(s.path_for(old,rows,key),records[key]['output']['benchmark']['ref'],'benchmark.npz')
    bindings = [c.read(archive.folder(k)/'parents.json','PARENTS',archive.scope,archive.source)
                for k in paired.PAIR]
    a,b = bindings
    c.require(a['parents']==b['parents'] and all(a['data'][role]['inputs']==b['data'][role]['inputs']
              for role in ('train','validation')),'Historical control inputs or teachers differ')
    states = []
    draws = []
    for key in paired.PAIR:
        epoch = c.read(archive.folder(key)/'epochs/01.json','EPOCH',archive.scope,archive.source)['data']
        draws.append(epoch['sampling'])
        states.append(paired.fingerprint(archive.state(key,checked[key]['selected'])))
        if key=='C03':
            paired.detached(epoch['diagnostics']['probes'])
    c.require(draws[0]==draws[1] and states[0]['trim']==states[1]['trim'] and states[0]!=states[1],
              'Expected the documented cross-node control discrepancy')
    print('Archived control mismatch retained. Same-allocation diagnostic required.',flush=True)


def acceptance(spec,run=None):
    from . import paired
    old,prior,archived,archive = reopen(spec)
    rows = s.state(spec)
    checks = workflow.outputs(spec,rows,cp.graph(spec)['accept'])
    hardware,drivers = workflow.check_hardware(checks)
    for key,item in archived.items():
        family = placement.family(key)
        placement.check_compatibility(item['hardware'],hardware[family],family,key)
        drivers[family].update(item['hardware']['driver'])
    for key,item in checks.items():
        peak = r.check_host_budget(item['output']['host_counter'],rows[key]['job'],spec['data']['limits'])
        requested = (spec['data']['resources']['recovery']['memory_mib']
                     if key=='paired' else placement.TARGET_MIB)
        c.require(r.memory(peak)<=requested,
                  'Measured recovery memory exceeds allocation for '+key)
    diagnostic = checks['paired']['output']
    paired.check(diagnostic)
    node = diagnostic['node']
    c.require(re.fullmatch('gpu[0-9]+',node) and diagnostic['host_counter'].get('node',node)==node,
              'Wrong paired diagnostic host')
    if run is not None:
        audit(old,prior,archived,run)
    policy = dict(spec['data']['resources']['recovery'],node=node)
    admission = dict(archive['projection'],recovery=policy)
    parents = {k:c.parse(s.path_for(spec,rows,k)/'result.json')['content_hash'] for k in checks}
    return c.record('QUALIFICATION',cp.TECH,spec['source'],
                    dict(spec=spec['content_hash'],archive=c.digest(archive),**parents),
                    admission=admission,hardware=hardware,scope_of_check='paired_requalification',
                    archived_control=dict(jobs=JOBS,matched=False,diagnostic=c.digest(diagnostic)),
                    observed_drivers={f:sorted(v) for f,v in drivers.items()},
                    mechanics={f:checks[k]['output'] for k,f in placement.MECHANICS.items()})
