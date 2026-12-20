"""Immutable specifications, scheduler templates and independent qualification evidence."""
from pathlib import Path
import re

from . import contracts as c, host_memory, placement, registry, resources as r, site, stage

TECH,SCIENCE = c.SCOPES
TASK = 'profile-'
SITE_EVIDENCE = c.PREFIX+'SITE_EVIDENCE/v3'
REQUIRED_CHECKS = ('installed_weaver','site_inventory')
PRIORITY = ('OFFLINE','M0HLT','CONCAT','DE050','R00','COMMON','FROZEN','CONTEXT','T02',
            'T02_W10','R14','M01','R12','R13','C02','B04')


def design():
    return dict(pin=registry.PIN,recipe=registry.recipe(),bundle=stage.transfer.LOCKED_BUNDLE,
                host_memory=host_memory.policy(),placement=placement.policy(),
                site_evidence=dict(contract=SITE_EVIDENCE,required=list(REQUIRED_CHECKS),
                                   concurrent='read_burst',site='hydra'),
                fits=[s.record() for s in registry.FITS.values()],profiles=list(r.PROFILES),
                assumptions=dict(epochs=900,draws=540000000,updates=4219200,eligible=42,
                                 partition='gpus',gpu=dict(placement.GRES),one_process=True,cpus=8,
                                 max_minutes=2880,precision='fp32',final_test=False))


def tasks(scope):
    graph = {k:list(v.parents) for k,v in registry.FITS.items()}
    if scope==TECH:
        graph = {**{key:[] for key in placement.MECHANICS},
                 **{k:(parents or list(placement.MECHANICS)) for k,parents in graph.items()}}
        for k in r.PROFILES:
            graph[TASK+k] = [k,*[TASK+p for p in registry.FITS[k].parents]]
        graph['accept'] = list(graph)
    else:
        graph['report'] = list(graph)
    return graph


def graph(spec):
    """Only the reviewed recovery profile changes the Slurm graph."""
    scope = spec['scope']
    result = tasks(scope)
    if 'recovery' not in spec['data']['resources']:
        return result
    if scope==TECH:
        return {**{k:[] for k in placement.MECHANICS},'paired':list(placement.MECHANICS),
                'accept':[*placement.MECHANICS,'paired']}
    result['CONCAT_first'] = []
    result['CONCAT'] = ['CONCAT_first']
    result['C03'].append('R00')
    return result


def gpu_request(spec,key):
    args = placement.gpu_args(placement.family(key))
    policy = spec['data']['resources'].get('recovery')
    if policy and spec['scope']==SCIENCE and key in ('CONCAT_first','CONCAT','R00','C03'):
        node = policy['node']
        c.require(re.fullmatch('gpu[0-9]+',node),'Invalid control node')
        args.append('--nodelist='+node)
    return args


def priority(name):
    if name=='CONCAT_first':
        return priority('CONCAT')
    if name in PRIORITY:
        return 1,PRIORITY.index(name)
    if name in registry.FITS:
        f = registry.FITS[name]
        return (3 if f.student else 2, f.parents, name)
    return (0 if name in placement.MECHANICS else 4, name)


def provenance(evidence,commit,limits):
    """Check prerequisites for the Hydra workers. Their miniatures run inside TECH."""
    needed = set(REQUIRED_CHECKS)
    if limits['writers']>1:
        needed.add('read_burst')
    c.require(isinstance(evidence,dict) and set(evidence)==needed,
              'Expected Hydra evidence keys: '+', '.join(sorted(needed)))
    for k,item in evidence.items():
        c.require(isinstance(item,dict) and isinstance(item.get('file'),str)
                  and Path(item['file']).is_absolute(),'Invalid evidence path '+k)
        path = c.plain(item['file'])
        c.require(item.get('commit')==commit and item.get('passed') is True and path.is_file() and
                  path.stat().st_size>0 and item.get('sha256')==c.sha256_file(path),'Invalid evidence '+k)
        if k=='site_inventory':
            report = c.parse(path)
            c.require(report.get('commit')==commit and report.get('contract')==SITE_EVIDENCE
                      and 'driver_survey' not in report and 'driver_survey' not in item,
                      'Changed site evidence or obsolete driver survey')
            placement.verify_probes(report.get('requests'))
        if k=='read_burst':
            c.require(type(item.get('concurrent')) is int and item['concurrent']>=limits['writers'],
                      'Insufficient read-burst qualification')
    return evidence


def command(spec,key,attempt,dependencies=()):
    d = spec['data']
    c.require(key in graph(spec) or key=='release','Unknown worker')
    folder = folder_for(spec,key,attempt)
    limits = d['limits']
    cpu = key in r.CPU_TASKS
    default_ram = placement.PROFILE_MIB if key.startswith(TASK) else placement.TARGET_MIB
    req = d['resources']['fits'].get(key,dict(memory_mib=default_ram,minutes=limits['site_minutes']))
    ram = (32768 if cpu else req['memory_mib'])
    minutes = min(1440,limits['site_minutes']) if cpu else req['minutes']
    if 'recovery' in d['resources']:
        if key=='paired':
            ram = d['resources']['recovery']['memory_mib']
        if key in ('CONCAT_first','CONCAT'):
            info = d['resources']['fits']['CONCAT']
            ram = info['memory_mib']
            minutes = info['segments'][int(key=='CONCAT')]['minutes']
            c.require(0<minutes<=limits['site_minutes'],'Invalid CONCAT allocation length')
    part = limits['cpu_partition'] if cpu else 'gpus'
    name = 'r3h_'+key
    token = spec['content_hash'][:24]+'-'+key+'-'+str(attempt)
    argv = ['sbatch','--parsable','--export=NONE','--partition='+part,'--account=default','--qos=normal',
            '--nodes=1','--ntasks=1','--cpus-per-task=8','--mem='+str(ram)+'M','--time='+str(minutes),
            '--kill-on-invalid-dep=yes','--job-name='+name,'--comment='+token,'--chdir='+d['project'],
            '--output='+(folder/'slurm-%j.out').as_posix()]
    if not cpu:
        argv.extend(gpu_request(spec,key))
    if dependencies:
        c.require(key=='release','Workers require already completed predecessor jobs')
        argv.append('--dependency=afterany:'+':'.join(dependencies))
    return argv+[(Path(d['project'])/'sbatch/run3_hydra_worker.sh').as_posix(),d['project'],d['root'],
                 spec['content_hash'],key,str(attempt)]


def folder_for(spec,key,attempt):
    return Path(spec['data']['root'])/'attempts'/key/str(attempt)


def plan(spec):
    d = spec['data']
    return c.record('PLAN',spec['scope'],spec['source'],dict(spec=spec['content_hash']),
                    host_memory=host_memory.policy(),placement=d['placement'],
                    root=d['root'],recipe=d['recipe'],cache=d['cache'],limits=d['limits'],
                    resources=d['resources'],mode=d['mode'],graph=graph(spec),
                    priority=sorted(graph(spec),key=priority),
                    commands={k:command(spec,k,1) for k in graph(spec)},
                    release=command(spec,'release','<wave>',['<accepted-ids>']) if d['mode']=='auto' else None)


def bind(root,scope,sources,environment,bundle,pop,limits,mode,budget,external):
    c.require(mode in ('operator','auto') and scope in c.SCOPES,'Invalid release mode')
    placement.verify_cache(budget['cache'])
    source = c.digest(sources)
    definition = design()
    parents = dict(design=c.digest(definition),environment=c.digest(environment),bundle=stage.transfer.LOCKED_BUNDLE,
                   evidence=c.digest(external),resources=c.digest(budget))
    return c.record('SPEC',scope,source,parents,root=str(root),project=sources['project'],commit=sources['commit'],
                    population=pop.fingerprints,recipe=registry.recipe(scope==TECH),bundle=str(bundle),
                    placement=definition['placement'],
                    cache=budget['cache'],resources=budget,limits=limits,mode=mode,workers=host_memory.WORKERS)


def check_qualification(path,sources,environment,limits,mode):
    path = c.plain(path)
    c.require(path.name=='accepted.json','Need technical admission')
    tech = load(path.parent)
    t = tech['data']
    c.require(tech['scope']==TECH and tech['source']==c.digest(sources)
              and tech['parents']['environment']==c.digest(environment)
              and limits['writers']<=t['limits']['writers'] and limits['host_mib']==t['limits']['host_mib']
              and limits['site_minutes']==t['limits']['site_minutes']
              and limits['cpu_partition']==t['limits']['cpu_partition']
              and (mode=='operator' or t['mode']=='auto'),'Qualification changed')
    from . import workflow
    obj = workflow.acceptance(tech)
    accepted = workflow.outputs(tech,workflow.state(tech),['accept'])['accept']
    c.require(c.parse(path)==obj and accepted['output']==obj['content_hash'],
              'Technical acceptance failed')
    return obj


def register(root,scope,bundle,commit,limits,mode,evidence,*,repair=False):
    from .population import register as population
    root = c.plain(root)
    bundle = c.plain(bundle)
    sources = site.source(site.ROOT,commit)
    environment = site.environment()
    identity = c.digest([registry.PIN,stage.transfer.LOCKED_BUNDLE,commit,scope])[:12]
    c.require(str(bundle)==stage.DEST and root.parent==Path(stage.HOME)/'campaigns' and
              re.fullmatch(('tech' if scope==TECH else 'science')+'_'+identity+'_r[1-9][0-9]*',root.name),
              'Unexpected dataset or campaign path. Expected prefix '+identity)
    if repair:
        from . import recovery
        c.require(scope==TECH and evidence is None,'Recovery is a separate qualification')
        external = recovery.inventory(sources,environment,limits)
        budget = recovery.budget(external,limits)
    elif scope==TECH:
        external = provenance(c.parse(evidence),commit,limits)
        budget = r.technical(limits)
    else:
        external = check_qualification(evidence,sources,environment,limits,mode)
        budget = external['data']['admission']
    pop = population(bundle,registry.recipe(scope==TECH))
    spec = bind(root,scope,sources,environment,bundle,pop,limits,mode,budget,external)
    if scope==SCIENCE and 'recovery' in budget:
        from . import recovery
        recovery.probe_pinned(spec)
    root.parent.mkdir(parents=True,exist_ok=True)
    r.headroom(root,limits,r.outstanding(budget,set(),[])+(r.BENCHMARKS if scope==TECH else 0))
    root.mkdir(mode=0o700)
    definition = design()
    for key,doc in [('source',sources),('environment',environment),('evidence',external),('design',definition),
                    ('spec',spec),('plan',plan(spec))]:
        c.publish(root/(key+'.json'),doc)
    return spec


def load(root,expected=None):
    root = c.plain(root)
    sources = site.source(site.ROOT,c.parse(root/'spec.json')['data']['commit'])
    return validate(root,sources,site.environment(),expected)


def validate(root,sources,env,expected=None):
    from types import SimpleNamespace
    spec = c.parse(root/'spec.json')
    d = spec['data']
    scope = spec['scope']
    for name,value in [('environment',env),('source',sources),('design',design())]:
        c.require(c.encode(c.parse(root/(name+'.json')))==c.encode(value),'Changed '+name)
    external = c.parse(root/'evidence.json')
    limits = d['limits']
    c.require(r.quota(**{k:v for k,v in limits.items() if k!='reserve'})==limits,'Invalid limits')
    if scope==TECH and 'recovery' in d['resources']:
        from . import recovery
        budget = recovery.budget(external,limits)
    elif scope==TECH:
        provenance(external,d['commit'],limits)
        budget = r.technical(limits)
    else:
        c.require(external['scope']==TECH and external['source']==spec['source']
                  and external['contract']==c.PREFIX+'QUALIFICATION/v2'
                  and set(external['data']['hardware'])==set(placement.GRES),'Invalid qualification')
        for family,profile in external['data']['hardware'].items():
            placement.verify_hardware(profile,family)
        budget = external['data']['admission']
    original = bind(root,scope,sources,env,stage.DEST,SimpleNamespace(fingerprints=d['population']),
                    limits,d['mode'],budget,external)
    c.require(c.encode(original)==c.encode(spec) and (expected is None or spec['content_hash']==expected)
              and c.encode(plan(spec))==c.encode(c.parse(root/'plan.json')),'Plan or spec mismatch')
    return spec
