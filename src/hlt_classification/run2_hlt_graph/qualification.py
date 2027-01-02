"""Same-source genuine CPU benchmark, capacity, restart and sweep evidence."""
import math
from pathlib import Path

from ..run2_campaign import contracts as base
from . import contracts as c,data,training


def qualify(benchmark_root,miniature_root,src,env,parent_evidence):
    from . import oscar as site
    br,mr=Path(benchmark_root),Path(miniature_root)
    bs,ms=(c.read(p/'campaign_spec.json','SPEC') for p in (br,mr))
    for s,mode in ((bs,'benchmark'),(ms,'mini')):
        if (s['mode']!=mode or s['source']!=src or s['environment']!=env or s['parent_evidence']!=parent_evidence
                or s['recipe']!=c.recipe(mode) or s['policy']!=c.policy() or s['final_test_accessed'] is not False
                or (Path(s['root']),Path(s['cache']))!=site.roots(src['commit'],mode,s['run'])):
            raise ValueError('HLT graph qualification source/parents/paths/recipe differ')
    bench=c.read(br/'benchmark.json','BENCHMARK',dict(spec=bs['content_hash']))
    site._successful(bs,'benchmark_report',bench['job']['id'],bench['content_hash'])
    if bench['workers']!=8 or len(bench['sources'])!=bs['sources'] or bench['final_test_accessed'] is not False:
        raise ValueError('Incomplete HLT tree CPU coverage')
    for i,row in enumerate(bench['sources']):
        source=c.read(Path(bs['cache'])/'benchmark_sources'/f'{i}.json','TREE_SOURCE')
        if row['source']!=i or source['content_hash']!=row['benchmark'] or source['benchmark'] is not True:
            raise ValueError('Wrong HLT benchmark source binding')
        site._successful(bs,f'prepare_{i:02d}',source['job']['id'],source['content_hash'])
    cache=data.cache(ms);fit=training.completed(ms,cache,'T02')
    site._successful(ms,'seal',cache['job']['id'],cache['content_hash']);site._successful(ms,'T02',fit['job']['id'],fit['content_hash'])
    first=c.read(mr/'T02/epoch_01.json','EPOCH');site._successful(ms,'T02_stop',first['job']['id'])
    if fit['restored_epoch']!=1 or first['job']['id']==fit['job']['id']:
        raise ValueError('HLT graph independent job restart not exercised')
    report=c.read(mr/'results.json','SWEEP_RESULT',dict(spec=ms['content_hash'],trees=cache['content_hash'],fit=fit['content_hash']))
    miniature=c.read(mr/'miniature.json','MINIATURE',dict(spec=ms['content_hash'],results=report['content_hash']))
    site._successful(ms,'report',miniature['job']['id'],report['content_hash'])
    if (report['fits']!={'T02':fit['content_hash']} or miniature['fits']!=report['fits']
            or miniature['final_test_accessed'] is not False):raise ValueError('Wrong HLT graph mini report')
    for mode in ('raw','ema'):
        if (len(report['readouts'][mode]['rows'])!=101 or not report['readouts'][mode]['alpha_shared_across_classes']
                or [r['alpha'] for r in report['readouts'][mode]['rows']]!=c.policy()['alpha_grid']):
            raise ValueError('Miniature ensemble grid differs')
    cap=c.read(mr/'capacity.json','CAPACITY',dict(spec=ms['content_hash']))
    site._successful(ms,'capacity',cap['job']['id'],cap['content_hash'])
    if (cap['batch']!=128 or cap['caps']!=[90,60] or cap['tree_internal_nodes']!=149 or cap['synthetic'] is not True
            or set(cap['results'])!={'T02'} or 'L40S' not in cap['device'] or fit['device']['type']!='cuda'
            or 'L40S' not in fit['device']['name']):raise ValueError('Genuine HLT graph L40S capacity evidence missing')
    peak=max(cap['results']['T02']['gpu_reserved_bytes'],fit['gpu_reserved_bytes'])
    if peak<=0 or peak>40*2**30:raise ValueError('Unsafe HLT graph GPU memory')
    full,mini=c.recipe('full'),c.recipe('mini');factor=full['epochs']/mini['epochs']
    tr=full['draws_per_epoch']/mini['draws_per_epoch'];vr=sum(full['quotas']['validation'])/sum(mini['quotas']['validation'])
    seconds=1.3*((fit['train_seconds']*tr+fit['checkpoint_seconds'])*factor+
        fit['validation_seconds']*vr*factor+fit['replay_seconds']*vr)+1800
    hours=max(4,math.ceil(seconds/3600));report_seconds=1.5*report['seconds']*vr+1800
    if hours>96 or report_seconds>12*3600 or any(r['scheduled_seconds']>48*3600 for r in bench['sources']):
        raise ValueError('HLT graph measured projection exceeds allocation; review resources')
    rows=sum(sum(x) for x in full['quotas'].values())
    scratch=math.ceil((1.5*rows*(149*5*12+149*2*2*2+160)+4*2**30)/2**30)
    home=math.ceil((1.5*fit['epoch_checkpoint_bytes']*22+sum(full['quotas']['validation'])*6*4*4+2*2**30)/2**30)
    budget=dict(required_home_gib=home,required_scratch_gib=scratch,fit_hours={'T02':hours},
        projected_seconds={'T02':seconds,'report':report_seconds},prepared_source_hours=48,
        student_memory_mib=192000,projected_gpu_bytes=peak)
    return c.record('QUALIFICATION',dict(benchmark=bench['content_hash'],miniature=miniature['content_hash'],capacity=cap['content_hash']),
        benchmark_root=str(br),miniature_root=str(mr),source=src,parent=parent_evidence['content_hash'],
        resources=budget,quality_gate=False,final_test_accessed=False)
