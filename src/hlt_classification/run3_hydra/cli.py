"""Thin, explicit CLI. No implicit launch on registration, inspection or staging."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

from . import campaign as cp, contracts as c, registry, resources as r, scheduler as s, site, stage


def preview():
    """Deterministic, disconnected illustration. It cannot be used as release evidence."""
    limits = r.quota(30*r.GIB,100000,6,2880,196608,'CPU_UNVERIFIED')
    source = dict(project='/EXAMPLE/project',commit='0'*40)
    spec = cp.bind('/EXAMPLE/science',cp.SCIENCE,source,{},stage.DEST,SimpleNamespace(fingerprints={}),
                   limits,'auto',r.technical(limits),{})
    return dict(example=True,qualified=False,message='Illustrative ceilings only. No authorization.',
                plan=cp.plan(spec))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True,dest='action')
    for name in ('inventory','stage'):
        q = sub.add_parser(name)
        q.add_argument('--bundle',required=True,type=Path)
        if name=='stage':
            q.add_argument('--upload',action='store_true',required=True)
            q.add_argument('--host',required=True)
            q.add_argument('--identity',type=Path,help='Optional local SSH identity file for this transfer')
            q.add_argument('--free-bytes',required=True,type=int)
        else:
            q.add_argument('--local',action='store_true')
    q = sub.add_parser('design')
    q.add_argument('--project',type=Path,default=site.ROOT)
    q.add_argument('--commit')
    sub.add_parser('preview')
    for name in ('qualify-plan','repair-plan','register'):
        q = sub.add_parser(name)
        tech = name!='register'
        q.add_argument('--technical-root' if tech else '--root',dest='root',type=Path,required=True)
        q.add_argument('--bundle',type=Path,required=True)
        q.add_argument('--commit',required=True)
        if name!='repair-plan':
            q.add_argument('--evidence' if tech else '--qualification',dest='evidence',type=Path,required=True)
        q.add_argument('--mode',choices=('operator','auto'),default='operator')
        for k in ('free-bytes','free-inodes','writers','site-minutes','host-mib','cpu-partition'):
            q.add_argument('--'+k,required=True,type=str if k=='cpu-partition' else int)
    for name in ('dry-run','submit','qualify','status','advance','verify','report','recover-plan','recover',
                 'reconcile','confirm-rejection','retirement-plan','retire-profiles'):
        q = sub.add_parser(name)
        if name in ('qualify','recover'):
            q.add_argument('--plan',required=True,type=Path)
        else:
            q.add_argument('--root',type=Path,required=True)
        if name in ('submit','qualify','advance','recover','confirm-rejection','retire-profiles'):
            q.add_argument('--approval',required=True)
        if name in ('recover-plan','reconcile','confirm-rejection'):
            q.add_argument('--fit',required=True)
        if name=='verify':
            q.add_argument('--complete',action='store_true',required=True)
        if name=='reconcile':
            q.add_argument('--job',required=True)
        if name=='confirm-rejection':
            q.add_argument('--proof',required=True,type=Path)
    for name in ('worker','replay'):
        q = sub.add_parser(name)
        q.add_argument('root',type=Path)
        q.add_argument('digest')
        q.add_argument('key')
        q.add_argument('attempt',type=int)
    return p


def dispatch(a,started):
    k = a.action
    if k=='design':
        doc = cp.design()
        if a.commit:
            doc['source'] = site.source(a.project,a.commit)
            for scope in c.SCOPES:
                doc[scope+'_prefix'] = c.digest([registry.PIN,doc['bundle'],a.commit,scope])[:12]
        return doc
    if k=='preview':
        return preview()
    if k=='inventory':
        doc = stage.inventory(a.bundle,local=a.local)
        return dict(bundle=doc['content_hash'],shards=len(doc['shards']),quotas=doc['quotas'],
                    bytes=sum(v['bytes'] for v in doc['shards'])+(a.bundle/'manifest.json').stat().st_size,
                    destination=stage.DEST)
    if k=='stage':
        return stage.upload(a.bundle,a.host,a.free_bytes,identity=a.identity)
    if k in ('qualify-plan','repair-plan','register'):
        limits = r.quota(a.free_bytes,a.free_inodes,a.writers,a.site_minutes,a.host_mib,a.cpu_partition)
        spec = cp.register(a.root,cp.SCIENCE if k=='register' else cp.TECH,a.bundle,a.commit,
                           limits,a.mode,getattr(a,'evidence',None),repair=k=='repair-plan')
        return dict(registered=str(a.root),spec=spec['content_hash'],plan=str(a.root/'plan.json'))
    if k in ('qualify','recover'):
        obj = c.parse(a.plan)
        a.root = Path(obj['data']['root'])
    spec = cp.load(a.root,getattr(a,'digest',None))
    if k=='dry-run':
        return dict(review=cp.plan(spec),approval=s.token(spec))
    if k in ('qualify','submit','advance'):
        c.require(k=='advance' or (k=='qualify')==(spec['scope']==cp.TECH),'Wrong approval scope')
        if k=='qualify':
            c.require(c.encode(obj)==c.encode(cp.plan(spec)),'Unreviewed plan')
        c.require((a.root/'approval.json').exists()==(k=='advance'),'Check status before advancing')
        return s.advance(spec,approval=a.approval)
    if k=='status':
        return s.status(spec)
    if k=='recover-plan':
        return s.recovery(spec,a.fit)
    if k=='recover':
        key = obj['data']['key']
        c.require(s.recovery(spec,key)==obj,'Recovery evidence changed')
        return s.advance(spec,approval=a.approval,retry=key)
    if k=='reconcile':
        return s.reconcile(spec,a.fit,a.job)
    if k=='confirm-rejection':
        return s.reject(spec,a.fit,a.proof,a.approval)
    from . import workflow
    if k in ('retirement-plan','retire-profiles'):
        return workflow.retire_profiles(spec,getattr(a,'approval',None))
    if k in ('worker','replay'):
        return workflow.worker(spec,a.key,a.attempt,started,k=='replay')
    if k in ('report','verify'):
        verified = workflow.finish(spec)
        if k=='report':
            c.require(spec['scope']==cp.SCIENCE,'Reports are for completed science runs')
            return next((a.root/'report').glob('*/results.md')).read_text(encoding='utf8')
        return verified
    raise ValueError(k)


def main(started=None):
    result = dispatch(parser().parse_args(),started or time.monotonic())
    print(result if isinstance(result,str) else json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
