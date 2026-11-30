"""Resolve one proven scheduler rejection without altering historical journals."""
from pathlib import Path
from . import contracts as c

REJECTION='sbatch: error: Batch job submission failed: Job dependency problem'


def rejected(intent_ref,response_ref,old):
    ip,rp=c.referenced(intent_ref),c.referenced(response_ref)
    base=Path(old.spec['root'])/'submission'
    c.require(ip.is_relative_to(base) and ip.parent.parent==base
        and ip.parent.name.startswith('attempt_') and ip.name.endswith('.intent.json')
        and rp==ip.with_name(ip.name.replace('.intent.json','.response.json'))
        and not ip.with_name(ip.name.replace('.intent.json','.submitted.json')).exists(),
        'Rejected submission locator/acceptance changed')
    intent,response=c.read(ip),c.read(rp)
    for value,kind in ((intent,'SUBMISSION_INTENT'),(response,'SUBMISSION_RESPONSE')):
        old.contracts.validate(value,kind,dict(spec=old.spec['content_hash']))
    fields=('parents','task','plan','command','execution_recovery','execution_spec')
    c.require(all(response[k]==intent[k] for k in fields)
        and response['returncode']!=0 and response['stdout']==''
        and response['stderr'].strip()==REJECTION,
        'Submission is not an explicit no-ID dependency rejection; reconcile scheduler before retry')
    plan=c.read(ip.parent/'plan.json');old.contracts.validate(plan,'PLAN',dict(spec=old.spec['content_hash']))
    c.require(intent['plan']==plan['content_hash'] and plan['execution_recovery']==intent['execution_recovery'],
        'Rejected submission plan binding differs')
    rows=[r for r in plan['commands'] if r['task']==intent['task']]
    # The observed rejection occurred on the first command, before any ID substitutions.
    c.require(len(rows)==1 and rows[0]==plan['commands'][0]
        and rows[0]['command']==intent['command'] and not list(ip.parent.glob('*.submitted.json')),
        'Only the unaccepted first submission can be reconciled by this repair')
    return intent


def install(old,refs):
    native=getattr(old.campaign.accepted_jobs,'_d20_original',old.campaign.accepted_jobs)
    def accepted(spec,*,unambiguous=True):
        c.require(spec==old.spec,'Rejected-journal adapter escaped original campaign')
        allowed=set()
        for row in refs:
            rejected(row['intent'],row['response'],old)
            allowed.add(str(c.referenced(row['intent'])))
        if unambiguous:
            for path in (Path(spec['root'])/'submission').glob('attempt_*/*.intent.json'):
                receipt=path.with_name(path.name.replace('.intent.json','.submitted.json'))
                c.require(receipt.exists() or str(path.resolve()) in allowed,
                    'Ambiguous submission outside the authenticated rejection; inspect journals')
        return native(spec,unambiguous=False)
    accepted._d20_original=native
    old.campaign.accepted_jobs=accepted


def previous(old,path,states,parity):
    path=Path(path).resolve(strict=True);spec=c.read(path);c.validate(spec,'SPEC',version=2)
    root=Path(spec['root']);project=Path(spec['project'])
    c.require(path==root/'repair_spec.json' and root.is_relative_to(c.BASE/'runs')
        and project.is_relative_to(c.BASE) and spec['parent_spec']==c.ref(Path(old.spec['root'])/'campaign_spec.json')
        and not spec.get('previous_repair') and not (root/'released.json').exists(),
        'Unexpected prior recovery; preserve completed/other executions')
    c.require(not any(p.is_symlink() for value in (root,project) for p in (value,*value.parents)),
        'Prior repair symlink is forbidden')
    import subprocess
    commit=subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True,timeout=30).strip()
    c.require(commit==spec['source']['commit'] and not subprocess.check_output(
        ['git','-C',str(project),'status','--porcelain','--untracked-files=all'],timeout=60).strip(),
        'Prior repair checkout differs')
    for name,digest in spec['source']['files'].items():
        c.require(c.digest(project/name)==digest,'Prior repair source changed: '+name)
    owned=Path(__file__).resolve().parent
    for name in ('reader.py','decode.py','probe.py','donors.json'):
        relative='src/hlt_classification/luka_d20_input_recovery/'+name
        c.require(spec['source']['files'][relative]==c.digest(owned/name),
            'Reader/probe numerical source changed; a new CPU probe is required: '+name)
    old_policy=c.validate(spec['policy'],'POLICY',version=2);current=c.policy()
    added={'dependencies','rejected_submission','prior_probe','future_readouts'}
    c.require(set(old_policy)==set(current)-added and all(old_policy[k]==current[k]
        for k in old_policy if k not in ('contract','schema_version','content_hash')),
        'Prior reader policy differs; a new CPU probe is required')
    probe=c.bootstrap_receipt(spec,'probe');release=c.bootstrap_receipt(spec,'release')
    status=states([probe['job'],release['job']])
    c.require(status[probe['job']]==('COMPLETED','0:0') and status[release['job']]==('FAILED','1:0'),
        'Prior reader/release accounting differs')
    proof=parity(spec,old)
    c.require(proof['job']==probe['job'],'Prior reader proof job differs')
    claim=c.read(root/'release.intent.json');c.validate(claim,'RELEASE_INTENT')
    c.require(claim['parents']==dict(repair=spec['content_hash']),'Prior release claim differs')
    refs=[]
    for ip in sorted((Path(old.spec['root'])/'submission').glob('attempt_*/*.intent.json')):
        intent=c.read(ip)
        if intent.get('execution_recovery')!=spec['content_hash']:continue
        rp=ip.with_name(ip.name.replace('.intent.json','.response.json'))
        row=dict(intent=c.ref(ip),response=c.ref(rp));value=rejected(row['intent'],row['response'],old)
        c.require(value['execution_spec']==c.ref(path),'Rejected intent belongs to another repair')
        c.require(any(r==dict(task=value['task'],command=value['command']) for r in claim['plan']['commands']),
            'Rejected command absent from prior release claim')
        refs.append(row)
    c.require(len(refs)==1,'Expected exactly one explicit first-command rejection and no accepted replacements')
    return dict(spec=c.ref(path),reader_parity=c.ref(root/'reader_parity.json'),
        probe_job=probe['job'],release_job=release['job'],release_intent=c.ref(root/'release.intent.json'),
        rejected_submissions=refs)
