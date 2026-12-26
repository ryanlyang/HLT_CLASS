"""Read-only authentication of completed original and recovery execution chains."""
from pathlib import Path
import re

from ..run2_campaign import (contracts as old, oscar, whole_recovery as recovery,
                            dense_execution as dense, training)
from . import contracts as c


def authenticate(parent_root, environment):
    parent, population, basis = recovery.parent_basis(parent_root, environment)
    if parent['source']['commit'] != c.BASE_DONOR:
        raise ValueError('Expected the completed bb942c63 Run2 campaign')
    # parent_basis verifies the original qualification, source equivalence,
    # membership, preparation ledger, baseline FITs and their payloads.
    root = Path(parent_root)
    claim = old.read(root/'whole_fit_recovery_claim.json', 'WHOLE_RECOVERY_CLAIM')
    resumed = old.read(Path(claim['root'])/'recovery_spec.json', 'WHOLE_RECOVERY_SPEC')
    recovery._policy(resumed)
    if (claim['parents'] != dict(spec=resumed['content_hash'])
            or resumed['parent_root'] != str(root) or resumed['basis'] != basis
            or resumed['environment'] != environment):
        # _validate_source is tied to its own executing checkout. Old checkouts
        # are authenticated independently below, never by the current HEAD.
        raise ValueError('Whole-fit recovery ownership differs')
    old_checkout = dense._checkout(resumed['source'])
    if old.sha256_file(old_checkout/recovery.WORKER) != resumed['source']['recovery_worker_sha256']:
        raise ValueError('Continuation worker changed')
    if dense.scientific_source(old_checkout) != basis['scientific_source']:
        raise ValueError('Continuation changed original scientific implementation')
    seen = {}
    for stage in old.STAGES:
        training.completed(parent, population, stage, seen)
    journals = sorted(Path(resumed['root']).glob('submit_*/ledger.json'))
    if not journals:
        raise ValueError('Missing whole-fit submission evidence')
    accepted = {}
    for path in journals:
        attempt = int(path.parent.name.removeprefix('submit_'))
        ledger = old.read(path, 'WHOLE_RECOVERY_LEDGER', dict(spec=resumed['content_hash']))
        if set(ledger['jobs']) != set(recovery.STAGES):
            raise ValueError('Ambiguous continuation submission')
        for stage, job in ledger['jobs'].items():
            recovery._accepted(resumed, stage, attempt, job)
            recovery._terminal(job, stage)
            completion = path.parent/(stage+'.complete.json')
            if not completion.exists():
                continue
            done = old.read(completion, 'WHOLE_RECOVERY_CONTINUATION',
                            dict(spec=resumed['content_hash'], fit=seen[stage]['content_hash']))
            # Historical Run2 FIT/EPOCH and continuation workers pass the
            # SLURM_JOB_ID string directly. The attempt belongs to the sealed
            # submission journal authenticated above, not the FIT's job field.
            if done['job'] != job or seen[stage]['job'] != job:
                raise ValueError(f"{stage} continuation job differs: expected {job!r}, "
                                 f"receipt={done['job']!r}, fit={seen[stage]['job']!r}")
            if (done['stage'] != stage or done['ending_epoch'] != 20
                    or done['original_spec'] != parent['content_hash']
                    or done['scientific_source'] != basis['scientific_source']
                    or done['final_test_accessed'] is not False):
                raise ValueError('Completed '+stage+' fit is not bound to its continuation job')
            status = oscar._run(['sacct','-S','now-60days','-n','-X','-P','-j',job,
                                 '-o','JobIDRaw,State%40,ExitCode']).split('|')
            if status[:3] != [job, 'COMPLETED', '0:0']:
                raise ValueError('Continuation did not complete successfully')
            accepted[stage] = dict(job=job, attempt=attempt, completion=done['content_hash'])
    if set(accepted) != set(recovery.STAGES):
        raise ValueError('Incomplete completed continuation bindings')
    for stage in ('M0HLT','OFFLINE'):
        job = old.read(root/'submit_1/ledger.json', 'LEDGER')['jobs'][stage+'_e20']
        if seen[stage]['job'] != job:
            raise ValueError(f"{stage} baseline final job differs: expected {job!r}, "
                             f"fit={seen[stage]['job']!r}")
    evidence = c.record('PARENTS', dict(spec=parent['content_hash'], population=population['content_hash']),
        root=str(root), recovery=resumed['content_hash'], executions=accepted,
        fits={k:v['content_hash'] for k,v in seen.items()}, basis=basis,
        final_test_accessed=False)
    return parent, population, seen, evidence


def reuse(parent_root,environment,evidence):
    """Read sealed metadata; each consumer hashes the payload it actually uses.

    Registration/dry review authenticate the complete histories. Rehashing
    every unused historical optimizer snapshot in each of thirty preparation
    jobs does not authenticate their ROOT inputs; those are checked separately.
    """
    c.validate_content_hash(evidence,expected_contract=c.PREFIX+'PARENTS/v1')
    root=Path(parent_root);parent=old.read(root/'campaign_spec.json','SPEC')
    population=oscar._population(parent)
    if (parent['content_hash']!=evidence['parents']['spec']
            or population['content_hash']!=evidence['parents']['population']
            or parent['root']!=str(root) or evidence['root']!=str(root)
            or parent['environment']!=environment or parent['recipe']!=old.recipe('full')
            or evidence['basis']['scientific_source']!=dense.scientific_source(oscar.PROJECT)):
        raise ValueError('Sealed parent metadata or scientific implementation changed')
    fits={k:old.read(root/k/'training_report.json','FIT') for k in old.STAGES}
    if {k:v['content_hash'] for k,v in fits.items()}!=evidence['fits']:
        raise ValueError('Sealed parent fit metadata changed')
    return parent,population,fits,evidence
