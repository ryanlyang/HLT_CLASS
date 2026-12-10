"""Authenticate preserved admission records when disposable cache metadata is gone.

This does not reconstruct a cache manifest or assert that discarded cache bytes
were reverified. The original admission binds its prepared hash to the original
foundation and the completed technical acceptance. Endpoint parity is separately
required before the new evaluator can read final-test particles.
"""
from pathlib import Path

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.luka_fullstat import campaign
from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_fullstat.contracts import COUNTS, validate
from hlt_classification.luka_fullstat_embedding_sweep.contracts import validate as validate_anchor
from . import contracts as c

MODES = ('admission_and_cache_metadata', 'preserved_admission_only')


def binding(anchor, foundation, *, mode=None):
    validate_anchor(anchor, 'ANCHOR')
    evidence = anchor['evidence']
    refs = {}

    def read_ref(key, ref, kind):
        path = validate_file_ref(ref)
        obj = c.read(path)
        validate(obj, kind)
        refs[key] = file_ref(path)
        return obj

    science = read_ref('science', anchor['spec'], 'RECOVERY_SPEC')
    if (anchor['parents'] != dict(parent=science['content_hash'])
            or science['counts'] != COUNTS or foundation['counts'] != COUNTS
            or science['prepared_sha256'] != evidence['prepared']
            or science['foundation_root'] != evidence['foundation_root']
            or science['cache_root'] != evidence['cache_root']
            or Path(refs['science']['path']) != Path(science['root'])/'campaign_spec.json'):
        raise ValueError('Original admission/prepared population differs')
    gate = read_ref('gate', science['gate'], 'RECOVERY_GATE')
    original = read_ref('original_gate', gate['original_gate'], 'GATE')
    saved_foundation = read_ref('foundation', gate['foundation'], 'FOUNDATION')
    preflight = read_ref('preflight', science['preflight'], 'PREFLIGHT')
    ledger_path = validate_file_ref(science['gate_ledger'])
    ledger = c.read_historical_ledger(ledger_path)
    refs['gate_ledger'] = file_ref(ledger_path)
    expected_parents = dict(gate=gate['content_hash'], cache=evidence['prepared'],
                            preflight=preflight['content_hash'])
    if (science['parents'] != expected_parents
            or saved_foundation != foundation
            or original['content_hash'] != evidence['foundation_gate']
            or gate['parents']['original_gate'] != original['content_hash']
            or gate['parents']['foundation'] != foundation['content_hash']
            or foundation['parents'] != dict(gate=original['content_hash'])
            or gate['counts'] != COUNTS or original['counts'] != COUNTS
            or science['source_commit'] != gate['source_commit']
            or science['source_snapshot'] != gate['source_snapshot']
            or Path(science['root']) != Path(gate['root'])/'science'
            or Path(refs['gate']['path']) != Path(gate['root'])/'gate_spec.json'
            or Path(refs['original_gate']['path']) != Path(original['root'])/'gate_spec.json'
            or Path(refs['foundation']['path']) != Path(evidence['foundation_root'])/'foundation.json'
            or Path(evidence['foundation_root']) != Path(original['root'])/'foundation'
            or any(g[key] != evidence[field] for g in (gate, original)
                   for key, field in (('cache_root', 'cache_root'), ('container', 'raw_container')))):
        raise ValueError('Preserved foundation/admission lineage differs')
    # This check uses only the authenticated scalar foundation and gate metadata.
    # It does not call campaign.validate_spec or load deleted particle caches.
    campaign.validate_foundation(original, foundation)
    if (preflight['parents'] != dict(gate=gate['content_hash'], cache=evidence['prepared'])
            or preflight['counts'] != COUNTS
            or preflight['source_snapshot'] != gate['source_snapshot']
            or preflight['recipe'] != science['training_recipe']
            or preflight['technical_checks_passed'] is not True
            or preflight['checkpoint_probability_roundtrip'] is not True
            or preflight['resource_envelope_ok'] is not True
            or preflight['fits_registered_walltime'] is not True
            or preflight['scientific_fit'] is not False
            or preflight['final_test_accessed'] is not False
            or Path(refs['preflight']['path']) != Path(gate['root'])/'preflight/preflight.json'
            or Path(ledger_path) != Path(gate['root'])/'gate_submission/submission_ledger.json'
            or ledger.get('dry_run') is not False
            or ledger['campaign_spec_sha256'] != gate['content_hash']
            or ledger['jobs']['preflight'] != preflight['job_id']):
        raise ValueError('Preserved technical acceptance/job binding differs')

    cache_path = Path(evidence['cache_root'])/'cache_manifest.json'
    if mode is None:
        try:
            cache_path.lstat()
        except FileNotFoundError:
            mode = MODES[1]
        else:
            mode = MODES[0]
    if mode not in MODES:
        raise ValueError('Unregistered preparation-binding method')
    if mode == MODES[0]:
        # Only absence selects the admission-only route. A corrupt/unreadable
        # manifest (including a broken symlink) must not silently fall back.
        cache = c.read(cache_path)
        validate(cache, 'CACHE', dict(gate=original['content_hash'], foundation=foundation['content_hash']))
        if (cache['content_hash'] != evidence['prepared']
                or cache['conventions'] != conventions(foundation['content_hash'])
                or cache['final_test_accessed'] is not False):
            raise ValueError('Historical prepared cache metadata differs')
        refs['cache_metadata'] = file_ref(cache_path)
    return c.artifact('PREPARATION_BINDING', parents=dict(anchor=anchor['content_hash'],
        science=science['content_hash'], gate=gate['content_hash'], original_gate=original['content_hash'],
        foundation=foundation['content_hash'], preflight=preflight['content_hash']),
        mode=mode, prepared_hash=evidence['prepared'], references=refs,
        historical_cache_payloads_reverified=False, final_test_accessed=False)


def verify(record, anchor, foundation):
    from hlt_classification.data.cache_contracts import validate_content_hash
    validate_content_hash(record, expected_contract=c.PREFIX+'PREPARATION_BINDING/v1')
    if binding(anchor, foundation, mode=record['mode']) != record:
        raise ValueError('Frozen preparation binding changed')
