"""Read old RAW banks under their original contracts; never relabel them EMA."""
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.provenance import capture_source_snapshot
from hlt_classification.luka_sixclass_wide_b256_oscar import (
    contracts as raw, campaign as raw_campaign, inspect as raw_inspect,
    recovery as raw_recovery, banks as raw_banks)
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    population, banks as ema_banks)
from hlt_classification.luka_sixclass_ema_early_oscar import banks as concat_banks
from . import contracts as c


class TrainRows:
    role = 'train'

    def __init__(self, arrays):
        self.identities = arrays['train_identities']
        self.labels = arrays['train_labels']

    def __len__(self):
        return len(self.labels)


def raw_parent(ref, current):
    path = validate_file_ref(ref)
    value = load_json(path); raw_campaign.check(value, live=False)
    comparisons = dict(path=Path(path) == Path(c.RAW_SPEC), root=Path(value['root']) == Path(c.RAW_ROOT),
        commit=value['commit'] == c.RAW_COMMIT, schema=value['schema_version'] == c.RAW_SCHEMA,
        population=value['population'] == current['population'], dataset=value['dataset'] == current['dataset'],
        transfer=value['transfer_manifest_sha256'] == current['transfer_manifest_sha256'],
        recipe=value['recipe'] == raw.recipe())
    failures = [k for k,v in comparisons.items() if not v]
    if failures:
        raise ValueError('Old uncapped population/source/recipe differs: '+', '.join(failures))
    return value


def rows(current):
    loaded = population.load(current['dataset'], current['population_root'])
    if loaded[0] != current['population']:
        raise ValueError('Current authenticated population differs')
    return TrainRows(loaded[-2])


def raw_result(parent, stage, *, payloads=False, cache=None, memo=None):
    if stage not in c.RAW_TEACHERS:
        raise PermissionError('Only the old uncapped UE100/DE050 targets are authorized')
    r = raw_inspect.completed_metadata(parent, stage, {} if memo is None else memo)
    origin = raw_recovery.origin(parent, stage)
    if (r['receipt']['job_id'] != c.RAW_JOBS[stage]
            or r['report']['selected_pass'] != c.RAW_EPOCHS[stage]
            or origin['content_hash'] != parent['content_hash']):
        raise ValueError('Old teacher job/selection/origin differs')
    folder = Path(origin['root'])/('train_'+stage)/'runs'/r['receipt']['job_id']
    names = dict(checkpoint='selected.pt', report='training_report.json', bank='bank/manifest.json')
    for key, name in names.items():
        if Path(r['receipt']['files'][key]['path']) != folder/name:
            raise ValueError('Old teacher payload escaped the accepted attempt')
    refs = {k:r['receipt']['files'][k] for k in ('checkpoint', 'report')}
    manifest = load_json(validate_file_ref(r['receipt']['files']['bank']))
    raw.validate(manifest, 'BANK', raw_banks.parents(origin, stage, refs))
    expected = dict(stage=stage, coordinate=raw.COORDINATES[stage], role='train',
        rows=parent['counts']['train'], width=128, temperature=2., refs=refs,
        normalization=raw.recipe()['normalization'],
        embedding_export=raw.recipe()['embedding_export'],
        probability_export=raw.recipe()['probability_export'])
    if any(manifest.get(k) != v for k,v in expected.items()) or 'teacher_readout' in manifest:
        raise ValueError('Historical RAW bank definition differs')
    result = dict(r, spec=origin, folder=folder, refs=refs, bank_manifest=manifest,
                  teacher_readout='raw')
    if payloads:
        if cache is None: raise ValueError('Authenticated TRAIN rows required for target reuse')
        if capture_source_snapshot(origin['project'], require_clean=True) != origin['source']:
            raise ValueError('Old teacher source changed')
        state = raw_campaign.terminal(r['receipt']['job_id'])
        if state[1].split()[0] != 'COMPLETED' or state[2] != '0:0':
            raise ValueError('Historical teacher did not complete successfully')
        bank(result, cache, stage)  # Checks every file, shape, value and ordered ID/label join.
    return result


def binding(result):
    return dict(result=file_ref(Path(result['spec']['root'])/('train_'+result['receipt']['stage'])/'result.json'),
        result_sha256=result['receipt']['content_hash'], bank=result['receipt']['files']['bank'],
        bank_sha256=result['bank_manifest']['content_hash'], selected_epoch=result['report']['selected_pass'],
        teacher_readout='raw')


def capture(current, *, arrays=None):
    ref = file_ref(c.RAW_SPEC); parent = raw_parent(ref, current)
    cache = TrainRows(arrays) if arrays is not None else rows(current)
    memo = {}
    models = {s:binding(raw_result(parent, s, payloads=True, cache=cache, memo=memo))
              for s in c.RAW_TEACHERS}
    return c.artifact('RAW_REUSE', parents=dict(population=current['population']['content_hash'],
        raw_spec=parent['content_hash']), spec=ref, models=models)


def check(record, current, *, payloads=False):
    parent = raw_parent(record['spec'], current)
    c.validate(record, 'RAW_REUSE', dict(population=current['population']['content_hash'],
                                       raw_spec=parent['content_hash']))
    if set(record['models']) != set(c.RAW_TEACHERS):
        raise ValueError('Wrong historical teacher inventory')
    cache = rows(current) if payloads else None
    memo = {}
    for stage in c.RAW_TEACHERS:
        result = raw_result(parent, stage, payloads=payloads, cache=cache, memo=memo)
        if binding(result) != record['models'][stage]:
            raise ValueError('Frozen historical teacher changed: '+stage)
    return parent


def resolve(spec, stage, *, payloads=False):
    parent = check(spec['raw_reuse'], spec)
    return raw_result(parent, stage, payloads=payloads, cache=rows(spec) if payloads else None)


def bank(result, cache, stage):
    if stage not in c.teacher_readouts():
        raise PermissionError('M0HLT is an anchor, not a DE000 teacher')
    implementation = raw_banks if stage in c.RAW_TEACHERS else ema_banks if stage == 'OFFLINE' else concat_banks
    value = implementation.Bank(result['folder']/'bank', cache, stage, result['refs'], result['spec'])
    # Original validators authenticate normalizations, probabilities, IDs and
    # labels. Readout identity is an additional mixed-campaign requirement.
    actual = value.manifest.get('teacher_readout', 'raw')
    if actual != c.teacher_readouts()[stage]:
        raise ValueError('Wrong teacher readout: '+stage)
    return value
