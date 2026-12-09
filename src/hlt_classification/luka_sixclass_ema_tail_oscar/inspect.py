"""Saved selections, actual training durations and matching RAW/EMA recovery."""
from pathlib import Path
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old, reporting
from hlt_classification.luka_sixclass_ema_ladder_oscar.inspect import print_results as original_print
from . import campaign, contracts as c, artifacts, controls


def results(spec):
    campaign.check(spec, live=False)
    memo = {}
    rows = {s: artifacts.metadata(spec, s, memo) for s in old.STAGES
            if s in ('OFFLINE', 'M0HLT') or (s == 'CONCAT' and (Path(campaign.parent(spec)['root'])/'train_CONCAT/result.json').exists()) or (Path(spec['root'])/('train_'+s)/'result.json').exists()}
    readouts = {}
    for kind in ('normal', 'ema'):
        models = {}
        for stage, row in rows.items():
            populations = row['metrics'][kind]; rec = {}
            for name, pop in populations.items():
                low, high = (rows[a]['metrics'][kind][name] for a in ('M0HLT', 'OFFLINE'))
                rec[name] = {k: reporting.recovery(pop['summary'].get(k), low['summary'].get(k), high['summary'].get(k))
                             for k in ('accuracy', 'macro_ovr_auc')}
                for efficiency in ('R50', 'R30'):
                    rec[name][efficiency] = {cls: reporting.recovery(pop[efficiency][cls].get('rejection'),
                        low[efficiency][cls].get('rejection'), high[efficiency][cls].get('rejection'))
                        for cls in old.CLASS_NAMES[1:]}
            key = 'selected_epoch' if kind == 'normal' else 'ema_selected_epoch'
            models[stage] = dict(selected_epoch=row['report'][key], metrics=populations, recovery_percent=rec)
        readouts[kind] = models
    return c.artifact('RESULTS', parents=dict(spec=spec['content_hash']), readouts=readouts,
        durations={s:dict(full_epochs=r['report']['full_epochs'], reason=r['report'].get('termination', {}).get('reason', 'upstream_result')) for s,r in rows.items()}, parent_anchors=list(c.REUSED),
        matched_ema_anchors=True, teacher_readout='selected_ema', recovery_definition='linear_gap',
        checkpoint_reselection=False, payloads_reverified=False)


def print_results(value):
    print('Fresh UE100 -> DE050 -> DE000; all teacher targets use selected EMA weights.')
    for stage, duration in value['durations'].items():
        print(stage, 'trained epochs:', duration['full_epochs'], 'finish:', duration['reason'])
    original_print(value)


def progress(spec, stage):
    campaign.check(spec, live=False)
    if stage in c.REUSED:
        rows = artifacts.metadata(spec, stage)['report']['validation_history']
    else:
        deps = {t: artifacts.metadata(spec, t) for t in c.TEACHERS[stage]}
        rows, _ = artifacts.history(spec, stage, artifacts.fit_parents(spec, stage, deps), states=False)
    print(stage, '- committed validation checks; no checkpoint reselection')
    print(f'{"Epoch":>6} {"Raw in AUC":>12} {"EMA in AUC":>12} {"Raw full AUC":>13} {"EMA full AUC":>13}')
    for row in rows:
        print(f"{row['cursor']['epoch_fraction']:6.1f} {row['validation']['macro_ovr_auc']:12.8f} "
              f"{row['ema']['validation']['macro_ovr_auc']:12.8f} {row['full_validation']['macro_ovr_auc']:13.8f} "
              f"{row['ema']['full_validation']['macro_ovr_auc']:13.8f}")
    if stage in c.STUDENTS: print('Manual control:', controls.status(spec, stage))
    print('Metadata only; no inference, final-test access, writes or job changes.')
