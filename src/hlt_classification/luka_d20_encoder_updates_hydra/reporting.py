"""Saved TRAIN diagnostic measurements; no model loading or inference."""
from pathlib import Path
import numpy as np
from hlt_classification.data.cache_contracts import load_json
from . import contracts as c


def table(spec):
    c.validate(spec,'SPEC');path=Path(spec['root'])/'result.json'
    if path.exists():
        result=load_json(path);c.validate(result,'RESULT')
        if result['parents']['spec']!=spec['content_hash']:raise ValueError('Diagnostic result parent differs')
    print('TRAIN-only; same-checkpoint alternatives, not trained-model performance.')
    print('Median over four fixed balanced global256 batches. Signed cosine: -1 opposed, +1 aligned.')
    print('Model                    Epoch EmbW RecoW  reco/base grad  base/reco cos  reco/base update  update cosine')
    for task,snap in spec['snapshots'].items():
        paths=sorted((Path(spec['root'])/'measurements'/task).glob('*.json'));rows=[]
        for batch,path in enumerate(paths,1):
            value=load_json(path);c.validate(value,'MEASUREMENT')
            if (value['parents']['spec']!=spec['content_hash'] or value['parents']['snapshot']!=snap['content_hash']
                    or value['task']!=task or value['batch']!=batch):raise ValueError('Measurement binding differs')
            rows.append(value['measurement'])
        if not rows:
            print(f'{task:25} {snap["epoch"]:4} no saved measurements yet');continue
        def med(values):
            values=[x for x in values if x is not None]
            return 'null' if not values else f'{float(np.median(values)):.5g}'
        for weight in c.EMBEDDING_WEIGHTS:
            selected=[r['counterfactuals'][str(weight)] for r in rows]
            g=[x['gradients']['encoder'] for x in selected];u=[x['updates']['encoder'] for x in selected]
            print(f'{task:25} {snap["epoch"]:4} {weight:4g} {rows[0]["encoder_reconstruction_weight"]:5.3f}'
                f' {med([x["reconstruction_to_base_norm"] for x in g]):>15}'
                f' {med([x["base_reconstruction_cosine"] for x in g]):>14}'
                f' {med([x["reconstruction_increment_to_base"] for x in u]):>17}'
                f' {med([x["base_with_reconstruction_cosine"] for x in u]):>14}')
        print(f'  {len(rows)}/{c.BATCHES} batches; detailed layer groups, losses and per-rank parity in measurements/{task}/')
    print('Zero reconstruction during its scheduled delay is expected. All updates were discarded.')
