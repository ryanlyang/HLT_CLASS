"""Apply the exact historical qualified TRAIN record, retaining its old identity."""
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.luka_balanced_reconstruction_hydra import normalization as donor,contracts as original
from . import contracts as c

policy=donor.policy
validate=donor.validate
choose=donor.choose


def qualified(spec):
    value=load_json(Path(spec['root'])/'normalization/qualified.json')
    return validate(value,spec,expected_hash=c.NORMALIZATION_HASH)
