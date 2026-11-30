"""Reuse identical HLT view construction; publish under the new spec."""
from hlt_classification.luka_sixclass_wide_b256_oscar import views as original
from . import contracts as c


def load(spec, stage, loaded, *, workers=None):
    c.main_policy(stage)
    caches, proof = original.load(spec, stage, loaded, workers=workers)
    fields = {k:v for k,v in proof.items() if k not in ('contract','schema_version','content_hash',*c.FLAGS)}
    return caches, c.artifact('VIEW_BUILD', **fields)
