"""Unchanged metrics and independent normal/EMA selection."""
from hlt_classification.luka_sixclass_wide_b256_oscar.reporting import (
    evaluate_probabilities, binary_hbb, validate_roles, validate_hbb, hbb_selected,
    recovery, rejection, metrics as original_metrics)
from . import contracts as c


def metrics(*args, readout, **kwargs):
    if readout not in ('normal','ema'):raise ValueError('Unknown readout')
    value = original_metrics(*args, **kwargs)
    fields = {k:v for k,v in value.items() if k not in ('contract','schema_version','content_hash',*c.FLAGS)}
    return c.artifact('METRICS',readout=readout, **fields)
