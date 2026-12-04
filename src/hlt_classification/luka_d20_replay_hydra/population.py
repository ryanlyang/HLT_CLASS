"""Authenticate the original scalar selection; never rebuild or write its root."""
from pathlib import Path
from hlt_classification.luka_balanced_reconstruction_hydra import population as original
from . import contracts as c

selections=original.selections


def load(dataset,folder):
    if Path(dataset)!=Path(c.DATASET):raise PermissionError('Use the frozen paired dataset')
    return original.load(dataset,Path(c.PARENT)/'population')
