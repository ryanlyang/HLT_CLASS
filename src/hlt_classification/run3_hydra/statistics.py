"""Canonical TRAIN transforms. Chunking bounds temporary FP64 working memory."""
import numpy as np
from .contracts import require


def coordinate(x, valid, standardize=True):
    """Normalize one physical coordinate in place, omitting unsupported targets."""
    require(x.shape == valid.shape and valid.dtype == bool, 'Bad validity mask')
    n = int(valid.sum())
    if not n:
        x.fill(0)
        return dict(count=0, mean=0., scale=1., clipped=0., disabled=True)
    # One column at a time, never a full float64 object table.
    v = x[valid].astype(np.float64)
    require(np.isfinite(v).all(), 'Nonfinite measurement')
    mean, sd = float(v.mean()), float(v.std())
    scale = max(sd, .001)
    if standardize:
        v -= mean
        v /= scale
    clipped = float(np.mean(abs(v) > 5)) if standardize else 0.
    if standardize:
        np.clip(v, -5., 5., out=v)
    x.fill(0)
    x[valid] = v
    return dict(count=n, mean=mean, scale=scale, clipped=clipped, standardized=standardize,
                constant=sd == 0., disabled=False)


def signed_log(x):
    # Exactly log1p on the nonnegative branch. TRAIN contains signed SV chi2 and mass.
    return np.copysign(np.log1p(np.abs(x)), x)
