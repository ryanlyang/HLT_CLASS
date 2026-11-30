"""Shorter epochs, preserving the full eligible pool and reference occurrences."""
from . import contracts as c


class PrefixSampler:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def draw(self, epoch, *, draws=None):
        draws = c.DRAWS if draws is None else draws
        if type(draws) is not int or not 0 < draws <= c.REFERENCE_DRAWS:
            raise ValueError('Draw prefix must lie within the reference epoch')
        # Generating only `draws` through the old two-vector RNG would move the
        # within-cell RNG stream. Build the full reference order and take a view.
        order = self.original.draw(epoch, draws=c.REFERENCE_DRAWS)
        prefix = order[:draws]
        prefix.flags.writeable = False
        return prefix
