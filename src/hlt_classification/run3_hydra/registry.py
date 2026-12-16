"""Frozen ordered design. Never derive optimizer or loss order from sorted JSON."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from ..run3_pilot import sampling, contracts as pilot


PIN = '7dc77f8f90fe380dfe35e9ec6f0920ebc0ed223e1317d000571952da20482208'
PLACEMENT_CONTRACT = 'SCOUTING_RUN3_HYDRA_PLACEMENT/v2'
REPLAY_FIELDS = ('ece15', 'brier', 'cross_entropy')
REPLAY_EPS = 8 * 2.0**-52
CORE = ('OFFLINE', 'CONCAT', 'DE050')
LADDER = (*CORE, 'M0HLT')
CORRECTIONS = ('JOINT', 'FROZEN', 'MULTI', 'CONTEXT')
FROZEN = CORRECTIONS[1:]
LOCAL = ('disk', 'annuli')
SUMMARY = ('sv_summary', 'extended_summary', 'histograms')
MULTI = ('MULTI.measurement', 'MULTI.layers', 'MULTI.appended', 'MULTI.vertex')
QUERY = tuple(f'Q07.q{i}' for i in range(6))
SLOTS = {k: {'E': 128} for k in (*LADDER, 'EXTRA', 'SCOUT_SV', 'SCOUT_SV_MATCH', 'T02', 'T06')}
SLOTS.update(COMMON={}, JOINT={'E': 64}, FROZEN={'E': 64, 'D': 128, 'z0': 6},
             CONTEXT={'E': 64, 'D': 128}, Q07={q.split('.')[1]: 128 for q in QUERY},
             MULTI={**{k.split('.')[1]: 32 for k in MULTI}, 'D': 128})
WIDTH = {p+'.'+k: d for p, slots in SLOTS.items() for k, d in slots.items()}
WIDTH.update({'OFFLINE.duplicate': 128, 'OFFLINE_COMMON.Z': 6, 'FROZEN.Z': 6})
PROBES = (1, 3, 8, 15)


def unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return out


def design():
    return json.loads(Path(__file__).with_name("registry.json").read_bytes(), object_pairs_hook=unique)


@dataclass(frozen=True)
class FitSpec:
    name: str
    role: str
    view: str
    parents: tuple[str, ...]
    terms: tuple[tuple[str, Fraction], ...]

    @property
    def student(self):
        return self.role == 'student'

    @property
    def physical(self):
        return next((k for k, _ in self.terms if k in LOCAL + SUMMARY or k.startswith('S.')), None)

    def record(self):
        return dict(name=self.name, role=self.role, view=self.view, parents=list(self.parents),
                    terms=[[k, str(w)] for k, w in self.terms], slots=list(SLOTS.get(self.name, {}).items()),
                    base='DE000' if self.student else self.name, seed=12345)


def expand(terms):
    for k, w in terms.items():
        group = {'MULTI.four': MULTI, 'Q07.q0..5': QUERY}.get(k, (k,))
        for name in group:
            yield name, Fraction(w) / len(group)


def compile_registry(value=None, seed=12345):
    value = design() if value is None else value
    encoded = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
    if sha256(encoded).hexdigest() != PIN or seed != value['seed']:
        raise ValueError('Unknown Run 3 design, term order or seed')
    fits = {}
    for name, deps in value['producers'].items():
        view = pilot.VIEWS.get(name, name.lower())
        fits[name] = FitSpec(name, 'producer', view, tuple(deps), ())
    for name, (deps, terms) in value['students'].items():
        fits[name] = FitSpec(name, 'student', 'scouting', CORE + tuple(deps), tuple(expand(terms)))
    done = set()
    for fit in fits.values():
        if not set(fit.parents) <= done or any(fits[p].student for p in fit.parents):
            raise ValueError('Invalid predecessor')
        done.add(fit.name)
    if len(fits) != 60 or set(SLOTS) != set(value['producers']):
        raise ValueError('Invalid fit inventory')
    return fits


FITS = compile_registry()


def recipe(mini=False):
    cfg = sampling.recipe('mini' if mini else 'pilot')
    cfg.update(design=design()['design'], precision='fp32', devices=4, global_batch=128,
               views={k: v.view for k, v in FITS.items()},
               teachers={k: list(v.parents) for k, v in FITS.items()},
               initialization='r3h-v1', probes=list(PROBES), devices_per_node=4,
               targets='measured-v2-signed-sv-chi2', algorithm='scouting-hydra/v2',
               gpu=PLACEMENT_CONTRACT, activation_offload=['CONCAT'],
               metric_replay=dict(contract='SCOUTING_RUN3_HYDRA_METRIC_REPLAY/v1',
                                  sealed_fields=list(REPLAY_FIELDS), max_scaled_error=REPLAY_EPS),
               strict_determinism=True, bootstrap=2000, increment_ramp_epochs=3)
    return cfg
