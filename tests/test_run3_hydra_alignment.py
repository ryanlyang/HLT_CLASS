"""Boundary and no-leak controls for the two Scouting-frame supervision paths."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_run3_hydra_cycle import fixture, index, store
from hlt_classification.run3_hydra import registry, students, targets, views


def test_match_eligibility_at_native_boundaries(monkeypatch):
    a = fixture(2)
    # Insert a neutral between charged rows. Assignment is in merged order.
    for k in a:
        if k.startswith('scoutpfcand_'):
            a[k] = [row[[0, 3, 1, 2]] for row in a[k]]
    matches = iter(([0, -1, 0, 2], [0, -1, 1, -1]))
    def assigned(*args):
        return SimpleNamespace(native_offline_index=np.array(next(matches)))
    monkeypatch.setattr(views.pilot.FullCardinalitySalienceMatcher, 'match', assigned)
    # Isolate the acceptance test from FP32 p4 roundoff at exactly 0.05.
    eta = iter(([0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [.05, .049, 0.]))
    def geometry(v):
        return np.ones(len(v)), np.array(next(eta)), np.zeros(len(v))
    monkeypatch.setattr(views, 'geometry', geometry)
    matched, audit = views.match(a)
    assert audit[:, :3, 0].tolist()==[[4, 2, 1], [3, 4, 1]]
    assert not audit[:, 3:].any()
    assert matched[:, :3, 11].tolist()==[[1, 0, 0], [0, 1, 0]]
    assert not matched[matched[:, :, 11]==0].any()
    # Track 0 is in the ordinary prefix despite its measured lost-track bit.
    assert matched[0, 0, 0]==1
    assert audit[1, 1, 1]==pytest.approx(.049)


def test_annulus_boundaries_and_duplicate_tracks(monkeypatch):
    a = fixture(1)
    a['cpfcandlt_btagSip3dSig'][0][:] = 50.
    g = views.pilot.scouting(a)
    # Geometry calls use Scouting C, Offline F (appended first), and SV in order.
    # Set equal eta for the two ordinary tracks to ensure both count.
    distances = iter(([0., .05, .1], [.1, .05, .05], [.05, .2]))
    def geometry(v):
        eta = np.zeros(v.shape[:2])
        x = next(distances)
        eta[0, :len(x)] = x
        return np.ones_like(eta), eta, np.zeros_like(eta)
    monkeypatch.setattr(views, 'geometry', geometry)
    rows = targets.spatial(a, g, 'annuli')
    assert rows['valid'].sum()==3
    zero = rows['values'][0, 0].reshape(3, 3)
    assert zero[:, 0].tolist()==[0, 1, 0]
    np.testing.assert_allclose(np.expm1(zero[:, 1]), [0, 2, 1])
    np.testing.assert_allclose(np.expm1(zero[:, 2]), [0, 0, 1])
    assert rows['values'][0, 1, 0]==1


def test_match_zero_projection_and_post_projection_mask():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    plain = registry.FITS['SCOUT_SV']
    enriched = registry.FITS['SCOUT_SV_MATCH']
    a = students.build_fit(plain).eval()
    b = students.build_fit(enriched).eval()
    batch = store(enriched, index('train', 8), small=False).batch(np.arange(8), 'cpu')
    with torch.no_grad():
        row = batch['side']['matched']
        baseline = a(groups=batch['groups'], side={}, target={})
        row[:, :, 11] = 1
        assert torch.equal(b(**batch)['logits'], baseline['logits'])
        b.net.extra[-1].bias.copy_(torch.linspace(-1, 1, 128))
        assert not torch.equal(b(**batch)['logits'], baseline['logits'])
        row[:, :, 11] = 0
        assert torch.equal(b(**batch)['logits'], baseline['logits'])
        assert torch.equal(b(**batch)['E'], baseline['E'])
