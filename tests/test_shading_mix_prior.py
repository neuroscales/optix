"""Per-axis smoothness and full-resolution order of the gamma-mixture flat."""

import math

import pytest
import torch

from optix.basis import dct_bending
from optix.models import random_sensor, simulate_gamma_mixture, simulate_sensor
from optix.shading.mix import GammaMixture
from optix.shading.mix._model import MAX_THETA


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _kappa(n, k):
    j = torch.arange(k, dtype=torch.float64)
    return 2 - 2 * torch.cos(math.pi * j / n)


def _data(flat, nframe=40, seed=0):
    spatial = tuple(flat.shape)
    sensor = random_sensor(
        spatial, offset=100.0, offset_sd=2.0, read_sd=2.0, gain=2.0,
        seed=seed, dtype=torch.float64,
    )  # fmt: skip
    draw = simulate_gamma_mixture(
        (nframe, *spatial), (300.0,), (6.0,), concentration=(4.0, 1.0),
        seed=seed, dtype=torch.float64,
    )  # fmt: skip
    data = simulate_sensor(flat * draw.signal / 2.0, sensor, seed=seed + 1)
    return data.round().to(torch.float64)


def _model(est, data):
    raw, layout = est._split(data)
    return est._model(
        raw, layout, est._backend(data),
        alpha=est._prior_alpha(est._backend(data)), gain=2.0,
    )  # fmt: skip


# -- dct_bending weights --
def test_bending_weight_matches_analytic():
    shape, k = (9, 7), (5, 4)
    ky, kx = _kappa(9, 5)[:, None], _kappa(7, 4)[None, :]
    plain = dct_bending(shape, k, order=2, dtype=torch.float64)
    torch.testing.assert_close(plain, (ky + kx) ** 2)
    one = dct_bending(
        shape, k, order=2, weight=(1.0, 0.0), dtype=torch.float64
    )
    torch.testing.assert_close(one, (ky**2).expand(5, 4))
    w = dct_bending(shape, k, order=2, weight=(2.0, 3.0), dtype=torch.float64)
    torch.testing.assert_close(w, (2 * ky + 3 * kx) ** 2)
    same = dct_bending(shape, k, order=2, weight=2.0, dtype=torch.float64)
    torch.testing.assert_close(same, 4 * plain)
    with pytest.raises(ValueError):
        dct_bending(shape, k, weight=(1.0, -1.0))
    with pytest.raises(ValueError):
        dct_bending(shape, k, weight=(1.0,))


# -- penalty of the fit --
def test_per_axis_lam_penalty():
    data = _data(torch.ones(10, 8), nframe=4)
    ky, kx = _kappa(10, 4)[:, None], _kappa(8, 3)[None, :]
    scalar = _model(GammaMixture(order=(4, 3), lam=2.5), data)
    assert scalar.prior.lam == 2.5
    torch.testing.assert_close(scalar.bending.double(), (ky + kx) ** 2)
    pair = _model(GammaMixture(order=(4, 3), lam=(4.0, 0.0)), data)
    assert pair.prior.lam == 1.0
    torch.testing.assert_close(pair.bending.double(), (4 * ky**2).expand(4, 3))
    # (λ, λ) is the scalar λ
    both = _model(GammaMixture(order=(4, 3), lam=(2.5, 2.5)), data)
    torch.testing.assert_close(
        both.prior.lam * both.bending, scalar.prior.lam * scalar.bending
    )
    # coefficients constant along y are unpenalised
    assert (pair.bending[0] == 0).all() and (pair.bending[1:] > 0).all()


@pytest.mark.parametrize("lam", [-1.0, (1.0,), (1.0, -2.0)])
def test_lam_invalid(lam):
    with pytest.raises(ValueError):
        GammaMixture(lam=lam)._lam()


def test_unpenalised_axis_is_not_smoothed():
    # columns alternate by ±25 %: the highest frequency along x
    h, w = 8, 10
    sign = torch.tensor([(-1.0) ** x for x in range(w)], dtype=torch.float64)
    flat = (0.25 * sign).exp().expand(h, w).clone()
    data = _data(flat, nframe=60)
    kw = dict(nclass=1, gain=2.0, order=(2, math.inf), max_iterations=40)
    free = GammaMixture(lam=(1e4, 0.0), **kw).fit(data)
    stiff = GammaMixture(lam=(1e4, 1e4), **kw).fit(data)
    est = free.estimates["shading"].flat.double().log()
    amp_free = (est * sign).mean().item()
    amp_stiff = (stiff.estimates["shading"].flat.double().log() * sign).mean()
    assert free.theta_.shape[-2:] == (2, w)
    assert abs(amp_free - 0.25) < 0.05
    assert abs(amp_stiff.item()) < 0.05


# -- order 0 / inf --
@pytest.mark.parametrize("order", [0, math.inf, (0, float("inf"))])
def test_full_order_resolves_to_shape(order):
    data = _data(torch.ones(9, 7), nframe=20)
    est = GammaMixture(nclass=1, gain=2.0, order=order, max_iterations=3)
    assert _model(est, data).param.theta.shape == (9, 7)
    est.fit(data)
    assert est.theta_.shape[-2:] == (9, 7)
    assert torch.isfinite(est.estimates["shading"].flat).all()


def test_mixed_order_resolves_one_axis():
    data = _data(torch.ones(9, 7), nframe=4)
    est = GammaMixture(order=(3, 0))
    assert _model(est, data).param.theta.shape == (3, 7)


@pytest.mark.parametrize("order", [2.5, -1, (1, 2, 3)])
def test_order_invalid(order):
    with pytest.raises(ValueError):
        GammaMixture(order=order)._order()


def test_full_order_too_large_raises():
    n = int(math.isqrt(MAX_THETA)) + 1
    data = _data(torch.ones(n, n), nframe=2)
    with pytest.raises(ValueError, match="coefficients"):
        _model(GammaMixture(order=math.inf), data)
