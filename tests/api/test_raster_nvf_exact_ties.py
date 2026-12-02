"""A raster's NVF normal field reads *exact equality* between neighbouring pixels (#129).

``factorization='nvf'`` builds its normal field from the interface mask, the pixels that differ
from a 4-neighbour (``eps != roll(eps)``), and ``'contour'``, ``'spectral'`` and ``'smooth'``
also read the number of distinct values: three or more delegate to ``'distance'``. Both are
exact comparisons. A pixel that leaves a tie by any amount, 1e-12 relative included, becomes an
interface of its own and the field is rebuilt around it. So ``sum R`` as a function of one
pixel's value is smooth on each side of a tie and the two sides share one limit, but the value
*at* the tie is not that limit: the jump does not shrink with the perturbation.

These tests pin that contract as documented in ``docs/guide/common/autodiff.md`` (exact ties
under NVF) and ``docs/theory/rcwa/nvf-normal-methods.md`` (exact ties): what is discontinuous,
what is not, what a preparation refuses, and that a derivative taken off a tie is the slope of
the answer the run returns. A change that makes the solve continuous through a tie fails the
first test on purpose; update both pages with it.

8 x 8 raster, centred 4 x 4 block of eps 12.25 in air, 400 nm cell, 150 nm thick, 900 nm,
p-polarized normal incidence, ``orders=(3, 3)`` (the jump is 4.7% under ``'distance'`` and
22% under ``'contour'`` there; at ``orders=(8, 8)`` it is 0.26% and 5.8%).
"""
from importlib.util import find_spec

import numpy as np
import pytest

from wavebit import Units, rcwa
from wavebit.errors import IncompatibleProblemError

#: ``'contour'`` needs the optional contourpy dependency; skip its cases without it.
needs_contourpy = pytest.mark.skipif(
    find_spec('contourpy') is None,
    reason="raster_normal_method='contour' needs the optional contourpy dependency")
CONTOUR = pytest.param('contour', marks=needs_contourpy)

ORDERS = (3, 3)
PIXEL = (2, 3)       # on the block's top edge; its neighbour (3, 3) is interior


def pattern(t=0.0, *, whole_block=False, start=12.25, xp=np):
    """The raster with pixel ``PIXEL`` (or, ``whole_block``, every block pixel) times ``1 + t``."""
    base = np.ones((8, 8), dtype=complex)
    base[2:6, 2:6] = 12.25
    select = np.zeros((8, 8))
    if whole_block:
        select[2:6, 2:6] = 1.0
    else:
        base[PIXEL] = start
        select[PIXEL] = 1.0
    if xp is np:
        return base + select * base * t
    return xp.asarray(base) + xp.asarray(select * base) * t


def problem(epsilon):
    return rcwa.Problem(
        units=Units(length='nm'),
        stack=rcwa.Stack(period=(400., 400.), layers=(rcwa.Layer(thickness=150., epsilon=epsilon),)),
        excitation=rcwa.Excitation(wavelength=900., sources=(rcwa.PlaneWave(polarization='p'),)))


def numerics(method):
    if method == 'li':
        return rcwa.Numerics(orders=ORDERS, factorization='li')
    return rcwa.Numerics(orders=ORDERS, factorization='nvf', raster_normal_method=method)


def reflectance(epsilon, method):
    return float(np.sum(rcwa.run(problem(epsilon), numerics=numerics(method)).R))


@pytest.mark.parametrize('method, jump', [('distance', 4e-2), pytest.param('contour', 2e-1, marks=needs_contourpy)])
def test_nvf_at_an_exact_tie_is_not_the_limit_of_either_side(method, jump):
    at = reflectance(pattern(0.0), method)
    above, below = (reflectance(pattern(t), method) for t in (1e-12, -1e-12))
    further = reflectance(pattern(1e-8), method)
    # The two sides share one limit, reached at O(t) ...
    assert abs(above - below) < 1e-12
    assert abs(further - above) < 1e-8
    # ... and the tie is not it: a 1e-12 split moves R by a fixed fraction.
    assert abs(above - at) / at > jump


@needs_contourpy
def test_contour_off_a_tie_answers_as_distance_does():
    """Three distinct values delegate ``'contour'`` to ``'distance'``: once split, they agree."""
    split = pattern(1e-12)
    assert reflectance(split, 'contour') == pytest.approx(reflectance(split, 'distance'), rel=1e-12)


def test_li_is_continuous_through_the_tie():
    at = reflectance(pattern(0.0), 'li')
    for t in (1e-12, -1e-12, 1e-8):
        assert abs(reflectance(pattern(t), 'li') - at) < 10 * abs(t) + 1e-14


@pytest.mark.parametrize('method', ['distance', CONTOUR])
def test_a_change_that_keeps_every_tie_is_continuous(method):
    """Scaling a whole equal-valued block moves no interface: R moves at O(t)."""
    at = reflectance(pattern(0.0, whole_block=True), method)
    for t in (1e-12, -1e-12, 1e-8):
        assert abs(reflectance(pattern(t, whole_block=True), method) - at) < 10 * abs(t) + 1e-14


@pytest.mark.parametrize('method', ['distance', CONTOUR])
def test_a_pixel_that_starts_distinct_is_continuous(method):
    """Already its own phase (12.25 * 1.1): no tie to break, R moves at O(t)."""
    start = 12.25 * 1.1
    at = reflectance(pattern(0.0, start=start), method)
    for t in (1e-12, -1e-12, 1e-8):
        assert abs(reflectance(pattern(t, start=start), method) - at) < 10 * abs(t) + 1e-14


@pytest.mark.parametrize('prepared_at, run_at', [(0.0, 1e-12), (1e-12, 0.0)])
def test_a_preparation_refuses_to_split_or_merge_a_tie(prepared_at, run_at):
    prepared = rcwa.prepare(problem(pattern(prepared_at)), numerics=numerics('distance'))
    with pytest.raises(IncompatibleProblemError) as error:
        prepared.run(problem(pattern(run_at)))
    assert error.value.issue.code == 'prepared.topology'


def test_a_preparation_off_the_tie_runs_on_the_same_side():
    prepared = rcwa.prepare(problem(pattern(1e-12)), numerics=numerics('distance'))
    ran = float(np.sum(prepared.run(problem(pattern(1e-4))).R))
    assert ran == pytest.approx(reflectance(pattern(1e-4), 'distance'), rel=1e-12)


def autograd(t, method):
    """``d(sum R)/dt`` by PyTorch autograd through ``rcwa.run``."""
    torch = pytest.importorskip('torch')
    live = torch.tensor(t, dtype=torch.float64, requires_grad=True)
    torch.sum(rcwa.run(problem(pattern(live, xp=torch)), numerics=numerics(method),
                       backend='torch').R).backward()
    return float(live.grad)


def central(t, h, method):
    return (reflectance(pattern(t + h), method) - reflectance(pattern(t - h), method)) / (2 * h)


@pytest.mark.parametrize('method', ['distance', CONTOUR])
def test_the_value_derivative_off_a_tie_is_the_slope_of_the_run(method):
    """At ``t = 1e-3``, against a central difference that stays on that side of the tie."""
    assert autograd(1e-3, method) == pytest.approx(central(1e-3, 1e-5, method), rel=1e-6)


@pytest.mark.parametrize('method', ['distance', CONTOUR])
def test_the_value_derivative_at_a_tie_is_the_tied_fields_slope(method):
    """At the tie the derivative holds the tied field; a difference across it measures the split one.

    10.6% apart under ``'distance'`` and 0.35% under ``'contour'`` at these orders (2.9% and
    0.74% at ``orders=(8, 8)``). Neither is wrong for what it measures: no difference quotient
    of the run reproduces the derivative at a tie.
    """
    at, across = autograd(0.0, method), central(0.0, 1e-6, method)
    assert abs(at - across) / abs(across) > 1e-3
