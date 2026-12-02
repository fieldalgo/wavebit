"""Issues #22 and #23: a uniform tilted uniaxial layer lit dark orders on the first-order path.

A uniform layer is invariant along the plane, so it couples no two orders: at
``orders=(2, 2)`` every order but the specular one is exactly zero, and the specular one is
the ``orders=(0, 0)`` solve. Before 2026-12-02 both issues broke the first property with the
second intact -- #22 (200 um, ``theta = 0.3+0.1j``) put 1.44e3 times the specular amplitude
into dark orders, #23 (ordinary index equal to the substrate's, ``0.2+0.6j``) 1.8 (ETM) and
9.6 (SMM). Both came from one place, the layer's eigendecomposition taken over the whole
``4N x 4N`` operator, which left rounding of 1e-13 in orders an eigenvector has no component
in; #22's round trips *between* orders (74 nepers, which the cap does not bound) and #23's
near-singular matching (condition 1e16) amplified it. The layer is now decomposed order by
order where its operator couples none (``solve_2d_first_order._layer_eig``).

The criteria, and what they rest on:

* dark orders below 1e-13 of the specular amplitude: the same scenes at a real angle, where
  nothing amplifies the rounding, left 4e-14 (#22) and 8e-14 (#23) there before the fix. The
  per-order decomposition leaves exact zeros.
* the specular order against an independent single-order reference
  (``tests/fixtures/rcwa/uniform_tensor_orders``, 50 digits) and against the solver's own
  ``orders=(0, 0)`` solve, within what that single-order solve itself reaches. That is 2.5e-13
  and 9.1e-13 on #22, against data sensitivities (condition times unit round-off) of 3.5e-14
  and 6.3e-13; 4.3e-10 on #23 off the match and 3.6e-10 at it for ETM (sensitivity 1e-10). At
  #23's exact match SMM's own single-order solve is 1.4e-7 off: the cap swaps the ordinary
  wave's pair there and pivots on its zero reflection
  (``docs/theory/rcwa/connecting-algorithms.md`` section 10, "What is left"), a limit within
  one order that this change does not touch and its criterion states.
* a patterned layer still couples orders, and is still decomposed whole: its non-specular
  orders carry light, ETM and SMM agree, and moving the pattern by a quarter period turns each
  order's amplitude by its own phase.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from wavebit import Material, Units, rcwa
import wavebit.rcwa._engine.solve_2d_first_order as first_order

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / 'fixtures' / 'rcwa' / 'uniform_tensor_orders' / 'values.json')
                       .read_text(encoding='utf-8'))
TENSOR_22 = [2.4, 2.4, 3.2 + 0.3j]
TENSOR_23 = [2.25, 2.25, 3.2]
DARK = 1e-13


def problem(principal, theta, thickness, regions=()):
    return rcwa.Problem(
        units=Units(length='nm'),
        stack=rcwa.Stack(period=(2000., 2000.), bottom=Material(2.25), layers=(
            rcwa.Layer(thickness=thickness, background=Material(principal).rotated(0.6, 'y'),
                       regions=regions),)),
        excitation=rcwa.Excitation(wavelength=730., sources=(rcwa.PlaneWave(theta=theta,
                                                                              phi=0.19),)))


def run(scene, orders, algorithm):
    return rcwa.run(scene, numerics=rcwa.Numerics(orders=(orders, orders), algorithm=algorithm,
                                                  formulation='first_order'))


def amplitudes(result):
    """``(4, n_v, n_u)``: reflected s, p and transmitted s, p amplitudes per order."""
    return np.stack([np.asarray(v)[0] for side in (result.reflection, result.transmission)
                     for v in (side.amplitude_ratio_s, side.amplitude_ratio_p)])


def specular_and_dark(scene, algorithm):
    """(the ``(2, 2)`` specular column, the largest other order, the ``(0, 0)`` column)."""
    full = amplitudes(run(scene, 2, algorithm)).reshape(4, -1)
    single = amplitudes(run(scene, 0, algorithm)).reshape(4)
    centre = full.shape[1] // 2
    return full[:, centre], np.max(np.abs(np.delete(full, centre, axis=1))), single


def relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# (scene, specular-vs-(0, 0) bound for ETM, for SMM). Measured after the fix on Linux x86-64
# OpenBLAS: 1.2e-15 / 5.3e-16 (#22), 1.3e-10 / 1.8e-7 (#23 at the match), 1.7e-12 / 1.4e-11
# (1e-10 off it), 1.5e-10 / 1.3e-12 (1e-6 off it).
CASES = {
    '22_20um': ((TENSOR_22, 0.3 + 0.1j, 2e4), 1e-11, 1e-11),
    '22_200um': ((TENSOR_22, 0.3 + 0.1j, 2e5), 1e-11, 1e-11),
    '22_200um_real': ((TENSOR_22, 0.3, 2e5), 1e-11, 1e-11),
    '23_match': ((TENSOR_23, 0.2 + 0.6j, 1e4), 2e-9, 1e-6),
    '23_plus_1e-10': (([2.25 * (1 + 1e-10)] * 2 + [3.2], 0.2 + 0.6j, 1e4), 1e-10, 1e-10),
    '23_minus_1e-10': (([2.25 * (1 - 1e-10)] * 2 + [3.2], 0.2 + 0.6j, 1e4), 1e-10, 1e-10),
    '23_plus_1e-6': (([2.25 * (1 + 1e-6)] * 2 + [3.2], 0.2 + 0.6j, 1e4), 2e-9, 2e-9),
    '23_match_real': ((TENSOR_23, 0.2, 1e4), 1e-12, 1e-12),
}


@pytest.mark.parametrize('algorithm', ['etm', 'smm'])
@pytest.mark.parametrize('case', list(CASES))
def test_a_uniform_layer_keeps_every_other_order_dark(case, algorithm):
    scene, etm_bound, smm_bound = CASES[case]
    specular, dark, single = specular_and_dark(problem(*scene), algorithm)
    assert dark <= DARK * np.max(np.abs(single)), dark
    assert relative(specular, single) < (etm_bound if algorithm == 'etm' else smm_bound)


# Bounds against the independent reference, by case and algorithm; the measured values are in
# the module docstring and in tests/fixtures/rcwa/uniform_tensor_orders/README.md.
REFERENCE_BOUNDS = {
    '22_200um_complex': (1e-11, 1e-11),
    '22_200um_real': (1e-11, 1e-11),
    '23_match_complex': (2e-9, 1e-6),
    '23_detuned_1e-6_complex': (2e-9, 2e-9),
    '23_match_real': (1e-12, 1e-12),
}


@pytest.mark.parametrize('orders', [0, 2])
@pytest.mark.parametrize('algorithm', ['etm', 'smm'])
@pytest.mark.parametrize('row', REFERENCE['rows'], ids=[r['name'] for r in REFERENCE['rows']])
def test_the_specular_order_against_an_independent_single_order_solve(row, algorithm, orders):
    principal = [complex(*v) for v in row['principal']]
    theta = complex(*row['theta'])
    result = run(problem(principal, theta.real if theta.imag == 0 else theta, row['thickness']),
                 orders, algorithm)
    k0 = 2 * np.pi / REFERENCE['wavelength']
    centre = orders, orders
    k_par = np.asarray(result.reflection.k_parallel)[0][centre] / k0
    assert np.max(np.abs(k_par - [complex(*v) for v in row['k_parallel']])) < 1e-15
    xyz = np.concatenate([np.asarray(side.amplitude_ratio_xyz)[0][centre]
                          for side in (result.reflection, result.transmission)])
    reference = np.array([complex(*v) for v in row['values']])
    bound = REFERENCE_BOUNDS[row['name']][algorithm == 'smm']
    assert relative(xyz, reference) < bound


@pytest.mark.parametrize('algorithm', ['etm', 'smm'])
@pytest.mark.parametrize('case', ['22_200um', '23_match'])
def test_the_whole_decomposition_lights_dark_orders(monkeypatch, case, algorithm):
    """The control: ``eig`` over the whole operator again, the decomposition before the fix.

    1.44e3 (#22, both algorithms), 1.8 (#23, ETM) and 9.6 (#23, SMM) of the specular amplitude
    on Linux x86-64 OpenBLAS; the issues reported 4.9e3, 16 and 19 on macOS arm64.
    """
    monkeypatch.setattr(first_order, '_layer_eig', lambda xp, M, n: first_order.eig(M))
    specular, dark, single = specular_and_dark(problem(*CASES[case][0]), algorithm)
    assert dark > 1e-3 * np.max(np.abs(single))


def test_only_an_operator_with_no_coupling_between_orders_is_split():
    """The split is exact: a uniform operator in per-order blocks, any coupling the whole one."""
    rng = np.random.default_rng(22)
    n = 9
    M = np.zeros((4 * n, 4 * n), complex)
    for i in range(n):
        idx = [i, n + i, 2 * n + i, 3 * n + i]
        M[np.ix_(idx, idx)] = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    lam, psi = first_order._layer_eig(np, M, n)
    order = np.arange(4 * n) % n
    for k in range(4 * n):
        own = order[np.argmax(np.abs(psi[:, k]))]
        assert np.all(psi[order != own, k] == 0)
    assert np.max(np.abs(M @ psi - psi * lam)) < 1e-13 * np.max(np.abs(M))
    coupled = M.copy()
    coupled[0, n + 1] = 1e-300                       # one coupling, however small
    whole = np.linalg.eig(coupled)
    got = first_order._layer_eig(np, coupled, n)
    assert np.array_equal(got[0], whole[0]) and np.array_equal(got[1], whole[1])


def patterned(theta, thickness, shift=0.):
    region = rcwa.Region(geometry=rcwa.Rectangle(center=(shift, 0.), size=(800., 900.)),
                         material=Material(6.25))
    return problem(TENSOR_22, theta, thickness, regions=(region,))


@pytest.mark.parametrize('theta', [0.3, 0.3 + 0.1j])
def test_a_patterned_layer_still_couples_orders(monkeypatch, theta):
    """A rectangle in the same tilted layer: orders couple, and the layer is decomposed whole."""
    calls = []
    layer_eig = first_order._layer_eig

    def recorded(xp, M, n):
        lam, psi = layer_eig(xp, M, n)
        whole = first_order.eig(M)
        calls.append(np.array_equal(np.asarray(lam), np.asarray(whole[0]))
                     and np.array_equal(np.asarray(psi), np.asarray(whole[1])))
        return lam, psi
    monkeypatch.setattr(first_order, '_layer_eig', recorded)
    etm = amplitudes(run(patterned(theta, 2e4), 2, 'etm'))
    smm = amplitudes(run(patterned(theta, 2e4), 2, 'smm'))
    assert calls and all(calls)
    lit = np.max(np.abs(np.delete(etm.reshape(4, -1), 12, axis=1)))
    assert lit > 1e-2 * np.max(np.abs(etm))
    assert relative(etm, smm) < 1e-10

    # A pattern moved by a quarter period along x turns order u by exp(-i u pi / 2), and leaves
    # every modulus; the transmitted and reflected columns alike.
    moved = amplitudes(run(patterned(theta, 2e4, shift=500.), 2, 'etm'))
    u = np.arange(-2, 3)
    phase = np.exp(-1j * u * np.pi / 2)[None, None, :]
    assert relative(moved, etm * phase) < 1e-9


def test_a_traced_uniform_layer_keeps_dark_orders_dark():
    """Under ``jax.jit`` no entry of the operator can be read; the traced selection takes the
    per-order decomposition where the traced operator holds the zeros. Before it the jitted #22
    scene was 4.7e2 off the eager one."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from wavebit.rcwa._factory import rcwa as legacy

    def solver(backend, theta):
        s = legacy(backend=backend, wavelength=730., period=(2000., 2000.), thickness=[2e5],
                   truncation_order=(2, 2), theta=theta, phi=.19, psi=0., factorization='li',
                   top=1., bot=2.25, layer_algorithm='ETM',
                   structure=[dict(background=Material(TENSOR_22).rotated(0.6, 'y'), shapes=[])])
        s.formulation = 'first_order'
        return s
    frozen = solver('numpy', 0.3 + 0.1j).freeze_geometry()

    def reflected(backend, t):
        r = solver(backend, t + 0.1j).solve(geometry=frozen, auto_detune=False)
        xp = jnp if backend == 'jax' else np
        return xp.stack([xp.ravel(r.s_inc.r_s), xp.ravel(r.s_inc.r_p)])

    eager = reflected('numpy', 0.3)
    traced = np.asarray(jax.jit(lambda t: reflected('jax', t))(jnp.asarray(0.3)))
    centre = traced.shape[1] // 2
    assert np.max(np.abs(np.delete(traced, centre, axis=1))) <= DARK * np.max(np.abs(traced))
    assert relative(traced, eager) < 1e-11
