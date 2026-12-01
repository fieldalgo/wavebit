"""The lattice-sum normal measure: a field with no length of the cell in it.

``material_projector_fields(..., lattice_sum=True)`` weighs every periodic image of every
interface interval by ``1/r**4``. :mod:`wavebit.rcwa._engine.integrated_normal` evaluates that
as a closed-form near part inside a radius plus a reciprocal-lattice series. The tests check
each part against quadrature of its definition, the whole against a direct sum over images,
and the two properties the measure exists for: neither the near radius nor the cell the
structure is written in enters the answer.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning, quad
from scipy.special import j0

from tests.rcwa.test_integrated_normal import _box_pair
from tests.rcwa.test_integrated_normal_live_pairs import SCENES, fields
from wavebit.rcwa._engine import boundary as b
from wavebit.rcwa._engine import integrated_normal as inormal

ORDER = inormal._WINDOW_ORDER


def window(u):
    """``1/u**2`` to order ``ORDER`` about ``u = 1``: what the far part takes inside the radius."""
    return sum((j + 1) * (1 - u) ** j for j in range(ORDER + 1))


# ------------------------------------------------------------------ the two parts


def transform_by_quadrature(x):
    """``g(x)`` from its definition. ``J0(z) = (2/pi) integral_0^(pi/2) cos(z sin(theta))``
    turns the tail into Fourier integrals over a half line, which QUADPACK integrates as
    such."""
    inner = quad(lambda t: window(t * t) * j0(x * t) * t, 0, 1, epsabs=1e-13, epsrel=1e-13,
                 limit=400)[0]

    def over_t(theta):
        omega = x * math.sin(theta)
        if omega < 1e-9:
            return 0.5
        return quad(lambda t: t**-3, 1, np.inf, weight="cos", wvar=omega, epsabs=1e-13,
                    limit=400)[0]

    with warnings.catch_warnings():
        # QUADPACK reports the cycles it could not extrapolate to 1e-13; 2e-9 is asked below
        warnings.simplefilter("ignore", IntegrationWarning)
        outer = (2 / math.pi) * quad(over_t, 0, math.pi / 2, epsabs=1e-12, epsrel=1e-12,
                                     limit=400)[0]
    return 2 * math.pi * (inner + outer)


@pytest.mark.parametrize("x", [0.0, 0.3, 4.9, 5.0, 5.1, 7.5, 20.0, 39.9, 59.9, 65.0, 79.9])
def test_the_far_transform_is_the_transform_of_the_far_kernel(x):
    got = float(inormal._far_transform(np, np.array([x]))[0])
    assert got == pytest.approx(transform_by_quadrature(x), abs=2e-9)


def test_the_far_transform_starts_at_its_mean_and_ends_at_its_reach():
    reach = inormal._SERIES_REACH
    ends = inormal._far_transform(np, np.array([0.0, reach, reach + 0.01, 10 * reach]))
    # the kernel's integral over the plane, in units of the radius
    assert ends[0] == pytest.approx((ORDER + 2) * math.pi, abs=1e-12)
    # eleven decades down where the series stops, and nothing kept beyond
    assert abs(ends[1]) < 1e-11 * ends[0]
    assert ends[2] == 0.0 and ends[3] == 0.0


@pytest.mark.parametrize(
    "point", [(0.15, 0.23), (0.7, 0.7), (0.1, -0.00000001), (0.9, 0.4), (0.9, 0.4000000001)]
)
def test_the_near_mass_is_the_integral_of_the_kernel_less_its_window(point):
    a = np.array([[0.1, 0.2], [0.3, 0.5], [-0.3, -0.2]])
    e = np.array([[0.4, 0.1], [0.2, -0.5], [0.5, 0.6]])
    p = np.array([point])
    mass, scale = inormal._interval_mass(
        np, p, a, e, (e * e).sum(1), 1.0, 1e-26, np.ones(3, dtype=bool), lattice_sum=True
    )
    expected = []
    for start, edge in zip(a, e):

        def integrand(t):
            r2 = np.sum((start + t * edge - p[0]) ** 2)
            return (1 / r2**2 - window(r2)) * np.linalg.norm(edge) if r2 < 1 else 0.0

        # the ends of the stretch inside the unit disc are kinks of the integrand
        along = edge / np.linalg.norm(edge)
        foot = (p[0] - start) @ along
        h2 = np.sum((p[0] - start) ** 2) - foot**2
        half = math.sqrt(max(1 - h2, 0.0))
        breaks = [t for t in ((foot - half) / np.linalg.norm(edge), (foot + half) / np.linalg.norm(edge))
                  if 0 < t < 1]
        expected.append(quad(integrand, 0, 1, points=breaks or None, epsabs=1e-12, epsrel=1e-12,
                             limit=400)[0])
    # the masses carry the row's scale, the nearest distance cubed
    np.testing.assert_allclose(mass[0] / scale[0], expected, rtol=2e-9, atol=1e-12)


def test_the_near_kernel_vanishes_at_the_radius_to_its_order():
    """The compact kernel vanishes with its slope at its radius; this one with ``ORDER``
    derivatives, which is what lets the far series stop where it does. A short interval at
    distance ``y`` weighs its length times ``(1 - u)**(ORDER + 1) (1 + (ORDER + 1) u) / u**2``,
    ``u = y**2``: the closed form of ``1/u**2`` less its Taylor polynomial."""
    length = 2e-5
    a, e = np.array([[-length / 2, 0.0]]), np.array([[length, 0.0]])

    def mass(y):
        got, scale = inormal._interval_mass(
            np, np.array([[0.0, y]]), a, e, (e * e).sum(1), 1.0, 1e-26, np.ones(1, dtype=bool),
            lattice_sum=True,
        )
        return got[0, 0] / scale[0]

    assert mass(1.0) == 0.0 and mass(1.001) == 0.0
    for y in (0.2, 0.5, 0.7, 0.85):
        u = y * y
        kept = (1 - u) ** (ORDER + 1) * (1 + (ORDER + 1) * u) / u**2
        assert mass(y) == pytest.approx(length * kept, rel=1e-6)


def test_each_interval_is_counted_once_in_a_cell_however_it_is_listed():
    basis = np.array([[1.0, 0.3], [0.0, 0.8]])
    rng = np.random.default_rng(3)
    starts = rng.uniform(-0.2, 1.2, (5, 2)) @ basis.T
    vectors = rng.uniform(-0.4, 0.4, (5, 2))
    a, e, live, members = [], [], [], []
    shifts = [(u, v) for u in (-2, -1, 0, 1, 2) for v in (-2, -1, 0, 1, 2)]
    for u, v in shifts:
        for index in range(5):
            a.append(starts[index] + u * basis[:, 0] + v * basis[:, 1])
            e.append(vectors[index])
            members.append(index)
            # 3 is listed a second time, reversed, under 5; where both are present one is
            # live, and which one changes from image to image
            live.append(index != 3 or (u + v) % 2 == 0)
        a.append(starts[3] + vectors[3] + u * basis[:, 0] + v * basis[:, 1])
        e.append(-vectors[3])
        members.append(5)
        live.append((u + v) % 2 == 1)
    lead, share = inormal._cell_share(np, basis, np.array(a), np.array(e), np.array(live), members)
    assert lead == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(share[[0, 1, 2, 4]], 1.0, atol=1e-14)
    assert 0 < share[3] < 1 and share[3] + share[5] == pytest.approx(1.0, abs=1e-14)


# ------------------------------------------------------------------ the whole field


def line_integral(h, s0, s1):
    """``integral_{s0}^{s1} ds / (h**2 + s**2)**2``, ``h > 0``.

    The antiderivative ``s / (2 h**2 (h**2 + s**2)) + atan(s / h) / (2 h**3)`` loses every
    digit where the stretch lies far along its own line from the foot (``h`` small beside
    ``|s|``): there the integrand's expansion in ``h**2`` is integrated term by term instead.
    """
    beyond = np.where(s0 * s1 > 0, np.minimum(np.abs(s0), np.abs(s1)), 0.0)
    along = h < 0.2 * beyond
    t0, t1 = np.where(along, s0, 1.0), np.where(along, s1, 2.0)
    series = sum((-1) ** n * (n + 1) * h ** (2 * n) * (t0 ** (-2 * n - 3) - t1 ** (-2 * n - 3)) / (2 * n + 3)
                 for n in range(14))
    closed = ((s1 / (h**2 + s1**2) - s0 / (h**2 + s0**2)) / (2 * h**2)
              + (np.arctan(s1 / h) - np.arctan(s0 / h)) / (2 * h**3))
    return np.where(along, series, closed)


def direct_sum(points, a, e, weight, cell, reach=30):
    """``sum_images integral weight n n^T / r**4 ds`` at ``points``, image by image out to
    ``reach`` cells each way, plus the continuum beyond: ``(points, 4)``.

    Beyond the block the interface measure is replaced by its mean per area, and
    ``integral r**-4 dA`` outside the block is ``integral dtheta / (2 r_edge(theta)**2)``.
    """
    a1, a2 = np.array([cell[0][0], cell[1][0]]), np.array([cell[0][1], cell[1][1]])
    area = abs(a1[0] * a2[1] - a1[1] * a2[0])
    length = np.linalg.norm(e, axis=1)
    along = e / length[:, None]
    normal = np.stack([along[:, 1], -along[:, 0]], axis=1)
    dyads = np.stack([np.ones(len(a)), normal[:, 0] ** 2, normal[:, 0] * normal[:, 1],
                      normal[:, 1] ** 2], axis=1)
    out = np.zeros((len(points), 4))
    for m in range(-reach, reach + 1):
        for n in range(-reach, reach + 1):
            v = points[:, None, :] - (a + m * a1 + n * a2)[None, :, :]
            s0 = -np.sum(v * along[None], axis=2)
            h = np.abs(v[:, :, 0] * along[None, :, 1] - v[:, :, 1] * along[None, :, 0])
            s1 = s0 + length[None, :]
            out += (line_integral(h, s0, s1) * weight[None, :]) @ dyads
    mean = (weight * length) @ dyads / area
    inverse = np.linalg.inv(np.column_stack([a1, a2]))
    theta = (np.arange(4096) + 0.5) * (2 * math.pi / 4096)
    direction = np.stack([np.cos(theta), np.sin(theta)], axis=1) @ inverse.T
    for row, p in enumerate(points):
        f = inverse @ p
        # the block is [-reach, reach + 1) in each fractional coordinate
        edge = np.minimum(
            np.where(direction[:, 0] > 0, (reach + 1 - f[0]), (-reach - f[0])) / direction[:, 0],
            np.where(direction[:, 1] > 0, (reach + 1 - f[1]), (-reach - f[1])) / direction[:, 1],
        )
        out[row] += mean * np.sum(1 / (2 * edge**2)) * (2 * math.pi / 4096)
    return out


@pytest.mark.parametrize("cell", [((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.35), (0.0, 0.8))],
                         ids=["square", "skewed"])
def test_the_field_is_the_direct_sum_over_every_image(cell):
    quad_ = np.array([[0.22, 0.31], [0.61, 0.24], [0.74, 0.66], [0.35, 0.58]])
    wedge = np.array([[0.78, 0.12], [0.93, 0.15], [0.86, 0.33]])
    offset = 0.5 * (np.array([cell[0][0], cell[1][0]]) + np.array([cell[0][1], cell[1][1]])) - 0.5
    regions = [(4.0, [quad_ + offset]), (9.0, [wedge + offset])]
    transform = b.reduction_transform(cell)
    plan = b.plan_interfaces(regions, cell, transform)
    segments = b.replay_interfaces(np, regions, 1.0, cell, transform, plan)
    contrasts = b.interface_contrasts(np, regions, 1.0, plan, np.float64)
    grid = (6, 5)
    got = np.stack(b.material_projector_fields(
        np, grid, cell, np.float64, segments, contrasts, plan, transform, lattice_sum=True))
    points = np.asarray(b._folded_sample_points(np, grid, cell, np.float64, transform))
    a, e, _, live = segments
    sums = direct_sum(points, a, e, np.where(live, contrasts**4, 0.0), cell)
    want = (sums[:, 1:] / sums[:, :1]).T.reshape(3, *grid)
    # What is left is the reference's: its continuum beyond thirty cells is off by 6e-9 and
    # 4e-9 on these two cells and by a sixteenth of that at sixty, down to the 3e-10 at
    # which the series itself stops.
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-8)


def _series_scene(cell):
    """Seven intervals for :func:`_far_fields` at the module's own radius: one too short for
    its sinc to be taken as a quotient, one of negative weight as a facing correction has."""
    rng = np.random.default_rng(3)
    basis = np.array(cell)
    a = (basis @ rng.uniform(-0.2, 1.2, (2, 7))).T
    e = rng.normal(0.0, 0.2, (7, 2))
    e[2] = (3e-9, -4e-9)
    weight = rng.uniform(0.5, 2.0, 7)
    weight[4] = -0.3
    length = np.hypot(e[:, 0], e[:, 1])
    reduced = np.array(b.reduced_basis(cell, b.reduction_transform(cell)), dtype=float)
    radius = inormal._NEAR_FRACTION * 0.5 * math.sqrt(max(
        np.sum((reduced[:, 0] + reduced[:, 1]) ** 2), np.sum((reduced[:, 0] - reduced[:, 1]) ** 2)
    ))
    return radius, a, e, length**2, weight, e[:, 1] / length, -e[:, 0] / length


def _series_by_terms(cell, grid, radius, a, e, l2, weight, nx, ny):
    """The far series written term by term over the whole reciprocal plane, complex, at the
    samples of ``grid`` on the cell as it is spelled."""
    basis = np.array(cell)
    reciprocal = 2 * math.pi * np.linalg.inv(basis)  # rows b1, b2
    reach = inormal._SERIES_REACH / radius
    bound = int(math.ceil(reach * max(np.hypot(*basis[:, 0]), np.hypot(*basis[:, 1])) / (2 * math.pi)))
    m1, m2 = (m.reshape(-1) for m in np.meshgrid(*[np.arange(-bound, bound + 1)] * 2))
    k = m1[:, None] * reciprocal[0] + m2[:, None] * reciprocal[1]
    modulus = np.hypot(k[:, 0], k[:, 1])
    k, modulus = k[modulus <= reach], modulus[modulus <= reach]
    gain = inormal._far_transform(np, modulus * radius) * radius / abs(np.linalg.det(basis))
    length = np.sqrt(l2)
    mid = a + e / 2
    structure = length * np.exp(-1j * (k @ mid.T)) * np.sinc((k @ e.T) / (2 * math.pi))
    parts = np.stack([weight, weight * nx * nx, weight * nx * ny, weight * ny * ny], axis=-1)
    coefficient = gain[:, None] * (structure @ parts)
    row, column = (index.reshape(-1) for index in np.meshgrid(*map(np.arange, grid), indexing="ij"))
    points = ((column + 0.5) / grid[1])[:, None] * basis[:, 0] + ((row + 0.5) / grid[0])[:, None] * basis[:, 1]
    return np.real(np.exp(1j * (points @ k.T)) @ coefficient)


@pytest.mark.parametrize("cell", [((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.35), (0.0, 0.8))],
                         ids=["square", "skewed"])
@pytest.mark.parametrize("block", [None, 2000])
def test_the_far_series_is_every_reciprocal_term(monkeypatch, cell, block):
    """The series keeps the orders of a half plane, each standing for itself and its
    conjugate, and takes every phase as a product of one table per lattice direction. Here it
    is written term by term over the whole plane, complex. A small block cuts the intervals
    and the orders into passes; the sum does not depend on the cut."""
    if block is not None:
        monkeypatch.setattr(inormal, "_SERIES_EAGER_BLOCK", block)
    scene = _series_scene(cell)
    grid = (5, 6)
    got = inormal._far_fields(np, grid, cell, None, np.float64, *scene)
    want = _series_by_terms(cell, grid, *scene)
    assert np.abs(want).max() > 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-11)


def _respelled(cell, shear):
    """The same lattice with ``shear`` copies of the first vector added to the second."""
    (a1x, a2x), (a1y, a2y) = cell
    return ((a1x, a2x + shear * a1x), (a1y, a2y + shear * a1y))


@pytest.mark.parametrize("shear", [1, 2, -3, 10])
@pytest.mark.parametrize("grid", [(6, 6), (5, 6)], ids=["square grid", "grid not square"])
def test_the_far_series_on_a_respelled_cell_is_the_same_series(shear, grid):
    """A basis that is not reduced spells the same lattice. On a square grid the series is
    summed on the reduced basis, whose grid the samples are (at other indices, and half a
    pixel over when the shear is odd), and handed back in the caller's order; on any other
    grid it is summed on the basis as given. Either way it is the series of the cell as
    spelled, term by term."""
    cell = _respelled(((1.0, 0.35), (0.0, 0.8)), shear)
    assert b.reduction_transform(cell) == ((1, -shear), (0, 1))
    scene = _series_scene(cell)
    got = inormal._far_fields(np, grid, cell, None, np.float64, *scene)
    np.testing.assert_allclose(got, _series_by_terms(cell, grid, *scene), rtol=0, atol=1e-11)


@pytest.mark.parametrize("shear", [2, 10, -4])
def test_two_spellings_of_a_cell_add_the_same_terms_in_the_same_order(shear):
    """With the reduced basis and the intervals the same to the bit, an even shear puts every
    sample on a sample of the reduced grid, and its far fields are that sample's bit for bit:
    a painted layer answered the same on every such spelling before the lattice sum, and
    does still. The entries here are dyadic, so the reduction is exact."""
    cell = ((1.0, 0.25), (0.0, 0.75))
    scene = _series_scene(cell)
    count = 8
    own = inormal._far_fields(np, (count, count), cell, None, np.float64, *scene)
    spelled = inormal._far_fields(np, (count, count), _respelled(cell, shear), None, np.float64, *scene)
    row, column = np.meshgrid(np.arange(count), np.arange(count), indexing="ij")
    there = (column + shear * row + shear // 2) % count
    np.testing.assert_array_equal(
        spelled.reshape(count, count, 4), own.reshape(count, count, 4)[row, there]
    )


@pytest.mark.parametrize("scene", sorted(SCENES))
def test_the_near_radius_does_not_enter_the_field(monkeypatch, scene):
    """The scenes hold what the far part has to count with care: curves, a skewed cell, an
    interface the clipper lists twice (the painted circles), a facing pair's correction.
    A quarter is the radius the measure was first shipped with."""
    cell, shapes = SCENES[scene]
    grid = (20, 24)
    want = fields(cell, shapes(cell), grid, np.float64, lattice_sum=True)
    for fraction in (0.25, 0.5, 1.0):
        monkeypatch.setattr(inormal, "_NEAR_FRACTION", fraction)
        got = fields(cell, shapes(cell), grid, np.float64, lattice_sum=True)
        np.testing.assert_allclose(got, want, rtol=0, atol=5e-10)


def supercell(cell, shapes, copies):
    """``copies`` of the structure along the first lattice vector, as one cell."""
    a1 = np.array([cell[0][0], cell[1][0]])
    wide = ((copies * cell[0][0], cell[0][1]), (copies * cell[1][0], cell[1][1]))
    moved = []
    for k in range(copies):
        shift = (k - (copies - 1) / 2) * a1
        moved += [dict(s, cx=s["cx"] + shift[0], cy=s["cy"] + shift[1]) for s in shapes]
    return wide, moved


@pytest.mark.parametrize("scene", ["skewed cell", "boxes on the grid"])
@pytest.mark.parametrize("copies", [2, 3])
def test_the_cell_does_not_enter_the_field(scene, copies):
    """One structure, written in its own cell and as a supercell of copies, at the same sample
    points. The compact measure reads its radius off the cell and gives two fields."""
    cell, shapes = SCENES[scene]
    rows, columns = 18, 14
    wide, moved = supercell(cell, shapes(cell), copies)
    for lattice_sum in (True, False):
        own = fields(cell, shapes(cell), (rows, columns), np.float64, lattice_sum=lattice_sum)
        other = fields(wide, moved, (rows, copies * columns), np.float64, lattice_sum=lattice_sum)
        difference = np.abs(_shared_samples(other, own, copies)).max()
        if lattice_sum:
            assert difference < 5e-10
        else:
            assert difference > 1e-3


def _shared_samples(other, own, copies):
    """``other`` on ``copies`` times as many columns over ``copies`` cells samples the first
    cell at the same points as ``own``, and every later cell at the same points again."""
    columns = own.shape[2]
    return np.concatenate(
        [other[:, :, k * columns:(k + 1) * columns] - own for k in range(copies)], axis=0
    )


# ------------------------------------------------------------------ contact


def _pair_field(regions, plan, cell, transform, facing=True):
    segments = b.replay_interfaces(np, regions, 1.0, cell, transform, plan)
    contrasts = b.interface_contrasts(np, regions, 1.0, plan, np.float64)
    merged = b.facing_contrasts(np, regions, 1.0, plan, np.float64) if facing else None
    return np.array(b.material_projector_fields(
        np, (24, 24), cell, np.float64, segments, contrasts, plan, transform,
        facing_contrasts=merged, lattice_sum=True,
    ))


def test_the_blend_reaches_the_contact_field_in_both_parts():
    """``test_integrated_normal.test_the_blend_reaches_the_contact_field`` on this measure.
    The two intervals of a closing sliver become one at contact, in the reciprocal series as
    in the near part: the facing correction is carried into both, or the far part would step."""
    cell = ((1.0, 0.0), (0.0, 1.0))
    transform = b.reduction_transform(cell)
    fields_ = []
    for gap in (1e-9, 0.0):
        regions = _box_pair(gap)
        plan = b.plan_interfaces(regions, cell, transform)
        fields_.append(_pair_field(regions, plan, cell, transform))
    assert np.max(np.abs(fields_[0] - fields_[1])) < 1e-7
    regions = _box_pair(1e-9)
    plan = b.plan_interfaces(regions, cell, transform)
    unblended = _pair_field(regions, plan, cell, transform, facing=False)
    assert np.max(np.abs(unblended - fields_[1])) > 0.1


# ------------------------------------------------------------------ the other backends


def _ellipse_field(module, x, plan, vertices, cell, transform, chunk, grid=(7, 9)):
    v = module.asarray(vertices) * module.stack([x, module.asarray(1.0)])
    regions = [(4.0, [v])]
    segments = b.replay_interfaces(module, regions, 1.0, cell, transform, plan)
    contrasts = b.interface_contrasts(module, regions, 1.0, plan, module.float64)
    return b.material_projector_fields(
        module, grid, cell, module.float64, segments, contrasts, plan, transform, chunk=chunk,
        lattice_sum=True,
    )[0]


def _ellipse(cell=((1.0, 0.0), (0.0, 1.0))):
    angles = np.linspace(0.0, 2 * np.pi, 96, endpoint=False)
    vertices = np.stack([0.2 * np.cos(angles) + 0.5, 0.14 * np.sin(angles) + 0.5], axis=-1)
    transform = b.reduction_transform(cell)
    return vertices, cell, transform, b.plan_interfaces([(4.0, [vertices])], cell, transform)


@pytest.mark.parametrize("capacity", [32, 1024])
def test_jax_matches_numpy_and_differentiates_through_both_parts(monkeypatch, capacity):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    monkeypatch.setattr(inormal, "_CANDIDATE_CAPACITY", capacity)
    vertices, cell, transform, plan = _ellipse()
    weights = np.arange(63).reshape(7, 9) / 63

    def field(module, x, chunk):
        return _ellipse_field(module, x, plan, vertices, cell, transform, chunk)

    want = field(np, np.asarray(1.0), 8)

    def objective(x):
        return jnp.sum(field(jnp, x, 16) * jnp.asarray(weights))

    got, derivative = jax.jit(jax.value_and_grad(objective))(jnp.asarray(1.0))
    assert float(got) == pytest.approx(float((want * weights).sum()), abs=2e-12)
    h = 1e-5
    secant = ((field(np, np.asarray(1.0 + h), 8) - field(np, np.asarray(1.0 - h), 8)) * weights).sum() / (2 * h)
    assert float(derivative) == pytest.approx(float(secant), rel=2e-5, abs=2e-7)


def test_jax_differentiates_through_a_traced_cell():
    """The reciprocal vectors, the radius and the cell's area all follow a traced basis; the
    orders kept and the samples' phases are fixed by the grid and the recorded reduction."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    vertices, cell, transform, plan = _ellipse()
    weights = np.arange(63).reshape(7, 9) / 63

    def objective(module, scale):
        stretched = ((scale, module.asarray(0.0)), (module.asarray(0.0), module.asarray(1.0)))
        return module.sum(
            _ellipse_field(module, module.asarray(1.0), plan, vertices, stretched, transform, 16)
            * module.asarray(weights)
        )

    derivative = jax.jit(jax.grad(lambda s: objective(jnp, s)))(jnp.asarray(1.0))
    h = 1e-5
    secant = (objective(np, np.asarray(1.0 + h)) - objective(np, np.asarray(1.0 - h))) / (2 * h)
    assert float(derivative) == pytest.approx(float(secant), rel=2e-5, abs=2e-7)


def test_jax_batches_materials_with_one_lane_optically_empty():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    angles = np.linspace(0.0, 2 * np.pi, 96, endpoint=False)
    ellipse = np.stack([0.12 * np.cos(angles) + 0.65, 0.09 * np.sin(angles) + 0.65], axis=-1)
    rectangle = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]])
    cell = ((1.0, 0.0), (0.0, 1.0))
    transform = b.reduction_transform(cell)
    plan = b.plan_interfaces([(4.0, [rectangle]), (9.0, [ellipse])], cell, transform)

    def field(module, epsilon):
        regions = [(epsilon, [module.asarray(rectangle)]), (9.0, [module.asarray(ellipse)])]
        segments = b.replay_interfaces(module, regions, 1.0, cell, transform, plan)
        contrasts = b.interface_contrasts(module, regions, 1.0, plan, module.float64)
        return module.stack(b.material_projector_fields(
            module, (5, 5), cell, module.float64, segments, contrasts, plan, transform,
            lattice_sum=True,
        ))

    epsilons = np.array([1.0, 4.0, 9.0])
    want = np.stack([field(np, epsilon) for epsilon in epsilons])
    got = jax.jit(jax.vmap(lambda epsilon: field(jnp, epsilon)))(jnp.asarray(epsilons))
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-12)


def test_torch_matches_numpy_and_differentiates_through_both_parts():
    torch = pytest.importorskip("torch")
    from array_api_compat import array_namespace

    vertices, cell, transform, plan = _ellipse()
    weights = np.arange(63).reshape(7, 9) / 63

    def objective(module, x):
        field = _ellipse_field(module, x, plan, vertices, cell, transform, 16)
        return module.sum(field * module.asarray(weights, dtype=module.float64))

    x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    value = objective(array_namespace(x), x)
    value.backward()
    assert float(value.detach()) == pytest.approx(float(objective(np, np.asarray(1.0))), abs=2e-12)
    h = 1e-5
    secant = (objective(np, np.asarray(1.0 + h)) - objective(np, np.asarray(1.0 - h))) / (2 * h)
    assert float(x.grad) == pytest.approx(float(secant), rel=2e-5, abs=2e-7)
