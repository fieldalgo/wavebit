"""
The cell basis as a design variable: numbers traced, ``axis_aligned`` not.

``lattice`` was eager NumPy until 2026-08-23, so ``jax.grad`` could not reach it -- only
``period`` was differentiable, which is two edge lengths of an axis-aligned cell. A hex angle
or a shear was not expressible as a design variable at all.

Splitting it takes a pytree, and the split is the whole point: the four numbers are children,
``axis_aligned`` is aux_data. That flag decides *which branch runs* -- the rectangular fold in
``parametric._round_field`` reads it, and it is what keeps the orthogonal path
bit-identical -- and a traced value cannot be branched on. As a child it would kill every
jitted solve while staying invisible eagerly.
"""

from wavebit._common.backend import _enable_x64 as _legacy_wavebit_enable_x64

from wavebit.lattice import meshgrid_xy as _legacy_wavebit_meshgrid_xy

from wavebit.rcwa._factory import rcwa as _legacy_wavebit_rcwa

import sys as _repository_sys
from pathlib import Path as _RepositoryPath
if __package__ in (None, ""):
    _repository_sys.path.insert(0, str(_RepositoryPath(__file__).resolve().parents[2]))
from tools.repository_paths import repository_root
import numpy as np
import pytest

import wavebit
from wavebit.lattice import Lattice, as_lattice, is_axis_aligned, periods_of, reduced_basis, reduction_transform

HEX = np.column_stack([[400.0, 0.0], [200.0, 400.0 * np.sqrt(3) / 2]])
SHEAR = np.column_stack([[400.0, 0.0], [350.0, 150.0]])


@pytest.mark.parametrize('backend', ['numpy', 'jax', 'torch'])
@pytest.mark.parametrize('keyword', [False, True])
def test_failed_structure_assignment_keeps_the_original_drawn_cell(backend, keyword):
    pytest.importorskip(backend)
    values = np.ones((1, 4, 4))
    cell = Lattice.rectangular(600., 600.)
    solver = _legacy_wavebit_rcwa(backend=backend, period=(600., 600.), thickness=(170.,),
                         truncation_order=(1, 1), wavelength=900., theta=.13, phi=.21,
                         structure=cell.drawn(values), mu=values)
    original_structure = solver.structure
    original_declaration = solver._structure_drawn_on
    with pytest.raises(ValueError, match='share a shape'):
        if keyword:
            solver.solve(structure=np.ones((1, 3, 3)))
        else:
            solver.structure = np.ones((1, 3, 3))
    assert solver.structure is original_structure
    assert solver._structure_drawn_on is original_declaration
    with pytest.raises(ValueError, match='drawn|cell|lattice'):
        solver.solve(lattice=((610., 0.), (0., 600.)))


def test_both_spellings_of_a_cell_arrive_as_one_type():
    for A, aligned in ((as_lattice(period=[700.0, 1100.0]), True),
                       (as_lattice(period=[640.0]), True),
                       (as_lattice(lattice=np.diag([700.0, 1100.0])), True),
                       (as_lattice(lattice=HEX), False),
                       (as_lattice(lattice=SHEAR), False)):
        assert isinstance(A, Lattice)
        assert A.axis_aligned is aligned
        assert is_axis_aligned(A) is aligned          # the free function reads either spelling

    # indexing still delegates, so every `A[0][1]` in the tree reads as it always did
    A = as_lattice(lattice=HEX)
    assert (A[0][0], A[0][1], A[1][0]) == (400.0, 200.0, 0.0)
    assert np.array_equal(np.asarray(A), HEX)
    assert periods_of(A) == periods_of(HEX)
    assert as_lattice(lattice=A) is A                 # idempotent


def test_the_basis_is_two_named_vectors():
    """``u`` and ``v``, the shape and the names fmmax's ``LatticeVectors`` uses.

    ``columns`` is derived, so the ``A[0][1]`` this package is written in still reads ``a2x``.
    Named because these are the two directions everything else is named after -- ``half_width_u``
    counts orders along ``u``, ``n_u`` counts raster samples along it. ``A[:, 0]`` needs the
    reader to know that the columns are the vectors and the rows are x and y; ``A.u`` does not.
    """
    A = as_lattice(lattice=HEX)
    assert np.allclose(A.u, HEX[:, 0]) and np.allclose(A.v, HEX[:, 1])
    assert np.allclose(np.asarray(A.columns), HEX)
    assert A[0][1] == pytest.approx(HEX[0, 1])          # a2x, as it always read
    assert np.array_equal(np.asarray(A), HEX)


def test_the_flag_is_aux_data_and_the_numbers_are_children():
    """A child is traced; aux_data is baked into the treedef and can be branched on.

    Two lattices holding the same numbers but a different flag must have *different* tree
    structures -- that is what stops jit reusing one branch's trace for the other.
    """
    jax = pytest.importorskip('jax')
    A = as_lattice(lattice=HEX)
    leaves, treedef = jax.tree_util.tree_flatten(A)
    assert len(leaves) == 2 and all(np.shape(x) == (2,) for x in leaves)
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back.axis_aligned is False and np.array_equal(np.asarray(back), HEX)
    assert jax.tree_util.tree_structure(A) != jax.tree_util.tree_structure(
        Lattice(A.u, A.v, True))


def test_a_basis_handed_in_traced_takes_the_general_path():
    """``axis_aligned`` cannot be read off a tracer, so it is ``False`` -- always correct.

    The oblique path solves a rectangular cell correctly; it is only not bit-identical to the
    shortcut. Guessing ``True`` would be the unsafe direction, and refusing would make the
    feature useless. A ``period`` stays ``True`` because it *spells* a diagonal.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    seen = []

    def f(M):
        seen.append(as_lattice(lattice=M).axis_aligned)
        return jnp.sum(M)

    jax.grad(f)(jnp.diag(jnp.array([700.0, 1100.0])))
    assert seen == [False]


def _analytic_loss(jnp, M, order=3):
    s = _legacy_wavebit_rcwa(backend='jax', wavelength=900.0, lattice=M, truncation_order=[order, order],
                     top=1.0, bot=1.0, theta=0.07, phi=0.31, psi=0.2, thickness=[300.0],
                     structure=[dict(background=1.0, shapes=[
                         dict(type='circle', cx=-50.0, cy=-20.0, lx=140.0, material=5.76)])],
                     factorization='nvf', shape_nvf_grid_size=64)
    return jnp.sum(s.solve().R)


def test_the_cell_geometry_is_a_design_variable():
    """All four basis components carry a gradient, the off-diagonals included.

    The off-diagonals are the new reach: they *are* the shear and the angle, and no spelling of
    ``period`` can express them.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    g = np.asarray(jax.grad(lambda M: _analytic_loss(jnp, M))(
        jnp.array([[400.0, 200.0], [0.0, 400.0 * np.sqrt(3) / 2]])))
    assert np.all(np.isfinite(g))
    assert np.count_nonzero(np.abs(g) > 1e-12) == 4, g


def test_on_a_diagonal_cell_it_is_the_period_gradient():
    """The one place the two spellings must agree, so one checks the other.

    ``grad`` with respect to ``period`` predates this and was already verified, which makes it
    an oracle: on ``diag(Lx, Ly)`` the derivative in ``a1x`` is the derivative in ``period[0]``.
    A point-wise finite difference is *not* usable here -- the normal field is sampled on a
    raster, so the loss carries a staircase and a two-sided difference differentiates the step
    rather than the physics. Measured: FD swung over 1.3e-4 to 2.3e-5 with resolution while AD
    held at 7.31e-6, and integrating AD across a window matched the true loss change to 0.1%.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    Lx, Ly = 700.0, 1100.0
    by_lattice = np.asarray(jax.grad(lambda M: _analytic_loss(jnp, M))(
        jnp.diag(jnp.array([Lx, Ly]))))
    by_period = np.asarray(jax.grad(
        lambda p: _analytic_loss(jnp, jnp.diag(p)))(jnp.array([Lx, Ly])))
    assert by_lattice[0, 0] == pytest.approx(by_period[0], rel=1e-9)
    assert by_lattice[1, 1] == pytest.approx(by_period[1], rel=1e-9)


# ----------------------------------------------------------- spelling a cell by its angle

def test_the_constructors_say_what_they_return():
    """``hexagonal(400.)`` did not say whether it built a cell or a shape. Now it does.

    A hexagon is a perfectly plausible *shape* in a package whose shape types are already
    ``rectangle`` / ``circle`` / ``ellipse``, so the bare names were ambiguous by construction.
    The sharpest case was ``oblique(lx, ly, angle)``: that is the **exact signature of a rotated
    rectangle shape**, with ``angle`` meaning the angle *between the edges* rather than a
    rotation. Nothing at the call site separated them. ``Lattice.oblique(...)`` carries the
    answer in the call, and so will anything added to the type later, without a second naming
    argument.

    The old spellings are **deleted**, not aliased: no release has happened, so a retired name
    has no audience to keep it for.
    """
    for name in ('hexagonal', 'oblique', 'rectangular'):
        assert not hasattr(wavebit, name), f'wavebit.{name} should be gone'
        assert hasattr(wavebit.Lattice, name), f'Lattice.{name} should exist'
    assert wavebit.Lattice is Lattice
    assert 'Lattice' in wavebit.__all__

    # the ambiguity that motivated it, side by side: same three numbers, two different objects
    cell = wavebit.Lattice.oblique(400.0, 520.0, np.radians(105.0))
    shape = {'type': 'rectangle', 'lx': 400.0, 'ly': 520.0, 'angle': np.radians(105.0)}
    assert isinstance(cell, Lattice) and isinstance(shape, dict)
    # `angle` is the angle *between* the edges here, so a2 is not 520 along the rotated axis
    a1, a2 = np.asarray(cell.u), np.asarray(cell.v)
    assert np.degrees(np.arccos(a1 @ a2 / (np.hypot(*a1) * np.hypot(*a2)))) == pytest.approx(105.0)


def test_a_hand_written_basis_can_join_the_type():
    """``from_columns`` is what gives a 2x2 written by hand the same ``.meshgrid_xy`` as a constructor.

    The docs bless writing the basis out (``np.column_stack((a1, a2))``) and ``lattice=`` has
    always taken it, but a bare array has no :meth:`Lattice.meshgrid_xy`, so the "name the basis once"
    spelling was unavailable to exactly the callers writing the most explicit code.

    It is what ``lattice=<2x2>`` already does at ingest, so ``axis_aligned`` is read off the
    matrix rather than assumed -- a diagonal handed in this way reports itself as one.
    """
    a1, a2 = np.array([400.0, 0.0]), np.array([200.0, 400.0 * np.sqrt(3) / 2])
    A = wavebit.Lattice.from_columns(np.column_stack((a1, a2)))
    assert isinstance(A, Lattice)
    assert np.allclose(np.asarray(A.u), a1) and np.allclose(np.asarray(A.v), a2)
    assert A.axis_aligned is False
    assert wavebit.Lattice.from_columns(np.diag([700.0, 1100.0])).axis_aligned is True

    # the gap it closes: the method is now reachable, and agrees with the free function
    assert [np.asarray(c).tobytes() for c in A.meshgrid_xy((9, 13))] ==\
        [np.asarray(c).tobytes() for c in _legacy_wavebit_meshgrid_xy((9, 13),
                                                       lattice=np.column_stack((a1, a2)))]


def test_an_orthogonal_cell_still_needs_no_lattice_at_all():
    """`period=` is the spelling for a rectangle and nothing about it got longer.

    Worth pinning because the constructors moving onto the type reads like the simple case got
    more ceremony. It did not: the orthogonal route never touches `Lattice`, and the
    coordinates it produces are bit-identical to the ones the object produces.
    """
    P = [700.0, 1100.0]
    by_period = [np.asarray(c).tobytes() for c in _legacy_wavebit_meshgrid_xy((17, 23), period=P)]
    by_object = [np.asarray(c).tobytes()
                 for c in wavebit.Lattice.rectangular(700.0, 1100.0).meshgrid_xy((17, 23))]
    assert by_period == by_object

    # and `rectangular` is the *exact* diagonal, which `oblique(.., pi/2)` is not
    assert np.asarray(wavebit.Lattice.rectangular(700.0, 1100.0)).tobytes() ==\
        np.diag([700.0, 1100.0]).tobytes()
    assert np.asarray(wavebit.Lattice.oblique(700.0, 1100.0, np.pi / 2))[0, 1] != 0.0


def test_a_cell_can_be_given_as_two_lengths_and_an_angle():
    from wavebit.lattice import periods_of

    A = wavebit.Lattice.oblique(400.0, 520.0, np.radians(105.0))
    assert periods_of(A) == pytest.approx((400.0, 520.0))
    assert A.axis_aligned is False
    # a1 along x, a2 at the stated angle to it
    a1, a2 = np.asarray(A)[:, 0], np.asarray(A)[:, 1]
    cos = float(a1 @ a2 / (np.linalg.norm(a1) * np.linalg.norm(a2)))
    assert np.degrees(np.arccos(cos)) == pytest.approx(105.0)

    assert np.allclose(np.asarray(wavebit.Lattice.hexagonal(400.0)),
                       np.asarray(wavebit.Lattice.oblique(400.0, 400.0, 2 * np.pi / 3)))
    assert np.asarray(wavebit.Lattice.rectangular(700.0, 1100.0)).tobytes() ==\
        np.diag([700.0, 1100.0]).tobytes()
    assert np.asarray(wavebit.Lattice.rectangular(640.0)).tobytes() == np.diag([640.0, 640.0]).tobytes()


def test_a_right_angle_reports_itself_as_one():
    """``axis_aligned`` is read off the basis rather than assumed from which function built it.

    To 1e-16 and not to the bit: ``cos(pi/2)`` is 6.1e-17, so the off-diagonal is ~7e-14 rather
    than 0. That is why :func:`rectangular` exists beside this.
    """
    A = wavebit.Lattice.oblique(700.0, 1100.0, np.pi / 2)
    assert A.axis_aligned is True
    assert np.allclose(np.asarray(A), np.diag([700.0, 1100.0]), atol=1e-12)
    with pytest.raises(ValueError, match='same line'):
        wavebit.Lattice.oblique(400.0, 400.0, 0.0)
    with pytest.raises(ValueError, match='same line'):
        wavebit.Lattice.oblique(400.0, 400.0, np.pi)


def test_the_angle_itself_is_a_design_variable():
    """Build the basis inside the differentiated function and the angle is a parameter.

    Nothing stores an angle -- ``oblique`` is a spelling that returns the same
    :class:`Lattice` -- so this works for the ordinary reason any expression does.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    def loss(angle):
        return _analytic_loss(jnp, jnp.asarray(wavebit.Lattice.oblique(400.0, 400.0, angle).columns))

    g = float(jax.grad(loss)(jnp.asarray(np.pi / 3)))
    assert np.isfinite(g) and abs(g) > 1e-12


@pytest.mark.parametrize('backend', ['jax', 'torch'])
@pytest.mark.parametrize('which', ['hexagonal a', 'oblique lx', 'oblique ly'])
def test_a_traced_length_beside_a_plain_angle_is_a_design_variable(which, backend):
    """``oblique`` took its namespace from the angle alone, so a traced length beside a Python
    angle went down the NumPy branch: ``np.stack`` raised for a JAX tracer and for a tensor under
    autograd, and converted a PyTorch forward-mode dual to its primal -- a constant basis and a
    zero derivative, silently. Now the basis is traced whichever argument is, and the length's
    derivative is the closed form ``d[lx, ly cos; 0, ly sin]``; the plain angle is taken in the
    length's precision, so the values are NumPy's."""
    angle = np.radians(104.0)
    build = {'hexagonal a': lambda x: wavebit.Lattice.hexagonal(x),
             'oblique lx': lambda x: wavebit.Lattice.oblique(x, 420.0, angle),
             'oblique ly': lambda x: wavebit.Lattice.oblique(420.0, x, angle)}[which]
    angle = 2.0 * np.pi / 3.0 if which == 'hexagonal a' else angle
    c, s = np.cos(angle), np.sin(angle)
    exact = {'hexagonal a': [[1.0, c], [0.0, s]], 'oblique lx': [[1.0, 0.0], [0.0, 0.0]],
             'oblique ly': [[0.0, c], [0.0, s]]}[which]
    plain = np.asarray(build(400.0))
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as jnp
        _legacy_wavebit_enable_x64()
        columns = lambda x: jnp.asarray(build(x).columns)
        value, derivative = columns(jnp.asarray(400.0)), jax.jacfwd(columns)(jnp.asarray(400.0))
        reverse = jax.jacrev(columns)(jnp.asarray(400.0))
        np.testing.assert_array_equal(np.asarray(reverse), np.asarray(derivative))
    else:
        torch = pytest.importorskip('torch')
        x = torch.tensor(400.0, dtype=torch.float64, requires_grad=True)
        built = build(x)
        assert built.axis_aligned is False
        value = built.columns
        derivative = torch.stack([torch.autograd.grad(value[i, j], x, retain_graph=True)[0]
                                  for i in range(2) for j in range(2)]).reshape(2, 2)
        value = value.detach()
    np.testing.assert_allclose(np.asarray(value), plain, rtol=1e-15, atol=1e-12)
    np.testing.assert_allclose(np.asarray(derivative), exact, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize('spelling', ['torch', 'jax'])
def test_a_concrete_length_of_another_framework_is_still_a_number(spelling):
    """Only an argument that carries a derivative chooses ``oblique``'s namespace. A concrete
    PyTorch or JAX scalar is a number, as it was before the namespace was read off the lengths:
    ``hexagonal`` of one gives NumPy's basis to the bit, and a NumPy solve over it gives the bits
    a Python float gives. Counting every non-NumPy array as traced kept the other framework's
    array, and the NumPy solve over the PyTorch spelling then raised."""
    if spelling == 'torch':
        torch = pytest.importorskip('torch')
        a = torch.tensor(400.0, dtype=torch.float64)
    else:
        pytest.importorskip('jax')
        _legacy_wavebit_enable_x64()
        import jax.numpy as jnp
        a = jnp.asarray(400.0)
    plain = wavebit.Lattice.hexagonal(400.0)
    other = wavebit.Lattice.hexagonal(a)
    assert np.asarray(other.columns).tobytes() == np.asarray(plain.columns).tobytes()
    eps = np.ones((16, 16))
    eps[4:12, 5:11] = 4.0
    assert _sum_t(other, eps, truncation=2) == _sum_t(plain, eps, truncation=2)


def test_the_raster_path_differentiates_the_basis_through_its_index_offsets():
    """The distance transform runs on the host; only the pixel *choice* is held fixed.

    Returning the distance and stopping the gradient there drops the metric's smooth half --
    ``d = hypot(step_j*dj, step_i*di)`` varies smoothly with the steps even when the nearest
    pixel does not change. Measured, that cost ~10% of ``d/d a2x`` on this cell and did not
    shrink with raster resolution, which is what said it was systematic. Rebuilding the
    distance from the returned offsets brings every component under 0.5%.

    **Which derivative this is.** ``meshgrid_xy`` is called once, at ``A``, and then ``loss(M)`` is
    differentiated -- so the array is held in *lattice* coordinates while the cell moves, and
    the pattern shears along with it. That is not an oversight here and it is not fixable
    there: a raster is numbers on indices, so a fixed array has no choice but to drag its
    pixels when the basis moves. It does mean this path answers a **different question** from
    the parametric one -- *"tilt the cell and shear the pattern with it"* against *"tilt the cell
    only"* -- and the two differ by 3.6x on a plain scene. Named and pinned by
    ``test_the_raster_basis_gradient_is_the_shear_along_one``; see also
    ``docs/theory/rcwa/oblique-lattice.md``, "Differentiating the cell".

    This test asserts finiteness and four live components, which is a statement about the
    *plumbing*. The size of the gradient is checked by
    ``test_the_basis_gradient_obeys_the_unimodular_chain_rule`` and its meaning by the test
    named above.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    A = np.asarray(wavebit.Lattice.hexagonal(400.0))
    n = 48
    X, Y = (np.asarray(c) for c in _legacy_wavebit_meshgrid_xy((n, n), lattice=A))
    eps = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)

    def loss(M):
        s = _legacy_wavebit_rcwa(backend='jax', wavelength=900.0, lattice=M, truncation_order=[4, 4],
                         top=1.0, bot=1.0, theta=0.1, phi=0.3, psi=0.2, thickness=[300.0],
                         structure=eps[None], factorization='nvf')
        return jnp.sum(s.solve().R)

    g = np.asarray(jax.grad(loss)(jnp.asarray(A)))
    assert np.all(np.isfinite(g)), g
    assert np.count_nonzero(np.abs(g) > 1e-12) == 4, g


_SQUARE_ROD = np.ones((1, 8, 8), dtype=complex)
_SQUARE_ROD[0, 2:6, 2:5] = 9.0 + 0.2j
_ONE_ROW = np.ones((1, 1, 12), dtype=complex)
_ONE_ROW[0, 0, 3:8] = 6.0 + 0.2j
_CELL_CASES = {
    # (raster, cell given the parameter, point, truncation)
    'period': (_SQUARE_ROD, lambda p, lift: dict(period=[p, lift(0.61)]), 0.77, [2, 2]),
    'oblique angle': (_SQUARE_ROD, lambda p, lift: dict(lattice=wavebit.Lattice.oblique(0.77, 0.77, p)),
                      np.radians(100.0), [2, 2]),
    'one row, period': (_ONE_ROW, lambda p, lift: dict(period=[p, lift(0.61)]), 0.77, [3, 0]),
    'one row, oblique angle': (_ONE_ROW, lambda p, lift: dict(lattice=wavebit.Lattice.oblique(0.77, 0.61, p)),
                               np.radians(100.0), [3, 0]),
}
#: An oblique cell whose sides differ, beside ``'oblique angle'``'s equal ones. On equal sides the
#: two pixel steps of ``'spectral'``'s bulk copy are equal in exact arithmetic, and its
#: nearest-donor ties used to be settled by the last bit of the metric: at 100 degrees the step
#: along ``v`` rounds to 1 - 2**-53, and 1e-7 rad away to 1 exactly, where bulk pixels copied
#: another donor and the read-out itself jumped by ~3e-4 -- inside a central difference's stencil.
#: Equal steps take one tie-break now (``normal_methods._edt_sampling``), so both are tested.
_UNEQUAL_SIDES = {
    'oblique angle, unequal sides': (
        _SQUARE_ROD, lambda p, lift: dict(lattice=wavebit.Lattice.oblique(0.77, 0.69, p)),
        np.radians(100.0), [2, 2]),
}


def _nvf_raster_read_out(backend, case, p, **options):
    raster, cell, _, truncation = {**_CELL_CASES, **_UNEQUAL_SIDES}[case]
    if backend == 'jax':
        import jax.numpy as xp
    elif backend == 'torch':
        import torch as xp
    else:
        xp = np
    lift = (lambda v: xp.asarray(np.asarray(v))) if backend else np.asarray
    s = _legacy_wavebit_rcwa(backend=backend, structure=lift(raster), thickness=[0.2], theta=0.2, phi=0.3,
                     psi=0.4, wavelength=0.777, top=1.0, bot=2.25, truncation_order=truncation,
                     factorization='nvf', layer_algorithm='SMM', **cell(p, lift), **options)
    r = s.solve()
    a = r.r_s.reshape(-1)[3]
    return r.R.sum().real - 0.7 * r.T.sum().real + 0.4 * a.real + 0.9 * a.imag


@pytest.mark.parametrize('backend', ['jax', 'torch', 'forward_ad'], ids=['jax', 'torch', 'torch, forward_ad'])
@pytest.mark.parametrize('case', list(_CELL_CASES))
def test_the_raster_normal_field_carries_the_cell_on_both_backends(case, backend):
    """The NVF raster's normal field is built in the cell's metric, and the ``'distance'``
    construction rebuilds the distance in it from host-chosen pixel offsets, so it carries the
    cell's derivative. That branch was JAX's alone (a ``pure_callback``). On PyTorch a ``period``
    under autograd was detached for the field -- the derivative 22% off a central difference on
    this 8 x 8 raster, with no error -- and a skewed cell under autograd met
    ``jax.lax.stop_gradient`` and raised a ``TypeError``. A one-row raster read the cell through
    NumPy and raised for every traced cell on both backends but a PyTorch ``period``.

    A PyTorch forward-mode dual passes a NumPy conversion that a tensor under autograd fails, its
    tangent dropped; each of these reads asks ``constant_array`` first, so a dual takes the same
    branch reverse mode does. Without it the tangents here came back 21-23% off, with no error,
    all but the one-row period's, which the shortcut answers without reading the cell."""
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as jnp
        _legacy_wavebit_enable_x64()
    else:
        torch = pytest.importorskip('torch')
        from torch.autograd import forward_ad
    _, _, at, _ = _CELL_CASES[case]
    h = 1e-6
    near = (_nvf_raster_read_out('numpy', case, at + h) - _nvf_raster_read_out('numpy', case, at - h)) / (2 * h)
    far = (_nvf_raster_read_out('numpy', case, at + 2 * h) - _nvf_raster_read_out('numpy', case, at - 2 * h)) / (4 * h)
    finite = (4 * near - far) / 3
    if backend == 'jax':
        got = float(jax.grad(lambda p: _nvf_raster_read_out('jax', case, p))(jnp.asarray(at)))
    elif backend == 'torch':
        x = torch.tensor(at, dtype=torch.float64, requires_grad=True)
        got = float(torch.autograd.grad(_nvf_raster_read_out('torch', case, x), x)[0])
    else:
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(torch.tensor(at, dtype=torch.float64),
                                        torch.tensor(1.0, dtype=torch.float64))
            got = float(forward_ad.unpack_dual(_nvf_raster_read_out('torch', case, dual)).tangent)
    assert got == pytest.approx(finite, rel=1e-6), (got, finite)


@pytest.mark.parametrize('backend', ['jax', 'torch'])
def test_a_side_derivative_at_equal_sides_does_not_follow_the_last_bit(backend):
    """At ``|a1| = |a2|`` the traced ``'distance'`` rebuild picks among equally near interface
    pixels, and a derivative along one side reads which one it picked: the distance is the same
    to every tied pixel, its slope along each step is not. The pick used to follow the last bit
    of the steps -- an ulp under 1 at some angles, exactly 1 at their neighbours -- so ``d/d|a2|``
    of this read-out came out 0.24021 or 0.24205 between angles 1e-7 rad apart, where it moves by
    2e-7. It has no derivative there (the one-sided slopes are 0.2421 and 0.2484); what it must
    not do is choose between them by round-off."""
    from wavebit.rcwa._engine.normal_methods import _metric, _steps
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as xp
        _legacy_wavebit_enable_x64()
    else:
        torch = xp = pytest.importorskip('torch')
    exact = lambda g: _steps(_metric(wavebit.Lattice.oblique(0.77, 0.77, g), (8, 8))) == (1.0, 1.0)
    angles = np.radians(100.0) + 1e-7 * np.arange(200)
    split = [k for k in range(len(angles) - 1) if exact(angles[k]) != exact(angles[k + 1])]
    assert split, 'no two neighbouring angles straddle the last bit; the scene tests nothing'

    def slope(angle):
        def read_out(length_v):
            s = _legacy_wavebit_rcwa(backend=backend, structure=xp.asarray(_SQUARE_ROD), thickness=[0.2],
                                     theta=0.2, phi=0.3, psi=0.4, wavelength=0.777, top=1.0, bot=2.25,
                                     truncation_order=[2, 2], factorization='nvf', layer_algorithm='SMM',
                                     lattice=wavebit.Lattice.oblique(0.77, length_v, angle))
            r = s.solve()
            a = r.r_s.reshape(-1)[3]
            return r.R.sum().real - 0.7 * r.T.sum().real + 0.4 * a.real + 0.9 * a.imag
        if backend == 'jax':
            return float(jax.grad(read_out)(xp.asarray(0.77)))
        x = torch.tensor(0.77, dtype=torch.float64, requires_grad=True)
        return float(torch.autograd.grad(read_out(x), x)[0])

    k = split[0]
    jump = abs(slope(angles[k]) - slope(angles[k + 1]))
    assert jump < 1e-5, f'd/d|a2| jumped by {jump:.3e} between angles 1e-7 rad apart'


@pytest.mark.parametrize('backend', ['jax', 'torch', 'forward_ad'], ids=['jax', 'torch', 'torch, forward_ad'])
@pytest.mark.parametrize('case', ['period', 'oblique angle', 'oblique angle, unequal sides'])
@pytest.mark.parametrize('method', ['spectral', 'smooth'])
def test_spectral_and_smooth_carry_the_cell_where_it_has_a_value(method, case, backend):
    """``'spectral'`` and ``'smooth'`` read the cell's metric in NumPy, and refused a traced cell
    until 2026-11-10 (before that, PyTorch detached a ``period`` and lost the field's share, 6%
    and 0.09% of this derivative). Where the cell has a value -- ``jax.grad``, PyTorch reverse
    and forward mode -- they take their choices on it and rebuild the rest in the traced metric
    (``normal_plans``), so the derivative is the central difference of the field rebuilt at each
    cell. The oblique cell is tested with equal sides and with unequal ones (``_UNEQUAL_SIDES``)."""
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as jnp
        _legacy_wavebit_enable_x64()
    else:
        torch = pytest.importorskip('torch')
        from torch.autograd import forward_ad
    _, _, at, _ = {**_CELL_CASES, **_UNEQUAL_SIDES}[case]
    options = dict(raster_normal_method=method)

    def numpy(p):
        return _nvf_raster_read_out('numpy', case, p, **options)
    h = 1e-6
    near = (numpy(at + h) - numpy(at - h)) / (2 * h)
    far = (numpy(at + 2 * h) - numpy(at - 2 * h)) / (4 * h)
    finite = (4 * near - far) / 3
    if backend == 'jax':
        got = float(jax.grad(lambda p: _nvf_raster_read_out('jax', case, p, **options))(
            jnp.asarray(at)))
    elif backend == 'torch':
        x = torch.tensor(at, dtype=torch.float64, requires_grad=True)
        got = float(torch.autograd.grad(_nvf_raster_read_out('torch', case, x, **options), x)[0])
    else:
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(torch.tensor(at, dtype=torch.float64),
                                        torch.tensor(1.0, dtype=torch.float64))
            got = float(forward_ad.unpack_dual(
                _nvf_raster_read_out('torch', case, dual, **options)).tangent)
    assert got == pytest.approx(finite, rel=1e-6), (got, finite)


@pytest.mark.parametrize('backend', ['jax', 'torch', 'forward_ad'], ids=['jax', 'torch', 'torch, forward_ad'])
@pytest.mark.parametrize('method', ['contour'])
def test_a_normal_field_built_in_numpy_refuses_a_traced_cell_by_name(method, backend):
    """``'contour'`` reads the cell's metric in NumPy and follows a curve whose place in the
    raster moves with it, so a cell derivative cannot pass through it. JAX raised
    ``TracerArrayConversionError`` there; PyTorch detached a ``period`` and returned the
    derivative without the field's share, 15% off a central difference on this raster. Both now
    name the limit and the methods that carry it."""
    pytest.importorskip('contourpy', reason="raster_normal_method='contour' needs the optional dependency")
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as jnp
        _legacy_wavebit_enable_x64()
        run = lambda: jax.grad(lambda p: _nvf_raster_read_out(
            'jax', 'period', p, raster_normal_method=method))(jnp.asarray(0.77))
    elif backend == 'torch':
        torch = pytest.importorskip('torch')
        x = torch.tensor(0.77, dtype=torch.float64, requires_grad=True)
        run = lambda: _nvf_raster_read_out('torch', 'period', x, raster_normal_method=method)
    else:
        torch = pytest.importorskip('torch')
        from torch.autograd import forward_ad

        def run():
            with forward_ad.dual_level():
                dual = forward_ad.make_dual(torch.tensor(0.77, dtype=torch.float64),
                                            torch.tensor(1.0, dtype=torch.float64))
                _nvf_raster_read_out('torch', 'period', dual, raster_normal_method=method)
    with pytest.raises(TypeError, match="raster_normal_method='distance' carries it"):
        run()


def test_a_freeze_takes_its_record_on_the_cell_s_value():
    """A freeze is the eager pass, and its record is taken on the cell's value -- a PyTorch
    ``period`` under autograd included, which the live solve no longer detaches for the normal
    field. A replay holds that field fixed on both backends, so their derivatives agree."""
    jax = pytest.importorskip('jax')
    torch = pytest.importorskip('torch')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()

    def replayed(backend, p):
        lift = (lambda v: jnp.asarray(np.asarray(v))) if backend == 'jax' else (lambda v: torch.as_tensor(np.asarray(v)))
        s = _legacy_wavebit_rcwa(backend=backend, structure=lift(_SQUARE_ROD), period=[p, lift(0.61)],
                         thickness=[0.2], theta=0.2, phi=0.3, psi=0.4, wavelength=0.777, top=1.0,
                         bot=2.25, truncation_order=[2, 2], factorization='nvf', layer_algorithm='SMM')
        return s, jnp if backend == 'jax' else torch

    x = torch.tensor(0.77, dtype=torch.float64, requires_grad=True)
    solver, _ = replayed('torch', x)
    geometry = solver.freeze_geometry()
    got = torch.autograd.grad(solver.solve(geometry=geometry).R.sum().real, x)[0]
    geometry_jax = replayed('jax', 0.77)[0].freeze_geometry()
    want = jax.grad(lambda p: jnp.sum(replayed('jax', p)[0].solve(geometry=geometry_jax).R).real)(jnp.asarray(0.77))
    assert float(got) == pytest.approx(float(want), rel=1e-11)


# ------------------------------------------------- one lattice, two uses: `meshgrid_xy` and `rcwa`

#: The scene both of the next two tests are sited on: a genuine Cartesian circle in a cell that
#: is square at 90 degrees and strongly skewed at 20, where a raster read on the wrong basis is
#: an ellipse rather than a slightly-wrong circle.
_L, _N, _R, _EPS = 640.0, 64, 100.0, 12.25


def _cell_at(gamma_deg, length=_L):
    """``|a1| = |a2| = length`` with ``gamma`` between them -- one knob, so a derivative is one."""
    g = np.radians(gamma_deg)
    return wavebit.Lattice.oblique(length, length, g)


def _sum_t(basis, eps, truncation=6):
    s = _legacy_wavebit_rcwa(backend='numpy', wavelength=900.0, lattice=basis, truncation_order=[truncation] * 2,
                     top=1.0, bot=1.0, theta=0.0, phi=0.0, psi=0.0, thickness=[300.0],
                     structure=np.asarray(eps)[None], factorization='nvf')
    return float(np.sum(np.asarray(s.solve().T)))


def _aspect_of_the_lit_pixels(eps, basis):
    """How round the *solved* structure is: the lit pixels placed on ``basis``, as a ratio.

    Read off the covariance rather than by fitting a circle, so it needs no centre and no
    threshold. A round feature gives 1; the number is the axis ratio of the ellipse of inertia.
    """
    A = np.asarray(basis)
    t = (np.arange(_N) + 0.5) / _N - 0.5
    U, V = np.meshgrid(t, t)
    X, Y = U * A[0, 0] + V * A[0, 1], U * A[1, 0] + V * A[1, 1]
    lit = np.asarray(eps) > 1.0
    w = np.linalg.eigvalsh(np.cov(np.stack([X[lit], Y[lit]])))
    return float(np.sqrt(w[1] / w[0]))


def test_the_two_uses_of_a_lattice_have_to_be_the_same_one():
    """The cell is needed twice -- to place the pixels and to solve them -- and only sameness saves it.

    ``meshgrid_xy`` returns genuine Cartesian coordinates; the lattice is not in the output, it is the
    *conversion*, because the array holds pixel indices and ``r = (u-0.5)*a1 + (v-0.5)*a2`` is
    the only thing that places them. So the same array means a different structure under a
    different basis, and the failure mode is the two uses diverging. Measured here, on a
    radius-100 Cartesian circle in a 640-unit cell at 64 px::

        grid's cell   solve's cell   aspect   sum(T)
        -----------   ------------   ------   -----
        90 deg        90 deg          1.00    0.157
        90 deg        20 deg          5.67    0.997
        20 deg        90 deg          5.60    0.532
        20 deg        20 deg          1.01    0.288

    Only the diagonal is round -- **the angle is irrelevant and sameness is the whole rule.**
    The top-right row is the dangerous one because it is what a caller who swaps ``lattice=``
    and reuses the array gets: ``sum(T)`` 0.157 -> 0.997, no error, no warning, and energy
    conserved throughout, which is why nothing downstream can be made to catch it.

    :meth:`Lattice.meshgrid_xy` exists for this and only this. It is a nudge, not a guarantee -- the
    free function still takes any ``lattice=`` -- and provenance cannot be attached to the
    array either, because the first ``np.where`` turns the coordinates into permittivity and
    there is nothing left to carry a tag.
    """
    drawn = {g: np.where(np.asarray(_cell_at(g).meshgrid_xy((_N, _N))[0]) ** 2
                         + np.asarray(_cell_at(g).meshgrid_xy((_N, _N))[1]) ** 2 < _R ** 2, _EPS, 1.0)
             for g in (90, 20)}

    aspect = {(g, s): _aspect_of_the_lit_pixels(drawn[g], _cell_at(s))
              for g in (90, 20) for s in (90, 20)}
    assert aspect[(90, 90)] == pytest.approx(1.00, abs=0.02)
    assert aspect[(20, 20)] == pytest.approx(1.01, abs=0.02)
    assert aspect[(90, 20)] == pytest.approx(5.67, rel=0.02)      # an ellipse, not a circle
    assert aspect[(20, 90)] == pytest.approx(5.60, rel=0.02)

    # ... and it is not a small perturbation of the answer either
    agree = _sum_t(_cell_at(90), drawn[90])
    diverge = _sum_t(_cell_at(20), drawn[90])
    assert agree == pytest.approx(0.157, abs=0.01)
    assert diverge == pytest.approx(0.997, abs=0.01)


def test_the_method_and_the_free_function_are_one_call():
    """``A.meshgrid_xy(g)`` is ``wavebit.meshgrid_xy(g, lattice=A)``, to the byte, on every spelling of a cell."""
    for A in (wavebit.Lattice.hexagonal(400.0), wavebit.Lattice.rectangular(700.0, 1100.0),
              wavebit.Lattice.oblique(400.0, 520.0, np.radians(105.0)), as_lattice(lattice=SHEAR)):
        by_method = [np.asarray(c).tobytes() for c in A.meshgrid_xy((9, 13))]
        by_function = [np.asarray(c).tobytes() for c in _legacy_wavebit_meshgrid_xy((9, 13), lattice=A)]
        assert by_method == by_function, A

    # the keywords ride through rather than being quietly dropped
    A = wavebit.Lattice.hexagonal(400.0)
    assert [np.asarray(c).tobytes() for c in A.meshgrid_xy((5, 7), dtype=np.float32)] ==\
        [np.asarray(c).tobytes() for c in _legacy_wavebit_meshgrid_xy((5, 7), lattice=A, dtype=np.float32)]
    with pytest.raises(ValueError, match='backend'):
        A.meshgrid_xy((4, 4), backend=9)
    with pytest.raises(ValueError, match='rows, columns'):
        A.meshgrid_xy((4,))

    # The first parameter is `grid_shape`. Plain `shape` collides with geometry -- this package
    # spells a piece of geometry a shape -- but the word is also what says the pair is
    # rows-first, the way an array's shape is; `sample_x` / `sample_y` are the x-first spelling
    # and mean counts per named axis. So the prefix disambiguates rather than the word changing.
    assert [np.asarray(c).tobytes() for c in A.meshgrid_xy(grid_shape=(9, 13))] ==\
        [np.asarray(c).tobytes() for c in _legacy_wavebit_meshgrid_xy(grid_shape=(9, 13), lattice=A)]
    with pytest.raises(TypeError):
        A.meshgrid_xy(shape=(9, 13))


def test_naming_both_period_and_lattice_is_refused():
    """Two spellings of one cell, not two cells -- and `lattice` used to win in silence.

    ``period`` is ``(|a1|, |a2|)``, the angle already gone, so on a skewed cell the two cannot
    both be honoured. Until 2026-09-01 the basis won and the period was dropped without a word,
    which reads as a lattice effect and is not one.

    **The refusal has to key on the keyword being *named*, not on the values disagreeing**,
    and that is what makes it delicate: three internal paths legitimately hold both and hand
    them on. Each is exercised below, because a refusal that broke any of them would take jit,
    the typed container, or the document format with it.
    """
    A = wavebit.Lattice.hexagonal(400.0)
    eps = np.where(np.asarray(A.meshgrid_xy((16, 16))[0]) ** 2 < 100.0 ** 2, 5.76, 1.0)[None]
    base = dict(backend='numpy', structure=eps, thickness=[300.0], wavelength=900.0,
                truncation_order=[2, 2], factorization='nvf')

    with pytest.raises(ValueError, match='period and lattice both given'):
        _legacy_wavebit_rcwa(**base, period=[700.0, 700.0], lattice=A)
    # ...and not only when they disagree: the values here are exactly `periods_of(A)`
    with pytest.raises(ValueError, match='period and lattice both given'):
        _legacy_wavebit_rcwa(**base, period=[400.0, 400.0], lattice=A)
    _legacy_wavebit_rcwa(**base, lattice=A)                       # one or the other is fine
    _legacy_wavebit_rcwa(**base, period=[400.0, 400.0])

    # 1. the JAX pytree rebuild: `period` is a child, `lattice` is aux data, so `__init__`
    #    sees both on every jitted call. `_tree_unflatten` drops the period, which is a no-op
    #    because assigning the basis overwrites the period slot anyway -- asserted here.
    jax = pytest.importorskip('jax')
    solver = _legacy_wavebit_rcwa(**{**base, 'backend': 'jax'}, lattice=A)
    leaves, treedef = jax.tree_util.tree_flatten(solver)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert np.allclose(np.asarray(rebuilt.lattice), np.asarray(A))
    assert np.allclose(np.asarray(rebuilt.period), np.asarray(solver.period))

    # 2. the typed container, which holds both by design (`period` is its derived readout)
    from wavebit._common.periodic import Stack
    stack = Stack.from_structure(eps, [300.0], lattice=A)
    kw = stack.as_kwargs()
    assert 'lattice' in kw and 'period' not in kw
    _legacy_wavebit_rcwa(**kw, backend='numpy', wavelength=900.0, truncation_order=[2, 2],
                 factorization='nvf')

    # 3. the document format, which *writes* `period` into every saved stack (`to_dict` emits
    #    it unconditionally), so a skewed document carries both and must still load and run.
    from wavebit._common.periodic import Incidence
    from wavebit._common._jobs_v1 import JobSpec
    spec = JobSpec(stack=stack, incidence=Incidence(wavelength=900.0, tetm='te'))
    reloaded = JobSpec.from_json(spec.to_json())
    assert 'period' in spec.to_dict()['stack']            # the writer still emits it
    assert np.allclose(np.asarray(as_lattice(lattice=reloaded.stack.lattice)), np.asarray(A))
    assert reloaded.key() == spec.key()


def test_a_cell_built_the_documented_way_survives_the_document():
    """``Stack`` took a ``Lattice`` and then ``to_json`` refused it -- accepted, unwritable.

    ``Stack`` stores the plain ``(2, 2)`` on purpose ("this layer passes through, and ingest
    converts"), and ``_jsonable`` recognises what it can write by ``hasattr(value, 'tolist')``.
    A ``Lattice`` has ``__array__`` but had no ``tolist``, so the cell built the way every
    document recommends -- ``wavebit.Lattice.hexagonal(400.)`` -- passed ``Stack.check`` and died at
    ``to_json`` with "value of type Lattice is not JSON-representable". Being accepted by one
    door and refused by the next is the failure mode; a plain 2x2 always worked.

    ``axis_aligned`` is not carried and does not need to be -- it is read back off the basis at
    ingest, which is where it is settled anyway -- so the round trip returns a nested list
    rather than a ``Lattice``, exactly as it already did for an ndarray.
    """
    from wavebit._common.periodic import Incidence
    from wavebit._common.periodic import Stack
    from wavebit._common._jobs_v1 import JobSpec

    A = wavebit.Lattice.hexagonal(400.0)
    assert A.tolist() == np.asarray(A).tolist()          # the array form, in plain Python

    for cell in (A, np.asarray(A), np.asarray(A).tolist()):
        stack = Stack.from_structure(np.ones((1, 4, 4)) * 2.0, [300.0], lattice=cell)
        assert not stack.check()                         # accepted...
        spec = JobSpec(stack=stack, incidence=Incidence(wavelength=900.0, tetm='te'))
        reloaded = JobSpec.from_json(spec.to_json())      # ...and writable
        assert np.allclose(np.asarray(as_lattice(lattice=reloaded.stack.lattice)),
                           np.asarray(A))
        assert reloaded.key() == spec.key()

    # and the reloaded document still solves the cell it named
    stack = Stack.from_structure(np.ones((1, 4, 4)) * 2.0, [300.0], lattice=A)
    kw = JobSpec.from_json(JobSpec(
        stack=stack, incidence=Incidence(wavelength=900.0, tetm='te')).to_json()).stack.as_kwargs()
    solver = _legacy_wavebit_rcwa(**kw, backend='numpy', truncation_order=[2, 2], wavelength=900.0,
                          factorization='nvf')
    assert np.allclose(np.asarray(solver.lattice), np.asarray(A))


def test_a_structure_with_no_cell_is_refused_rather_than_solved_on_the_unit_one():
    """``period=(1., 1.)`` is a real cell; assuming it for a structure nobody sized is not.

    The default is the coherent partner of ``wavelength=1.`` and 35 call sites in this
    repository rely on it -- every one of them building a solver with **no structure**, to
    exercise the spec plumbing. Those still build. What is refused is *solving a structure* on
    a cell nobody chose.

    Measured, and it is why this is a refusal and not a warning: the same hex scene with
    ``lattice=`` forgotten answers **0.989790** against the correct **0.927664**, no error and
    energy conserved. The parametric path was already safe (a shape's lengths are absolute, so
    the omission raises "larger than the period"); the raster was the only silent one, because
    a raster carries no length of its own.
    """
    A = wavebit.Lattice.hexagonal(400.0)
    X, Y = (np.asarray(c) for c in A.meshgrid_xy((64, 64)))
    eps = np.where(X ** 2 + Y ** 2 < 90.0 ** 2, 12.25, 1.0)[None]
    base = dict(backend='numpy', thickness=[300.0], wavelength=900.0, truncation_order=[6, 6],
                top=1.0, bot=1.0, theta=0.0, phi=0.0, psi=0.0, factorization='nvf')

    with pytest.raises(ValueError, match='no cell was given'):
        _legacy_wavebit_rcwa(**base, structure=eps)

    # the door the constructor cannot watch: a structure assigned afterwards
    late = _legacy_wavebit_rcwa(**base)
    late.structure = eps
    with pytest.raises(ValueError, match='no cell was given'):
        late.solve()

    # a solver with no structure still builds on the default -- the 35 sites
    _legacy_wavebit_rcwa(**base)
    # ...and naming the cell, by either spelling, is all it takes
    stated = float(np.sum(np.asarray(_legacy_wavebit_rcwa(**base, structure=eps, lattice=A).solve().T)))
    assert stated == pytest.approx(0.927664, abs=1e-4)

    # what the refusal is standing in front of: the unit cell answers, plausibly and wrongly
    silent = _legacy_wavebit_rcwa(**base, structure=eps, period=[1.0, 1.0])
    got = float(np.sum(np.asarray(silent.solve().T)))
    assert got == pytest.approx(0.989790, abs=1e-4)
    assert abs(got - stated) > 0.05                       # not a rounding difference


def test_the_two_meshgrids_are_one_mesh_in_two_frames():
    """``meshgrid_xy`` and ``meshgrid_uv`` are the same points, expressed two ways.

    The suffix is the whole point of the pair: one mesh, and the question is which coordinate
    system to hand it back in. ``_xy`` moves when the basis does; ``_uv`` does not read the
    basis at all, which is what makes it the lattice frame -- a pattern written on it is a set
    of *fractions* and stays correct on every cell.

    Both return filled 2-D arrays rather than 1-D axes, and on a skewed cell they have to:
    ``X`` depends on the row as well as the column, because a pixel's own edges are ``a1/Nx``
    and ``a2/Ny``. That is asserted below rather than described.
    """
    hexa = wavebit.Lattice.hexagonal(640.0)
    X, Y = (np.asarray(c) for c in hexa.meshgrid_xy((8, 8)))
    U, V = (np.asarray(c) for c in hexa.meshgrid_uv((8, 8)))
    assert X.shape == U.shape == (8, 8)                    # filled, not 1-D axes

    # `_uv` ignores the basis: any cell gives the same fractions
    for other in (wavebit.Lattice.rectangular(999.0, 7.0),
                  wavebit.Lattice.oblique(3.0, 400.0, np.radians(20.0))):
        assert np.array_equal(U, np.asarray(other.meshgrid_uv((8, 8))[0]))
    assert U.min() == pytest.approx(-0.4375) and U.max() == pytest.approx(0.4375)

    # `_xy` is exactly that mesh carried through the basis
    A = np.asarray(hexa)
    assert np.allclose(X, U * A[0, 0] + V * A[0, 1])
    assert np.allclose(Y, U * A[1, 0] + V * A[1, 1])

    # pixel centres, not edges: N per row, and half a pixel in from the wall
    rect = wavebit.Lattice.rectangular(640.0, 640.0)
    xs = np.asarray(rect.meshgrid_xy((4, 4))[0])[0]
    assert len(xs) == 4                                    # edges would be 5
    assert xs[0] == pytest.approx(-320.0 + 0.5 * 160.0)

    # a pixel is a parallelogram, and its edges are a1/n and a2/n -- which is why a skewed
    # cell cannot separate into 1-D axes and a rectangular one can
    step_col = np.array([X[0, 1] - X[0, 0], Y[0, 1] - Y[0, 0]])
    step_row = np.array([X[1, 0] - X[0, 0], Y[1, 0] - Y[0, 0]])
    assert np.allclose(step_col, A[:, 0] / 8) and np.allclose(step_row, A[:, 1] / 8)
    assert not np.allclose(X, X[0][None, :])               # skewed: X reads the row too
    Xr = np.asarray(rect.meshgrid_xy((8, 8))[0])
    assert np.allclose(Xr, Xr[0][None, :])                 # rectangular: it does not


def test_a_declared_structure_is_refused_on_another_cell():
    """``Lattice.drawn`` is the Cartesian frame's invariant, and the only one either frame has.

    A raster is legal on any basis, so a structure drawn on one cell and solved on another is
    silent and large: a radius-100 circle on a 640 square, solved on ``hexagonal(640.)``, gives
    ``sum(T) = 0.251270`` where redrawing gives 0.350164. Energy conserves either way and it
    reads as the lattice effect the caller asked for, which is what makes it hard to catch.

    **The lattice frame has nothing to check and is left alone.** A bare array is *meant* to be
    portable -- fractions of the cell -- so it stays accepted everywhere, which is also what
    every pre-existing caller passes.
    """
    sq, hx = wavebit.Lattice.rectangular(640.0, 640.0), wavebit.Lattice.hexagonal(640.0)
    X, Y = (np.asarray(c) for c in sq.meshgrid_xy((64, 64)))
    layer = np.where(X ** 2 + Y ** 2 < 100.0 ** 2, 12.25, 1.0)[None]
    base = dict(thickness=[300.0], wavelength=900.0, truncation_order=[6, 6], top=1.0, bot=1.0,
                theta=0.0, phi=0.0, psi=0.0, factorization='nvf')

    def total(cell, structure, backend='numpy'):
        s = _legacy_wavebit_rcwa(backend=backend, lattice=cell, structure=structure, **base)
        return float(np.sum(np.asarray(s.solve().T)))

    assert total(sq, sq.drawn(layer)) == pytest.approx(0.157394, abs=1e-5)
    with pytest.raises(ValueError, match='drawn on a different cell'):
        total(hx, sq.drawn(layer))

    # the bare array is the other frame, and is not touched
    assert total(hx, layer) == pytest.approx(0.251270, abs=1e-5)

    # ...and the number the refusal stands in front of is not a rounding difference
    Xh, Yh = (np.asarray(c) for c in hx.meshgrid_xy((64, 64)))
    redrawn = np.where(Xh ** 2 + Yh ** 2 < 100.0 ** 2, 12.25, 1.0)[None]
    assert abs(total(hx, hx.drawn(redrawn)) - total(hx, layer)) > 0.09


def test_the_documented_combination_table_is_what_the_code_does():
    """Every row of ``docs/theory/rcwa/oblique-lattice.md`` "Every combination, measured", re-measured.

    The table is the page's summary of four separate mechanisms -- the two refusals on naming a
    cell, the declaration check, and the parametric path's freedom -- so it is exactly the kind of
    text that rots one row at a time while each mechanism's own test stays green.
    """
    A = wavebit.Lattice.rectangular(640.0, 640.0)
    B = wavebit.Lattice.oblique(640.0, 640.0, 70.0)
    X, Y = (np.asarray(c) for c in A.meshgrid_xy((128, 128)))
    ras = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)[None]
    ana = [{'background': 1.0, 'shapes': [
        {'type': 'circle', 'cx': 0.0, 'cy': 0.0, 'lx': 300.0, 'material': 12.25}]}]

    def total(**kw):
        s = _legacy_wavebit_rcwa(backend='numpy', thickness=[300.0], wavelength=900.0,
                         truncation_order=[6, 6], top=1.0, bot=1.0, theta=0.0, phi=0.0,
                         psi=0.0, factorization='nvf', **kw)
        return float(np.sum(np.asarray(s.solve().T)))

    ON_A = 0.420214
    assert total(period=[640.0, 640.0], structure=ras) == pytest.approx(ON_A, abs=1e-5)
    assert total(lattice=A, structure=ras) == pytest.approx(ON_A, abs=1e-5)
    assert total(lattice=B, structure=ras) == pytest.approx(0.110040, abs=1e-5)  # the hazard
    with pytest.raises(ValueError, match='both given'):
        total(period=[640.0, 640.0], lattice=A, structure=ras)
    with pytest.raises(ValueError, match='no cell was given'):
        total(structure=ras)

    assert total(lattice=A, structure=A.drawn(ras)) == pytest.approx(ON_A, abs=1e-5)
    with pytest.raises(ValueError, match='drawn on a different cell'):
        total(lattice=B, structure=A.drawn(ras))
    # the check compares bases, not keywords, so the other spelling of the same cell passes
    assert total(period=[640.0, 640.0], structure=A.drawn(ras)) == pytest.approx(ON_A, abs=1e-5)

    assert total(lattice=A, structure=ana) == pytest.approx(0.438099, abs=1e-5)
    assert total(lattice=B, structure=ana) == pytest.approx(0.121451, abs=1e-5)  # also correct
    with pytest.raises(ValueError, match='no cell was given'):
        total(structure=ana)
    with pytest.raises(ValueError, match='no frame to declare'):
        A.drawn(ana)


def test_the_parametric_spelling_has_no_frame_to_declare():
    """``drawn`` refuses a parametric structure, because moving its cell is *legal*.

    A shape's ``lx`` and ``cx`` are absolute Cartesian lengths, so the same recipe describes
    the same geometry on every cell -- solving it on a different one is a thing a caller may
    legitimately want, not a mistake. Wrapping it would turn that into a refusal of a
    **correct** answer, and a guard that blocks correct work is worse than no guard: measured,
    two shapes on a 640 square give 0.999273073 and the identical structure on
    ``hexagonal(640.)`` gives 0.999866166, and both are right.

    Those two numbers were 0.999232558 and 0.999851063 until 2026-09-06, when the rectangle's
    field took fixed face normals over its ring of images (the piece field) -- a layer holding
    a box moves by that class of amount, the accepted price of fixed normals (the corner
    quadrants read the diagonal of their two faces rather than the radial direction, which is
    what buys the exact grating and the sheared and tilted boxes). The values were re-pinned
    once in between to a two-stage blend's 0.999282 / 0.999870 and that pin lasted, on a 1e-5
    tolerance, 1.07e-6 short of failing after the one-stage blend replaced it. The rows of the
    one-stage tree, at ``shape_nvf_grid_size`` 1024, against a raster of the same two shapes on each
    cell factorized by NVF with the ``'contour'`` field:

        square   order 6   fold 0.999232558   pieces 0.999273073   raster N=640 0.999166752
                                                                   raster N=1280 0.999175416
                 order 9   fold 0.999359317   pieces 0.999389752   raster N=640 0.999355565
                                                                   raster N=1280 0.999366428
        hex      order 6   fold 0.999851063   pieces 0.999866166   raster N=640 0.999827858
                                                                   raster N=1280 0.999832264
                 order 9   fold 0.999912730   pieces 0.999923934   raster N=640 0.999906577
                                                                   raster N=1280 0.999911943

    From the N = 1280 reference the fold sits 5.7e-5 / 7.1e-6 (square, orders 6 / 9) and
    1.9e-5 / 7.9e-7 (hex), the pieces 9.8e-5 / 2.3e-5 and 3.4e-5 / 1.2e-5: the raster
    instrument sits nearer the fold at both orders on both cells, and that is stated rather
    than read as a verdict -- its ``'contour'`` construction is distance-based and extends off
    the interface the way the corner-radial rule did, and off the interface a normal field is
    a numerical device. The point of the test -- a different cell, a different and still-right
    answer -- is unchanged. Pinned to 1e-7 now: a rounding-level change should not pass.

    The raster is the only spelling with a frame, because its pixels are fractions of the cell.
    """
    sq, hx = wavebit.Lattice.rectangular(640.0, 640.0), wavebit.Lattice.hexagonal(640.0)
    shapes = [{'background': 1.0, 'shapes': [
        {'type': 'circle', 'cx': -150.0, 'cy': 0.0, 'lx': 160.0, 'material': 12.25},
        {'type': 'rectangle', 'cx': 150.0, 'cy': 0.0, 'lx': 160.0, 'ly': 100.0,
         'material': 9.0}]}]

    with pytest.raises(ValueError, match='no frame to declare'):
        sq.drawn(shapes)

    def total(cell):
        s = _legacy_wavebit_rcwa(backend='numpy', lattice=cell, structure=shapes, thickness=[300.0],
                         wavelength=900.0, truncation_order=[6, 6], top=1.0, bot=1.0,
                         theta=0.0, phi=0.0, psi=0.0)
        return float(np.sum(np.asarray(s.solve().T)))

    assert total(sq) == pytest.approx(0.999273073, abs=1e-7)
    assert total(hx) == pytest.approx(0.999866166, abs=1e-7)   # a different cell, still right

    # the raster with the same two features does have a frame, and keeps its guard
    X, Y = (np.asarray(c) for c in sq.meshgrid_xy((64, 64)))
    two = np.where(((X + 150.0) ** 2 + Y ** 2 < 80.0 ** 2)
                   | ((X - 150.0) ** 2 + Y ** 2 < 80.0 ** 2), 12.25, 1.0)[None]
    with pytest.raises(ValueError, match='drawn on a different cell'):
        _legacy_wavebit_rcwa(backend='numpy', lattice=hx, structure=sq.drawn(two), thickness=[300.0],
                     wavelength=900.0, truncation_order=[6, 6], top=1.0, bot=1.0,
                     theta=0.0, phi=0.0, psi=0.0, factorization='nvf').solve()


def test_the_declaration_survives_every_backend_and_the_jit_boundary():
    """The reason it is a wrapper and not an ndarray subclass, pinned.

    A subclass was the obvious mechanism and it only works on NumPy: ``jnp.asarray`` and
    ``torch.as_tensor`` copy the numbers into their own type and the Python attribute is gone,
    so the guard would have been live on one backend and **silently absent** on the other two
    -- the worst shape a guard can have. The wrapper is taken apart at ingest instead, so what
    travels is an ordinary array plus one aux key.

    It has to survive the pytree round trip too: ``_solve_field_compiled``, the body of the
    jitted ``solve_field``, is ``jax.jit``-decorated with ``self`` at argnum 0, so every jitted
    call rebuilds the solver, and a declaration lost there would stop checking without saying
    so.
    """
    sq, hx = wavebit.Lattice.rectangular(640.0, 640.0), wavebit.Lattice.hexagonal(640.0)
    X, Y = (np.asarray(c) for c in sq.meshgrid_xy((24, 24)))
    layer = np.where(X ** 2 + Y ** 2 < 100.0 ** 2, 12.25, 1.0)[None]
    base = dict(thickness=[300.0], wavelength=900.0, truncation_order=[3, 3], top=1.0, bot=1.0,
                theta=0.0, phi=0.0, psi=0.0, factorization='nvf')

    for backend, cast in (('numpy', lambda a: a),
                          ('jax', lambda a: pytest.importorskip('jax.numpy').asarray(a)),
                          ('torch', lambda a: pytest.importorskip('torch').as_tensor(a))):
        _legacy_wavebit_rcwa(backend=backend, lattice=sq, structure=sq.drawn(cast(layer)), **base).solve()
        with pytest.raises(ValueError, match='drawn on a different cell'):
            _legacy_wavebit_rcwa(backend=backend, lattice=hx,
                         structure=sq.drawn(cast(layer)), **base).solve()

    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    solver = _legacy_wavebit_rcwa(backend='jax', lattice=sq, structure=sq.drawn(jnp.asarray(layer)), **base)
    leaves, treedef = jax.tree_util.tree_flatten(solver)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt._structure_drawn_on is not None
    assert np.allclose(np.asarray(rebuilt._structure_drawn_on, dtype=float), np.asarray(sq))
    rebuilt.lattice = hx
    with pytest.raises(ValueError, match='drawn on a different cell'):
        rebuilt.solve()


@pytest.mark.parametrize('spelling', ['period', 'lattice'])
def test_a_declared_structure_crosses_the_jitted_door_and_a_moved_cell_is_refused_there(spelling):
    """The declaration is checked on the live solver, before the compiled call.

    Inside the compiled ``solve_field`` the cell is a traced child -- the period always was one,
    and the basis is one since 2026-09-24 -- so the comparison cannot run there: a structure
    from ``Lattice.drawn`` on a solver given ``period=`` raised ``TracerArrayConversionError``
    at the check on every call through that door, the cell it was drawn on included; given
    ``lattice=``, it would have since the basis became a child. The door now makes the
    check itself on the concrete cell it was handed and the one inside skips a traced cell,
    so the declared structure answers as the eager door does and a moved cell is refused.
    """
    pytest.importorskip('jax')
    sq = wavebit.Lattice.rectangular(640.0, 640.0)
    X, Y = (np.asarray(c) for c in sq.meshgrid_xy((12, 12)))
    layer = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)[None]
    cell = dict(period=[640.0, 640.0]) if spelling == 'period' else dict(lattice=sq)
    solver = _legacy_wavebit_rcwa(backend='jax', structure=sq.drawn(layer), thickness=[300.0],
                          wavelength=900.0, truncation_order=[2, 2], top=1.0, bot=1.0,
                          theta=0.1, phi=0.2, psi=0.3, factorization='nvf', answers='field',
                          **cell)
    geometry = solver.freeze_geometry()
    got, _ = solver.solve_field(3, 3, 2, geometry=geometry)
    want, _ = solver.solve_field_eager(3, 3, 2, geometry=geometry)
    assert np.abs(np.asarray(got.T) - np.asarray(want.T)).max() < 1e-12
    moved = (dict(period=[700.0, 640.0]) if spelling == 'period'
             else dict(lattice=wavebit.Lattice.hexagonal(640.0)))
    with pytest.raises(ValueError, match='drawn on a different cell'):
        solver.solve_field(3, 3, 2, geometry=geometry, **moved)


def test_a_declared_structure_on_a_traced_cell_is_compared_under_grad_and_refused_under_jit():
    """The check reads a ``jax.grad`` cell by its primal, and refuses a ``jax.jit`` one by name.

    It read the cell with ``np.asarray``, which a grad tracer refuses as much as a jit one, so
    any gradient through the cell of a declared structure died in the check with
    ``TracerArrayConversionError``. Under ``jax.grad`` the cell has a value, and the line every
    geometry check here draws puts it on the checked side: the cell it was drawn on answers, a
    moved one is refused. Under ``jax.jit`` there is no value, and outside the jitted
    ``solve_field`` -- which compares the concrete cell before its compiled call -- nothing has
    compared it, so a moved cell there would be the silent answer the declaration exists to
    stop. It is refused, naming the ways that can compare.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()
    sq = wavebit.Lattice.rectangular(640.0, 640.0)
    X, Y = (np.asarray(c) for c in sq.meshgrid_xy((12, 12)))
    layer = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)[None]
    # Li's rule, not NVF: NVF's own record check reads the cell with `np.asarray` too
    # (`factorization._lattice_key`), a separate refusal of a grad-traced cell that this does
    # not reach.
    solver = _legacy_wavebit_rcwa(backend='jax', lattice=sq, structure=sq.drawn(layer), thickness=[300.0],
                          wavelength=900.0, truncation_order=[2, 2], top=1.0, bot=1.0,
                          theta=0.1, phi=0.2, psi=0.3)
    geometry = solver.freeze_geometry()

    def total(cell):
        # Declared axis-aligned, as `Lattice.rectangular` would: a bare traced array cannot
        # say so, and Li's rule refuses a cell it cannot see is rectangular.
        basis = wavebit.Lattice(cell[:, 0], cell[:, 1], True)
        return jnp.sum(solver.solve(lattice=basis, geometry=geometry).T).real

    drawn_on = jnp.asarray(np.asarray(sq))
    assert np.isfinite(np.asarray(jax.grad(total)(drawn_on))).all()
    with pytest.raises(ValueError, match='drawn on a different cell'):
        jax.grad(total)(drawn_on + jnp.asarray([[60.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match='traced, under jax.jit or jax.vmap'):
        jax.jit(total)(drawn_on)
    assert np.array_equal(np.asarray(solver.lattice), np.asarray(sq))


def test_a_solver_handed_to_jax_jit_whole_still_solves_its_declared_structure():
    """``jax.jit(lambda s: s.solve(...))(solver)`` on a ``Lattice.drawn`` structure answers.

    The cell basis became a pytree child on 2026-09-24, so inside any jit that takes the solver
    itself as an argument the cell is a tracer, and the declaration check -- which reads it --
    refused a solver it had accepted while the basis rode in aux data. The flatten that starts
    the trace now makes the comparison while the cell is still concrete, and the rebuilt copy
    trusts it for as long as it holds that same cell. So the whole-solver jit answers what the
    eager solve does; a cell moved on the live solver is refused at the flatten, by name; a
    cell reassigned *inside* the trace was compared by nothing, and is refused; and a rebuilt
    copy flattens again, which it could not while the declaration came back as a tuple.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()
    hx = wavebit.Lattice.hexagonal(640.0)
    X, Y = (np.asarray(c) for c in hx.meshgrid_xy((12, 12)))
    layer = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)[None]
    solver = _legacy_wavebit_rcwa(backend='jax', lattice=hx, structure=hx.drawn(layer), thickness=[300.0],
                          wavelength=900.0, truncation_order=[2, 2], top=1.0, bot=1.0,
                          theta=0.1, phi=0.2, psi=0.3, factorization='nvf', answers='field')
    geometry = solver.freeze_geometry()
    eager = float(jnp.sum(solver.solve(geometry=geometry).T).real)

    whole = jax.jit(lambda s: jnp.sum(s.solve(geometry=geometry).T).real)
    assert float(whole(solver)) == pytest.approx(eager, abs=1e-12)

    def reassigned(s, cell):
        return jnp.sum(s.solve(lattice=wavebit.Lattice(cell[:, 0], cell[:, 1], False),
                               geometry=geometry).T).real
    with pytest.raises(ValueError, match='traced, under jax.jit or jax.vmap'):
        jax.jit(reassigned)(solver, jnp.asarray(np.asarray(hx)))

    leaves, treedef = jax.tree_util.tree_flatten(solver)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    jax.tree_util.tree_flatten(rebuilt)                        # a second flatten
    result, _ = rebuilt.solve_field(3, 3, 2, geometry=geometry)
    assert float(jnp.sum(result.T).real) == pytest.approx(eager, abs=1e-12)

    solver.lattice = wavebit.Lattice.rectangular(640.0, 640.0)
    with pytest.raises(ValueError, match='drawn on a different cell'):
        whole(solver)


def test_a_structure_redeclared_inside_the_trace_is_not_trusted():
    """The flatten's comparison covers the declaration it compared, not a later one.

    Inside a whole-solver ``jax.jit`` the cell is a traced child, and the rebuilt copy trusted
    the flatten's comparison for as long as it held the same *cell*. A structure redeclared on
    another cell inside the trace kept that cell, so it was trusted: measured on a hexagonal
    cell, a raster declared on a square one answered ``0.130064`` where the eager solve refuses.
    The trust is keyed on the declaration too, which is a child beside the cell.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()
    sq, hx = wavebit.Lattice.rectangular(640.0, 640.0), wavebit.Lattice.hexagonal(640.0)
    X, Y = (np.asarray(c) for c in hx.meshgrid_xy((8, 8)))
    layer = np.where(X ** 2 + Y ** 2 < 150.0 ** 2, 12.25, 1.0)[None]
    solver = _legacy_wavebit_rcwa(backend='jax', lattice=hx, structure=hx.drawn(layer), thickness=[300.0],
                          wavelength=900.0, truncation_order=[1, 1], top=1.0, bot=1.0,
                          theta=0.1, phi=0.2, psi=0.3, factorization='nvf', answers='field')
    geometry = solver.freeze_geometry()

    def redeclared(s):
        s.structure = sq.drawn(layer)
        return jnp.sum(s.solve(geometry=geometry).T).real
    with pytest.raises(ValueError, match='traced, under jax.jit or jax.vmap'):
        jax.jit(redeclared)(solver)


def test_a_basis_built_before_jax_was_imported_crosses_the_jitted_door():
    """The basis is a pytree child, so its class must be a pytree before the first flatten.

    ``Lattice`` registers itself when one is built with JAX already loaded. A basis built
    first -- ``Lattice.hexagonal(...)`` ahead of the first ``rcwa(backend='jax')``, the order a
    script naturally has -- is handed on unchanged by the setter, so no later ``Lattice`` is
    built to register the class, and the jitted door refused the solver's own cell as "not a
    valid JAX type". The backend registers it on import. A fresh interpreter, because this
    process imported JAX long ago.
    """
    import os
    import subprocess
    import sys
    import textwrap
    pytest.importorskip('jax')
    child = textwrap.dedent("""
import sys
import numpy as np
from wavebit.lattice import Lattice as wavebit_Lattice
from wavebit.rcwa._factory import rcwa as wavebit_rcwa
assert 'jax' not in sys.modules
cell = wavebit_Lattice.hexagonal(700.0)
eps = np.where(np.random.default_rng(0).random((1, 6, 6)) < 0.4, 5.76, 1.0)
solver = wavebit_rcwa(backend='jax', lattice=cell, structure=eps, truncation_order=[1, 1],
                      thickness=[300.0], wavelength=900.0, theta=0.2, phi=0.1, psi=0.3,
                      answers='field', factorization='nvf')
result, _ = solver.solve_field(3, 3, 2, geometry=solver.freeze_geometry())
print('OK' if np.isfinite(np.asarray(result.T)).all() else 'not finite')
""")
    root = repository_root()
    env = {k: v for k, v in os.environ.items() if not k.startswith('JAX')}
    env['JAX_PLATFORMS'] = 'cpu'
    env['PYTHONPATH'] = os.pathsep.join((str(root / 'src'), str(root)))
    out = subprocess.run([sys.executable, '-c', child], capture_output=True, text=True, env=env,
                         cwd=str(root), encoding='utf-8')
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-1] == 'OK', out.stdout[-3000:]


def test_the_raster_basis_gradient_is_the_shear_along_one():
    """Which of the two lattice-derivatives the raster path computes, named by measurement.

    A raster is held in *lattice* coordinates, so a fixed array drags its pixels when the basis
    moves: differentiating through one asks *"tilt the cell and shear the pattern with it"*.
    The parametric path asks *"tilt the cell only"*, because its lengths are absolute Cartesian
    quantities. Both are legitimate questions and the code says which is which nowhere, so this
    test says it.

    **The identification is made against an independent path, not against the raster itself.**
    Shearing the circle along the cell turns it into an ellipse whose semi-axes and angle are
    the singular values and left singular vectors of ``A(gamma) @ A(gamma0)^-1`` -- and *that*
    is expressible analytically, staircase-free. At gamma=75 on the scene above, per degree::

        raster jax.grad                              -3.3806e-02
        analytic FD, shape sheared with the cell     -3.0704e-02     <- 10% away
        analytic FD, shape held fixed                -9.4996e-03     <- 3.6x away

    Verified stable rather than assumed: over ``truncation_order`` 6/8/10/12/14 crossed with
    raster 64/128/256, the raster gradient sits **2.8% to 23.7%** from the sheared derivative
    and **211% to 323%** from the fixed one. It is not stable below that -- at 48 px and
    ``truncation_order=5`` the two candidates cross (-9.72e-03 against -8.95e-03 and
    -3.35e-02), which is truncation error rather than a change of meaning, and is why this test
    is sited at 6/64 and not lower.

    The raster arm is ``jax.grad``, and it agrees with a finite difference over the **frozen**
    array to 0.7% (-3.3806e-02 against -3.3555e-02), so the AD is a faithful derivative of the
    loss it was handed. Redrawing the array at each gamma -- the other question, asked of the
    raster -- does not converge at all: -2.12e-01, -3.25e-01, -7.64e-01 at h = 0.5, 0.25, 0.1
    degrees, because the redraw flips pixels discretely and the quotient differentiates the
    staircase. That is a fact about a **binary** raster and not about rasters: smoothing the
    indicator over about one pixel makes the redraw differentiable, and ``jax.grad`` then agrees
    with a finite difference to **0.54%** (-8.0137e-03 against -7.9710e-03 per degree, float64).
    This docstring claimed until 2026-09-02 that the fixed-shape derivative was "not reachable
    from a raster by any means"; it is reachable, and saying otherwise told readers not to try
    something that works. What the smoothing costs is a separate and still unmeasured question
    -- see ``docs/theory/rcwa/oblique-lattice.md``, "What is binary and what is not".

    None of that changes what *this* test pins, which is that the shipped raster path, handed a
    held array, answers the shear-along question.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    gamma, h = 75.0, 0.5
    A0 = np.asarray(_cell_at(gamma))
    X, Y = (np.asarray(c) for c in _cell_at(gamma).meshgrid_xy((_N, _N)))
    eps = np.where(X ** 2 + Y ** 2 < _R ** 2, _EPS, 1.0)

    def loss(M):
        s = _legacy_wavebit_rcwa(backend='jax', wavelength=900.0, lattice=M, truncation_order=[6, 6],
                         top=1.0, bot=1.0, theta=0.0, phi=0.0, psi=0.0, thickness=[300.0],
                         structure=jnp.asarray(eps)[None], factorization='nvf')
        return jnp.sum(s.solve().T)

    # d/d gamma, in degrees: the chain rule onto the one knob `_cell_at` turns
    rad = np.radians(gamma)
    dA = np.array([[0.0, -_L * np.sin(rad)], [0.0, _L * np.cos(rad)]]) * np.pi / 180.0
    raster = float(np.sum(np.asarray(jax.grad(loss)(jnp.asarray(A0))) * dA))

    def analytic(gamma_deg, shear):
        A = np.asarray(_cell_at(gamma_deg))
        if shear:
            U, sv, _ = np.linalg.svd(A @ np.linalg.inv(A0))
            shape = dict(type='ellipse', cx=0.0, cy=0.0, lx=2 * _R * sv[0], ly=2 * _R * sv[1],
                         angle=float(np.arctan2(U[1, 0], U[0, 0])), material=_EPS)
        else:
            shape = dict(type='circle', cx=0.0, cy=0.0, lx=2 * _R, material=_EPS)
        s = _legacy_wavebit_rcwa(backend='numpy', wavelength=900.0, lattice=A, truncation_order=[6, 6],
                         top=1.0, bot=1.0, theta=0.0, phi=0.0, psi=0.0, thickness=[300.0],
                         structure=[dict(background=1.0, shapes=[shape])])
        return float(np.sum(np.asarray(s.solve().T)))

    def slope(shear):
        return (analytic(gamma + h, shear) - analytic(gamma - h, shear)) / (2 * h)

    sheared, fixed = slope(True), slope(False)
    # a degenerate scene, where the two questions had the same answer, would pass the rest
    assert abs(sheared - fixed) / abs(fixed) > 1.0, (sheared, fixed)
    assert abs(raster - sheared) / abs(sheared) < 0.25, (raster, sheared)
    assert abs(raster - fixed) / abs(fixed) > 1.5, (raster, fixed)


def test_the_two_hexagonal_spellings_are_one_lattice_and_two_calculations():
    """60 and 120 degrees generate the same lattice; they do not truncate the same way.

    The default is 120, the crystallographic setting, and the reason is not taste: the
    three-fold rotation is *visible in the primitive vectors* there and is not at 60. Measured
    below -- at 120 a 120-degree rotation sends ``a1`` straight to ``a2``; at 60 it sends it to
    ``a2 - a1``. Both are lattice vectors, as they must be for one lattice, but only one of
    them lets you read the symmetry off the basis.

    60 remains the alternative basis whose cell is two equilateral triangles, and is what
    ``docs/theory/rcwa/oblique-lattice.md`` and the S4 cross-check in it are written on.
    """
    a = 400.0
    A120 = np.asarray(wavebit.Lattice.hexagonal(a))
    A60 = np.asarray(wavebit.Lattice.hexagonal(a, np.radians(60.0)))
    assert np.allclose(A60[:, 1] - A60[:, 0], A120[:, 1])          # a2_120 = a2_60 - a1

    # the reason for the default, measured rather than asserted
    t = 2 * np.pi / 3
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    assert np.allclose(rot @ A120[:, 0], A120[:, 1])               # a1 -> a2, exactly
    assert not np.allclose(rot @ A60[:, 0], A60[:, 1])             # a1 -> a2 - a1

    def points(A):
        return {tuple(np.round(m * A[:, 0] + n * A[:, 1], 6))
                for m in range(-3, 4) for n in range(-3, 4)}

    assert len(points(A60) & points(A120)) >= 37                   # one lattice

    def g_set(A, N):
        det = np.linalg.det(A)
        b1 = 2 * np.pi / det * np.array([A[1, 1], -A[0, 1]])
        b2 = 2 * np.pi / det * np.array([-A[1, 0], A[0, 0]])
        return {tuple(np.round(m * b1 + n * b2, 9))
                for m in range(-N, N + 1) for n in range(-N, N + 1)}

    shared = len(g_set(A60, 4) & g_set(A120, 4))
    assert 55 < shared < 81, shared                                # two truncations, not one

    # and the omitted centre lands elsewhere, because the fundamental cell does
    assert 0.5 * (A120[0, 0] + A120[0, 1]) == pytest.approx(100.0)
    assert 0.5 * (A60[0, 0] + A60[0, 1]) == pytest.approx(300.0)


def test_the_solver_always_has_a_basis_to_give():
    """``solver.lattice`` materialises ``diag(period)`` rather than answering ``None``.

    One place to ask what the cell is, one type back. It answered ``None`` for the
    axis-aligned default until 2026-08-23, on the grounds that "a basis has to be concrete"
    and ``period`` may be a tracer -- which stopped being true when :class:`Lattice` split its
    numbers (pytree children, traceable) from ``axis_aligned`` (aux_data, and known from which
    keyword was used rather than from a number).

    That the ``None`` cost something is visible in the tree: ``draw.slice_structure`` reaches
    past this property to ``_geometry_lattice_for`` to get the materialised basis "instead of
    a lookalike".
    """
    eps = np.ones((1, 12, 20))
    eps[0, 3:8, 2:7] = 12.25
    kw = dict(backend='numpy', wavelength=900.0, truncation_order=dict(u=4, v=1), top=1.0, bot=1.0,
              theta=0.1, phi=0.3, psi=0.2, structure=eps, thickness=[300.0])

    by_period = _legacy_wavebit_rcwa(period=[700.0, 1100.0], **kw).lattice
    assert isinstance(by_period, Lattice) and by_period.axis_aligned is True
    assert np.allclose(np.asarray(by_period), np.diag([700.0, 1100.0]))

    by_lattice = _legacy_wavebit_rcwa(lattice=HEX, factorization='nvf', **kw).lattice
    assert isinstance(by_lattice, Lattice) and by_lattice.axis_aligned is False
    assert np.allclose(np.asarray(by_lattice), HEX)

    # a lone period is the square it has always been
    assert np.allclose(np.asarray(_legacy_wavebit_rcwa(period=[640.0], **kw).lattice),
                       np.diag([640.0, 640.0]))


def test_a_traced_period_still_gives_a_basis():
    """The case the ``None`` existed for. Its shape is a diagonal whether or not it is readable.

    So ``axis_aligned`` is ``True`` without reading a number -- which is exactly what aux_data
    is for, and why materialising is now available where it once was not.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    from wavebit.lattice import as_lattice as _as

    seen = []

    def f(p):
        A = _as(period=p)
        seen.append((type(A).__name__, A.axis_aligned))
        return jnp.sum(A.u) + jnp.sum(A.v)

    g = jax.grad(f)(jnp.array([700.0, 1100.0]))
    assert seen == [('Lattice', True)]
    assert np.allclose(np.asarray(g), [1.0, 1.0])        # d(Lx + Ly)/d(period)


def test_a_traced_period_is_still_a_cell():
    """``jax.grad`` over ``period`` solved a *different structure* until 2026-08-24.

    ``_geometry_lattice_for`` returned ``None`` when ``period`` could not be read as concrete --
    which is exactly when it is the variable under differentiation. ``None`` downstream is not
    "unknown": it is the identity metric, i.e. **square pixels**. So on a raster whose pixels
    are not square in real space, the forward solve inside ``value_and_grad`` answered for a cell
    nobody asked for, and the gradient was the exact derivative of that other function.

    Measured on a 200 x 400 cell at 32 x 32: eager ``sum(T)`` 0.964225033797 against
    0.962499142191 returned by ``value_and_grad`` -- and that second number was *bit-identical*
    to forcing ``_geometry_lattice_for`` to ``None``, which is what named the cause.

    The oracle is the definition of ``value_and_grad`` and not a physical claim: the value it
    returns is the value of the function. A square cell cannot show it -- with square pixels the
    identity metric *is* the right one -- which is why this scene is 200 x 400 on a square
    raster.

    ``rel=1e-7`` sits between two measured numbers. The suite runs JAX at its default precision
    (nothing here enables x64), so the two calls differ by 1.1e-09 relative on correct code; the
    defect moved the value by 1.8e-03. Four orders of margin below the one, two above the other.

    Nothing had to be built for the fix. :func:`~wavebit.lattice.as_lattice` has taken a
    traced ``period`` since the basis became a design variable -- a diagonal shape is known to be
    axis-aligned without reading a number, which is why that flag is aux_data -- so the call was
    there and simply was not made.
    """
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')

    n = 32
    t = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(t, t)
    structure = np.where(((U - 0.5) ** 2 + (V - 0.5) ** 2) < 0.09, 5.76, 1.0)[None, ...]

    def loss(period):
        solver = _legacy_wavebit_rcwa(backend='jax', structure=jnp.asarray(structure),
                              truncation_order=[4, 4], thickness=[150.0], wavelength=900.0,
                              top=1.0, bot=1.0, theta=0.2, phi=0.3, psi=0.4,
                              factorization='nvf', period=period)
        return jnp.sum(jnp.asarray(solver.solve().T))

    period = jnp.asarray([200.0, 400.0])                 # non-square cell, square raster
    eager = float(loss(period))
    value, grad = jax.value_and_grad(loss)(period)
    assert eager == pytest.approx(0.5, abs=0.5)          # a degenerate loss would pass the rest
    assert float(value) == pytest.approx(eager, rel=1e-7)
    assert np.all(np.isfinite(np.asarray(grad)))


def _rod_on_cell(basis, n=48, radius=150.0):
    """A disc on the lattice grid of ``basis`` -- the same object whatever the spelling."""
    X, Y = (np.asarray(c) for c in _legacy_wavebit_meshgrid_xy((n, n), lattice=basis))
    return np.where(X ** 2 + Y ** 2 < radius ** 2, 12.25, 1.0)


@pytest.mark.parametrize('cell,tol', [
    ('oblique', 1e-9),                      # unequal edge lengths: machine precision
    ('hex', 1e-2),                          # equal lengths: genuine EDT ties, see the docstring
], ids=['oblique-400x537', 'hex-400'])
def test_the_basis_gradient_obeys_the_unimodular_chain_rule(cell, tol):
    """``grad L(A @ U) == grad L(A) @ inv(U).T`` -- a chain rule, not a golden and not an FD.

    ``U = [[0, 1], [1, 0]]`` swaps ``a1`` and ``a2``, ``det U = -1``, so ``A @ U`` is the same
    point lattice written the other way round. Writing the raster transposed states the same
    physical object, so the loss is invariant and its gradient must transform by ``inv(U).T``.
    Nothing here compares the code to itself, and nothing here needs a step size.

    **This is the check the shipped basis-gradient test could not make.** That one asserts
    ``isfinite`` and that four components exceed 1e-12, which a gradient of the right *shape*
    and the wrong *size* passes. On its own scene -- ``hexagonal(400)``, 48x48, a 150 nm rod --
    ``d(sum R)/d a1x`` read **-2.70e+08** against the loss's own slope of -8.12e-04 over a 4 nm
    window: eleven orders out, finite, four components nonzero, green. The cause was an
    exact-zero guard in ``normal_vector_field``'s normalisation (fixed 2026-08-24); this law
    reads 1.44e-01 with it live and 5.4e-04 without.

    The two arms have different tolerances and both numbers are measured. Unequal edge lengths
    give 1.2e-13 -- the identity is exact and the arithmetic is all that is left. Equal lengths
    do not: 37 of 2304 pixels sit at a genuine distance-transform tie, where which interface
    pixel is nearest is a choice rather than a fact, and that choice does not transpose with the
    raster. 1e-2 is above that residual and two orders below what the defect produced.

    The primal equality is the loose one deliberately. It checks that the two spellings
    really are one crystal; it is not what this test is for. Its residual moves with whether
    JAX is running in x64 -- 1.2e-13 with, 2.4e-08 without -- and which of those holds
    depends on import order within the process, so a tight bound here passes in a whole-file
    run and fails when the test is selected alone. The chain rule's own residual does not
    move with x64 at all, which is why it is the one carrying the argument.
    """
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')

    if cell == 'hex':
        basis = np.asarray(wavebit.Lattice.hexagonal(400.0))
    else:
        angle = np.radians(105.0)
        basis = np.column_stack(([400.0, 0.0],
                                 [537.3 * np.cos(angle), 537.3 * np.sin(angle)]))
    structure = _rod_on_cell(basis)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])

    def grad_of(cell_basis, raster):
        def loss(M):
            solver = _legacy_wavebit_rcwa(backend='jax', wavelength=900.0, lattice=M,
                                  truncation_order=[4, 4], top=1.0, bot=1.0, theta=0.1,
                                  phi=0.3, psi=0.2, thickness=[300.0],
                                  structure=raster[None], factorization='nvf')
            return jnp.sum(solver.solve().R)
        return (float(loss(jnp.asarray(cell_basis))),
                np.asarray(jax.grad(loss)(jnp.asarray(cell_basis))))

    primal, g = grad_of(basis, structure)
    swapped, g_swapped = grad_of(basis @ swap, structure.T)

    scale = float(np.max(np.abs(g)))
    assert scale > 1e-12, scale                       # a dead gradient would pass the rest
    assert swapped == pytest.approx(primal, rel=1e-5)  # the two spellings are one crystal
    want = g @ np.linalg.inv(swap).T
    assert float(np.max(np.abs(g_swapped - want))) / scale < tol, (cell, g, g_swapped)


def test_a_traced_scene_attribute_takes_the_live_arm_and_says_nothing():
    """The tracer arms in the JAX ``period`` and ``thickness`` setters were unreachable.

    Each setter tested ``type(x) is DynamicJaxprTracer`` *after* an arm that already accepts
    ``isinstance(x, jnp.ndarray)`` -- which is ``True`` for a tracer inside ``jax.jit``. So the
    live arm caught every one, and the arm written for tracers ran never.

    It was not inert-looking code. Both copies carried ``print('init period')`` and
    ``jax.debug.print('init period')``, and the copy in the *thickness* setter printed that same
    wrong word: a debug line left in a shipped library, naming the wrong attribute, in a branch
    that could not execute. Nobody saw it because nobody reached it.

    Two things are asserted, because deleting the arm is only safe if both hold: the live arm
    keeps the autograd graph (``jnp.array(tracer, dtype=...)`` does), and it stores at
    ``float_dtype`` rather than passing the tracer through raw as the dead arm did. Neither is
    visible in a gradient's *value* -- a wrong dtype still differentiates -- so the dtype is
    read directly.
    """
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    import contextlib
    import io as _io

    structure = np.ones((1, 8, 8))
    structure[0, 2:5, 1:4] = 5.76

    def build(period, thickness):
        return _legacy_wavebit_rcwa(backend='jax', structure=jnp.asarray(structure),
                            truncation_order=[3, 3], thickness=thickness, wavelength=900.0,
                            top=1.0, bot=1.0, theta=0.2, phi=0.3, psi=0.4,
                            factorization='nvf', period=period)

    seen = {}

    def loss(x):
        solver = build([x[0], x[1]], [150.0])
        seen['period_dtype'] = solver.period.dtype
        seen['float_dtype'] = solver.float_dtype
        return jnp.sum(solver.solve().T)

    def loss_thickness(t):
        solver = build([400.0, 400.0], t)
        seen['thickness_dtype'] = solver.thickness.dtype
        return jnp.sum(solver.solve().T)

    chatter = _io.StringIO()
    with contextlib.redirect_stdout(chatter):
        g_period = jax.grad(loss)(jnp.asarray([400.0, 400.0]))
        g_thickness = jax.grad(loss_thickness)(jnp.asarray([150.0]))

    assert chatter.getvalue() == ''                       # the deleted arm was the only printer
    assert np.all(np.isfinite(np.asarray(g_period)))
    assert np.all(np.isfinite(np.asarray(g_thickness)))
    assert np.count_nonzero(np.asarray(g_period)) == 2     # a severed graph gives zeros
    assert seen['period_dtype'] == seen['float_dtype']
    assert seen['thickness_dtype'] == seen['float_dtype']


@pytest.mark.parametrize('backend', ['jax', 'torch'])
def test_a_period_written_as_two_separate_leaves_still_carries_gradient(backend):
    """`period=[a, b]` where a and b are arrays, not a single array of two.

    Rebuilding the pair from such a list is the obvious spelling and it is the one that loses
    the graph -- `torch.tensor([leaf, leaf])` raises outright, and the working version stacks
    instead, casting each element first so nothing is created at single precision.

    Torch had that branch and the other two did not, because Torch is where it was hit. Folding
    the three setters into one gave it to JAX as well, which is correct -- `jnp.stack` and
    `jnp.array` agree on values and on gradients for a list of scalars, measured -- but it was
    a branch no JAX test reached, since every JAX caller in this suite passes `period` as one
    whole `jnp.asarray([...])`. This is that case.

    The gradient is held to a NumPy central difference, not to `!= 0`. A pair rebuilt with the
    second entry detached still differentiates through the first: measured 2026-10-14, cutting
    the second leaf in the `period` setter gave -1.25e-4 against the true -1.10e-3 on both
    backends, and the nonzero check passed it. Both backends agree with the difference to 2.4e-9.
    """
    structure = np.ones((1, 8, 8))
    structure[0, 2:6, 2:6] = 4.0
    cfg = dict(truncation_order=[3, 3], thickness=[150.0], wavelength=900.0, top=1.0, bot=1.0,
               theta=0.2, phi=0.3, psi=0.4)

    def reference(p):
        return float(np.real(np.asarray(_legacy_wavebit_rcwa(
            backend='numpy', structure=structure, period=[p, 2.0 * p], **cfg).solve().T)).sum())

    h = 1e-3
    expected = (reference(400.0 + h) - reference(400.0 - h)) / (2 * h)

    if backend == 'jax':
        jax = pytest.importorskip('jax')
        jnp = pytest.importorskip('jax.numpy')

        def loss(p):
            solver = _legacy_wavebit_rcwa(backend='jax', structure=jnp.asarray(structure),
                                  period=[p, 2.0 * p], **cfg)
            return jnp.sum(jnp.asarray(solver.solve().T))

        p = jnp.asarray(400.0)
        grad = float(jax.grad(loss)(p))
        assert grad == pytest.approx(expected, rel=1e-6), (grad, expected)
        # and the pair really was built from both entries, not from the first twice
        solver = _legacy_wavebit_rcwa(backend='jax', structure=jnp.asarray(structure),
                              period=[p, 2.0 * p], **cfg)
    else:
        torch = pytest.importorskip('torch')
        leaf = torch.tensor(400.0, dtype=torch.float64, requires_grad=True)
        solver = _legacy_wavebit_rcwa(backend='torch', structure=torch.asarray(structure),
                              period=[leaf, 2.0 * leaf], **cfg)
        torch.real(solver.solve().T).sum().backward()
        assert leaf.grad is not None
        assert float(leaf.grad) == pytest.approx(expected, rel=1e-6), (float(leaf.grad), expected)

    got = np.asarray(solver.period, dtype=float) if backend == 'jax' else\
        solver.period.detach().numpy()
    assert got.tolist() == [400.0, 800.0], 'the second entry was dropped'
    assert str(np.asarray(got).dtype) == str(np.dtype(np.float64))


# ------------------------------------------------------------------- the reduced basis

def _lagrange_reduced(A, tol=1e-9):
    """The condition itself, on a ``(2, 2)``: ``|a1 . a2| <= min(|a1|^2, |a2|^2) / 2``."""
    A = np.asarray(A, dtype=float)
    a1, a2 = A[:, 0], A[:, 1]
    return abs(a1 @ a2) <= 0.5 * min(a1 @ a1, a2 @ a2) * (1.0 + tol)


REDUCED_CELLS = {
    'square': np.diag([700.0, 700.0]),
    'rectangle': np.diag([700.0, 1100.0]),
    'rectangle, long first': np.diag([1100.0, 700.0]),
    'hex 60, exact': np.array([[700.0, 350.0], [0.0, 700.0 * np.sqrt(3.0) / 2.0]]),
    'hex 120, via cos': np.asarray(Lattice.hexagonal(700.0)),
    'hex 60, via cos': np.asarray(Lattice.hexagonal(700.0, np.radians(60.0))),
    'shear 200 / 700': np.array([[700.0, 200.0], [0.0, 700.0]]),
    "Li's checkerboard": np.array([[1.25, 1.25], [1.25, -1.25]]),
    'elongated 700 x 7000': np.diag([700.0, 7000.0]),
}


@pytest.mark.parametrize('name', list(REDUCED_CELLS))
def test_the_reduction_is_the_identity_on_a_reduced_basis(name):
    """A reduced basis comes back as itself -- the same object, so nothing built on it moves.

    Both hexagonal spellings are on the boundary of the condition, ``a1 . a2 = +-|a1|^2 / 2``
    exactly, and ``Lattice.hexagonal`` reaches them through ``cos(2 pi / 3)``, which is one
    half to 1e-16 and not to the bit: without the 1e-9 band the 120-degree cell would have
    been "reduced" to the 60-degree one on a rounding hair, and the field on it would not
    have been byte-identical to the one built before the reduction existed. Measured after
    the change: 75 of 75 field and projector-coefficient arrays on the square, the
    rectangle, both hex spellings, the shear and the checkerboard are byte-identical.
    """
    A = as_lattice(lattice=REDUCED_CELLS[name])
    assert _lagrange_reduced(A)
    assert reduction_transform(A) == ((1, 0), (0, 1))
    assert reduced_basis(A) is A
    assert reduced_basis(REDUCED_CELLS[name]).axis_aligned is A.axis_aligned


@pytest.mark.parametrize('name, cell', [
    ('2 a1 + (50, 700)', np.array([[700.0, 1450.0], [0.0, 700.0]])),
    ('3 a1 + (50, 700)', np.array([[700.0, 2150.0], [0.0, 700.0]])),
    ('10 a1 + (50, 700)', np.array([[700.0, 7050.0], [0.0, 700.0]])),
    ('-7 a1 + (50, 700)', np.array([[700.0, -4850.0], [0.0, 700.0]])),
    ('(400, 700) on a 700 square', np.array([[700.0, 400.0], [0.0, 700.0]])),
    ('10 a1 on a square', np.array([[700.0, 7000.0], [0.0, 700.0]])),
    ('this file\'s SHEAR', SHEAR),
])
def test_the_reduction_spans_the_same_lattice(name, cell):
    """``A @ T`` with ``T`` integer and unimodular: the same point lattice, reduced.

    Every offset the normal field enumerates is counted on ``A @ T``, so this is the whole
    contract: nothing but the *names* of the images may change. ``T`` is the identity here
    on no row -- each cell is unreduced -- and a shear of ``10 a1`` on a square reduces *to*
    the square, which the returned :class:`Lattice` reports as axis-aligned.
    """
    A = as_lattice(lattice=cell)
    assert not _lagrange_reduced(A)
    T = np.asarray(reduction_transform(A))
    assert T.dtype.kind == 'i' and abs(round(float(np.linalg.det(T)))) == 1
    R = reduced_basis(A)
    assert R is not A and isinstance(R, Lattice)
    assert np.allclose(np.asarray(R), np.asarray(A) @ T, rtol=0, atol=1e-9)
    assert _lagrange_reduced(R)
    # the same lattice: each reduced vector is an integer combination of the given ones
    coefficients = np.linalg.solve(np.asarray(A), np.asarray(R))
    assert np.allclose(coefficients, np.round(coefficients), atol=1e-9)
    assert abs(abs(np.linalg.det(np.asarray(R))) - abs(np.linalg.det(np.asarray(A)))) < 1e-6
    assert R.axis_aligned is bool(is_axis_aligned(np.asarray(R)))
    assert reduced_basis(R) is R                        # and reduced is a fixed point


def test_any_unimodular_spelling_reduces_to_a_reduced_one():
    """Random reduced cells, re-spelled by random unimodular integer matrices, reduce back.

    Not to the *same* basis -- a lattice has several reduced bases (the sign of a vector,
    the two hexagonal spellings) -- but to one that is reduced and spans the same points.
    """
    rng = np.random.default_rng(20260907)
    for _ in range(400):
        length = rng.uniform(1.0, 3.0)
        angle = rng.uniform(np.radians(60.0), np.radians(120.0))     # reduced: |cos| <= 1/2
        base = np.array([[1.0, length * np.cos(angle)], [0.0, length * np.sin(angle)]])
        base = base if _lagrange_reduced(base) else np.array([[1.0, 0.0], [0.0, length]])
        U = np.eye(2, dtype=int)
        for _ in range(rng.integers(1, 5)):
            k = int(rng.integers(-6, 7))
            U = U @ (np.array([[1, k], [0, 1]]) if rng.random() < 0.5 else np.array([[1, 0], [k, 1]]))
        if rng.random() < 0.5:
            U = U @ np.array([[0, 1], [1, 0]])
        A = base @ U
        T = np.asarray(reduction_transform(A))
        R = A @ T
        assert abs(round(float(np.linalg.det(T)))) == 1
        assert _lagrange_reduced(R), (A, T)
        coefficients = np.linalg.solve(base, R)
        assert np.allclose(coefficients, np.round(coefficients), atol=1e-8)


def test_a_traced_basis_reduces_from_its_primal_and_the_gradient_is_the_transform():
    """``jax.grad``: reduced from the primal, ``dR / dA = T`` exactly; ``jax.jit``: refused.

    The replay reduces a traced basis with the plan's recorded integers, so a gradient with
    respect to the cell flows through the reduced vectors as the integer combination they
    are: for ``a2 = 10 a1 + (50, 700)``, ``a2' = a2 - 10 a1``, so ``d(sum a2') / d a1 = -10``
    and ``d(sum a2') / d a2 = 1``. A ``jax.jit`` tracer has no primal to reduce from and the
    read raises, which is what the planner turns into the freeze refusal.
    """
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()

    def sum_of_reduced_a2(M):
        return jnp.sum(reduced_basis(as_lattice(lattice=M)).v)

    M = jnp.asarray(np.array([[700.0, 7050.0], [0.0, 700.0]]))
    assert float(sum_of_reduced_a2(M)) == pytest.approx(750.0, abs=1e-9)
    grad = np.asarray(jax.grad(sum_of_reduced_a2)(M))
    assert np.array_equal(grad, np.array([[-10.0, 1.0], [-10.0, 1.0]]))
    with pytest.raises(TypeError):
        jax.jit(sum_of_reduced_a2)(M)


@pytest.mark.parametrize('backend', ['numpy', 'jax', 'jax-traced'])
def test_a_cell_iterates_over_two_rows_and_refuses_a_third_on_every_backend(backend):
    """``for row in A`` reads x then y and stops, and ``A[2]`` raises, whatever holds the numbers.

    Without ``__iter__`` Python iterated by calling ``A[0], A[1], A[2], ...`` until an
    ``IndexError``. JAX clamps an out-of-range index, so on a JAX cell ``A[2]`` was the last row
    again and a traced period on a polygon never finished its forward derivative (#132). The
    iteration here is bounded by ``islice``, so a regression fails instead of hanging.
    """
    import itertools
    A0 = np.array([[400.0, 50.0], [0.0, 360.0]])

    def check(A):
        rows = list(itertools.islice(iter(A), 5))
        assert len(rows) == 2
        for i in (2, -3, 7):
            with pytest.raises(IndexError):
                A[i]
        with pytest.raises(IndexError):
            A[0, 2]
        with pytest.raises(IndexError):
            A[2, 0]
        # The public multi-indexing reads as it always did.
        return (rows, A[0][1], A[0, 1], A[:, 1], A[-1], A[1, -2], A[np.int64(1)][0], A[..., 0])

    if backend == 'numpy':
        A = Lattice.from_columns(A0)
        rows, *picks = check(A)
        np.testing.assert_array_equal(np.asarray(rows), A0)
        assert [float(picks[0]), float(picks[1])] == [50.0, 50.0]
        np.testing.assert_array_equal(picks[2], A0[:, 1])
        np.testing.assert_array_equal(picks[3], A0[-1])
        assert float(picks[4]) == 0.0 and float(picks[5]) == 0.0
        np.testing.assert_array_equal(picks[6], A0[..., 0])
        return
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    _legacy_wavebit_enable_x64()
    if backend == 'jax':
        rows, *_ = check(Lattice(jnp.asarray(A0[:, 0]), jnp.asarray(A0[:, 1]), False))
        np.testing.assert_array_equal(np.asarray(jnp.stack(rows)), A0)
        return

    def traced(py):
        A = Lattice(jnp.stack([jnp.asarray(400.0), 0.0 * py]), jnp.stack([jnp.asarray(50.0), py]), False)
        rows, *picks = check(A)
        # Each row read through iteration still carries the cell's tangent.
        return sum(jnp.sum(r * w) for r, w in zip(rows, (1.0, 3.0))) + picks[1] + picks[3][1]

    value, tangent = jax.jvp(traced, (360.0,), (1.0,))
    assert float(value) == pytest.approx(450.0 + 3.0 * 360.0 + 50.0 + 360.0)
    assert float(tangent) == pytest.approx(3.0 + 1.0)
    assert float(jax.grad(traced)(360.0)) == pytest.approx(4.0)
