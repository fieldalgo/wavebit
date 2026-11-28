"""``wall_resolution`` derivatives with respect to a rectangle's size and centre.

The stretch's walls are the rectangles' edges; when an edge is traced or carries a derivative
the walls are placed as backend values (``stretch.TracedStretch``) and the derivative runs through
the coordinate tables, the half-spaces' plane waves and the field's sample points. What is pinned:
the derivative against central differences on JAX and PyTorch (a block, an edge that is not a
wall, a field), a jitted or vmapped ``Prepared.run`` against the eager run, the answer NaN where a
replay's edges leave the prepared order, and the refusal of a traced rectangle angle. The
measurements behind the criteria are in ``docs/validation/rcwa/wall-resolution.md``
("Derivatives and JAX transforms").
"""
import numpy as np
import pytest

from wavebit import Material, Units, rcwa
from wavebit.errors import UnsupportedFeatureError

jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)
jnp = jax.numpy

P, H = 400.0, 150.0
METAL = -20 + 1.5j


def _rect(size, center):
    return rcwa.Region(geometry=rcwa.Rectangle(size=size, center=center),
                       material=Material(epsilon=METAL))


def _problem(regions, theta=0.35, fields=False):
    return rcwa.Problem(
        units=Units(length='nm'),
        stack=rcwa.Stack(period=(P, P), layers=[rcwa.Layer(thickness=H, regions=regions)]),
        excitation=rcwa.Excitation(wavelength=900.0, sources=[rcwa.PlaneWave(
            side='top', polarization='p', theta=theta)]),
        outputs=rcwa.Outputs(fields=fields))


def _block(sx=200.0, sy=200.0, cx=0.0, cy=0.0, **kwargs):
    return _problem([_rect((sx, sy), (cx, cy))], **kwargs)


def _numerics(orders=(3, 3)):
    return rcwa.Numerics(orders=orders, factorization='li', wall_resolution=0.02)


def _central(build, x, h=1e-3, numerics=None):
    numerics = numerics or _numerics()
    value = lambda t: float(np.sum(np.asarray(rcwa.run(build(t), numerics=numerics).R)))
    return (value(x + h) - value(x - h)) / (2 * h)


# --------------------------------------------------------------------------- derivatives


@pytest.mark.parametrize('name', ['sx', 'sy'])
def test_a_size_derivative_matches_central_differences_on_jax_and_torch(name):
    """Measured at most 5.2e-8 of the difference on this block (criterion K1, 1e-6)."""
    torch = pytest.importorskip('torch')
    build = lambda t: _block(**{name: t})
    central = _central(build, 200.0)
    from_jax = float(jax.grad(lambda t: jnp.sum(rcwa.run(build(t), numerics=_numerics(),
                                                         backend='jax').R))(200.0))
    x = torch.tensor(200.0, dtype=torch.float64, requires_grad=True)
    (from_torch,) = torch.autograd.grad(
        rcwa.run(build(x), numerics=_numerics(), backend='torch').R.sum(), x)
    assert abs(from_jax - central) <= 1e-6 * abs(central)
    assert abs(from_torch.item() - central) <= 1e-6 * abs(central)
    assert abs(from_torch.item() - from_jax) <= 1e-9 * abs(from_jax)


def test_an_edge_that_is_not_a_wall_moves_without_changing_the_answer():
    """Two rectangles of one material that touch make no wall where they touch; moving that edge
    (both rectangles together) describes the same block, so the derivative is zero, and it runs
    through the implicit inverse of the coordinate. The outer edge is a wall: measured 8.2e-9."""
    def touching(split, right=100.0):
        return _problem([_rect((split + 100.0, 200.0), ((split - 100.0) / 2, 0.0)),
                         _rect((right - split, 200.0), ((right + split) / 2, 0.0))])

    run = lambda split, right: jnp.sum(rcwa.run(touching(split, right), numerics=_numerics(),
                                                backend='jax').R)
    d_split, d_right = jax.grad(run, argnums=(0, 1))(0.0, 100.0)
    central = _central(lambda t: touching(0.0, t), 100.0)
    assert abs(float(d_split)) <= 1e-9 * abs(central)
    assert abs(float(d_right) - central) <= 1e-6 * abs(central)


@pytest.mark.slow
def test_a_field_takes_a_centre_derivative_eagerly():
    """The sample points move in the computational coordinate as the walls do. Measured 1.3e-8."""
    x, y = [-150.0, -50.0, 50.0, 150.0], [0.0, 60.0]

    def energy(cy, xp=jnp, backend='jax'):
        field = rcwa.run(_block(cy=cy, fields=True), numerics=_numerics(),
                         backend=backend).field(x=x, y=y, z=[75.0]).values[..., :3]
        return xp.sum(xp.abs(field) ** 2)

    h = 1e-3
    central = (float(energy(h, np, 'numpy')) - float(energy(-h, np, 'numpy'))) / (2 * h)
    assert abs(float(jax.grad(energy)(0.0)) - central) <= 1e-6 * abs(central)


@pytest.mark.slow
def test_a_two_layer_size_derivative_matches_central_differences():
    """The second layer's walls are coordinate lines of the first. At orders (5, 5), where this
    stack solves, on the one cell of its kind whose difference is stable (steps 1e-2 and 1e-3
    agree to 3.3e-9): measured 1.8e-8. Its centre cells read 4 to 5 digits alike between the two
    steps but not 1e-7, so they are not a reference; a centre derivative is pinned on the field."""
    numerics = _numerics(orders=(5, 5))

    def stack(sx):
        return rcwa.Problem(
            units=Units(length='nm'), stack=rcwa.Stack(period=(P, P), layers=[
                rcwa.Layer(thickness=H, regions=[_rect((200.0, 200.0), (0.0, 0.0))]),
                rcwa.Layer(thickness=H, regions=[_rect((sx, 120.0), (40.0, 30.0))])]),
            excitation=rcwa.Excitation(wavelength=900.0, sources=[rcwa.PlaneWave(
                side='top', polarization='p', theta=0.35)]))

    central = _central(stack, 160.0, numerics=numerics)
    gradient = float(jax.grad(lambda t: jnp.sum(rcwa.run(stack(t), numerics=numerics,
                                                         backend='jax').R))(160.0))
    assert abs(gradient - central) <= 1e-6 * abs(central)


@pytest.mark.parametrize('name, start, block', [
    ('sx', 200.0, {'cx': 150.0}),
    ('sy', 200.0, {'cx': 150.0, 'cy': 160.0}),
], ids=['across-the-x-edge', 'across-a-corner'])
def test_a_rectangle_across_the_cell_edge_takes_a_size_derivative(name, start, block):
    """A rectangle across the cell edge is the pieces the edges cut it into; a piece's edge at
    the cell edge stays there and the other moves with the rectangle. Central differences at
    steps 1e-2 and 1e-3 agree to 6.1e-9 (x) and 4.3e-8 (corner); measured 2.8e-9 and 4.7e-8 on
    JAX (criterion K1, 1e-6)."""
    torch = pytest.importorskip('torch')
    build = lambda t: _block(**{name: t}, **block)
    central = _central(build, start)
    from_jax = float(jax.grad(lambda t: jnp.sum(rcwa.run(build(t), numerics=_numerics(),
                                                         backend='jax').R))(start))
    x = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    (from_torch,) = torch.autograd.grad(
        rcwa.run(build(x), numerics=_numerics(), backend='torch').R.sum(), x)
    assert abs(from_jax - central) <= 1e-6 * abs(central)
    assert abs(from_torch.item() - central) <= 1e-6 * abs(central)
    assert abs(from_torch.item() - from_jax) <= 1e-9 * abs(from_jax)


@pytest.mark.slow
def test_a_rectangle_across_a_corner_takes_a_centre_derivative():
    """Beside a block, a rectangle across the corner moves along y: every piece's free edge moves
    and the gap to the block changes. At orders (4, 4) on this cell, steps 1e-2 and 1e-3 agree to
    1.3e-7; measured 9.6e-8. Its centre along x is not a reference here: the two steps differ by
    5e-6 to 2e-5 at the cells tried (165 to 195)."""
    numerics = _numerics(orders=(4, 4))

    def pair(cy):
        return _problem([_rect((200.0, 200.0), (-40.0, 0.0)), _rect((100.0, 160.0), (180.0, cy))])

    central = _central(pair, 150.0, numerics=numerics)
    gradient = float(jax.grad(lambda t: jnp.sum(rcwa.run(pair(t), numerics=numerics,
                                                         backend='jax').R))(150.0))
    assert abs(gradient - central) <= 1e-6 * abs(central)


# --------------------------------------------------------------------------- jit and vmap


@pytest.mark.slow
def test_jit_and_vmap_over_the_geometry_answer_what_the_eager_run_answers():
    numerics = _numerics(orders=(2, 2))
    prepared = rcwa.prepare(_block(), numerics=numerics, backend='jax')

    def powers(sx, cy):
        result = prepared.run(_block(sx=sx, cy=cy))
        return jnp.concatenate([jnp.ravel(result.R), jnp.ravel(result.T)])

    points = [(200.0, 0.0), (203.0, 2.0), (198.5, -1.0)]
    eager = np.stack([np.asarray(powers(*p)) for p in points])
    jitted = jax.jit(powers)
    compiled = np.stack([np.asarray(jitted(*p)) for p in points])
    mapped = np.asarray(jax.vmap(powers)(*(jnp.asarray(c) for c in zip(*points))))
    scale = np.maximum(1.0, np.abs(eager))
    # Measured 9.8e-14 and 1.6e-13 at orders (3, 3); 1e-11 as for the materials, after a CI runner
    # read 1.016e-12 between a jitted and an eager run (test_wall_resolution_transforms.py).
    assert np.all(np.abs(compiled - eager) <= 1e-11 * scale)
    assert np.all(np.abs(mapped - eager) <= 1e-11 * scale)
    size = lambda t: jnp.sum(prepared.run(_block(sx=t)).R)
    assert float(jax.jit(jax.grad(size))(200.0)) == pytest.approx(float(jax.grad(size)(200.0)),
                                                                 rel=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize('moved', [{'sx': 1.0}, {'sx': 400.0}, {'cx': 150.0}],
                         ids=['walls-too-close', 'walls-on-the-cell-edge', 'across-the-cell-edge'])
def test_a_replay_that_leaves_the_prepared_order_answers_nan(moved):
    """Under jax.jit or jax.vmap the walls' count and order are the preparation's; a replay whose
    edges leave them is no longer that solve, and answers NaN with numerical_finite False."""
    numerics = _numerics(orders=(2, 2))
    prepared = rcwa.prepare(_block(), numerics=numerics, backend='jax')
    name, value = next(iter(moved.items()))

    def run(t):
        result = prepared.run(_block(**{name: t}))
        return jnp.sum(result.R), result.validity.checks['numerical_finite']

    power, finite = jax.jit(run)(value)
    assert np.isnan(float(power)) and not bool(finite)
    start = {'sx': 200.0, 'cx': 0.0}[name]
    powers, finite = jax.vmap(run)(jnp.asarray([start, value]))
    assert np.isfinite(float(powers[0])) and bool(finite[0])
    assert np.isnan(float(powers[1])) and not bool(finite[1])


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize('transform', ['grad', 'torch'])
def test_a_traced_rectangle_angle_is_refused_by_its_path(transform):
    def tilted(angle):
        return _problem([rcwa.Region(geometry=rcwa.Rectangle(size=(200.0, 200.0), angle=angle),
                                     material=Material(epsilon=METAL))])

    with pytest.raises(UnsupportedFeatureError) as caught:
        if transform == 'torch':
            torch = pytest.importorskip('torch')
            leaf = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            rcwa.run(tilted(leaf), numerics=_numerics(), backend='torch')
        else:
            jax.grad(lambda t: jnp.sum(rcwa.run(tilted(t), numerics=_numerics(),
                                                backend='jax').R))(0.0)
    assert caught.value.code == 'rcwa.unsupported'
    assert caught.value.path == 'stack.layers[0].regions[0].geometry.angle'
