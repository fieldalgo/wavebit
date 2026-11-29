"""``shape_normal_method='interfaces'`` on the lattice-sum measure, at the level of a solve.

The measure itself is tested in ``test_normal_field_lattice_sum.py``. These are the solves that
show what selecting it changes: a structure answers the same in its own cell and in a
supercell of copies, and contact stays continuous.
"""

import numpy as np
import pytest

from tests.rcwa.test_integrated_normal import _own_image, _two_boxes


def _transmission(regions, method, grid=64, copies=1, orders=3, period=600.0):
    from wavebit import Material, Units, rcwa

    layer = rcwa.Layer(thickness=0.4 * period, background=Material(1.0), regions=regions)
    problem = rcwa.Problem(
        units=Units(length="nm"),
        stack=rcwa.Stack(period=(copies * period, period), bottom=Material(2.25), layers=(layer,)),
        excitation=rcwa.Excitation(
            wavelength=840.0, sources=(rcwa.PlaneWave(theta=0.25, phi=0.4, polarization="p"),)
        ),
    )
    numerics = rcwa.Numerics(orders=(copies * orders, orders), shape_nvf_grid_size=grid,
                             shape_normal_method=method)
    return float(rcwa.run(problem, numerics=numerics).T.sum())


@pytest.mark.filterwarnings("ignore::wavebit.rcwa.diagnostics.ExperimentalWarning")
@pytest.mark.parametrize(
    "scene",
    [
        lambda g: _two_boxes(g),
        lambda g: _two_boxes(g, angle=0.3),
        lambda g: _two_boxes(g, offset=0.1 * 600.0, height=0.45),
        _own_image,
    ],
    ids=["boxes", "turned-boxes", "partial-overlap", "own-periodic-image"],
)
def test_closing_a_sliver_has_no_transmission_step_under_the_lattice_sum(scene):
    """``test_integrated_normal.test_closing_a_sliver_has_no_transmission_step``, on the
    measure ``shape_normal_method='interfaces'`` selects: the facing correction is carried
    into the far part too, or contact would step there."""
    closed = _transmission(scene(0.0), "interfaces")
    differences = [abs(_transmission(scene(h), "interfaces") - closed) for h in (1e-8, 1e-10)]
    assert differences[0] < 1e-9
    assert differences[1] < 0.05 * differences[0] + 2e-13


@pytest.mark.filterwarnings("ignore::wavebit.rcwa.diagnostics.ExperimentalWarning")
def test_a_supercell_of_copies_answers_as_the_cell_under_interfaces():
    """The known limit this measure removes (normal-field-known-limits, section 10). With
    the sample points shared -- twice the samples over twice the cell would need a
    rectangular grid, so the pillar's own cell takes half of them both ways -- what is left
    is rounding."""
    from wavebit import Material, Units, rcwa

    def both(copies):
        centres = [(k - (copies - 1) / 2) * 600.0 for k in range(copies)]
        regions = tuple(
            rcwa.Region(geometry=rcwa.Circle(radius=150.0, center=(x, y)), material=Material(6.25))
            for x in centres for y in centres
        )
        layer = rcwa.Layer(thickness=240.0, background=Material(1.0), regions=regions)
        problem = rcwa.Problem(
            units=Units(length="nm"),
            stack=rcwa.Stack(period=(copies * 600.0, copies * 600.0), bottom=Material(2.25), layers=(layer,)),
            excitation=rcwa.Excitation(
                wavelength=840.0, sources=(rcwa.PlaneWave(theta=0.25, phi=0.4, polarization="p"),)
            ),
        )
        numerics = rcwa.Numerics(orders=(2 * copies, 2 * copies), shape_nvf_grid_size=48 * copies,
                                 shape_normal_method="interfaces")
        return float(rcwa.run(problem, numerics=numerics).T.sum())

    assert both(2) == pytest.approx(both(1), abs=1e-11)


@pytest.mark.filterwarnings("ignore::wavebit.rcwa.diagnostics.ExperimentalWarning")
def test_float32_gradients_through_the_lattice_sum_are_finite_in_any_length_unit():
    """``test_painted_material_continuity.test_float32_blend_gradients_are_finite_in_any_length_
    unit`` on its scalar painted scene, under the method that selects the lattice sum: the far
    part forms reciprocal vectors, an area and a radius from the cell, and they must cancel
    whatever the length unit is."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from tests.rcwa.test_painted_material_continuity import (
        BLEND_SCENES,
        _legacy_wavebit_enable_x64,
        _legacy_wavebit_rcwa,
    )

    _legacy_wavebit_enable_x64()

    def solver(backend, module, p, scale, precision):
        shapes = [
            {k: (v * scale if k in ("lx", "ly", "cx", "cy") else v) for k, v in shape.items()}
            for shape in BLEND_SCENES["scalar painted"](p)
        ]
        dtype = module.float32 if precision else module.float64
        return _legacy_wavebit_rcwa(
            backend=backend, lattice=module.asarray(np.diag([600.0, 600.0]), dtype=dtype) * scale,
            wavelength=900.0 * scale, thickness=[170.0 * scale], truncation_order=(1, 1),
            theta=0.17, phi=0.3, polarization=(0.8, 0.6j), factorization="nvf",
            shape_nvf_grid_size=15, complex_dtype=precision, shape_normal_method="interfaces",
            structure=[dict(background=1.0, shapes=shapes)],
        )

    point = np.array([160.0, 100.0])
    geometry = solver("numpy", np, point, 1.0, 0).freeze_geometry()

    def transmission(p, scale, precision):
        s = solver("jax", jnp, p, scale, precision)
        return jnp.real(s.solve(geometry=geometry, auto_detune=False).T.sum())

    expected, slope = jax.jit(jax.value_and_grad(lambda p: transmission(p, 1.0, 0)))(
        jnp.asarray(point)
    )
    calculate = jax.jit(jax.value_and_grad(lambda p, scale: transmission(p, scale, 1)))
    for scale in (1.0, 1e-3, 1e-6, 1e-9, 1e-10):
        value, gradient = calculate(
            jnp.asarray(point, dtype=jnp.float32), jnp.asarray(scale, dtype=jnp.float32)
        )
        assert np.all(np.isfinite(np.asarray(gradient))), scale
        assert float(value) == pytest.approx(float(expected), abs=5e-5)
        np.testing.assert_allclose(
            np.asarray(gradient), np.asarray(slope), rtol=0.0, atol=2e-6, err_msg=str(scale)
        )
