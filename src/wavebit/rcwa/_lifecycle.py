"""Validated RCWA preparation and stateless execution over the numerical engine."""
from dataclasses import dataclass, field
from contextlib import contextmanager
from types import MappingProxyType

import numpy as np

from .._common.execution import Execution, CheckReport
from .._common.backend import eager_under_torch_compile
from ..errors import (ValidationError, UnsupportedFeatureError, IncompatibleProblemError, NumericalError,
                      WavebitError)
from .problem import Problem
from .sources import ElectricDipole, GaussianBeam
from .numerics import Numerics
from ._engine.geometry import StaleGeometryError
from . import _adapt


#: Engine wording a public caller never wrote, and its public spelling, applied in order (the
#: whole-sentence advice first). The engine keeps its own wording for its own callers and tests;
#: only the public door rewords. The detuning advice is not only a spelling: the engine's
#: ``solve`` retries by default, a public run only with ``Numerics(detuning=...)``.
_SPELLING = (
    (r'solve\(auto_detune=True\), the default, does that retry for you, so seeing this means it '
     r'was disabled or the retry failed too\.',
     'rcwa.Numerics(detuning=...) makes that retry for a single plane wave; it is off by '
     'default (detuning=None), so seeing this means it was not set or the retry failed too.'),
    (r'solve\(auto_detune=True\), the default, does that retry for you\.',
     'rcwa.Numerics(detuning=...) makes that retry for a single plane wave; it is off by '
     'default (detuning=None).'),
    (r'\buse auto_detune\b', 'set rcwa.Numerics(detuning=...)'),
    (r'\bauto_detune\b', 'Numerics(detuning=...)'),
    (r'\btruncation_order\[1\] is 0', 'the second entry of Numerics(orders=...) is 0 on a 1D lattice'),
    (r'\bmax\(truncation_order\)', 'max(orders)'),
    (r'\btruncation_order=\[([^\]]*)\]', r'Numerics(orders=(\1))'),
    (r'\btruncation_order=\(([^)]*)\)', r'Numerics(orders=(\1))'),
    (r'\btruncation_order=(\d+)', r'Numerics(orders=(\1, \1))'),
    (r'(\d)\*truncation_order\b', r'\1*orders'),
    (r'\btruncation_order\b', 'Numerics(orders=...)'),
    (r'\bcomplex_dtype=0\b', "precision='double'"),
    (r'\bcomplex_dtype=1\b', "precision='single'"),
    (r'\bcomplex_dtype\b', 'precision'),
    (r'\bspectral_extent\b', 'GaussianBeam(angular_spectrum_extent=...)'),
    (r"\blayer_algorithm='(SMM|ETM)'", lambda m: f"Numerics(algorithm='{m.group(1).lower()}')"),
    (r'\bexcitation names order\b', 'IncidentOrders(weights=...) names order'),
    # A stale record: the engine's caller holds the record and freezes it again; a prepared
    # calculation holds it for the caller, who can only prepare again.
    (r'Call freeze_geometry\(\) again((?: (?:with|under) [^.]*?)?), or drop geometry= to [a-z ]+\.',
     r'Prepare the problem again with rcwa.prepare(...)\1; on JAX, rcwa.compile(...) prepares '
     r'again by itself.'),
    (r'; freeze_geometry\(\) again', '; prepare the problem again with rcwa.prepare(...)'),
)


def _public(text):
    """``text`` in the spelling of the public declarations."""
    import re
    for engine, public in _SPELLING:
        text = re.sub(engine, public, text)
    return text


def _issue(error, path='problem'):
    if isinstance(error, WavebitError):
        return error.issue
    # As the error _normalize_errors raises for it, so the issue records that class.
    if isinstance(error, NotImplementedError):
        return UnsupportedFeatureError(_public(str(error)), code='rcwa.unsupported', path=path).issue
    return ValidationError(_public(str(error)), code='rcwa.invalid', path=path).issue


@contextmanager
def _normalize_errors():
    """Translate legacy admission failures at the public API boundary, in public spelling."""
    try:
        yield
    except WavebitError:
        raise
    except NotImplementedError as error:
        raise UnsupportedFeatureError(_public(str(error)), code='rcwa.unsupported', path='problem') from error
    except (TypeError, ValueError) as error:
        raise ValidationError(_public(str(error)), code='rcwa.invalid', path='problem') from error


def _linalg_errors():
    """A singular or nonconvergent factorization, on every backend: PyTorch's own error is a
    ``RuntimeError``, which reached the caller raw where NumPy's became ``rcwa.singular``."""
    import sys
    torch = sys.modules.get('torch')
    extra = (torch.linalg.LinAlgError,) if torch is not None else ()
    return (np.linalg.LinAlgError, FloatingPointError) + extra


def _engine_scene(solver):
    return getattr(solver, '_scene', solver)


def _refuse_traced_stretch_geometry(problem):
    """Refuse a geometry ``wall_resolution`` reads as numbers when it is traced, by its path.

    A rectangle's size and centre may be traced or carry a derivative: the stretch then places
    its walls as backend values (`rcwa._engine.stretch.TracedStretch`, 2026-11-28). The cell, a
    rectangle's angle and a circle's or an ellipse's radius, centre or angle are still read as
    numbers (the stretch's period; Li's axis-aligned rectangles; the matched coordinates), so a
    JAX tracer under ``jax.grad``, ``jax.jit`` or ``jax.vmap``, or a PyTorch tensor that requires
    grad, there would move the solve's coordinates with no derivative through them. A geometry
    written as numbers inside a transformed function is a constant and is solved.
    """
    from .._common.backend import carries_autodiff
    from .problem import Rectangle
    moving = set()
    for i, layer in enumerate(problem.stack.layers):
        for j, region in enumerate(layer.regions):
            if isinstance(region.geometry, Rectangle):
                moving.update(f'stack.layers[{i}].regions[{j}].geometry.{name}'
                              for name in ('size', 'center'))
    for path, value in _adapt.geometry_values(problem).items():
        if path in moving:
            continue
        if any(_adapt.abstract(v) or carries_autodiff(v) for v in _adapt.leaves(value)):
            raise UnsupportedFeatureError(
                'This geometry is traced or carries a derivative, and wall_resolution builds its '
                'coordinates from it as numbers: a derivative with respect to the cell, an '
                'angle, or a circle\'s or an ellipse\'s radius or centre, and jax.jit or jax.vmap '
                'over it, is not implemented under wall_resolution. Write it as numbers (a '
                'constant inside a transformed function), or leave wall_resolution unset. A '
                'rectangle\'s size and centre, materials, wavelength and the incident angles may '
                'be traced.',
                code='rcwa.unsupported', path=path)


def _resolve(problem, numerics, execution):
    if not isinstance(problem, Problem):
        raise ValidationError('rcwa lifecycle functions require rcwa.Problem.', code='problem.type', path='problem')
    if not isinstance(numerics, Numerics):
        raise ValidationError('numerics must be rcwa.Numerics.', code='numerics.type', path='numerics')
    execution.validate()
    _adapt.refuse_foreign_autodiff(problem, execution)
    _adapt.validate_values(problem)
    if problem.outputs.scattering and numerics.algorithm != 'smm':
        raise UnsupportedFeatureError('Scattering matrices require algorithm="smm".',
                                      code='rcwa.scattering_algorithm', path='outputs.scattering')
    if numerics.wall_resolution is not None:
        if problem.outputs.scattering:
            raise UnsupportedFeatureError(
                'A scattering matrix is not available under wall_resolution: it has a port per '
                'order, and in the stretched coordinates only the propagating orders of a '
                'half-space are plane waves.', code='rcwa.unsupported', path='outputs.scattering')
        if not _adapt.single_plane(problem):
            raise UnsupportedFeatureError(
                'wall_resolution is implemented for one incident plane wave.',
                code='rcwa.unsupported', path='numerics.wall_resolution')
        _refuse_traced_stretch_geometry(problem)
    if not _adapt.single_plane(problem):
        if problem.outputs.diffraction:
            raise UnsupportedFeatureError('Coherent beams and internal sources currently expose boundary power and requested fields. Use Outputs(diffraction=False); no unique single-incident-port R/T is invented.',
                                          code='rcwa.coherent_diffraction', path='outputs.diffraction')
        if problem.outputs.scattering:
            raise UnsupportedFeatureError('A coherent-source result does not retain a unique group-independent scattering matrix. Use rcwa.operators for explicit operators.',
                                          code='rcwa.coherent_scattering', path='outputs.scattering')
        if numerics.detuning is not None:
            raise UnsupportedFeatureError('Detuning is not implemented for coherent-source runs.',
                                          code='rcwa.coherent_detuning', path='numerics.detuning')
        if numerics.half_space_merge_tolerance:
            raise UnsupportedFeatureError('half_space_merge_tolerance is not implemented for coherent-source runs: their cascade solves every layer as given.',
                                          code='rcwa.coherent_half_space_merge', path='numerics.half_space_merge_tolerance')
        if _adapt.opaque(problem):
            raise UnsupportedFeatureError('The coherent-source assembly is an eager capability. Its host grouping does not support jax.jit or jax.vmap; eager jax.grad reads its values, as PyTorch does.',
                                          code='rcwa.coherent_transform', path='excitation.sources')
    solvers = []
    with execution._scope():
        for wavelength in _adapt.wavelengths(problem):
            _adapt.refuse_zero_permittivity_layers(problem, execution, wavelength)
            _adapt.refuse_near_zero_smm_layers(problem, numerics, execution, wavelength)
            _adapt.refuse_nonfinite_wavevector(problem)
            solver = _adapt.build_solver(problem, numerics, execution, wavelength)
            scene = _engine_scene(solver)
            if numerics.topology_check == 'host' and (
                    not _adapt.single_plane(problem)
                    or any(layer.epsilon is not None for layer in problem.stack.layers)
                    or scene._has_tensor_materials()):
                raise UnsupportedFeatureError('Host topology checks support scalar-material region layers and one plane wave; raster, tensor and coherent paths retain their own guards.',
                                              code='prepared.host_topology_scope', path='numerics.topology_check')
            scene._check_before_building()
            solvers.append(solver)
    _refuse_missing_contourpy(numerics)
    return solvers


def _refuse_unbounded_power_region(problem):
    """Refuse a localized source without a finite rectangle ``power_region`` before anything runs.

    A ``GaussianBeam`` or an isolated ``ElectricDipole`` has finite extent, so the engine sums
    its boundary power over a finite rectangle and refuses ``None``, ``'cell'``, ``'infinite'``
    or any other string when it solves. ``check`` and ``prepare`` solve nothing, so they passed
    it and ``run`` refused it (``rcwa.invalid`` at ``problem``). The same condition is read here,
    from the public declarations; a rectangle is left to the engine's own value checks.
    """
    region = problem.outputs.power_region
    if region is not None and not isinstance(region, str):
        return
    for i, source in enumerate(problem.excitation.sources):
        if isinstance(source, GaussianBeam) or (isinstance(source, ElectricDipole)
                                                and source.repetition == 'isolated'):
            name = 'GaussianBeam' if isinstance(source, GaussianBeam) else "ElectricDipole(repetition='isolated')"
            raise ValidationError(
                f'excitation.sources[{i}] is a {name}, which has finite extent: its boundary power '
                f'is taken over a finite area, and power_region={region!r} names none. Give '
                'Outputs(power_region=((xmin, xmax), (ymin, ymax))) in the length unit, a '
                "rectangle that holds the beam or the dipole's emission; 'cell' and 'infinite' are "
                'for periodic sources.',
                code='outputs.power_region', path='outputs.power_region',
                expected='((xmin, xmax), (ymin, ymax))', actual=region)


_POWER_REGIONS = "'cell', 'infinite' or ((xmin, xmax), (ymin, ymax))"


def _refuse_unreadable_power_region(problem, execution, solvers):
    """Refuse a ``power_region`` a coherent-source run cannot read, before anything runs.

    Every run that is not a single ``PlaneWave`` takes its boundary power over the region, and
    the engine refuses three of them only when it solves (``rcwa.invalid`` at ``problem``): ``None``
    when the sources fall into more than one Bloch sector, a string other than ``'cell'`` or
    ``'infinite'``, and a value that is not a ``(2, 2)`` rectangle with positive widths. The same
    conditions are read here; the sector count is the engine's own grouping, at each wavelength.
    A single ``PlaneWave`` does not read the region, so nothing is refused for it.
    """
    if _adapt.single_plane(problem):
        return
    region = problem.outputs.power_region
    if region is None:
        for wavelength, solver in zip(_adapt.wavelengths(problem), solvers):
            try:
                with execution._scope(), _engine_scene(solver)._device_scope():
                    count = len(solver._bloch_groups())
            except (TypeError, ValueError, NotImplementedError):
                # The run's grouping refuses these sources first, in its own words.
                return
            if count > 1:
                raise ValidationError(
                    f'The sources fall into {count} Bloch sectors (in-plane wavevectors that do not '
                    f'differ by a reciprocal lattice vector) at wavelength {float(wavelength)!r}, '
                    'and power_region=None reads as one cell of one sector. Give '
                    "Outputs(power_region='cell'), 'infinite', or ((xmin, xmax), (ymin, ymax)) in "
                    'the length unit: the area their boundary power is averaged over.',
                    code='outputs.power_region', path='outputs.power_region',
                    expected=_POWER_REGIONS, actual=None)
        return
    if isinstance(region, str):
        if region not in ('cell', 'infinite'):
            raise ValidationError(
                f"power_region={region!r} names no area. Give 'cell' (one lattice cell), 'infinite' "
                '(the infinite-area mean) or ((xmin, xmax), (ymin, ymax)) in the length unit.',
                code='outputs.power_region', path='outputs.power_region',
                expected=_POWER_REGIONS, actual=region)
        return
    # As the engine reads it.
    try:
        box = np.asarray(region, dtype=float)
    except (TypeError, ValueError):
        box = None
    if box is None or box.shape != (2, 2) or not np.all(np.isfinite(box)) or np.any(box[:, 1] <= box[:, 0]):
        raise ValidationError(
            f'power_region={region!r} is not a rectangle: give ((xmin, xmax), (ymin, ymax)), two '
            'pairs of real numbers in the length unit with xmin < xmax and ymin < ymax, '
            "or 'cell' or 'infinite'.",
            code='outputs.power_region', path='outputs.power_region',
            expected=_POWER_REGIONS, actual=region)


def _refuse_patterned_dipole_host(problem, execution, solvers):
    """Refuse an ``ElectricDipole`` whose host layer is not one material, before anything runs.

    The engine expands a dipole in the modes of a uniform layer and refuses one in a layer with
    regions, or in a raster of more than one value, only when it solves (``rcwa.invalid`` at
    ``problem``). The host layer and the uniformity are the engine's own, read from the scene
    ``_resolve`` built at each wavelength. A dipole outside every layer, or on an interface, is
    left to the run, which refuses it first.
    """
    from ._engine.source_expansion import dipole_host_layer, uniform_host_layer
    dipoles = [(i, s) for i, s in enumerate(problem.excitation.sources) if isinstance(s, ElectricDipole)]
    if not dipoles:
        return
    for solver in solvers:
        scene = _engine_scene(solver)
        with execution._scope(), scene._device_scope():
            edges = np.r_[0., np.cumsum([float(np.real(_adapt.host(d, 'stack.layers.thickness')))
                                         for d in scene.thickness])]
            for i, dipole in dipoles:
                z = float(np.real(_adapt.host(dipole.position, f'excitation.sources[{i}].position')[2]))
                try:
                    li = dipole_host_layer(edges, z, 1e-12*max(1., edges[-1]))
                except ValueError:
                    return
                if not uniform_host_layer(scene, li):
                    raise ValidationError(
                        f'excitation.sources[{i}] is an ElectricDipole at z={z!r}, inside '
                        f'stack.layers[{li}], which is not one material: a dipole is expanded in '
                        'the modes of a uniform layer. Put it in a layer with no regions (or a '
                        'raster of one value), or add a thin uniform layer around it.',
                        code='source.host_layer', path=f'excitation.sources[{i}]',
                        expected='a uniform host layer', actual=f'stack.layers[{li}]')


def _short_shape_grid(numerics, solvers):
    """The ``numerics.grid`` warning for a stated grid below ``4*max(orders)+1`` that a region layer reads.

    On the shape NVF path every layer with regions reads ``shape_nvf_grid_size``, and any
    positive grid runs. A scalar-material layer takes the scalar shape builder, which reads its
    normal field through the field's trigonometric interpolant; a layer of a stack that holds a
    tensor material reads it through the tensor builder's own interpolation (and, under
    ``fourier_coefficients='sampled'``, paints its regions on it). Below ``4*max(orders)+1``
    the grid resolves fewer orders than the projectors use, and this says so, with what was
    measured for each kind of layer. A layer without regions reads no grid, so a stack of
    them (or no layers) does not warn. Until 2026-11-11 a scalar shape layer refused such a
    grid. ``None`` when there is nothing to warn about.
    """
    from ..errors import Issue
    from ._engine.anisotropy import integrated_shapes
    from ._engine.tensor_shapes import _isotropic
    grid = numerics.shape_nvf_grid_size
    scene = _engine_scene(solvers[0])
    if grid is None or scene.factorization.value != 'nvf' or scene.modeling_path != 'parametric':
        return None
    (_, half_u), (_, half_v) = scene.order_window
    need = max(4*half_u + 1, 4*half_v + 1)
    structure = scene.structure or ()
    layers = [i for i, layer in enumerate(structure) if layer.get('shapes')]
    if grid >= need or not layers:
        return None
    # The engine's own dispatch: in a tensor stack an isotropic layer takes the scalar builder
    # under the integrated coefficients, and is painted with the rest under 'sampled'.
    if not scene._has_tensor_materials():
        scalar = layers
    elif integrated_shapes(scene):
        scalar = [i for i in layers if _isotropic(structure[i]) is not None]
    else:
        scalar = []
    tensor = [i for i in layers if i not in scalar]

    def named(indices, one, many):
        return f'{", ".join(f"stack.layers[{i}]" for i in indices)} {one if len(indices) == 1 else many}'

    said = []
    if scalar:
        said.append(
            f'{named(scalar, "takes", "take")} the scalar shape builder, which reads the normal '
            'field through its trigonometric interpolant: on ten scalar shape layers at orders '
            '(3, 3) and (5, 5), against the default grid, R and T moved by up to 2.6e-1 per order '
            'below 4*max(orders)+1 and by up to 4.9e-2 at it, lossless layers conserved energy to '
            '2e-13, and a shape gradient was off by up to 120%.')
    if tensor:
        said.append(
            f'{named(tensor, "is", "are")} in a stack with tensor materials, which reads the grid '
            'through its own interpolation of the normal field (and paints its regions on it '
            "under fourier_coefficients='sampled'): on three tensor layers, against the default "
            "grid, R and T moved by up to 2.6e-2 per order (1.3e-1 under 'sampled'), and material "
            'gradients by more than 100% at most grids tested, at some with the wrong sign.')
    return Issue(
        code='numerics.grid', severity='warning', path='numerics.shape_nvf_grid_size',
        expected=f'>= {need}', actual=grid,
        message=f'shape_nvf_grid_size={grid} is below 4*max(orders)+1 = {need} at Numerics(orders='
                f'({half_u}, {half_v})): this runs, but the grid resolves fewer orders than the '
                f'projectors use. {" ".join(said)} Leave shape_nvf_grid_size=None, or check '
                'convergence in the grid; see wavebit.rcwa.diagnostics.ShapeGridWarning.')


def _report(problem, numerics, execution, solvers):
    scene = _engine_scene(solvers[0])
    window = tuple(tuple(v) for v in scene.order_window)
    modes = (2*window[0][1]+1)*(2*window[1][1]+1)
    cbytes = 16 if execution.precision == 'double' else 8
    single = _adapt.single_plane(problem)
    warning = _short_shape_grid(numerics, solvers)
    return CheckReport(
        issues=() if warning is None else (warning,),
        estimates={'retained_spatial_modes': modes,
                   'one_dense_material_matrix_bytes': modes*modes*cbytes,
                   'one_first_order_matrix_bytes': (4*modes)**2*cbytes,
                   'scope': 'individual dense matrix storage only; excludes temporaries, layer copies, source groups, and backend runtime; not a peak-memory bound'},
        # A merge tolerance is decided from concrete materials: a run that traces them -- a jit
        # or vmap that takes a material as its argument, any material gradient -- refuses it.
        # Materials written as constants inside a jitted function stay concrete and are read,
        # but a preparation cannot know which a later jit will do, so jit is not claimed.
        # wall_resolution takes materials, the wavelength and the incident angles live, under
        # gradients, jax.jit and jax.vmap; its geometry is read as numbers and refused when traced.
        capabilities={'eager': True, 'material_gradients': (execution.backend != 'numpy' and single
                                                            and not numerics.half_space_merge_tolerance),
                      'jit': (execution.backend == 'jax' and single
                              and not numerics.half_space_merge_tolerance),
                      'vmap': execution.backend == 'jax' and single,
                      'geometry_reuse': 'concrete topology validation, including eager JAX gradients; Cartesian Li edge-order device guard or explicitly selected scalar-shape host callback under JIT/vmap',
                      'topology_check': numerics.topology_check,
                      'diffraction': single, 'coherent_boundary_power': not single,
                      'physical_convergence': 'not established by admission or finite arithmetic'},
        resolved={'order_window': window, 'wavelength_count': len(solvers),
                  'layer_count': len(problem.stack.layers), 'fourier_coefficients': scene.fourier_coefficients.value,
                  'factorization': scene.factorization.value,
                  'algorithm': numerics.algorithm, 'formulation': numerics.formulation,
                  # The layout a solve takes, read from the solver before any has run:
                  # '1d_te' / '1d_tm' (the pure path a polarization word takes on a one-row
                  # raster), '1d_conical' or '2d' (also every coherent-source run, whose cascade
                  # is 2D). Result.diagnostics['solve_path'] has the layout each wavelength's
                  # solve took.
                  'solve_path': solvers[0]._solve_path(planned=True),
                  'half_space_merge_tolerance': numerics.half_space_merge_tolerance,
                  'exceptional_points': numerics.exceptional_points,
                  # None, or the slope of the solve's coordinates at the rectangles' walls.
                  'wall_resolution': numerics.wall_resolution,
                  # None under 'li'/'laurent', and on a raster, whose normal field is built at
                  # the raster's own resolution (an explicit grid there is refused,
                  # rcwa.unsupported). A stack of region-free layers resolves to 'nvf' and
                  # reports the grid, default or explicit, although its answer does not read it.
                  'shape_nvf_grid_size': (scene.shape_nvf_grid_size
                                          if scene.factorization.value == 'nvf'
                                          and scene.modeling_path == 'parametric' else None),
                  # Which normal field a shape layer builds: None where nothing reads it (a
                  # raster, 'li' / 'laurent', the circular projector, tensor materials, which
                  # refuse an explicit value), else 'per_shape' or the experimental 'interfaces'.
                  'shape_normal_method': (scene.shape_normal_method.value
                                          if scene.factorization.value == 'nvf'
                                          and scene.modeling_path == 'parametric'
                                          and scene.nvf_projector.value == 'linear'
                                          and not scene._has_tensor_materials() else None),
                  'backend': execution.backend, 'device': execution.device, 'precision': execution.precision,
                  'retained_fields': problem.outputs.fields, 'retained_scattering': problem.outputs.scattering,
                  'length_units': problem.units.length})


@eager_under_torch_compile
def check(problem, *, numerics, backend='numpy', device='cpu', precision='double'):
    """Return admission and scoped resource estimates without solving scattering."""
    execution = Execution(backend=backend, device=device, precision=precision)
    try:
        if _adapt.opaque(problem):
            raise UnsupportedFeatureError('check requires concrete inputs; call it outside jax.jit or jax.vmap.',
                                          code='check.concrete', path='problem')
        problem = _adapt.primal_problem(problem)
        from . import _profile
        if _profile.holds_profile(problem):
            # The structure as it would be sliced, without solving to choose the count.
            _profile.refuse(problem)
            slicing = numerics.slicing if isinstance(numerics, Numerics) and numerics.slicing else None
            count = slicing.count if slicing and slicing.count != 'auto' else (slicing or _profile.Slicing()).min_count
            rule = (slicing or _profile.Slicing()).rule
            fractions = tuple(_profile.plan_fractions(problem, i, count, rule)
                              if isinstance(layer, _profile.ProfiledLayer) else None
                              for i, layer in enumerate(problem.stack.layers))
            sliced, owner = _profile.expand(problem, fractions, tuple(False for _ in fractions))
            return _profile.publish_report(check(sliced, numerics=numerics, backend=backend,
                                                 device=device, precision=precision), owner)
        solvers = _resolve(problem, numerics, execution)
        _adapt.refuse_nonfinite(problem)
        # prepare refuses a layer whose regions cannot be built while it freezes their geometry,
        # which check does not do, so the freeze's layer refusals run here without its record.
        # Once: the solvers differ only in their materials, each evaluated at its wavelength.
        # The refusals read the regions and the cell, and the builder a material picks --
        # tensor or scalar -- is the same at every wavelength.
        with execution._scope():
            _engine_scene(solvers[0])._check_layer_geometry()
        _refuse_unbounded_power_region(problem)
        _refuse_unreadable_power_region(problem, execution, solvers)
        _refuse_patterned_dipole_host(problem, execution, solvers)
        return _report(problem, numerics, execution, solvers)
    except (ValidationError, TypeError, ValueError, NotImplementedError) as error:
        return CheckReport(issues=(_issue(error),))


def _warn(report):
    """Emit each warning issue of a preparation's report as its diagnostics category."""
    import os
    import sys
    import warnings
    from .diagnostics import ShapeGridWarning
    # Attributed to the caller's line, past this package and torch.compile's wrapper frames.
    skip = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    dynamo = sys.modules.get('torch._dynamo')
    if dynamo is not None:
        skip.append(os.path.dirname(os.path.abspath(dynamo.__file__)))
    for issue in report.issues:
        if issue.severity == 'warning' and issue.code == 'numerics.grid':
            warnings.warn(issue.message, ShapeGridWarning, skip_file_prefixes=tuple(skip))


def _refuse_missing_contourpy(numerics):
    """Refuse ``raster_normal_method='contour'`` where contourpy, which it needs, is not installed.

    Called once the solvers have accepted the request, so a request with no reader keeps its
    own refusal. Without this, check passed and the run raised the engine's bare ImportError.
    """
    import importlib.util
    if numerics.raster_normal_method == 'contour' and importlib.util.find_spec('contourpy') is None:
        raise UnsupportedFeatureError(
            "raster_normal_method='contour' extracts subpixel level sets with contourpy, which is "
            "not installed. `pip install contourpy` (it ships with matplotlib), or use "
            "raster_normal_method='spectral', which needs nothing beyond NumPy/SciPy.",
            code='numerics.unavailable', path='numerics.raster_normal_method')


def _partition_guards(problem, solvers):
    """Freeze only equality partitions needed by raster host preparation.

    New material values may change, but the recorded phase partition must remain
    identical. This conservative guard prevents a traced replay from silently
    changing compression or NVF interfaces.
    """
    scene = _engine_scene(solvers[0])
    if not any(layer.epsilon is not None for layer in problem.stack.layers):
        return ()
    if scene.factorization.value == 'li' and scene.fourier_coefficients.value == 'sampled':
        return ()
    out = []
    for i, layer in enumerate(problem.stack.layers):
        for name in ('epsilon', 'mu'):
            value = getattr(layer, name)
            if value is None:
                continue
            a = _adapt.host(value, f'stack.layers[{i}].{name}')
            _, first, inverse = np.unique(a.reshape(-1), return_index=True, return_inverse=True)
            out.append((i, name, first.copy(), inverse.copy()))
    return tuple(out)


def _runtime_checks(problem, execution, partitions):
    xp = _adapt._namespace(execution)
    finite = xp.asarray(True)
    for value in _adapt.leaves(problem):
        a = _adapt._array(xp, value, execution, complex_value=True)
        finite = finite & xp.all(xp.isfinite(a))
    positive_wavelength = xp.asarray(True)
    for value in _adapt.wavelengths(problem):
        a = _adapt._array(xp, value, execution, True)
        positive_wavelength = positive_wavelength & xp.all((xp.real(a) > 0) & (xp.imag(a) == 0))
    positive_thickness = xp.asarray(True)
    for layer in problem.stack.layers:
        a = _adapt._array(xp, layer.thickness, execution, True)
        positive_thickness = positive_thickness & xp.all((xp.real(a) >= 0) & (xp.imag(a) == 0))
    polarization = xp.asarray(True)
    for source in problem.excitation.sources:
        if hasattr(source, 'polarization') and not isinstance(source.polarization, str):
            a = _adapt._array(xp, source.polarization, execution, True)
            # |a|^2 as a times its conjugate, never as abs(a)**2: under jax.jit, XLA's algebraic
            # simplifier (jaxlib 0.11.0) reads the constant pair (0, 1) as an iota and rewrites
            # abs(iota) to the iota itself, a complex value where a real one belongs, and the
            # compile aborts the process (a RET_CHECK in HandleAbs). The truth value is the same.
            polarization = polarization & (xp.sum(xp.real(a*xp.conj(a))) > 0)
    if _adapt.single_plane(problem):
        polarization = polarization & (xp.abs(_adapt._array(xp, problem.excitation.sources[0].amplitude,
                                                           execution, True)) > 0)
    partition = xp.asarray(True)
    for i, name, first, inverse in partitions:
        if _adapt.opaque(getattr(problem.stack.layers[i], name)) and len(first) > 256:
            raise UnsupportedFeatureError('The prepared raster has more than 256 distinct phases. Its equality partition cannot be economically guarded under a trace; use sampled Li, or prepare each concrete design outside the transform.',
                                          code='rcwa.raster_partition_transform', path=f'stack.layers[{i}].{name}')
        a = _adapt._array(xp, getattr(problem.stack.layers[i], name), execution, True).reshape(-1)
        # Backend integer constants preserve indexing under JIT and Torch grad.
        from .._common.backend import as_array
        idx = as_array(xp, first, dtype=xp.int64, device=getattr(a, 'device', None))
        owners = as_array(xp, inverse, dtype=xp.int64, device=getattr(a, 'device', None))
        phases = a[idx]
        partition = partition & xp.all(a == phases[owners])
        if len(first) <= 256:
            identity = xp.eye(len(first), dtype=xp.bool, device=getattr(a, 'device', None))
            partition = partition & xp.all((phases[:, None] != phases[None, :]) | identity)
        elif not _adapt.opaque(getattr(problem.stack.layers[i], name)):
            current = _adapt.host(getattr(problem.stack.layers[i], name), 'raster').reshape(-1)[first]
            partition = partition & xp.asarray(len(np.unique(current)) == len(first))
    return {'finite_inputs': finite, 'positive_wavelength': positive_wavelength,
            'nonnegative_thickness': positive_thickness, 'nonzero_polarization': polarization,
            'raster_partition': partition}


def _refuse_guard(problem, name):
    """Raise the failed runtime guard ``name``, naming the non-finite field where one is readable."""
    found = _adapt.nonfinite_leaf(problem) if name == 'finite_inputs' else None
    if found is not None:
        path, value = found
        raise IncompatibleProblemError(f'The prepared runtime guard failed: {path} holds a non-finite '
                                       f'value ({value!r}).', code=f'prepared.{name}', path=path,
                                       expected='finite values', actual=value)
    raise IncompatibleProblemError('The prepared runtime guard failed.', code=f'prepared.{name}', path='problem')


@eager_under_torch_compile
@dataclass(frozen=True)
class Prepared:
    """A fixed numerical contract and static geometry, with no last-call state."""
    numerics: Numerics
    execution: Execution
    report: CheckReport
    contract: object
    _structure: object = field(repr=False)
    _geometry: tuple = field(repr=False)
    _partitions: tuple = field(repr=False)
    _coherent_dependencies: object = field(repr=False)
    _host_topology: object = field(repr=False, default=None)
    #: The slicing plan of a problem holding a ProfiledLayer, which runs its sliced layouts
    #: through ordinary preparations (:mod:`._profile`); ``None`` for every other problem.
    _profile: object = field(repr=False, default=None)

    def _traced_rectangles(self, problem):
        """The exact Cartesian edge plan has a complete array-valued guard.

        Other painting/normal-field plans still require their concrete checks.
        Cell and orientation remain fixed during an external transformation.
        """
        from .problem import Rectangle
        if (self.numerics.factorization != 'li'
                or _adapt.has_tracer(problem.stack.lattice if problem.stack.lattice is not None else problem.stack.period)
                or any(g.rectilinear_plans is None for g in self._geometry)):
            return False
        return all(isinstance(r.geometry, Rectangle)
                   and not _adapt.has_tracer(r.geometry.angle) and r.geometry.angle == 0
                   for layer in problem.stack.layers for r in layer.regions)

    def _topology_checks(self, problem):
        if not self._traced_rectangles(problem):
            if self._host_topology is not None and any(
                    _adapt.has_tracer(v) and not _adapt.carries_primal(v)
                    for v in _adapt.geometry_values(problem).values()):
                from ._host_topology import traced_check
                return {'shape_topology': traced_check(problem, self._host_topology)}
            return {}
        xp = _adapt._namespace(self.execution)
        valid = xp.asarray(True)
        periods = (problem.stack.period if problem.stack.lattice is None else
                   (problem.stack.lattice[0][0], problem.stack.lattice[1][1]))
        from ._engine import rectilinear
        for geometry in self._geometry:
            for layer, plan in zip(problem.stack.layers, geometry.rectilinear_plans):
                for axis, nodes in enumerate((plan.x, plan.y)):
                    period = _adapt._array(xp, periods[axis], self.execution)

                    def read(owner):
                        rectangle = layer.regions[owner].geometry
                        return (_adapt._array(xp, rectangle.center[axis], self.execution),
                                _adapt._array(xp, rectangle.size[axis], self.execution))

                    # Each rectangle still crosses the cell edge the plan cut it at, and is
                    # no longer than the period (`rectilinear._primal_axes`).
                    for owner, crossing in enumerate(rectilinear.crossings(plan, axis)):
                        center, size = read(owner)
                        low = period/2 + center - plan.folds[owner][axis]*period - size/2
                        high = low + size
                        valid = valid & (size > 0) & (size <= period)
                        if crossing == rectilinear.LOWER:
                            valid = valid & (low < 0)
                        elif crossing == rectilinear.UPPER:
                            valid = valid & (high > period)
                        else:
                            valid = valid & (low >= 0) & (high <= period)
                    positions = []
                    for piece, side in nodes:
                        if piece == -1:
                            positions.append(side*period)
                        else:
                            owner, cuts = plan.pieces[piece]
                            center, size = read(owner)
                            positions.append(rectilinear.edge(center, size, period, plan.folds[owner][axis],
                                                              *cuts[axis], side))
                    edges = xp.stack(positions)
                    valid = valid & xp.all(edges[:-1] <= edges[1:])
        return {'rectilinear_topology': valid}

    def _solvers(self, problem):
        if not isinstance(problem, Problem):
            raise ValidationError('Prepared.run/validate require rcwa.Problem.',
                                  code='problem.type', path='problem')
        _adapt.check_structure(problem, self._structure)
        if _adapt.coherent_dependencies(problem) != self._coherent_dependencies:
            raise IncompatibleProblemError('Coherent source grouping dependencies changed. Prepare again after changing directions, wavelengths, sampling, cell, or half-space response.',
                                           code='prepared.source_grouping', path='excitation.sources')
        if self.numerics.wall_resolution is not None:
            # Before the topology guards, whose refusal does not say why this solve needs numbers.
            _refuse_traced_stretch_geometry(problem)
        traced_geometry = False
        concrete_topology = True
        if _adapt.has_tracer(problem):
            for path, value in _adapt.geometry_values(problem).items():
                if not _adapt.has_tracer(value):
                    continue
                traced_geometry = True
                # An eager jax.grad tracer carries its primal, so the topology is checked
                # on that below, as a PyTorch tensor is. Under jit or vmap there is none.
                if not _adapt.carries_primal(value):
                    if self._traced_rectangles(problem) or self._host_topology is not None:
                        concrete_topology = False
                    else:
                        raise UnsupportedFeatureError('This geometry decision has no traced topology guard. Fixed-cell Cartesian Li rectangle sizes and centres are supported; prepare other concrete geometry outside the transform.',
                                                      code='prepared.host_topology', path=path)
            if self.numerics.detuning is not None and _adapt.opaque(problem):
                raise UnsupportedFeatureError('Adaptive detuning is eager-only. Use exact-point numerics under a transform, or explicitly change the physical input and prepare that problem.',
                                              code='prepared.detuning_transform', path='numerics.detuning')
        solvers = _resolve(problem, self.numerics, self.execution)
        # Built only to be checked: the run keeps the traced values and their tangents.
        checked = (_resolve(_adapt.primal_geometry(problem), self.numerics, self.execution)
                   if traced_geometry and concrete_topology else solvers)
        for solver, geometry in zip(checked if concrete_topology else (), self._geometry):
            try:
                _engine_scene(solver)._refuse_a_stale_geometry_record(geometry)
            except (ValueError, RuntimeError) as error:
                raise IncompatibleProblemError(_public(str(error)), code='prepared.topology', path='stack') from error
        return solvers

    def validate(self, problem):
        """Eagerly report whether a concrete problem can reuse this preparation."""
        if self._profile is not None:
            return self._profile.validate(problem)
        try:
            if _adapt.opaque(problem):
                raise UnsupportedFeatureError('validate requires concrete inputs; call it outside jax.jit or jax.vmap.',
                                              code='validate.concrete', path='problem')
            problem = _adapt.primal_problem(problem)
            with self.execution._scope():
                solvers = self._solvers(problem)
                checks = _runtime_checks(problem, self.execution, self._partitions)
                checks.update(self._topology_checks(problem))
                for name, passed in checks.items():
                    if not bool(_adapt.host(passed, name)):
                        _refuse_guard(problem, name)
                return _report(problem, self.numerics, self.execution, solvers)
        except (ValidationError, TypeError, ValueError, NotImplementedError, RuntimeError) as error:
            return CheckReport(issues=(_issue(error),))

    def run(self, problem):
        """Execute live values after structural and numerical guard checks."""
        from .results import pack
        if self._profile is not None:
            with self.execution._scope(), _normalize_errors():
                return self._profile.run(problem)
        with self.execution._scope(), _normalize_errors():
            solvers = self._solvers(problem)
            checks = _runtime_checks(problem, self.execution, self._partitions)
            checks.update(self._topology_checks(problem))
            for name, passed in checks.items():
                if not _adapt.opaque(passed) and not bool(_adapt.host(passed, name)):
                    _refuse_guard(problem, name)
            solved = []
            for solver, geometry in zip(solvers, self._geometry):
                try:
                    if _adapt.single_plane(problem):
                        result = solver.solve(geometry=geometry, auto_detune=self.numerics.detuning or False)
                    else:
                        result = solver.solve(geometry=geometry)
                except _linalg_errors() as error:
                    raise NumericalError(_public(str(error)), code='rcwa.singular', path='problem') from error
                except StaleGeometryError as error:
                    # The builders compare a record with the layer wherever the layer has values.
                    # Eagerly `_solvers` does it first; under `jax.jit` a raster that is a
                    # constant of the trace reaches the builder's own check, and is refused
                    # with the code the eager run gives.
                    raise IncompatibleProblemError(_public(str(error)), code='prepared.topology',
                                                   path='stack') from error
                solved.append((solver, result))
            result = pack(problem, self.numerics, self.execution, solved, checks, self.report)
            finite = result.validity.checks['numerical_finite']
            if not _adapt.opaque(finite) and not bool(_adapt.host(finite, 'result')):
                raise NumericalError('The requested solve produced nonfinite observables; no implicit detuning was applied.',
                                     code='rcwa.nonfinite', path='result')
            return result


@eager_under_torch_compile
def prepare(problem, *, numerics, backend='numpy', device='cpu', precision='double'):
    """Validate concrete values and freeze the static geometry needed by the engine."""
    execution = Execution(backend=backend, device=device, precision=precision)
    from .._common.pytrees import register_dataclass
    from dataclasses import fields
    from .problem import Outputs
    register_dataclass(Numerics, static_fields=tuple(f.name for f in fields(Numerics)))
    register_dataclass(Outputs, static_fields=tuple(f.name for f in fields(Outputs)))
    register_dataclass(Execution, static_fields=('backend', 'device', 'precision'))
    if _adapt.opaque(problem):
        raise UnsupportedFeatureError('prepare requires a concrete problem. Prepare outside jax.jit or jax.vmap and pass live Problems to Prepared.run.',
                                      code='prepare.concrete', path='problem')
    # Under an eager jax.grad, prepare at the point being differentiated, as a PyTorch call
    # reads through its tensors: a preparation keeps static records only, never a tracer.
    problem = _adapt.primal_problem(problem)
    from . import _profile
    if _profile.holds_profile(problem):
        if not isinstance(numerics, Numerics):
            raise ValidationError('numerics must be rcwa.Numerics.', code='numerics.type', path='numerics')
        with execution._scope(), _normalize_errors():
            plan = _profile.Profiled(problem, numerics, lambda sliced: prepare(
                sliced, numerics=numerics, backend=backend, device=device, precision=precision))
        inner, owner = plan.inner(problem, plan.count, plan.prepared_merged)
        contract = MappingProxyType({**inner.contract, 'z_slicing': (
            'slice boundaries are fractions of each ProfiledLayer thickness, fixed here; a run '
            'moves the thickness and every slice width, and a layer the same at every height '
            'is solved as one layer unless its geometry carries a derivative')})
        return Prepared(numerics=numerics, execution=execution,
                        report=_profile.publish_report(inner.report, owner), contract=contract,
                        _structure=None, _geometry=(), _partitions=(), _coherent_dependencies=None,
                        _profile=plan)
    with execution._scope(), _normalize_errors():
        solvers = _resolve(problem, numerics, execution)
        _adapt.refuse_nonfinite(problem)
        geometry = tuple(_engine_scene(solver).freeze_geometry() for solver in solvers)
        _refuse_unbounded_power_region(problem)
        _refuse_unreadable_power_region(problem, execution, solvers)
        _refuse_patterned_dipole_host(problem, execution, solvers)
        report = _report(problem, numerics, execution, solvers)
        _warn(report)
        partitions = _partition_guards(problem, solvers)
        host_topology = None
        if numerics.topology_check == 'host':
            from ._host_topology import make_check
            scene = _engine_scene(solvers[0])
            host_topology = make_check(problem, geometry, scene.factorization.value, scene.nvf_projector.value)
    contract = MappingProxyType({'static': ('numerics', 'execution', 'units', 'layer/source/model counts',
                                          'array/tensor shapes', 'magnetic presence', 'outputs', 'spectral shape'),
                                 'live': ('material coefficients', 'wavelength', 'source amplitude and polarization',
                                          'layer thickness', 'concrete geometry within validated topology for a single plane wave'),
                                 'coherent_grouping': 'cell, wavelength, source directions/sampling and half-space responses are fixed; prepare again to change them',
                                 'runtime_guards': ('finite inputs', 'positive wavelength', 'nonnegative thickness',
                                                    'nonzero polarization', 'raster phase partition',
                                                    'Cartesian Li rectangle edge order and positive sizes'),
                                 'traced_geometry': 'fixed-cell Cartesian Li rectangle sizes and centers use an array-valued topology guard under jit/vmap; other admitted scalar shapes/cells can explicitly select topology_check=host, otherwise they require concrete values or the primal of eager jax.grad',
                                 'topology_check': numerics.topology_check,
                                 'host_topology': 'when explicitly selected, live scalar shape/cell geometry is checked by a CPU callback; vmap checks sequentially, numerical derivatives stay on the selected backend',
                                 'cache_policy': 'static geometry only; every run rebuilds material, mode, and propagation operators'})
    return Prepared(numerics=numerics, execution=execution, report=report, contract=contract,
                    _structure=_adapt.structure_key(problem), _geometry=geometry, _partitions=partitions,
                    _coherent_dependencies=_adapt.coherent_dependencies(problem), _host_topology=host_topology)


@eager_under_torch_compile
def run(problem, *, numerics, backend='numpy', device='cpu', precision='double'):
    """Prepare and run one complete physical problem."""
    return prepare(problem, numerics=numerics, backend=backend, device=device, precision=precision).run(problem)
