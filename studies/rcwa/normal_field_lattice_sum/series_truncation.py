"""How far does the truncated reciprocal series leave the lattice sum's field from its limit?

The lattice-sum normal measure (``wavebit.rcwa._engine.integrated_normal``, ``lattice_sum=True``)
splits ``1/r**4`` at a radius. The near part subtracts a polynomial that follows ``1/r**4`` to a
chosen order at the radius; the far part is a Fourier series over the reciprocal lattice, kept
up to ``|k| * radius = reach``. The far kernel has as many continuous derivatives as the order,
so its transform falls as ``x**-(order + 2.5)``, and a straight interval's own coefficient falls
as ``1/x``: what the truncation leaves in the projector depends on the order and the reach, and
this measures it. A smaller radius leaves more to the series, so the radius is varied too.

One layer: a quadrilateral of permittivity 4 and a wedge of 9 in a unit cell of background 1,
sampled 40 x 40. The module is run with its order, reach and radius replaced, and with the
transform of each order computed by SciPy (``kernel_transform.transform``) in place of the
stored coefficients, which exist for the shipped order alone. The reference is order 9 at
reach 160 and half the cell's half diagonal; order 11 at a quarter of it and the same reach
is printed against it first, as the reference's own uncertainty.

Run from the repository root (about five minutes):

    python studies/rcwa/normal_field_lattice_sum/series_truncation.py

``records/series_truncation.log`` is its output.
"""

import contextlib
import platform
from importlib import metadata

import numpy as np

from studies.rcwa.normal_field_lattice_sum.kernel_transform import transform
from wavebit.rcwa._engine import boundary as b
from wavebit.rcwa._engine import integrated_normal as inormal

CELL = ((1.0, 0.0), (0.0, 1.0))
REGIONS = [
    (4.0, [np.array([[0.22, 0.31], [0.61, 0.24], [0.74, 0.66], [0.35, 0.58]])]),
    (9.0, [np.array([[0.78, 0.12], [0.93, 0.15], [0.86, 0.33]])]),
]
GRID = (40, 40)


@contextlib.contextmanager
def module_with(order, reach, fraction):
    saved = (inormal._WINDOW_ORDER, inormal._SERIES_REACH, inormal._NEAR_FRACTION, inormal._far_transform)

    def by_scipy(xp, x):
        flat = np.asarray(x, dtype=float).reshape(-1)
        return np.where(flat <= reach, transform(flat, order), 0.0).reshape(np.shape(x))

    inormal._WINDOW_ORDER, inormal._SERIES_REACH, inormal._NEAR_FRACTION = order, reach, fraction
    inormal._far_transform = by_scipy
    try:
        yield
    finally:
        (inormal._WINDOW_ORDER, inormal._SERIES_REACH, inormal._NEAR_FRACTION,
         inormal._far_transform) = saved


def shipped_field():
    reduction = b.reduction_transform(CELL)
    plan = b.plan_interfaces(REGIONS, CELL, reduction)
    segments = b.replay_interfaces(np, REGIONS, 1.0, CELL, reduction, plan)
    contrasts = b.interface_contrasts(np, REGIONS, 1.0, plan, np.float64)
    return np.stack(b.material_projector_fields(
        np, GRID, CELL, np.float64, segments, contrasts, plan, reduction, lattice_sum=True))


def field(order, reach, fraction):
    with module_with(order, reach, fraction):
        return shipped_field()


def main():
    print(f'python {platform.python_version()}  {platform.system()} {platform.machine()}  '
          + '  '.join(f'{name} {metadata.version(name)}' for name in ('wavebit', 'numpy', 'scipy')))
    print(f'shipped: order {inormal._WINDOW_ORDER}, reach {inormal._SERIES_REACH:g}, '
          f'radius {inormal._NEAR_FRACTION:g} of the half diagonal')
    reference = field(9, 160.0, 0.5)
    print(f'order 11, reach 160, radius 0.25 against the reference: '
          f'{np.abs(field(11, 160.0, 0.25) - reference).max():.1e}')
    reaches = (40.0, 60.0, 70.0, 80.0, 100.0)
    print('largest difference of a projector entry from the reference')
    print('radius  order  ' + '  '.join(f'reach {reach:<4g}' for reach in reaches))
    for fraction in (0.125, 0.25, 0.5):
        for order in (3, 5, 7, 9):
            row = [np.abs(field(order, reach, fraction) - reference).max() for reach in reaches]
            print(f'{fraction:<6g}  {order:<5d}  ' + '  '.join(f'{value:<10.1e}' for value in row))
    print(f'the module as shipped (stored coefficients) against the reference: '
          f'{np.abs(shipped_field() - reference).max():.1e}')


if __name__ == '__main__':
    main()
