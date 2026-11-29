"""How far did the answers of ``shape_normal_method='interfaces'`` move when it took the lattice sum?

Until 2026-11-29 the setting read the compact boundary measure, whose radius is half the longest
diagonal of the reduced cell; it now reads the lattice sum, which has no such length. Both are
truncations of the same kind, so the answers differ at the level of the truncation error. This
solves three layers under the setting at rising orders, once as it is and once held on the
compact measure, on the default normal grid:

  circle     a circle of radius 0.25 of the period, permittivity 6.25
  rectangle  a 0.53333 x 0.3 rectangle turned by 0.3 rad, permittivity 9
  apart      a circle of radius 0.18333 (permittivity 4) and a 0.26667 x 0.36667 rectangle turned
             by 0.4 rad (permittivity 9), apart

in a square cell of period 1 with background 1, thickness 0.4, on a substrate of 2.25, at
wavelength 1.4, theta 0.25, phi 0.4, p polarisation.

Run from the repository root (about half an hour on four cores):

    python studies/rcwa/normal_field_lattice_sum/measure_change.py

``records/measure_change.log`` is its output.
"""

import contextlib
import os
import platform
import warnings
from importlib import metadata

import numpy as np

from wavebit import Material, Units, rcwa
from wavebit.rcwa._engine import boundary

ORDERS = (5, 9, 13, 17)


def region(geometry, epsilon):
    return rcwa.Region(geometry=geometry, material=Material(epsilon))


LAYERS = {
    'circle': (region(rcwa.Circle(radius=0.25), 6.25),),
    'rectangle': (region(rcwa.Rectangle(size=(0.53333, 0.3), angle=0.3), 9.0),),
    'apart': (region(rcwa.Circle(radius=0.18333, center=(-0.25, 0.0)), 4.0),
              region(rcwa.Rectangle(size=(0.26667, 0.36667), center=(0.26667, 0.06667), angle=0.4), 9.0)),
}


@contextlib.contextmanager
def compact_measure():
    """Hold the boundary route on the compact measure for the duration of a solve."""
    fields = boundary.material_projector_fields

    def compact(*args, **options):
        options['lattice_sum'] = False
        return fields(*args, **options)

    boundary.material_projector_fields = compact
    try:
        yield
    finally:
        boundary.material_projector_fields = fields


def transmission(regions, order):
    problem = rcwa.Problem(
        units=Units(length='um'),
        stack=rcwa.Stack(period=(1.0, 1.0), bottom=Material(2.25),
                         layers=(rcwa.Layer(thickness=0.4, background=Material(1.0), regions=regions),)),
        excitation=rcwa.Excitation(wavelength=1.4, sources=(
            rcwa.PlaneWave(theta=0.25, phi=0.4, polarization='p'),)))
    result = rcwa.run(problem, numerics=rcwa.Numerics(orders=(order, order),
                                                       shape_normal_method='interfaces'))
    return float(np.sum(np.asarray(result.T)[0]))


def main():
    print(f'python {platform.python_version()}  {platform.system()} {platform.machine()}  '
          f'logical CPUs {os.cpu_count()}  '
          + '  '.join(f'{name} {metadata.version(name)}' for name in ('wavebit', 'numpy', 'scipy')))
    warnings.simplefilter('ignore', rcwa.diagnostics.ExperimentalWarning)
    transmission(LAYERS['rectangle'], 3)
    print('layer       order   T, lattice sum   T, compact       difference')
    for name, regions in LAYERS.items():
        for order in ORDERS:
            now = transmission(regions, order)
            with compact_measure():
                before = transmission(regions, order)
            print(f'{name:10s}  {order:5d}   {now:.9f}      {before:.9f}      {now-before:+.2e}', flush=True)


if __name__ == '__main__':
    main()
