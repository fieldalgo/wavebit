"""How far did the answers of the boundary route move when it took the lattice sum?

The route's normal field read the compact boundary measure, whose radius is half the longest
diagonal of the reduced cell; it now reads the lattice sum, which has no such length. Both are
truncations of the same kind, so the answers differ at the level of the truncation error.
``shape_normal_method='interfaces'`` changed on 2026-11-29, and the layers the default sends to
the route (regions that overlap, or any polygon) on 2026-11-30.

``--part interfaces`` (the default part) solves three layers under that setting at rising
orders, once as it is and once held on the compact measure, on the default normal grid:

  circle     a circle of radius 0.25 of the period, permittivity 6.25
  rectangle  a 0.53333 x 0.3 rectangle turned by 0.3 rad, permittivity 9
  apart      a circle of radius 0.18333 (permittivity 4) and a 0.26667 x 0.36667 rectangle turned
             by 0.4 rad (permittivity 9), apart

``--part default`` does the same under the default settings, on layers the default builds on
the route, and prints the time of each solve as well:

  painted block     a 0.6 x 0.6 block of permittivity 4 with a 0.2 x 0.6 strip of 9 painted over it
  circle in square  a circle of radius 0.2 (permittivity 9) painted inside a 0.5 x 0.5 square (4)
  circle on edge    the same circle painted across the edge of a 0.5 x 0.3 rectangle turned by 0.3 rad
  triangle          a polygon of three vertices, permittivity 9
  ell               an L-shaped polygon of six vertices, permittivity 6.25
  triangle, circle  a smaller triangle (9) and a circle of radius 0.15 (4), apart

All in a square cell of period 1 with background 1, thickness 0.4, on a substrate of 2.25, at
wavelength 1.4, theta 0.25, phi 0.4, p polarisation.

Run from the repository root (about half an hour on four cores for each part):

    python studies/rcwa/normal_field_lattice_sum/measure_change.py
    python studies/rcwa/normal_field_lattice_sum/measure_change.py --part default

``records/measure_change.log`` is the first part's output, measured on 2026-11-29, and
``records/measure_change_default.log`` the second's, measured on 2026-11-30.
"""

import argparse
import contextlib
import os
import platform
import time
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

TRIANGLE = [(-0.28, -0.2), (0.3, -0.12), (-0.05, 0.3)]
ELL = [(-0.3, -0.3), (0.3, -0.3), (0.3, -0.05), (-0.05, -0.05), (-0.05, 0.3), (-0.3, 0.3)]
DEFAULT_ORDERS = (5, 9, 13)
DEFAULT_LAYERS = {
    'painted block': (region(rcwa.Rectangle(size=(0.6, 0.6)), 4.0),
                      region(rcwa.Rectangle(size=(0.2, 0.6)), 9.0)),
    'circle in square': (region(rcwa.Rectangle(size=(0.5, 0.5)), 4.0),
                         region(rcwa.Circle(radius=0.2), 9.0)),
    'circle on edge': (region(rcwa.Rectangle(size=(0.5, 0.3), angle=0.3), 4.0),
                       region(rcwa.Circle(radius=0.2, center=(0.2, 0.05)), 9.0)),
    'triangle': (region(rcwa.Polygon(vertices=TRIANGLE), 9.0),),
    'ell': (region(rcwa.Polygon(vertices=ELL), 6.25),),
    'triangle, circle': (region(rcwa.Polygon(vertices=[(0.6 * x - 0.2, 0.6 * y) for x, y in TRIANGLE]), 9.0),
                         region(rcwa.Circle(radius=0.15, center=(0.28, 0.2)), 4.0)),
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


def transmission(regions, order, method='interfaces'):
    problem = rcwa.Problem(
        units=Units(length='um'),
        stack=rcwa.Stack(period=(1.0, 1.0), bottom=Material(2.25),
                         layers=(rcwa.Layer(thickness=0.4, background=Material(1.0), regions=regions),)),
        excitation=rcwa.Excitation(wavelength=1.4, sources=(
            rcwa.PlaneWave(theta=0.25, phi=0.4, polarization='p'),)))
    result = rcwa.run(problem, numerics=rcwa.Numerics(orders=(order, order),
                                                       shape_normal_method=method))
    return float(np.sum(np.asarray(result.T)[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--part', choices=('interfaces', 'default'), default='interfaces')
    part = parser.parse_args().part
    print(f'python {platform.python_version()}  {platform.system()} {platform.machine()}  '
          f'logical CPUs {os.cpu_count()}  '
          + '  '.join(f'{name} {metadata.version(name)}' for name in ('wavebit', 'numpy', 'scipy')))
    warnings.simplefilter('ignore', rcwa.diagnostics.ExperimentalWarning)
    transmission(LAYERS['rectangle'], 3)
    if part == 'interfaces':
        print('layer       order   T, lattice sum   T, compact       difference')
        for name, regions in LAYERS.items():
            for order in ORDERS:
                now = transmission(regions, order)
                with compact_measure():
                    before = transmission(regions, order)
                print(f'{name:10s}  {order:5d}   {now:.9f}      {before:.9f}      {now-before:+.2e}', flush=True)
        return
    print('under the default settings, on layers the default builds on the boundary route')
    print('layer             order   T, lattice sum   T, compact       difference   time (s): lattice sum, compact')
    for name, regions in DEFAULT_LAYERS.items():
        for order in DEFAULT_ORDERS:
            start = time.perf_counter()
            now = transmission(regions, order, None)
            between = time.perf_counter()
            with compact_measure():
                before = transmission(regions, order, None)
            end = time.perf_counter()
            print(f'{name:16s}  {order:5d}   {now:.9f}      {before:.9f}      {now-before:+.2e}    '
                  f'{between-start:6.1f}  {end-between:6.1f}', flush=True)


if __name__ == '__main__':
    main()
