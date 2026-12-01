"""The Chebyshev coefficients of the lattice sum's far-kernel transform.

``wavebit.rcwa._engine.integrated_normal`` splits ``1/r**4`` at a radius into a near part it
integrates in closed form and a far part it sums over the reciprocal lattice. With
``u = (r / radius)**2`` the far kernel is

    Q(u) = sum_{j=0}^{m} (j + 1) (1 - u)**j    inside the radius  (1/u**2 to order m about 1),
    1/u**2                                     outside,

and its Fourier transform over the plane at ``|k| = x / radius`` is ``g(x) / radius**2`` with

    g(x) = 2 pi * (integral_0^1 Q(t**2) J0(x t) t dt + integral_1^inf J0(x t) / t**3 dt).

The second integral is ``J0(x)/2 - x J1(x)/4 - x**2/4 * Ji0(x)``, ``Ji0(x) = integral_x^inf
J0(t)/t dt`` (two integrations by parts), and ``Ji0(x) = -gamma - log(x/2) + (an entire
function of x**2)``. So ``g(x) - pi/2 * x**2 * log(x/2)`` is entire in ``x**2``; that is fitted
in ``x**2`` up to ``SPLIT``, and ``g`` itself from there to ``REACH``.

The module holds the two coefficient tables this prints, so that the transform is the same
arithmetic on NumPy, JAX and PyTorch. Run from the repository root:

    python studies/rcwa/normal_field_lattice_sum/kernel_transform.py

``records/kernel_transform.log`` is its output. ``tests/rcwa/test_normal_field_lattice_sum.py``
checks the module's transform against quadrature of the definition written a different way,
and ``series_truncation.py`` beside this file measures what the order and the reach buy.
"""

import math
import platform
from importlib import metadata

import numpy as np
from numpy.polynomial import chebyshev
from scipy.special import j0, j1

ORDER = 9
SPLIT = 5.0
REACH = 80.0
NEAR_DEGREE = 10
FAR_DEGREE = 56


def ji0(x):
    """``integral_x^inf J0(t)/t dt``: the series below 6, the smooth integrand from there on."""
    x = np.asarray(x, dtype=float)
    small = np.minimum(x, 6.0)
    out = -np.euler_gamma - np.log(small / 2)
    term = np.ones_like(small)
    for j in range(1, 40):
        term = -term * (small / 2) ** 2 / j**2
        out = out - term / (2 * j)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    for i in np.nonzero(x > 6.0)[0]:
        edges = np.linspace(6.0, x[i], int(math.ceil(x[i] - 6.0)) + 1)
        mid, half = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
        t = mid[:, None] + half[:, None] * nodes[None, :]
        out[i] -= np.sum(half[:, None] * weights[None, :] * j0(t) / t)
    return out


def transform(x, order=ORDER):
    """``g(x)`` for the window of the given order, by SciPy: the fit's reference."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    safe = np.where(x > 0, x, 1.0)
    outer = np.where(x > 0, j0(safe) / 2 - safe * j1(safe) / 4 - safe**2 / 4 * ji0(safe), 0.5)
    nodes, weights = np.polynomial.legendre.leggauss(96 + 2 * int(math.ceil(float(np.max(x)))))
    t, w = (nodes + 1) / 2, weights / 2
    window = sum((j + 1) * (1 - t * t) ** j for j in range(order + 1))
    inner = np.sum((w * window * t)[None, :] * j0(x[:, None] * t[None, :]), axis=1)
    return 2 * math.pi * (inner + outer)


def entire_part(u):
    x = np.sqrt(np.maximum(u, 0.0))
    out = transform(x)
    positive = x > 0
    out[positive] -= math.pi / 2 * x[positive] ** 2 * np.log(x[positive] / 2)
    return out


def evaluate(x, near, far):
    """The module's ``_far_transform``, in NumPy."""
    low = np.minimum(x, SPLIT)
    safe = np.where(low > 0, low, 1.0)
    below = chebyshev.chebval(2 * low * low / SPLIT**2 - 1, near) + math.pi / 2 * low * low * np.log(safe / 2)
    high = np.clip(x, SPLIT, REACH)
    above = chebyshev.chebval((2 * high - REACH - SPLIT) / (REACH - SPLIT), far)
    return np.where(x <= SPLIT, below, np.where(x <= REACH, above, 0.0))


def table(name, values):
    rows = [', '.join(repr(float(v)) for v in values[i:i + 3]) for i in range(0, len(values), 3)]
    return f'{name} = (\n    ' + ',\n    '.join(rows) + ',\n)'


def main():
    print(f'python {platform.python_version()}  {platform.system()} {platform.machine()}  '
          + '  '.join(f'{name} {metadata.version(name)}' for name in ('numpy', 'scipy')))
    print(f'order {ORDER}, split {SPLIT}, reach {REACH}')
    near = chebyshev.chebinterpolate(lambda t: entire_part((t + 1) * SPLIT**2 / 2), NEAR_DEGREE)
    far = chebyshev.chebinterpolate(lambda t: transform((t * (REACH - SPLIT) + REACH + SPLIT) / 2), FAR_DEGREE)
    x = np.linspace(0.0, REACH, 16001)
    exact = transform(x)
    print(f'g(0) / pi = {float(exact[0] / math.pi)!r}  (order + 2 = {ORDER + 2})')
    print('g at 20, 40, 60, 80 = ' + ', '.join(f'{value:.3e}' for value in transform([20.0, 40.0, 60.0, 80.0])))
    print(f'largest |fit - g| on [0, {REACH:g}] at {len(x)} points = {np.max(np.abs(evaluate(x, near, far) - exact)):.2e}')
    print(table('_NEAR_SERIES', near))
    print(table('_FAR_SERIES', far))


if __name__ == '__main__':
    main()
