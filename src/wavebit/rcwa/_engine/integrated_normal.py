"""Finite-support boundary integrals for the scalar painted normal projector.

Each physical interval contributes its normal dyad times
    contrast**4 * integral (1 / |p-q|**2 - 1 / radius**2)**2 ds,
inside the radius and zero outside. This positive measure is additive under straight
subdivision and tends to zero with a disappearing interval away from its endpoint.
The kernel and its first derivative vanish at the support boundary. Existing image
bounds retain every segment within half the reduced cell's longest diagonal.

Two intervals bounding a sliver thinner than ``interfaces.facing_gap`` are blended toward
the single interval its closing leaves (:func:`_facing_corrections`): without that, a
contact replaced two weights by one at once and stepped the field everywhere.

An inverse-distance pole recovers the exact normal on an interface. Evaluate all
integrals in units of the support radius and multiply by the common nearest distance
cubed; that common scale cancels when the dyads are normalised. A series avoids
cancellation on extensions of a segment's supporting line.

**The lattice sum** (``lattice_sum=True``). The support radius above is a length of the cell
(half the reduced cell's longest diagonal), so one structure written in two cells has two
fields. The lattice sum has no such length: each interval of every periodic image contributes
    contrast**4 * integral 1 / |p-q|**4 ds,
which is the limit of the measure above as its radius grows without bound, and a function of
the structure alone. It is evaluated in two parts about a radius that no longer enters the
answer. Inside it, ``1/r**4`` less its Taylor polynomial of order ``_WINDOW_ORDER`` in
``r**2`` about the radius is integrated in closed form as before; the difference and that
many of its derivatives vanish at the radius. What is left -- the polynomial inside and
``1/r**4`` outside -- is bounded and as many times differentiable, so its sum over the lattice
is a rapidly converging Fourier series over the reciprocal lattice, in which a straight
interval's coefficient is closed form (:func:`_far_fields`).
"""

import math

from wavebit.rcwa._engine import boundary as b
from wavebit._common.geometry.interfaces import facing_gap


_CANDIDATE_CAPACITY = 1024

#: The lattice sum's near radius, as a fraction of half the reduced cell's longest diagonal.
#: The answer does not depend on it; the cost does. The near part's work grows with its
#: square and the number of reciprocal terms falls with it. At most one, since the planned
#: images are those within the whole of that half diagonal. On the default grid a 256-gon's
#: field took 5.8 s at a quarter, 3.7 s at 0.177, 3.3 s at an eighth and 4.2 s at 0.088
#: while the series was still summed order by order; with the series as it is now an
#: eighth takes 2.1 s, of which the series is 0.4 s.
_NEAR_FRACTION = 0.125
#: The order to which the near part's polynomial follows ``1/r**4`` at the radius. What is
#: left for the series is that many times differentiable, and its transform falls as the
#: order plus 2.5 in the exponent. With the reach below, the truncated series leaves a
#: projector entry 4.0e-11 from its limit on the layer of
#: ``studies/rcwa/normal_field_lattice_sum/series_truncation.py``; order three leaves
#: 3.8e-7 at this reach.
_WINDOW_ORDER = 9
#: Reciprocal terms kept: ``|k| * radius`` up to this. A smaller radius leaves more to the
#: series: at an eighth, a reach of sixty left 2.8e-10 and seventy 1.5e-10.
_SERIES_REACH = 80.0
#: Entries per ``(reciprocal terms x intervals)`` temporary of :func:`_far_fields`: the first
#: where the series is traced into one program, which pays for every block it is cut into,
#: and the second where each block runs as it is met and is quickest held in the cache.
_SERIES_BLOCK = 2_000_000
_SERIES_EAGER_BLOCK = 100_000
# The far kernel's transform, :func:`_far_transform`: Chebyshev coefficients written by
# ``studies/rcwa/normal_field_lattice_sum/kernel_transform.py`` for this order and reach, and
# checked against quadrature of the definition in
# ``tests/rcwa/test_normal_field_lattice_sum.py``.
_SERIES_SPLIT = 5.0
_NEAR_SERIES = (
    4.628740987565896, -30.508622739659835, -0.5685816851410085,
    0.011055661153312841, -0.0002039639396914549, 3.185449983143165e-06,
    -4.1592728453307165e-08, 4.5702924273365915e-10, -4.274318273060502e-12,
    5.1191374371807215e-14, 2.2608177956003187e-15,
)
_FAR_SERIES = (
    0.8909098229913719, -1.7397026811253893, 1.6184121581940807,
    -1.4322540343171586, 1.2023389119922836, -0.9530853265133834,
    0.7083828605232035, -0.4881700178411186, 0.30604992734240927,
    -0.16830135508663024, 0.07431302390588418, -0.018159533522318437,
    -0.009177638433370801, 0.017513929730862545, -0.0155860249234177,
    0.009905524341523694, -0.004414473383817895, 0.0008014206073102379,
    0.0007973061987828537, -0.001014487364535356, 0.0006236702396209169,
    -0.00018108904167832954, -7.002604206299998e-05, 0.0001232513160578543,
    -7.446055672002746e-05, 1.4808688483843283e-05, 1.4317424460737802e-05,
    -1.4856377792970423e-05, 5.057857692598165e-06, 1.6865578233070781e-06,
    -2.627999595063104e-06, 9.476192006608505e-07, 2.9188183050790336e-07,
    -4.087043348188171e-07, 9.524801838398339e-08, 7.212529435545277e-08,
    -5.1484157305806734e-08, 1.8693535999934274e-10, 1.1566451873198633e-08,
    -3.1298125176080518e-09, -1.68111212742107e-09, 1.0507043579367807e-09,
    6.709533580625139e-11, -1.8729525708916077e-10, 1.5262965988821498e-11,
    3.161973988829763e-11, -9.403271819218966e-12, -1.953759218567134e-12,
    9.314205444689799e-13, 5.592145157894337e-13, -3.8684730771691124e-13,
    1.164588576741085e-13, 2.1860148003270626e-15, 4.3688188438925406e-14,
    -1.1978611549019797e-14, 3.456296735206905e-15, -6.7252514523301515e-15,
)


def _interval_mass(xp, p, a, e, l2, radius, threshold2, valid, lattice_sum=False):
    # Units of the compact-support radius. Integrate (1/r^2 - 1)^2 along each line; for the
    # lattice sum, 1/r^4 less its Taylor polynomial in r^2 about one, and return with the
    # masses the scale they carry: the nearest distance cubed, zero on an interface.
    norm = xp.sqrt(l2)
    t = e / norm[:, None]
    v = (p[:, None, :] - a[None, :, :]) / radius
    s0 = -xp.sum(v * t[None, :, :], axis=-1)
    h2 = (v[:, :, 0] * t[None, :, 1] - v[:, :, 1] * t[None, :, 0]) ** 2
    half = xp.sqrt(xp.maximum(1 - h2, xp.full_like(h2, 1e-30)))
    lo = xp.maximum(s0, -half)
    hi = xp.minimum(s0 + norm[None, :] / radius, half)
    length = xp.maximum(hi - lo, xp.zeros_like(lo))
    live = (length > 0) & (h2 < 1) & valid[None, :]
    # Scale all weights by the closest distance cubed before evaluating the pole.
    d2 = xp.where(lo > 0, h2 + lo * lo, xp.where(hi < 0, h2 + hi * hi, h2))
    minimum = xp.min(xp.where(live, d2, 1.0), axis=1)
    on = minimum <= threshold2 / radius**2
    d = xp.sqrt(xp.where(on, 1.0, minimum))[:, None]
    # A split endpoint owns half the line pole; two halves equal an unsplit line,
    # including a grid sample exactly at a junction of different normals.
    tolerance = xp.sqrt(threshold2) / radius
    pole = xp.where((lo < -tolerance) & (hi > tolerance), 1.0, 0.5)
    lo = xp.where(on[:, None], 0.0, lo)
    hi = xp.where(on[:, None], 0.0, hi)
    length = xp.where(on[:, None], 0.0, length)
    h2 = xp.where(on[:, None], 1.0, h2)
    D = h2 + lo * hi
    small = (D > 0) & (h2 * length**2 < 0.01 * D**2)
    ds = xp.where(small, D, 1.0)
    x2 = h2 * (length / ds) ** 2
    # Stable atan(x)/x and (atan(x)-x/(1+x*x))/(2*x**3).
    # Horner form avoids repeated generic powers on NumPy and bounds the trace.
    f = xp.full_like(x2, 9 / 19)
    g = xp.full_like(x2, 1 / 17)
    for k in range(7, -1, -1):
        f = (k + 1) / (2 * k + 3) - x2 * f
        g = 1 / (2 * k + 1) - x2 * g
    w2small = d**3 * (length / ds) * g
    w4small = d**3 * length / (ds**2 + h2 * length**2) + (d * length / ds) ** 3 * f
    h = xp.sqrt(xp.where(small | on[:, None] | ~live, 1.0, h2))
    angle = xp.atan2(h * length, h * h + lo * hi)
    denom0 = h * h + lo * lo
    denom1 = h * h + hi * hi
    w2large = d**3 * angle / h
    w4large = (d / h) ** 3 * (angle + h * (hi / denom1 - lo / denom0)) / 2
    w2 = xp.where(small, w2small, w2large)
    w4 = xp.where(small, w4small, w4large)
    if lattice_sum:
        mass = xp.maximum(w4 - d**3 * _window_moment(lo, hi, length, h2), xp.zeros_like(w4))
    else:
        mass = xp.maximum(w4 - 2 * w2 + d**3 * length, xp.zeros_like(w4))
    # The singular limit only retains the interfaces through the sample.
    mass = xp.where(
        on[:, None], pole * xp.astype(d2 <= threshold2 / radius**2, p.dtype), mass
    )
    mass = xp.where(live, mass, 0.0)
    if lattice_sum:
        return mass, xp.where(on, 0.0, d[:, 0] ** 3)
    return mass


def _window_moment(lo, hi, length, h2):
    """The integral over ``lo <= s <= hi`` of the polynomial the lattice sum's near part takes
    from ``1/r**4``: ``sum_{j=0}^{m} (j + 1) v**j`` with ``v = 1 - h2 - s**2`` and ``m =
    _WINDOW_ORDER``.

    That is ``1/u**2`` to order ``m`` about ``u = 1`` in ``u = h2 + s**2``, so what the near
    part keeps, ``v**(m + 1) * (1 + (m + 1) u) / u**2``, vanishes with ``m`` derivatives at
    the radius and is never negative inside. With ``J_j`` the integral of ``v**j``, one
    integration by parts gives ``(2 j + 1) J_j = [s v**j] + 2 j (1 - h2) J_{j-1}``: every term
    of the sum is positive, so nothing cancels. Plain arithmetic on arrays, shared by the
    dense and the live-pair evaluation so that they stay equal to the bit; ``1 - h2`` is held
    at zero for a pair outside the radius, whose mass is discarded and must stay finite.
    """
    c = 1 - h2
    c = (c + abs(c)) / 2
    v_lo, v_hi = c - lo * lo, c - hi * hi
    edge_lo, edge_hi = lo, hi
    moment = length
    total = moment
    for j in range(1, _WINDOW_ORDER + 1):
        edge_lo, edge_hi = edge_lo * v_lo, edge_hi * v_hi
        moment = (edge_hi - edge_lo + (2 * j) * (c * moment)) / (2 * j + 1)
        total = total + (j + 1) * moment
    return total


def _cell_share(xp, basis, a, e, live, members):
    """One cell's worth of each listed interval: ``(lead, share)``.

    ``a, e, live`` are imaged copies and ``members`` names, copy by copy, the interval each is
    a copy of (a static sequence). The lattice sum's far part wants every physical interval of
    one cell exactly once, and the copies do not say which one that is: an interval the
    clipper handed over twice is live in one of its two listings, and which one differs from
    image to image (:func:`~wavebit.rcwa._engine.boundary._continued_endpoints` keeps the
    earlier of the two wherever they meet). So each live copy is weighed by a window of its
    midpoint that adds to one over the lattice -- a tent over ``[-1/2, 3/2]`` in each
    fractional coordinate of the reduced cell -- and an interval's ``share`` is the sum over
    its copies: one, or for a twice-listed interval two shares that add to one. Every copy
    the window can reach lies within half a cell of the cell, which the planned images hold.
    ``lead`` is the position of each interval's first copy, in the order the shares are in.
    """
    mid_x, mid_y = a[:, 0] + e[:, 0] / 2, a[:, 1] + e[:, 1] / 2
    det = basis[0, 0] * basis[1, 1] - basis[0, 1] * basis[1, 0]
    u = (basis[1, 1] * mid_x - basis[0, 1] * mid_y) / det
    v = (basis[0, 0] * mid_y - basis[1, 0] * mid_x) / det
    tent = xp.clip(1 - xp.abs(u - 0.5), 0.0, 1.0) * xp.clip(1 - xp.abs(v - 0.5), 0.0, 1.0)
    held = xp.where(live, tent, xp.zeros_like(tent))
    positions = {}
    for position, member in enumerate(members):
        positions.setdefault(member, []).append(position)
    width = max(len(found) for found in positions.values())
    table = [found + [len(members)] * (width - len(found)) for found in positions.values()]
    padded = xp.concat([held, xp.zeros_like(held[:1])], axis=0)
    share = xp.sum(padded[xp.asarray(table, dtype=xp.int64)], axis=1)
    return [found[0] for found in positions.values()], share


def _chebyshev(xp, t, coefficients):
    """A Chebyshev series at ``t`` in [-1, 1], by Clenshaw's recurrence."""
    b1, b2 = xp.zeros_like(t), xp.zeros_like(t)
    for c in coefficients[:0:-1]:
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coefficients[0]


def _far_transform(xp, x):
    """``g(x)``: the far kernel's Fourier transform at ``|k| = x / radius``, times ``radius**2``.

    The far kernel is what the near part leaves of ``1/r**4``: ``Q(u) = sum_{j=0}^{m}
    (j + 1) (1 - u)**j`` with ``u = (r / radius)**2`` and ``m = _WINDOW_ORDER`` inside the
    radius, and ``1/r**4`` outside. Its transform over the plane is

        g(x) = 2 pi * (integral_0^1 Q(t**2) J0(x t) t dt + integral_1^inf J0(x t) / t**3 dt),

    ``g(0) = (m + 2) pi``, falling as ``x**-(m + 2.5)``. It is ``pi/2 * x**2 * log(x/2)`` plus
    an entire function of ``x**2``, which is how it is stored up to ``_SERIES_SPLIT``; beyond
    that it is stored itself, up to ``_SERIES_REACH``, and is zero from there on.
    """
    near = xp.minimum(x, xp.full_like(x, _SERIES_SPLIT))
    u = near * near
    safe = xp.where(near > 0, near, xp.ones_like(near))
    low = _chebyshev(xp, 2 * u / _SERIES_SPLIT**2 - 1, _NEAR_SERIES) + (math.pi / 2) * u * xp.log(safe / 2)
    far = xp.clip(x, _SERIES_SPLIT, _SERIES_REACH)
    high = _chebyshev(
        xp, (2 * far - _SERIES_REACH - _SERIES_SPLIT) / (_SERIES_REACH - _SERIES_SPLIT), _FAR_SERIES
    )
    return xp.where(x <= _SERIES_SPLIT, low, xp.where(x <= _SERIES_REACH, high, xp.zeros_like(x)))


def _far_fields(xp, grid, lattice, transform, dtype, radius, a, e, l2, weight, nx, ny):
    """The far part of the lattice sum at every sample, times ``radius**3``: ``(samples, 4)``,
    the weight and its ``xx``, ``xy`` and ``yy`` dyad sums.

    ``a, e, l2, weight, nx, ny`` list each physical interval of one cell once; ``weight`` is
    its ``contrast**4``, zero where it does not count and signed for a facing correction.
    With ``G`` the far kernel (:func:`_far_transform`) and ``k`` over the reciprocal lattice,

        sum_images integral G(|p - q|) ds  =  (1/|cell|) sum_k G^(k) S(k) exp(i k.p),
        S(k) = integral exp(-i k.q) ds = L exp(-i k.mid) sinc(k.e / 2)

    for a straight interval of length ``L``, midpoint ``mid`` and vector ``e``. The samples are
    ``(i + 1/2)/Nx a1 + (j + 1/2)/Ny a2`` on the basis as the caller spelled it
    (:func:`wavebit.lattice.sample_grid`); folding them by lattice vectors does not change
    ``exp(i k.p)``, and there ``k.p`` is ``2 pi`` times a rational number, so the phases are
    exact constants and the series is two matrix products.

    The series is summed on the reduced basis wherever the samples allow it. A basis that is
    not reduced is the reduced one times an integer ``T`` of determinant ``+-1``, so on a
    square grid its samples are the reduced basis's own grid, each sample at another index
    and all of them half a pixel over along a direction whose column of ``T`` sums to an even
    number: the fields are computed there and handed back in the caller's order. One lattice
    spelled two ways then gets the same terms added in the same order, so its fields are the
    same to the bit wherever its segments and samples are, as they were on the compact
    measure; and the orders are the reduced basis's rectangle, not one stretched along the
    spelling. A grid that is not square has no such map and is summed on the basis as given.

    The orders are a fixed rectangle that holds every ``k`` with ``|k| * radius <=
    _SERIES_REACH`` on any cell with this reduction: ``k.a1 = 2 pi m1`` bounds ``|m1|`` by
    ``|k| |a1| / 2 pi``, ``a1`` is an integer combination of the reduced vectors, and the
    radius is at least ``_NEAR_FRACTION / 2`` of the longer of those. The fields are real,
    so half of the rectangle is summed and counted twice.

    ``S(k)`` for every order and interval is most of the work, and it is done without a
    transcendental function per pair: with ``k = m1 b1 + m2 b2``, both ``k.mid`` and
    ``k.e / 2`` are a term in ``m1`` plus a term in ``m2``, so their cosines and sines come
    from one table per lattice direction by the addition formulas. That and the half plane
    took a 256-gon's series on the default grid from 0.38 s to 0.1 s before the near
    radius was halved, which put four times the orders in it.
    """
    import numpy as np
    from wavebit.lattice import reduction_transform

    rows, columns = grid
    (t00, t01), (t10, t11) = reduction_transform(lattice) if transform is None else transform
    onto, half_rows, half_columns = None, 1, 1
    if rows == columns and (t00, t01, t10, t11) != (1, 0, 0, 1):
        # The caller's sample (r, c) sits at ((2 C + h1) / 2N, (2 R + h2) / 2N) of the reduced
        # cell, with (C, R) an integer map of (c, r) that is one to one modulo N.
        sign = t00 * t11 - t01 * t10
        c, r = np.meshgrid(np.arange(columns), np.arange(rows))
        along_1 = sign * (t11 * (2 * c + 1) - t01 * (2 * r + 1))
        along_2 = sign * (t00 * (2 * r + 1) - t10 * (2 * c + 1))
        half_columns, half_rows = (t11 + t01) % 2, (t00 + t10) % 2
        onto = (((along_2 - half_rows) // 2) % rows) * columns + ((along_1 - half_columns) // 2) % columns
        lattice = b.reduced_basis(lattice, ((t00, t01), (t10, t11)))
        t00, t01, t10, t11 = 1, 0, 0, 1
    a1x, a2x = (xp.asarray(lattice[0][j], dtype=dtype) for j in range(2))
    a1y, a2y = (xp.asarray(lattice[1][j], dtype=dtype) for j in range(2))
    det = a1x * a2y - a2x * a1y
    reach = _SERIES_REACH / (math.pi * _NEAR_FRACTION)
    k1 = int(math.ceil(reach * (abs(t11) + abs(t10))))
    k2 = int(math.ceil(reach * (abs(t01) + abs(t00))))
    # Half the rectangle: the term of -k is the conjugate of the term of k, so an order
    # with m2 > 0 stands for both and the row m2 = 0 holds its own two halves.
    order1 = np.arange(-k1, k1 + 1)
    order2 = np.arange(0, k2 + 1)
    m1 = xp.asarray(order1, dtype=dtype)[:, None]
    m2 = xp.asarray(order2, dtype=dtype)[:, None]
    two_pi = 2 * math.pi
    kx = two_pi * (m1[None, :, 0] * a2y - m2 * a1y) / det
    ky = two_pi * (m2 * a1x - m1[None, :, 0] * a2x) / det
    # The zero order's square root has no slope to give a traced cell.
    square = kx * kx + ky * ky
    positive = square > 0
    modulus = xp.where(
        positive, xp.sqrt(xp.where(positive, square, xp.ones_like(square))), xp.zeros_like(square)
    )
    gain = _far_transform(xp, modulus * radius) * radius / xp.abs(det)
    gain = gain * xp.asarray(np.where(order2 > 0, 2.0, 1.0), dtype=dtype)[:, None]

    length = xp.sqrt(l2)
    measure = weight * length
    parts = xp.stack([measure, measure * nx * nx, measure * nx * ny, measure * ny * ny], axis=-1)
    # The folded starts can come in a wider type than the solve's; the midpoints are taken
    # in it and the series in the solve's.
    mid_x = xp.astype(a[:, 0] + e[:, 0] / 2, dtype)
    mid_y = xp.astype(a[:, 1] + e[:, 1] / 2, dtype)
    e_x, e_y = xp.astype(e[:, 0], dtype), xp.astype(e[:, 1], dtype)
    # k.q = 2 pi (m1 q1 + m2 q2) in the fractional coordinates of q, so the cosine and sine
    # of every order's phase are products of two tables, one per lattice direction, and the
    # only transcendental work is those tables: orders along one direction times intervals.
    mid_1 = two_pi * (a2y * mid_x - a2x * mid_y) / det
    mid_2 = two_pi * (a1x * mid_y - a1y * mid_x) / det
    half_1 = math.pi * (a2y * e_x - a2x * e_y) / det
    half_2 = math.pi * (a1x * e_y - a1y * e_x) / det
    count, wide = int(a.shape[0]), len(order1)
    block = _SERIES_BLOCK if "jax" in xp.__name__ else _SERIES_EAGER_BLOCK
    width = max(1, min(count, block // wide))
    step = max(1, block // (wide * width))
    real = imaginary = None
    for first in range(0, count, width):
        chosen = slice(first, first + width)
        held = parts[chosen]
        z_1 = m1 * half_1[None, chosen]
        cos_z1, sin_z1 = xp.cos(z_1), xp.sin(z_1)
        phase = m1 * mid_1[None, chosen]
        cos_1, sin_1 = xp.cos(phase), xp.sin(phase)
        real_rows, imaginary_rows = [], []
        for low in range(0, len(order2), step):
            z_2 = (m2[low:low + step] * half_2[None, chosen])[:, None, :]
            cos_z2, sin_z2 = xp.cos(z_2), xp.sin(z_2)
            phase = (m2[low:low + step] * mid_2[None, chosen])[:, None, :]
            cos_2, sin_2 = xp.cos(phase), xp.sin(phase)
            z = z_2 + z_1[None, :, :]
            tiny = xp.abs(z) < 1e-3
            sinc = xp.where(
                tiny,
                1 - z * z / 6,
                (sin_z2 * cos_z1[None, :, :] + cos_z2 * sin_z1[None, :, :])
                / xp.where(tiny, xp.ones_like(z), z),
            )
            cosine = sinc * (cos_2 * cos_1[None, :, :] - sin_2 * sin_1[None, :, :])
            sine = sinc * (sin_2 * cos_1[None, :, :] + cos_2 * sin_1[None, :, :])
            shape = (cosine.shape[0], wide, 4)
            flat = (cosine.shape[0] * wide, cosine.shape[2])
            real_rows.append(xp.reshape(xp.matmul(xp.reshape(cosine, flat), held), shape))
            imaginary_rows.append(-xp.reshape(xp.matmul(xp.reshape(sine, flat), held), shape))
        real_rows = xp.concat(real_rows, axis=0)
        imaginary_rows = xp.concat(imaginary_rows, axis=0)
        real = real_rows if real is None else real + real_rows
        imaginary = imaginary_rows if imaginary is None else imaginary + imaginary_rows
    real = xp.permute_dims(gain[:, :, None] * real, (2, 0, 1))
    imaginary = xp.permute_dims(gain[:, :, None] * imaginary, (2, 0, 1))

    def phases(orders, count, half):
        # 2 pi m (i + half/2) / count, reduced exactly before the cosine.
        turns = (orders[None, :] * (2 * np.arange(count)[:, None] + half)) % (2 * count)
        angle = math.pi * turns / count
        return xp.asarray(np.cos(angle), dtype=dtype), xp.asarray(np.sin(angle), dtype=dtype)

    cos1, sin1 = phases(order1, columns, half_columns)
    cos2, sin2 = phases(order2, rows, half_rows)
    along_c = xp.matmul(real, cos1.T) - xp.matmul(imaginary, sin1.T)
    along_s = xp.matmul(real, sin1.T) + xp.matmul(imaginary, cos1.T)
    fields = xp.matmul(cos2, along_c) - xp.matmul(sin2, along_s)
    fields = xp.reshape(xp.permute_dims(fields, (1, 2, 0)), (rows * columns, 4))
    if onto is not None:
        fields = xp.take(fields, xp.asarray(onto.reshape(-1), dtype=xp.int64), axis=0)
    return fields


def _smootherstep(xp, x):
    x = xp.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 + x * (6.0 * x - 15.0))


def _facing_corrections(xp, A, E, L2, contrasts, merged, plan, basis, gap):
    """Signed sub-interval weights that carry each facing pair toward its closed state.

    For a facing pair ``(p, q, m, n)`` bounding a sliver of region Y between X and Z, the
    part of ``p`` covered by ``q``'s projection, and the part of ``q`` covered by ``p``'s,
    are weighted ``s * c**4 + (1 - s) * c_XZ**4 / 2`` instead of ``c**4``. ``s`` rises from
    zero at contact to one at the separation ``gap`` with a C2 smootherstep, so a pair at
    or beyond that separation is unchanged. At contact the two halves add to the single
    X|Z interval the plan then holds. Straight subdivision leaves the mass integral
    unchanged, so weighting a sub-interval is the same as splitting the interval there.

    Returns per pair side: parent piece, start and end fractions on it, and the weight to
    add over that sub-interval (the blended weight minus the parent's own).
    """
    parents, lows, highs, weights = [], [], [], []
    for k, (p, q, m, n) in enumerate(plan.facing):
        # The basis entries are plain floats for a concrete cell and arrays for a traced one.
        shift = xp.stack(
            [
                xp.asarray(m * basis[0][0] + n * basis[0][1], dtype=A.dtype),
                xp.asarray(m * basis[1][0] + n * basis[1][1], dtype=A.dtype),
            ]
        )
        ap, ep, aq, eq = A[p], E[p], A[q] + shift, E[q]
        sides = []
        for a0, e0, a1, e1 in ((ap, ep, aq, eq), (aq, eq, ap, ep)):
            # Fractions of the other interval's ends along this one, clipped to it.
            t0 = xp.sum((a1 - a0) * e0) / xp.sum(e0 * e0)
            t1 = xp.sum((a1 + e1 - a0) * e0) / xp.sum(e0 * e0)
            lo = xp.clip(xp.minimum(t0, t1), 0.0, 1.0)
            hi = xp.clip(xp.maximum(t0, t1), 0.0, 1.0)
            sides.append((a0, e0, lo, hi))
        # The ends of each whole interval against the other's line, as the planner measures it
        # (`interfaces._facing_separation`).
        separation = []
        for (a0, e0, _, _), (a1, e1, _, _) in ((sides[0], sides[1]), (sides[1], sides[0])):
            for x in (a0 - a1, a0 + e0 - a1):
                separation.append(xp.abs(x[0] * e1[1] - x[1] * e1[0]) / xp.sqrt(xp.sum(e1 * e1)))
        blend = 1.0 - _smootherstep(xp, xp.max(xp.stack(separation)) / gap)
        closed = merged[k] ** 4 / 2
        for piece, (_, _, lo, hi) in zip((p, q), sides):
            parents.append(piece)
            lows.append(lo)
            highs.append(hi)
            weights.append(blend * (closed - contrasts[piece] ** 4))
    return parents, xp.stack(lows), xp.stack(highs), xp.stack(weights)


def projector_fields(
    xp,
    grid,
    lattice,
    dtype,
    segment_data,
    contrasts,
    plan,
    transform=None,
    chunk=None,
    facing_contrasts=None,
    lattice_sum=False,
):
    """The three projector fields on ``grid``. ``lattice_sum`` selects the measure with no
    length of the cell in it (module docstring); otherwise the compact one."""
    A, E, L2, _active = segment_data
    ids = [i for g in plan.groups for i in g]
    if not ids:
        return (
            xp.ones(grid, dtype=dtype),
            xp.zeros(grid, dtype=dtype),
            xp.zeros(grid, dtype=dtype),
        )
    A, E, L2 = b.periodic_segments(
        xp, A, E, L2, lattice, transform, plan.images, plan.groups
    )
    pairs = [tuple(sorted((plan.pieces[i].left, plan.pieces[i].right))) for i in ids]
    keys = sorted(set(pairs))
    labels = [keys.index(x) for x in pairs]
    scale = b._cell_scale(xp, lattice, dtype)
    repeat = b._continued_endpoints(
        xp, A, E, L2, xp.sum(E * E, axis=1) > 0, labels, scale
    )[2]
    strength = contrasts[xp.asarray(ids)]
    distinct = xp.asarray([pair[0] != pair[1] for pair in pairs])
    geometric = distinct & (xp.sum(E * E, axis=1) > 0) & ~repeat
    valid = (strength > 0) & geometric
    t = E / xp.sqrt(L2)[:, None]
    nx, ny = t[:, 1], -t[:, 0]
    contrast = strength**4
    basis = b.reduced_basis(lattice, transform)
    basis = xp.stack(
        [
            xp.stack([xp.asarray(basis[i][j], dtype=dtype) for j in range(2)])
            for i in range(2)
        ]
    )
    radius = 0.5 * xp.sqrt(
        xp.maximum(
            xp.sum((basis[:, 0] + basis[:, 1]) ** 2),
            xp.sum((basis[:, 0] - basis[:, 1]) ** 2),
        )
    )
    if lattice_sum:
        radius = _NEAR_FRACTION * radius
    pts = b._folded_sample_points(xp, grid, lattice, dtype, transform)
    threshold2 = b._on_interface_threshold2(xp, lattice, dtype)

    extra = None
    side_of_copy = None
    if plan.facing and facing_contrasts is not None:
        base_A, base_E, base_L2, _ = segment_data
        gap = facing_gap(xp, b.reduced_basis(lattice, transform), dtype)
        parents, lows, highs, weights = _facing_corrections(
            xp, base_A, base_E, base_L2, contrasts, facing_contrasts, plan,
            b.reduced_basis(lattice, transform), gap,
        )
        # Every periodic copy of a parent carries its sub-interval, at the same fractions.
        copies, sides = [], []
        for side, parent in enumerate(parents):
            for position, piece in enumerate(ids):
                if piece == parent:
                    copies.append(position)
                    sides.append(side)
        side_of_copy = list(sides)
        copies = xp.asarray(copies, dtype=xp.int64)
        sides = xp.asarray(sides, dtype=xp.int64)
        lo, hi = lows[sides], highs[sides]
        sub_A = A[copies] + lo[:, None] * E[copies]
        sub_E = (hi - lo)[:, None] * E[copies]
        sub_L2 = xp.sum(sub_E * sub_E, axis=1)
        sub_weight = weights[sides]
        # A pair at or beyond the gap adds nothing and is left out entirely, so the field of
        # a layer whose slivers are all wider is the field without this correction, bit for bit.
        sub_live = (sub_weight != 0) & (sub_L2 > 0) & ~repeat[copies]
        extra = (
            sub_A,
            sub_E,
            xp.where(sub_L2 > 0, sub_L2, xp.ones_like(sub_L2)),
            sub_live,
            sub_weight,
            nx[copies],
            ny[copies],
        )

    far = None
    if lattice_sum:
        # Each physical interval of one cell once, with the share of it the live copies hold.
        lead, share = _cell_share(xp, basis, A, E, valid, ids)
        once = xp.asarray(lead, dtype=xp.int64)
        far_a, far_e, far_l2, far_nx, far_ny = A[once], E[once], L2[once], nx[once], ny[once]
        far_weight = contrast[once] * xp.astype(share, contrast.dtype)
        if extra is not None and side_of_copy:
            lead, share = _cell_share(xp, basis, extra[0], extra[1], extra[3], side_of_copy)
            once = xp.asarray(lead, dtype=xp.int64)
            far_a = xp.concat([far_a, extra[0][once]], axis=0)
            far_e = xp.concat([far_e, extra[1][once]], axis=0)
            far_l2 = xp.concat([far_l2, extra[2][once]], axis=0)
            far_nx = xp.concat([far_nx, extra[5][once]], axis=0)
            far_ny = xp.concat([far_ny, extra[6][once]], axis=0)
            far_weight = xp.concat(
                [far_weight, extra[4][once] * xp.astype(share, contrast.dtype)], axis=0
            )
        far = _far_fields(
            xp, grid, lattice, transform, dtype, radius,
            far_a, far_e, far_l2, far_weight, far_nx, far_ny,
        )
        # The far sums ride with their sample through every chunking below.
        pts = xp.concat([pts, far], axis=1)

    def normalised(total, xx, xy, yy):
        nonempty = total > 0
        total = xp.where(nonempty, total, 1.0)
        return xp.stack(
            [
                xp.where(nonempty, xx / total, 1.0),
                xy / total,
                yy / total,
            ],
            axis=-1,
        )

    def integrate_block(p, a, e, l2, live, weight, normal_x, normal_y, indices=None):
        count = a.shape[0]
        if lattice_sum:
            p, tail = p[:, :2], p[:, 2:]
        if extra is not None:
            a = xp.concat([a, extra[0]], axis=0)
            e = xp.concat([e, extra[1]], axis=0)
            l2 = xp.concat([l2, extra[2]], axis=0)
            live = xp.concat([live, extra[3]], axis=0)
        mass = _interval_mass(xp, p, a, e, l2, radius, threshold2, live, lattice_sum)
        if lattice_sum:
            mass, scale = mass
        if extra is not None:
            # Elementwise but for the minimum distance, which a sub-interval of a live
            # interval never lowers: the parents' masses are those computed without it.
            mass, sub_mass = mass[:, :count], mass[:, count:] * extra[4][None, :]
        mass = mass * weight[None, :]
        if indices is not None:
            # Restore the full ordered reduction, including exact zeros, so NumPy
            # chunk size cannot change its pairwise summation tree by one ulp.
            full_mass = xp.zeros((p.shape[0], len(A)), dtype=mass.dtype)
            full_mass[:, indices] = mass
            mass, normal_x, normal_y = full_mass, nx, ny
        total = xp.sum(mass, axis=1)
        xx = xp.sum(mass * normal_x**2, axis=1)
        xy = xp.sum(mass * normal_x * normal_y, axis=1)
        yy = xp.sum(mass * normal_y**2, axis=1)
        if extra is not None:
            total = total + xp.sum(sub_mass, axis=1)
            xx = xx + xp.sum(sub_mass * extra[5] ** 2, axis=1)
            xy = xy + xp.sum(sub_mass * extra[5] * extra[6], axis=1)
            yy = yy + xp.sum(sub_mass * extra[6] ** 2, axis=1)
        if lattice_sum:
            total = total + scale * tail[:, 0]
            xx = xx + scale * tail[:, 1]
            xy = xy + scale * tail[:, 2]
            yy = yy + scale * tail[:, 3]
        return normalised(total, xx, xy, yy)

    def integrate(p, a, e, l2, live, weight, normal_x, normal_y, indices=None):
        if "jax" in xp.__name__:
            # vmap turns a lane-dependent cond into a select: even a sparse lane
            # can execute the dense fallback. Bound its point x interval arrays
            # by the sparse branch's working size, including facing corrections.
            # Split points only: the nearest-distance scale and ordered interval
            # reductions must still see every interval of each individual point.
            intervals = len(a) + (len(extra[0]) if extra is not None else 0)
            rows = max(1, (chunk or 256) * _CANDIDATE_CAPACITY // intervals)
            if len(p) > rows:
                return b._scanned_normals(
                    xp,
                    lambda points: integrate_block(
                        points, a, e, l2, live, weight, normal_x, normal_y, indices
                    ),
                    p, len(p), rows, width=3,
                )
        return integrate_block(p, a, e, l2, live, weight, normal_x, normal_y, indices)

    def full(p):
        return integrate(p, A, E, L2, valid, contrast, nx, ny)

    lower, upper = xp.minimum(A, A + E), xp.maximum(A, A + E)

    def evaluate(p):
        # A box farther than the support radius contributes exactly zero, including
        # its first derivative. This is an exact sparse evaluation, not a length
        # cutoff. The conservative box test can retain extra intervals harmlessly.
        place = p[:, :2] if lattice_sum else p
        gap = xp.maximum(lower - xp.max(place, axis=0), xp.min(place, axis=0) - upper)
        gap = xp.maximum(gap, xp.zeros_like(gap))
        # Candidate locations depend on geometry only. Including spectral
        # contrast here batches the predicate even for a shared geometry, so
        # vmap executes the dense fallback too. Zero-contrast candidates are
        # harmless extra slots, provided the integral still uses their live mask.
        keep = geometric & (xp.sum(gap**2, axis=1) <= radius**2)
        if "jax" in xp.__name__ and len(A) > _CANDIDATE_CAPACITY:
            # Static-size gather for JIT/AD, with a full fallback for dense scenes.
            # No assumption about a maximum physical interface count is made.
            import jax

            count = xp.sum(xp.astype(keep, xp.int64))
            index = xp.nonzero(keep, size=_CANDIDATE_CAPACITY, fill_value=0)[0]
            selected = (xp.arange(_CANDIDATE_CAPACITY) < count) & valid[index]
            return jax.lax.cond(
                count <= _CANDIDATE_CAPACITY,
                lambda _: integrate(
                    p,
                    A[index],
                    E[index],
                    L2[index],
                    selected,
                    contrast[index],
                    nx[index],
                    ny[index],
                ),
                lambda _: full(p),
                operand=None,
            )
        if "numpy" in xp.__name__ and "jax" not in xp.__name__:
            index = xp.nonzero(keep)[0]
            if not len(index) and extra is None:
                if lattice_sum:
                    # Nothing within the radius: the far part alone, at the unit scale a
                    # sample with no live interval carries.
                    return normalised(p[:, 2], p[:, 3], p[:, 4], p[:, 5])
                return xp.stack(
                    [
                        xp.ones_like(p[:, 0]),
                        xp.zeros_like(p[:, 0]),
                        xp.zeros_like(p[:, 0]),
                    ],
                    axis=-1,
                )
            return integrate(
                p,
                A[index],
                E[index],
                L2[index],
                valid[index],
                contrast[index],
                nx[index],
                ny[index],
                indices=index,
            )
        return full(p)

    if (
        "numpy" in xp.__name__
        and "jax" not in xp.__name__
        and _tree_matches_numpy(len(A), pts.dtype)
        and (extra is None or _tree_matches_numpy(extra[0].shape[0], pts.dtype))
    ):
        result = _sparse_fields(
            pts[:, :2], grid, A, E, L2, valid, contrast, nx, ny, radius, threshold2,
            chunk or 256, extra, far,
        )
    else:
        result = b._chunked(xp, evaluate, pts, chunk or 256, 3, A, E, contrasts)
    return tuple(xp.reshape(result[:, i], grid) for i in range(3))


# ------------------------------------------------------------ NumPy: live pairs only
#
# The dense NumPy evaluation above forms every (sample, interval) pair of a chunk and sums
# each row over every imaged interval, zeros included, so that the pairwise summation tree --
# and therefore the last bit -- does not depend on which intervals a chunk kept. About half
# of a chunk's kept pairs are inside the support, and a kept interval is a few of the
# thousands imaged, so most of that work multiplies and adds zeros. The functions below
# evaluate the same expressions on the live pairs alone and rebuild NumPy's own summation
# tree around them, which leaves every value bit for bit as the dense evaluation produces it.
#
# NumPy reduces a contiguous float row as ``0 + pairwise(row)``: blocks of at most 128 summed
# in eight interleaved accumulators, a sequential tail, halves split at a multiple of eight.
# Adding a zero changes no nonzero partial sum, so a leaf accumulator is the sequential sum of
# its nonzero entries and an empty subtree contributes an exact zero. Only the sign of an
# all-zero partial sum can differ, and the leading ``0 +`` removes that. Whether the installed
# NumPy still reduces this way is checked once per width against ``numpy.sum`` itself
# (:func:`_tree_matches_numpy`); on any mismatch the dense evaluation runs instead.

#: Samples per side of the square tiles :func:`_sparse_fields` takes. A tile's box keeps the
#: intervals within the support radius of it, so a larger tile keeps more of them and pays
#: less per tile. The compact measure's radius is the whole half diagonal: a tile keeps most
#: of the layer whatever its size, and eight samples a side is the fastest. The lattice
#: sum's near radius is a fraction of that, and thirty-two is: at a quarter of the half
#: diagonal a 256-gon's field on the default grid took 11.2 s at eight and 5.4 s at
#: thirty-two, and at an eighth 3.9 s at sixteen, 2.6 s at thirty-two and 2.8 s at
#: sixty-four (whole solves). Every value is the same to the bit, since the tile decides
#: which pairs are looked at and not how they are summed.
_TILE = 8
_LATTICE_TILE = 32


def _pairwise_plan(n):
    """NumPy's pairwise summation tree for an ``n``-wide row.

    For each column: its leaf; its slot, 0-7 one of the leaf's eight accumulators and 8 the
    sequential tail; and its place in that slot's sequence. Also whether each leaf starts
    with accumulators (it is at least eight wide) and the leaves as nested pairs in the
    order their sums are added."""
    import numpy as np
    leaf = np.empty(n, dtype=np.int64)
    slot = np.empty(n, dtype=np.int64)
    place = np.empty(n, dtype=np.int64)
    eight = []

    def split(lo, m):
        if m <= 128:
            index = len(eight)
            eight.append(m >= 8)
            leaf[lo:lo + m] = index
            body = m - m % 8 if m >= 8 else 0
            slot[lo:lo + body] = np.arange(body) % 8
            place[lo:lo + body] = np.arange(body) // 8
            slot[lo + body:lo + m] = 8
            place[lo + body:lo + m] = np.arange(m - body)
            return index
        half = m // 2
        half -= half % 8
        return (split(lo, half), split(lo + half, m - half))

    tree = split(0, n) if n else None
    return leaf, slot, place, np.asarray(eight, dtype=bool), tree


def _in_place_order(start, key, place, values):
    """Add ``values`` into ``start[key]`` one place at a time, in increasing ``place``.

    Entries sharing a key are a sequence; within one place every key is distinct."""
    import numpy as np
    if not len(key):
        return start
    order = np.argsort(place.astype(np.uint8), kind='stable')
    bounds = np.searchsorted(place[order], np.arange(int(place.max()) + 2))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        at = order[lo:hi]
        start[key[at]] = start[key[at]] + values[at]
    return start


def _tree_sum(rows, columns, values, count, plan):
    """``numpy.sum(dense, axis=-1)`` for each row of ``values``, where ``dense[w]`` is the
    ``(count, n)`` array holding ``values[w, i]`` at ``(rows[i], columns[i])`` and zero
    elsewhere: ``(width, count)``. The pairs must be distinct and in row-major order."""
    import numpy as np
    leaf, slot, place, eight, tree = plan
    width = values.shape[0]
    leaves = len(eight)
    if tree is None or not len(rows):
        return np.zeros((width, count), dtype=values.dtype)
    cell = rows * leaves + leaf[columns]
    first = np.empty(len(cell), dtype=bool)
    first[0] = True
    np.not_equal(cell[1:], cell[:-1], out=first[1:])
    used = cell[first]
    which = np.cumsum(first) - 1
    sl, pl = slot[columns], place[columns]
    body = sl < 8
    # Each accumulator is a sequence over places, in column order; a missing place is an
    # exact zero.
    if values.dtype == np.float64:
        # bincount adds its weights into float64 bins in input order, from zero.
        key = which[body] * 8 + sl[body]
        r = np.zeros((width, len(used) * 8), dtype=values.dtype)
        if body.any():
            r = np.stack([np.bincount(key, weights=v, minlength=len(used) * 8)
                          for v in (values[:, body] if not body.all() else values)])
        r = r.reshape(width, len(used), 8)
    else:
        places = int(pl[body].max()) + 1 if body.any() else 1
        grid = np.zeros((width, len(used) * places * 8), dtype=values.dtype)
        grid[:, (which[body] * places + pl[body]) * 8 + sl[body]] = values[:, body]
        grid = grid.reshape(width, len(used), places, 8)
        r = grid[:, :, 0]
        for k in range(1, places):
            r = r + grid[:, :, k]
        del grid
    res = ((r[..., 0] + r[..., 1]) + (r[..., 2] + r[..., 3])) + (
        (r[..., 4] + r[..., 5]) + (r[..., 6] + r[..., 7]))
    # A leaf narrower than eight is a plain sequential sum from zero.
    res = np.where(eight[used % leaves][None, :], res, np.zeros_like(res))
    tail = ~body
    if tail.any():
        res = _in_place_order(res.T.copy(), which[tail], pl[tail], values[:, tail].T).T
    dense = np.zeros((width, leaves * count), dtype=values.dtype)
    dense[:, (used % leaves) * count + used // leaves] = res
    dense = dense.reshape(width, leaves, count)
    return np.zeros((width, count), dtype=values.dtype) + _leaf_sums(tree, dense)


def _leaf_sums(node, dense):
    """The leaves' sums added in the order of the tree. A module function: a closure that
    called itself would be a reference cycle holding ``dense`` until the collector ran, a
    megabyte per tile."""
    if isinstance(node, tuple):
        return _leaf_sums(node[0], dense) + _leaf_sums(node[1], dense)
    return dense[:, node]


_TREE_CHECKED = {}


def _tree_matches_numpy(n, dtype):
    """Whether :func:`_tree_sum` reproduces ``numpy.sum`` on this NumPy, for width ``n``."""
    import numpy as np
    key = (n, np.dtype(dtype).str)
    if key not in _TREE_CHECKED:
        rng = np.random.default_rng(n)
        dense = (rng.standard_normal((6, n))*np.exp(rng.uniform(-30., 30., (6, n)))).astype(dtype)
        dense[rng.random((6, n)) < .8] = 0
        dense[0] = 0
        rows, columns = np.nonzero(dense)
        got = _tree_sum(rows, columns, dense[rows, columns][None, :], 6, _pairwise_plan(n))
        _TREE_CHECKED[key] = bool(np.array_equal(got[0], np.sum(dense, axis=1)))
    return _TREE_CHECKED[key]


def _kept(p, lower, upper, valid, radius):
    """The intervals whose boxes lie within the support radius of ``p``'s box, as the dense
    evaluation keeps them."""
    import numpy as np
    gap = np.maximum(lower - np.max(p, axis=0), np.min(p, axis=0) - upper)
    gap = np.maximum(gap, np.zeros_like(gap))
    return np.nonzero(valid & (np.sum(gap**2, axis=1) <= radius**2))[0]


def _live_mass(p, a, e, l2, radius, threshold2, valid, padded, lattice_sum=False):
    """:func:`_interval_mass` on its live pairs only: ``(rows, columns, mass)``, and for the
    lattice sum each row's scale as well.

    Every expression is :func:`_interval_mass`'s, on the same operands, element by element;
    a branch it discards with ``where`` is evaluated only where it is kept, except that the
    series is also evaluated on the few live pairs that take the closed form, and then
    discarded. ``padded(rows, live)`` says whether the dense evaluation's row also held an
    interval that was kept but not live, whose 1 then entered the row's minimum."""
    import numpy as np
    norm = np.sqrt(l2)
    t = e / norm[:, None]
    width = a.shape[0]
    vx = (p[:, None, 0] - a[None, :, 0]) / radius
    vy = (p[:, None, 1] - a[None, :, 1]) / radius
    # -sum(v * t, axis=-1): NumPy adds the two products into its zero identity.
    s0 = vx * t[None, :, 0]
    s0 += vy * t[None, :, 1]
    s0 += 0.0
    np.negative(s0, out=s0)
    h2 = vx * t[None, :, 1]
    h2 -= vy * t[None, :, 0]
    del vx, vy
    np.square(h2, out=h2)
    half = np.maximum(1 - h2, 1e-30)
    np.sqrt(half, out=half)
    hi = s0 + norm / radius
    np.minimum(hi, half, out=hi)
    np.negative(half, out=half)
    lo = np.maximum(s0, half, out=s0)
    del half
    live = hi > lo  # length = max(hi - lo, 0) > 0
    live &= h2 < 1
    live &= valid[None, :]
    flat = np.flatnonzero(live)
    del live
    rows = flat // width
    columns = flat - rows * width
    lo, hi, h2 = lo.ravel().take(flat), hi.ravel().take(flat), h2.ravel().take(flat)
    length = np.maximum(hi - lo, 0)
    d2 = np.where(lo > 0, h2 + lo * lo, np.where(hi < 0, h2 + hi * hi, h2))
    # The row minimum over live pairs; min is exact in any order. A kept pair that is not
    # live contributed 1 to it.
    count = p.shape[0]
    minimum = np.full(count, np.inf, dtype=d2.dtype)
    if len(rows):
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        minimum[rows[starts]] = np.minimum.reduceat(d2, starts)
    number = np.bincount(rows, minlength=count)
    above = np.nonzero(minimum > 1.0)[0]
    if lattice_sum:
        # A row with no live pair keeps the unit scale: its far part is still its field.
        minimum[above] = 1.0
    elif len(above):
        minimum[above[padded(above, number[above])]] = 1.0
    on = minimum <= threshold2 / radius**2
    d = np.sqrt(np.where(on, 1.0, minimum))
    d3 = d**3
    pinned = on[rows]
    if pinned.any():
        mass = np.empty_like(lo)
        tolerance = np.sqrt(threshold2) / radius
        pole = np.where((lo[pinned] < -tolerance) & (hi[pinned] > tolerance), 1.0, 0.5)
        mass[pinned] = pole * (d2[pinned] <= threshold2 / radius**2).astype(p.dtype)
        free = ~pinned
        mass[free] = _free_mass(lo[free], hi[free], length[free], h2[free],
                                d[rows[free]], d3[rows[free]], lattice_sum)
    else:
        mass = _free_mass(lo, hi, length, h2, d[rows], d3[rows], lattice_sum)
    if lattice_sum:
        return rows, columns, mass, np.where(on, 0.0, d3)
    return rows, columns, mass


def _free_mass(lo, hi, length, h2, d, d3, lattice_sum=False):
    import numpy as np
    D = h2 + lo * hi
    small = (D > 0) & (h2 * length**2 < 0.01 * D**2)
    ds = np.where(small, D, 1.0)
    q = length / ds
    x2 = h2 * q**2
    f = np.full_like(x2, 9 / 19)
    scratch = np.empty_like(x2)
    # The lattice sum has no 1/r**2 moment in it; its series and closed form are left out.
    g = None if lattice_sum else np.full_like(x2, 1 / 17)
    for k in range(7, -1, -1):
        np.multiply(x2, f, out=scratch)
        np.subtract((k + 1) / (2 * k + 3), scratch, out=f)
        if g is not None:
            np.multiply(x2, g, out=scratch)
            np.subtract(1 / (2 * k + 1), scratch, out=g)
    w2 = None if lattice_sum else d3 * q * g
    w4 = d3 * length / (ds**2 + h2 * length**2) + (d * length / ds) ** 3 * f
    s = np.flatnonzero(~small)
    if len(s):
        lg, ll, hh, ld3, dl = lo[s], length[s], hi[s], d3[s], d[s]
        h = np.sqrt(h2[s])
        angle = np.arctan2(h * ll, h * h + lg * hh)
        denom0 = h * h + lg * lg
        denom1 = h * h + hh * hh
        if w2 is not None:
            w2[s] = ld3 * angle / h
        w4[s] = (dl / h) ** 3 * (angle + h * (hh / denom1 - lg / denom0)) / 2
    if lattice_sum:
        return np.maximum(w4 - d3 * _window_moment(lo, hi, length, h2), 0)
    return np.maximum(w4 - 2 * w2 + d3 * length, 0)


def _sparse_fields(pts, grid, A, E, L2, valid, contrast, nx, ny, radius, threshold2, chunk,
                   extra=None, far=None):
    """The NumPy fields of :func:`projector_fields`, bit for bit, from live pairs only.

    Samples are taken in square tiles, whose boxes keep fewer intervals than the dense
    evaluation's runs of ``chunk`` consecutive samples; ``chunk`` is still consulted for the
    one thing a run's kept set decides, the 1 a kept but dead interval puts in a row's
    minimum.

    ``extra`` is :func:`projector_fields`' facing sub-intervals. The dense evaluation appends
    all of them to every run's kept intervals, so they share each row's minimum, and sums
    their signed masses in a second reduction of their own width; so does this.

    ``far`` is the lattice sum's far part per sample (:func:`_far_fields`) and selects that
    measure; each row's sums take it at the row's scale, after the reductions, as the dense
    evaluation adds it."""
    import numpy as np
    plan = _pairwise_plan(len(A))
    lower, upper = np.minimum(A, A + E), np.maximum(A, A + E)
    flat = np.arange(pts.shape[0]).reshape(grid)
    out = np.empty((pts.shape[0], 3), dtype=pts.dtype)
    kept_in_run = {}

    def padded_for(sel):
        def padded(rows, live):
            runs = sel[rows] // chunk
            for run in set(runs.tolist()):
                if run not in kept_in_run:
                    kept_in_run[run] = len(_kept(pts[run * chunk:(run + 1) * chunk],
                                                 lower, upper, valid, radius))
            kept = np.asarray([kept_in_run[r] for r in runs.tolist()], dtype=np.int64)
            return kept + appended > live
        return padded

    appended = 0 if extra is None else extra[0].shape[0]
    if appended:
        sub_A, sub_E, sub_L2, sub_live, sub_weight, sub_nx, sub_ny = extra
        sub_plan = _pairwise_plan(appended)
        sub_nx2, sub_ny2 = sub_nx**2, sub_ny**2

    nx2, ny2 = nx**2, ny**2
    tile = _TILE if far is None else _LATTICE_TILE
    for i0 in range(0, grid[0], tile):
        for j0 in range(0, grid[1], tile):
            sel = flat[i0:i0 + tile, j0:j0 + tile].reshape(-1)
            p = pts[sel]
            index = _kept(p, lower, upper, valid, radius)
            a, e, l2, live = A[index], E[index], L2[index], valid[index]
            if appended:
                a = np.concatenate([a, sub_A], axis=0)
                e = np.concatenate([e, sub_E], axis=0)
                l2 = np.concatenate([l2, sub_L2], axis=0)
                live = np.concatenate([live, sub_live], axis=0)
            found = _live_mass(p, a, e, l2, radius, threshold2, live, padded_for(sel),
                               far is not None)
            rows, columns, mass = found[:3]
            if appended:
                parent = columns < len(index)
                sub_rows, sub_columns = rows[~parent], columns[~parent] - len(index)
                sub_mass = mass[~parent] * sub_weight[sub_columns]
                rows, columns, mass = rows[parent], columns[parent], mass[parent]
            columns = index[columns]
            mass = mass * contrast[columns]
            terms = np.empty((4, len(mass)), dtype=mass.dtype)
            terms[0] = mass
            np.multiply(mass, nx2[columns], out=terms[1])
            np.multiply(mass, nx[columns], out=terms[2])
            terms[2] *= ny[columns]
            np.multiply(mass, ny2[columns], out=terms[3])
            sums = _tree_sum(rows, columns, terms, len(sel), plan)
            if appended:
                terms = np.empty((4, len(sub_mass)), dtype=sub_mass.dtype)
                terms[0] = sub_mass
                np.multiply(sub_mass, sub_nx2[sub_columns], out=terms[1])
                np.multiply(sub_mass, sub_nx[sub_columns], out=terms[2])
                terms[2] *= sub_ny[sub_columns]
                np.multiply(sub_mass, sub_ny2[sub_columns], out=terms[3])
                sums = sums + _tree_sum(sub_rows, sub_columns, terms, len(sel), sub_plan)
            if far is not None:
                sums = sums + found[3][None, :] * far[sel].T
            total = sums[0]
            nonempty = total > 0
            total = np.where(nonempty, total, 1.0)
            out[sel] = np.stack([np.where(nonempty, sums[1] / total, 1.0),
                                 sums[2] / total, sums[3] / total], axis=-1)
    return out
