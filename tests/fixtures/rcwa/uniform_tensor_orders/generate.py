"""Independent 50-digit single-order reference for issues #22 and #23; no Wavebit imports.

A uniform tilted uniaxial layer (principal values ``(eo, eo, ee)`` rotated by ``0.6`` rad about
``y``, active and right-handed) on a substrate of permittivity 2.25, vacuum above, lit from the
top by an s-polarized plane wave at ``(theta, phi = 0.19)``, 730 nm. Berreman's 4x4 transfer
``psi(d) = expm(i k0 M d) psi(0)`` for ``psi = (Ex, Ey, Hx, Hy)``, with ``curl E = i k0 H``, in
the frame turned about ``z`` so that the plane of incidence is ``x'z``. Each half-space wave
takes the root with ``Re(kz) + Im(kz) > 0`` along its direction of travel (Maystre's cut, the
documented half-space convention). Stored are the specular reflected and transmitted electric
fields, Cartesian, over the incident one -- what ``amplitude_ratio_xyz`` reports -- so no s/p
normalisation enters.

Run manually with mpmath 1.3.0 (BSD-3-Clause, LICENSE in its distribution), a
reference-generation tool only, not a runtime or CI dependency. Inputs keep their binary64
values before promotion. The solver rounds the same inputs (rotation, angle) to binary64 before
it starts, so it cannot be closer to these values than the data's sensitivity allows; the
``condition`` of each case, also stored, is the largest relative change of the answer over
four random relative perturbations of every input of size 1e-30, divided by 1e-30.
"""
import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
WAVELENGTH = 730.
SUBSTRATE = 2.25
TILT = 0.6
PHI = 0.19
CASES = [
    ('22_200um_complex', (2.4, 2.4, 3.2 + 0.3j), 0.3 + 0.1j, 200000.),
    ('22_200um_real', (2.4, 2.4, 3.2 + 0.3j), 0.3, 200000.),
    ('23_match_complex', (2.25, 2.25, 3.2), 0.2 + 0.6j, 10000.),
    ('23_detuned_1e-6_complex', (2.25 * (1 + 1e-6), 2.25 * (1 + 1e-6), 3.2), 0.2 + 0.6j, 10000.),
    ('23_match_real', (2.25, 2.25, 3.2), 0.2, 10000.),
]


def c(z):
    z = complex(z)
    return mp.mpc(mp.mpf(z.real), mp.mpf(z.imag))


def maystre(x):
    q = mp.sqrt(x)
    return q if mp.re(q) + mp.im(q) > 0 else -q


def berreman(e, kx):
    """``M`` in ``dpsi/dz = i k0 M psi``, plane of incidence ``xz`` (Berreman 1972)."""
    ezz = e[2][2]
    M = mp.matrix(4, 4)
    M[0, 0] = -kx * e[2][0] / ezz
    M[0, 1] = -kx * e[2][1] / ezz
    M[0, 3] = 1 - kx ** 2 / ezz
    M[1, 2] = -1
    M[2, 0] = -(e[1][0] - e[1][2] * e[2][0] / ezz)
    M[2, 1] = kx ** 2 - e[1][1] + e[1][2] * e[2][1] / ezz
    M[2, 3] = e[1][2] * kx / ezz
    M[3, 0] = e[0][0] - e[0][2] * e[2][0] / ezz
    M[3, 1] = e[0][1] - e[0][2] * e[2][1] / ezz
    M[3, 3] = -e[0][2] * kx / ezz
    return M


def wave(n2, kx, kz, pol):
    """``(psi, E)`` of an s or p plane wave ``exp(i k0 (kx x + kz z))`` with ``H = k x E``."""
    if pol == 's':
        return [0, 1, -kz, 0], [0, 1, 0]
    n = mp.sqrt(n2)
    return [kz / n, 0, 0, n], [kz / n, 0, -kx / n]


def solve(principal, theta, depth, scale=lambda v: v):
    k0 = 2 * mp.pi / scale(mp.mpf(WAVELENGTH))
    t, phi = scale(c(theta)), scale(mp.mpf(PHI))
    kt = mp.sin(t)                                # vacuum above: k_par / k0 = sin(theta)
    cp, sp = mp.cos(phi), mp.sin(phi)
    a = scale(mp.mpf(TILT))
    Ry = mp.matrix([[mp.cos(a), 0, mp.sin(a)], [0, 1, 0], [-mp.sin(a), 0, mp.cos(a)]])
    E = Ry * mp.diag([scale(c(v)) for v in principal]) * Ry.T
    Rz = mp.matrix([[cp, sp, 0], [-sp, cp, 0], [0, 0, 1]])   # lab -> incidence frame
    Er = Rz * E * Rz.T
    e = [[Er[i, j] for j in range(3)] for i in range(3)]
    sub = scale(c(SUBSTRATE))
    P = mp.expm(1j * k0 * scale(mp.mpf(depth)) * berreman(e, kt))
    kzv, kzs = maystre(1 - kt ** 2), maystre(sub - kt ** 2)
    inc, _ = wave(1, kt, -kzv, 's')
    up = [wave(1, kt, kzv, p) for p in 'sp']
    down = [wave(sub, kt, -kzs, p) for p in 'sp']
    A, b = mp.matrix(4, 4), mp.matrix(4, 1)
    for j in range(2):
        v = P * mp.matrix(down[j][0])
        for i in range(4):
            A[i, j], A[i, 2 + j] = up[j][0][i], -v[i]
    for i in range(4):
        b[i] = -inc[i]
    x = mp.lu_solve(A, b)
    out = []
    for (w1, w2), (x1, x2) in ((up, (x[0], x[1])), (down, (x[2], x[3]))):
        field = Rz.T * mp.matrix([x1 * w1[1][i] + x2 * w2[1][i] for i in range(3)])
        out.extend(field[i] for i in range(3))
    return out, (kt * cp, kt * sp)


def condition(principal, theta, depth, base):
    import random
    rng = random.Random(0)
    delta = mp.mpf('1e-30')
    size = max(abs(v) for v in base)
    worst = mp.mpf(0)
    for _ in range(4):
        def scale(v):
            return v * (1 + delta * mp.mpc(rng.gauss(0, 1), rng.gauss(0, 1)) if isinstance(v, mp.mpc)
                        else 1 + delta * rng.gauss(0, 1))
        moved, _ = solve(principal, theta, depth, scale)
        worst = max(worst, max(abs(u - v) for u, v in zip(moved, base)) / size / delta)
    return float(worst)


def main():
    rows = []
    for name, principal, theta, depth in CASES:
        values, (kx, ky) = solve(principal, theta, depth)
        rows.append(dict(
            name=name, principal=[[complex(v).real, complex(v).imag] for v in principal],
            theta=[complex(theta).real, complex(theta).imag], thickness=depth,
            k_parallel=[[float(mp.re(kx)), float(mp.im(kx))], [float(mp.re(ky)), float(mp.im(ky))]],
            values=[[float(mp.re(v)), float(mp.im(v))] for v in values],
            condition=condition(principal, theta, depth, values)))
    record = dict(reference='Berreman 4x4 transfer, mpmath 1.3.0, 50 decimal digits',
                  wavelength=WAVELENGTH, substrate=SUBSTRATE, tilt_y=TILT, phi=PHI,
                  values='reflected (Ex, Ey, Ez), transmitted (Ex, Ey, Ez) over the incident field',
                  rows=rows)
    path = Path(__file__).with_name('values.json')
    path.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
