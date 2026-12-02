# Uniform tilted-uniaxial single-order reference

| Entry | Question |
| --- | --- |
| `generate.py` | What are the specular reflected and transmitted fields of issues #22 and #23's uniform tilted uniaxial layer, from a 50-digit Berreman transfer, and how sensitive is each answer to its inputs? |
| `values.json` | What are those fixed reference values, per case, with each case's inputs, `k_parallel` and relative condition number? |

The generator imports no Wavebit code. It uses mpmath 1.3.0 (BSD-3-Clause; official
installed distribution `LICENSE`), only for manual reference generation; CI reads JSON
with the standard library, and no new runtime or test dependency is required. Inputs keep
their binary64 values before promotion to 50 decimal digits.

Each case is a layer of principal permittivities `(eo, eo, ee)`, rotated by 0.6 rad about
`y` (active, right-handed), on a substrate of permittivity 2.25 with vacuum above, lit from
the top by an s-polarized plane wave at `phi = 0.19`, 730 nm. Values are the specular
reflected `(Ex, Ey, Ez)` and transmitted `(Ex, Ey, Ez)` over the incident field, the
quantity `amplitude_ratio_xyz` reports, so no s/p normalization enters the comparison.
Each half-space wave takes the root with `Re(kz) + Im(kz) > 0` along its direction of
travel (Maystre's cut, `wavebit._common.conventions.boundary_kz`).

`condition` is the largest relative change of the answer under four random relative
perturbations of every input of size 1e-30, divided by 1e-30. A solver that rounds its
inputs to binary64 first cannot be expected closer than about `condition * 1.1e-16`:
3.5e-14 and 6.3e-13 on #22 (200 um, `theta = 0.3+0.1j` and `0.3`), 9.0e-11 at #23's match
and 1.0e-10 at 1e-6 off it (`0.2+0.6j`), 3.1e-14 at #23's real angle.

Measured with the fix of 2026-12-02 (Linux x86-64, OpenBLAS, Python 3.13.18, NumPy 2.5.5),
relative to the largest reference component, at `orders=(0, 0)` / `(2, 2)`:

| case | ETM | SMM |
| --- | --- | --- |
| `22_200um_complex` | 2.5e-13 / 2.5e-13 | 2.5e-13 / 2.5e-13 |
| `22_200um_real` | 9.1e-13 / 9.1e-13 | 9.1e-13 / 9.1e-13 |
| `23_match_complex` | 3.6e-10 / 4.6e-10 | 1.4e-7 / 1.8e-7 |
| `23_detuned_1e-6_complex` | 4.3e-10 / 5.6e-10 | 4.5e-10 / 4.5e-10 |
| `23_match_real` | 7.8e-14 / 7.8e-14 | 7.8e-14 / 7.8e-14 |

Before it, `(2, 2)` read 4.5e-13, 9.2e-12, 1.5e-9 (ETM) and 1.9e-3 (SMM), 1.9e-9 and
7.3e-13 on the same rows. SMM at #23's exact match is 1.4e-7 off at `(0, 0)` too: there
the round-trip cap swaps the ordinary wave's pair and pivots on its zero reflection, a
limit within one order (`docs/theory/rcwa/connecting-algorithms.md` section 10, "What is
left").

Generate deliberately with `python tests/fixtures/rcwa/uniform_tensor_orders/generate.py`.
These are new analytical references, not replacements for existing goldens. Do not
regenerate acceptance values to accommodate a failing implementation.
