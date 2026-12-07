# Connecting algorithms — ETM, SMM, and why a plain transfer is not on the list

> **Historical API:** snippets and descriptions using `wavebit.compat` on this page require a historical checkout.
> The namespace is absent from current installations; the pre-retirement baseline is
> [revision `3c8a50f8`](https://github.com/fieldalgo/wavebit/tree/3c8a50f8a6506240169538957e99648a4b18ca3a).
> Reproduce recorded experiments with their own cited commit and environment; their measurements have not been rerun.


Written: 2026-08-11. Measured on an Apple M4, NumPy 2.5.1 against Accelerate, float64, single
thread as configured. Times are per solve, averaged over 3–8 runs after two warm-up calls; the
warm-up matters, and leaving it out reported SMM as **twice as fast** as ETM on the smallest case
before the first-call overhead had been paid.

Targets:
- `src/wavebit/rcwa/_engine/engine.py` — `_SOLVES`, where `layer_algorithm` becomes a function
- `src/wavebit/rcwa/_engine/solve_2d.py`, `solve_1d.py` — the ETM recursion (`big_A_i`, `big_T`)
- `src/wavebit/rcwa/_engine/scattering.py` — the SMM cascade
- `src/wavebit/rcwa/_engine/solve_2d_first_order.py` — all three, on the first-order path
- `src/wavebit/_common/conventions.py` — `etm_mode_q` / `layer_root`, the one place the two algorithms
  label a layer's modes differently (§10), and `layer_label_rule` / `power_down_labels`, how a
  double-negative layer is labelled (§11)
- `src/wavebit/rcwa/_engine/maxvol_labels.py` — ETM's labels at a complex in-plane wavevector,
  chosen from the state below the layer (§10)
- `src/wavebit/rcwa/_engine/half_space_merge.py` — a layer of a half-space's own medium, merged
  into it (§10)

**The keyword is `layer_algorithm`** (it was `connecting_algo` until 2026-08-20; the values
`'ETM'` / `'SMM'` / `'TMM'` did not move). "Connecting algorithm" stays the name of the *idea*
throughout this document, because that is what the literature calls it; the keyword says what
it selects — how the per-layer solutions are chained into a stack — without an abbreviation.
Since 2026-10-13 the public `wavebit.rcwa` module spells the choice
`rcwa.Numerics(algorithm='smm' | 'etm')` and defaults to `'smm'`; `layer_algorithm`, with its
`'ETM'` default, is the keyword of the earlier interface, `wavebit.compat.legacy`, which the
snippets below use (`wavebit` there means `from wavebit.compat import legacy as wavebit`).

**This document is about the connecting algorithm, not about anisotropy.** The choice is the same
question for an isotropic grating as for a magneto-optic film — it changes no physics, only how
per-layer modes are chained. Anisotropy appears here for one reason: the first-order path
is the only one carrying **all three** algorithms, so it is the only place they can be measured
side by side. The shipped second-order solver does not offer a plain transfer at all. Treat the
first-order path below as the test bed, not the subject; what that path *is* and what it can do is
[`first-order-formulation.md`](first-order-formulation.md).

**What each section was run on**, because the numbers below do not all have the same scope and
the difference matters more than any of them:

| § | solve path | structure | patterned? | varies | held |
|---|---|---|---|---|---|
| 3 | second-order | square pillar array, `n = 2.6` in air | **yes** | truncation_order 3–7, 1–12 layers | 17°/31°, 200 nm |
| 4 | first-order | uniform slab, `n = 1.5 + 0.1j` | no | thickness 1 µm – 10 mm | 35°, one order |
| 5 | first-order | uniform slab, `n = 1.5` | no | truncation_order 0–4 | 35°/40°, 220 nm |
| 5 | second-order | pillar array **and** uniform slabs | **both** | truncation_order 1–5 | 35°/40°, 220 nm |
| 6 | first-order | Voigt + rotated-uniaxial stack | no | 2–160 layers | 35°, one order |

The first-order rows are unpatterned throughout, and not by choice: **a patterned anisotropic layer
has no factorization yet**, so the first-order path cannot be handed one. Where a conclusion drawn
from a uniform case has to carry over to a grating — §5 — it is checked on the second-order path,
which does have gratings, rather than assumed.

---

## TL;DR

| | second-order (shipped) | first-order | stability | cost |
|---|---|---|---|---|
| **`'ETM'`** | default | default | unbounded | 1.00x |
| `'SMM'` | yes | yes | unbounded | 1.25–1.57x |
| `'TMM'` | **not offered** | diagnostic only | refuses past modal exponent 9 | 0.94x |

1. ETM and SMM are **the same answer**, to 8e-16 on a real grating. Choosing between them is a
   cost and structure decision, never an accuracy one -- at a real in-plane wavevector. At a
   complex one that took ETM labelling its layers' modes by the half-space's rule (§10); before
   2026-10-02 it lost up to 12 digits there. Since 2026-10-15 ETM chooses those labels from the
   state below each layer (an etched grating on its own slab had left it O(1) off where SMM was
   right), and a layer of a half-space's own medium is merged into that half-space, which is the
   exact answer where both algorithms had returned one side of a knife edge or raised (§10). A
   knife edge no merge reaches is still open (§10, "What is left"). A double-negative layer is
   labelled by where its modes' power goes (§11); before 2026-10-04 ETM raised `LinAlgError` on a
   quarter of the stacks that rest one on its own medium. The one stack ETM cannot write is Pendry's perfect-lens pair, which
   it names (§11). Where a layer sets negative permittivity beside positive, SMM lost up to
   4.5e-10 to rounding at its gap until 2026-10-09, when the gap's waves changed (§11).
2. ETM is cheaper everywhere measured, so it is the earlier interface's default on both paths
   (the public `rcwa.Numerics` defaults to `'smm'`, above).
3. A plain transfer matrix is not a third option you would ever pick. It cannot run a grating at
   all — not because layers are thick, but because **diffraction orders are evanescent**, and it
   is already refusing at 25 orders on a 220 nm layer.

## 1. What is being chosen

Every RCWA solve has two halves. First each layer's eigenmodes, which all three algorithms share
— they are the same `eig` on the same operator. Then those per-layer modes are **joined** into a
stack response, and that is the connecting algorithm. It changes no physics, only the arithmetic
by which the layers are chained.

The reason it is a choice at all is that the obvious chaining does not work.

A note on the names, since the literature is looser than this codebase can afford to be: the
enhanced transmittance recursion is a transfer-matrix method too, so calling it `'ETM'` and
reserving `'TMM'` for the plain, unstabilised transfer is a distinction made here on purpose. The
public second-order and first-order paths offer `'ETM'` and `'SMM'`, including field reconstruction.
`'TMM'` exists only in the internal first-order diagnostic helper; neither public path accepts it.

## 2. Why the obvious one fails

Inside a layer some modes decay along `+z` and others along `-z`. Write the layer as a transfer
matrix — field at the bottom from field at the top — and both live in one matrix:

```
        ┌ exp(-x)      ·    ┐          x = k0 * |Im(lam)| * d,  the modal exponent
        │    ·      exp(+x) │          per layer and per Fourier order
        └───────────────────┘
```

Inverting that loses relative precision like `eps * exp(2x)`. Measured against the exact Airy
slab, with a bound deliberately placed where accuracy fails rather than where the arithmetic
overflows:

| modal exponent | predicted `eps·exp(2x)` | plain transfer, measured |
|---|---|---|
| 5.7 | 2e-11 | 7.5e-13 |
| 9.1 | 1.8e-8 | 1.2e-8 |
| 15.9 | 1.5e-2 | 8.5e-4 |
| 34.0 | — | 5.1e+25 |

The prediction and the measurement agree, which is what makes the bound derivable rather than
tuned. `src/wavebit/rcwa/_engine/solve_2d_first_order.py::_MAX_EXPONENT` is set from it.

**ETM removes the growing term instead of cancelling it.** Sweeping upward with the state below a
layer written as `psi = G t`, decomposing in that layer's modes gives `a_f = X_f⁻¹ P t` — and
`X_f⁻¹` is precisely the growing factor. Absorbing it into the unknown leaves

```
    G_above = Psi_f + Psi_b · X_b · (Q P⁻¹) · X_f
```

in which `X_f` and `X_b` appear only as the bounded, decaying factors they are. **SMM gets there
differently**: writing outgoing waves in terms of incoming ones means every exponential is a
decay by construction, and layers compose by the Redheffer star product.

Both rest on the same physical fact — a mode carrying energy towards `+z` cannot gain amplitude
on the way, so `Im(lam_f) >= 0` — which is why neither is stable in a **gain** medium. There the
growth is the physics rather than an artefact, and nothing guards it. A complex in-plane
wavevector breaks the same fact without any gain, and §10 is what that costs ETM.

## 3. They agree

A square pillar array, `top = 1.0`, `bot = 2.1025` (vacuum over an `n = 1.45` substrate), 17°
at azimuth 31°, four 200 nm layers unless noted:

| truncation_order | orders | layers | \|ETM − SMM\| | R + T | ETM | SMM | SMM/ETM |
|---|---|---|---|---|---|---|---|
| 3 | 49 | 4 | 7.8e-15 | 1.000000000 | 50 ms | 69 ms | 1.37 |
| 5 | 121 | 4 | 3.8e-15 | 1.000000000 | 232 ms | 364 ms | 1.57 |
| 7 | 225 | 4 | 7.2e-15 | 1.000000000 | 1265 ms | 1974 ms | 1.56 |
| 5 | 121 | 1 | 1.3e-15 | 1.000000000 | 97 ms | 121 ms | 1.25 |
| 5 | 121 | 12 | 7.8e-16 | 1.000000000 | 818 ms | 1161 ms | 1.42 |

`scattering.py` records this ratio as ~1.1–1.4x. Re-measured here it is 1.25–1.57x — the same
picture, a little dearer, on different hardware and a different structure. Nothing in the choice
turns on the difference.

On the first-order path, over five tensors × three incidences × both polarisations: **ETM vs SMM
3.3e-15, ETM vs plain transfer 1.8e-15** wherever the plain transfer is willing to answer at all.

At a patterned exceptional point, first-order ETM and SMM previously disagreed by up to 2.45;
the regular-pair construction brings their agreement to about 1e-13 in the 2026-10-12 design
measurements. See [`rayleigh-points.md` §9](rayleigh-points.md#9-the-first-order-path-at-a-patterned-exceptional-point)
for the mechanism and the coincident-cluster and trace limits.

## 4. Thickness

First-order, `n = 1.5 + 0.1j` at 35°, against the exact Airy slab. The third column is the
**answer** — the transmittance the closed form gives — and the last three are each algorithm's
**relative error** against it:

| d (nm) | exponent | *T* (exact) | ETM err | SMM err | plain err |
|---|---|---|---|---|---|
| 1 000 | 1.1 | 0.0900 | 1.4e-15 | 3.1e-15 | 2.9e-15 |
| 5 000 | 5.7 | 1.1e-05 | 1.1e-14 | 1.3e-14 | 7.5e-13 |
| 10 000 | 11.3 | 1.3e-10 | 2.3e-14 | 2.5e-14 | refuses |
| 30 000 | 34.0 | 2.6e-30 | 8.4e-14 | 8.5e-14 | refuses |
| 100 000 | 113.3 | 3.5e-99 | 2.5e-13 | 2.6e-13 | refuses |
| 10 000 000 | 11 328 | 0 | exact 0 | exact 0 | refuses |

The medium absorbs, so *T* collapses with thickness: at 1 µm the exponent is 1.1, the single pass
keeps `exp(-2x) = 0.10` of the power, and after the interfaces 9% emerges (the other 83% is
absorbed, 8% reflected). By 30 µm the answer is 1e-30 and by 100 µm it is 1e-99 — numbers no
transfer matrix can reach by cancellation, and the reason the two stable algorithms are still
tracking a closed form there at 1e-13.

Past an exponent of about 700 the transmission underflows to zero, which is the right answer
rather than a failure — and the reflectance there is the closed-form single-interface Fresnel
value, reproduced to 4e-16.

## 5. Fourier orders, which is the real argument

Diffraction orders above the light line are evanescent, and their modal exponent grows with the
order index **whatever the layer thickness**. On a 220 nm slab of `n = 1.5`:

| truncation_order | orders | max exponent | ETM | SMM | plain | ETM | SMM |
|---|---|---|---|---|---|---|---|
| (0,0) | 1 | 0.0 | — | 2e-16 | 4e-16 | 0.2 ms | 0.2 ms |
| (1,1) | 9 | 7.0 | 4e-15 | 4e-15 | 4e-15 | 0.8 ms | 1.0 ms |
| (2,2) | 25 | 13.9 | 6e-15 | 6e-15 | **refuses** | 12 ms | 13 ms |
| (3,3) | 49 | 20.6 | 2e-14 | 2e-14 | **refuses** | 35 ms | 38 ms |
| (4,4) | 81 | 27.2 | 2e-14 | 2e-14 | **refuses** | 118 ms | 128 ms |

(Deviation columns are against the single-order answer, which a uniform layer must reproduce
exactly since it cannot diffract.)

**That table is a uniform slab, because the first-order path cannot express a patterned anisotropic
layer at all** — so read on its own it extrapolates from an unpatterned case to a real grating. The
second-order path does have gratings, and its modes go as `exp(-k0 q d)`, so the same exponent is
directly readable there. Measured on a square pillar array (`n = 2.6` in air, 220 nm) beside uniform
slabs of each index:

| truncation_order | orders | uniform n=1.5 | uniform n=2.6 | pillar array |
|---|---|---|---|---|
| 1 | 9 | 7.0 | 5.0 | 7.3 |
| 2 | 25 | 13.9 | 13.0 | **14.1** |
| 3 | 49 | 20.6 | 20.0 | **20.7** |
| 5 | 121 | 33.7 | 33.4 | **33.8** |

Patterning barely moves it, and neither does nearly doubling the index. The order index dominates:
a high order's decay rate is set by its `kx`, which the period and wavelength fix and the material
does not. So the uniform measurement does carry over — that is now measured rather than assumed.

`truncation_order = (2, 2)` is a *small* calculation. So the plain transfer is not "weak on thick stacks" — it
cannot run a real problem, and that is the historical reason RCWA needed the enhanced form
(Moharam et al. 1995) rather than a preference between two equivalent recursions.

## 6. Cost with stack depth

First-order, alternating Voigt and rotated-uniaxial layers, single order:

| layers | ETM | SMM | plain | SMM/ETM | plain/ETM |
|---|---|---|---|---|---|
| 2 | 0.22 ms | 0.28 ms | 0.20 ms | 1.27 | 0.92 |
| 10 | 0.78 ms | 1.04 ms | 0.73 ms | 1.33 | 0.93 |
| 40 | 2.74 ms | 3.75 ms | 2.60 ms | 1.37 | 0.95 |
| 160 | 10.95 ms | 14.46 ms | 10.26 ms | 1.32 | 0.94 |

All three are linear in depth — the per-layer `eig` dominates — and the ratios are flat, so the
choice does not change with stack size.

## 7. So when would you pick SMM

Not for accuracy, and not for stability. Two structural reasons:

- **A layer's scattering matrix depends only on that layer** and the shared reference, and the
  star product is associative. Layer responses can be built once and then cascaded, cached or
  reordered without touching their neighbours. ETM's recursion carries a state that already
  contains everything below the current layer, so it has no such piece to reuse.
- **It is the formulation most published results are stated in**, which makes it the natural
  thing to compare against a paper.

And one practical one: two independent joinings agreeing is a real check on both. Every first-order
stability test in `tests/rcwa/test_solve_2d_first_order.py` runs against ETM *and* SMM for that reason —
parametrising it is what caught SMM's block sizing being unexercised at more than one order once
ETM became the default.

## 8. The scattering matrix the cascade keeps

An SMM solve builds the stack's whole `S` — both sides, every order — in order to answer at all
(`R` and `T` are two of its blocks applied to the incident vector) and used to throw it away.
`solver.scattering` is what survives now, on the earlier interface below. (Since 2026-10-13 the
public module returns it as `result.scattering` when `rcwa.Outputs(scattering=True)` is asked of
an `algorithm='smm'` run, and refuses that request under `'etm'`.)

```python
solver = wavebit.rcwa(layer_algorithm='SMM', answers='amplitude', ...)
solver.solve()
S = solver.scattering               # a ScatteringMatrix, or None
S.S11, S.S12, S.S21, S.S22          # half-space to half-space, incidence-relative
S.blocks                            # the four together
S.entry_port, S.exit_port           # the basis each end is expressed in
```

Three things bound it, and each is a decision rather than an implementation detail:

- **It rides `answers='amplitude'`, not a rung of its own.** An `S` *is* amplitude information,
  and the rung below said only power was wanted. It costs no arithmetic and four matrices of
  memory whatever the stack's depth — the cascade already built it.
- **Absent after an ETM solve, and it says so.** Reading `solver.scattering` when there is none
  raises, naming which of three reasons applies: the algorithm forms none, the rung keeps power
  only, or no solve has run. Two of those are declarations, where "solve again" is false advice,
  and one is a state, where it is the whole advice — the same split
  `_require_field_declaration` already makes for `reconstruct_field`. A bare `None` said all
  three at once and then surfaced as `'NoneType' object has no attribute 'S11'`. The ETM case is
  not a knob going unread: it is the shape of the algorithm the caller chose, and it is the
  *only* thing `'SMM'` buys. Everything else the two algorithms produce — amplitudes, per-layer
  state, the reconstructed field — is identical, and the ETM is cheaper at all of it.
- **It goes on the solver, not into `Result`.** `Result` is a registered pytree with fixed
  children, so carrying matrices there would change its structure and drag them across every
  `jit` and `grad` boundary.

**Its ports are the two half-spaces, not the cascade's gap.** The internal gap basis (its waves
chosen per order, §11) is a gauge, and it cancels between the entry and exit interface factors.
Re-run a solve with the gap's waves scaled by 2.7 and these blocks move 3.6e-15 to 7.0e-15 while
a gap-embedded per-layer block moves 0.44 to 0.80 against its own magnitude. That is why
these numbers are directly readable and the per-layer ones are deliberately not exposed: they
would need `_ab_matrices`, the gap → half-space conversion, shipped beside them to mean
anything. The note beside `_ANSWERS_LADDER` in `src/wavebit/rcwa/_engine/enums.py` carries that measurement.

**Orientation is the hazard, not the numbers.** These are orientation-blind matrices, so
handing them over without a stated frame is the same shape of defect as a backside field cell
in a mirrored frame (`conventions.md`): every number plausible, every number mirrored. They are
therefore *incidence-relative* — `S11` reflects back into the incidence medium whichever side
is lit — matching what the field cell and the `R`/`T` reads already do.

The tests pin the contract rather than the values: `S11` and `S21` times the incident column
*are* the reported `r_s` and `t_s` on either side -- and on the p block `-r_p` and
`t_p * (n/mu)_exit / (n/mu)_lit`, because its port variable is the p wave's magnetic field
(`docs/reference/common/conventions.md` states it once for every path; the pure 1D matrix is the s-s or p-p
block of the conical one since 2026-09-27); `S22` and `S12` answer the *other* side's
solve, which is the point of keeping the whole matrix and the half of it the lit side never
reads; and the backside matrix matches the scene a caller would build by hand — flipped stack,
swapped half-spaces, lit from the top. The last two run at normal incidence on purpose:
`theta` is incidence-relative, so at an angle the two sides do not share `kx` and their
cascades are built on different order grids. `theta = 0` is where one matrix really does hold
both answers.

## 9. Cascading stacks

An `S` is what lets a stack be used as a *component*. `ScatteringMatrix.cascade` joins two of
them into the matrix their joined stack would have:

```python
# layers run bottom to top, so the upper piece -- the one the light reaches first -- is the tail
first  = solve(layers[2:], top=1.0,  bot=joint, theta=theta).scattering
second = solve(layers[:2], top=joint, bot=1.5,  theta=theta_in_joint).scattering
whole  = first.cascade(second)

whole.S11 @ delta                          # the ordinary answer again: r_s (-r_p on a p port)
first.cascade(second).cascade(third)       # chains, for a stack cut into more pieces
```

The two halves are solved as **independent problems** that know nothing of each other, and the
composite reproduces the stack solved whole to 1e-15 in all four blocks. The Redheffer star
product's `inv(I - second.S11 @ first.S22)` is the infinite bounce at the cut — which is why it
needs `first.S22`, the response to light arriving at the first piece's far face *from outside*,
a thing no single one-sided solve contains.

**The plane where they meet is a basis, not a layer.** A half-space has no thickness and nothing
propagates in it, so nominating one at the cut changes nothing: air, `eps = 2.25`, `eps = 12` all
give the same composite to 1e-15, and inserting a real zero-thickness air layer into the whole
stack moves it by 3.7e-16.

**It is incidence-relative, like every other orientation here.** The argument is the piece the
light reaches *next*, not the piece geometrically below. Lit from the top those are the same
thing; lit from the bottom they are opposite, and the next piece sits geometrically above.
Getting it backwards is refused rather than answered.

### Why it is worth the trouble

Two cases, and neither is exotic:

- **A thick substrate.** A grating on a 0.5–1 mm wafer cannot go in the stack — the phase across
  the wafer is meaningless at that length and coherence is lost anyway. The standard treatment
  is the grating's `S`, the back surface's Fresnel, and an *incoherent* sum of intensities over
  the bounces. That needs the grating's response from below, i.e. `S22` and `S12`. Simulating a
  sample somebody actually measured usually lands here.
- **Reuse across a sweep.** Twenty-five points moving only the last of six layers, 41 orders:
  0.243 s re-solving the whole stack each point against 0.063 s solving the fixed part once and
  cascading — **3.85x**, agreeing to 3e-15. This is the "built once and then cascaded, cached or
  reordered" of section 7, finally reachable.

### The trap, and why `cascade` refuses

Both pieces must sit on the **same order grid**. This API derives `kx` from
`n_inc * sin(theta)`, so a joint medium of a different index shifts the whole grid — the same
`theta` then means a different `k_par`. Joining across that mismatch is silently wrong:

| | reflected power | transmitted power |
| --- | --- | --- |
| `theta` converted | 0.696952 | 0.508050 |
| same `theta` (the mistake) | 0.764553 | 0.460943 |
| the stack solved whole | 0.696952 | 0.508050 |

Ten percent out, with no NaN, no negative power, and nothing to notice. It is the same
"`theta` is measured in the incidence medium" trap as backside illumination, in a new place.
So `ScatteringMatrix` carries its `Port` at each end — the retained in-plane wavevectors
`kx_over_k0`/`ky_over_k0`, the half-space (`refractive_index`, `mu`) and the polarization
channel — and `cascade` refuses a mismatch by name, with the
conversion in the message:

```
sin(theta_next) = sin(theta_this) * n_this / n_joint
```

The channel is the mismatch no order grid can show. `Port.channel` is `'te'` or `'tm'` on the
pure 1D path, whose ports count one polarization, and `'sp'` on the coupled ones (conical, 2D and
first-order alike, which is why a second-order piece and a first-order piece join). A TE and a TM
matrix of the same cut share every other field — the same orders, the same media, the same size — so
until 2026-09-27 `cascade` joined them, and the result was the stack's matrix for neither: off by
0.28 to 2.3 of each block's largest entry against either polarization's whole-stack matrix, measured
on the cut `tests/rcwa/test_scattering_core.py` takes apart. A pure piece against a coupled one was
refused already, but by its `ky` (`None` on the pure path), with advice to convert `theta` that
cannot help; the channel is now asked first. To join across polarizations, solve every piece on
the coupled path — `polarization` or `psi` at `phi = 0` on a 1D grating, instead of `tetm`.

Multiplying two matrices by hand with `redheffer_star` skips that check. It is internal for
that reason: it operates on gap-basis per-layer blocks, which carry no ports at all.

## 10. ETM's labels at a complex in-plane wavevector

Written 2026-10-02. NumPy, float64 unless noted.

ETM and SMM consume the same modes, but not the same **labels**. A layer mode comes as a `±q`
pair, and which root is called "down" (`+`) is a choice. In exact arithmetic it is free, and SMM
keeps it free in practice: flipping a random half of the roots in the scene below moved SMM's
`r0` by at most 1.3e-10. ETM is not free to choose.

**Why.** The recursion writes everything below an interface in terms of the layer's `+`
amplitudes, through `a = (W^-1 F + V^-1 G)/2`, and inverts it (`big_A_i`). So `a` is the inverse of
a *transmission*, from the layer's `+` modes into the medium below, and it is well conditioned only
when those modes are the waves that medium receives: the root `boundary_kz` gives the same plane
wave. A `+` mode that travels *up* turns that entry of `a` into a reflection, and an interface
that does not reflect the mode makes `a` singular. SMM never meets this, because it joins every
layer through its gap, whose waves no layer mode reproduces (§11).

**When the labels part.** `mode_q` takes the decaying root, `Re(q) >= 0`. At every real `k_par` in
a passive layer that is the half-space's root too, bit for bit (4e5 random media). A complex
`k_par` (a complex `theta`) or a gain layer puts `q**2` above the real axis, and there a
propagating mode's decaying root travels up.

**The case that showed it.** A 1D grating of permittivities `[1, 25, 1, 25, 25, 25]`, period
2000 nm, 100 nm thick, vacuum above, `eps = 25` below, `truncation_order = 30`, 900 nm, conical at
`phi = 0.3`, `theta = 0.5 + 0.3j`. Its wide `eps = 25` block rests on the `eps = 25` substrate, so
the modes confined to it cross into the substrate with nothing to reflect them:

| | real `theta = 0.5` | `theta = 0.5 + 0.3j`, decaying labels | `0.5 + 0.3j`, ETM labels |
|---|---|---|---|
| cond(`a`) at the substrate | 1.2e+02 | **2.6e+15** | 1.4e+02 |
| `r0` moved by a 1e-14 nudge of `theta`, ETM | 1e-15 | **2.1e-04** | 8.1e-16 |
| same, SMM | 1e-15 | 2.0e-15 | 2.0e-15 |

The smallest singular value of `a` was 5.1e-15, carried by modes such as `q = 0.002348+4.978114j`:
a real part of 0.0023 is enough for the decaying rule to pick the upward root. A nudge of 1e-10
or 1e-6 moved ETM by as much (7.0e-05, 6.6e-05), so this was a floor, not conditioning. It needs
both a mislabelled mode and an interface it crosses unreflected. A 1 nm `eps = 1` film between
grating and substrate makes the interface reflect, and the floor went (1.9e-15, decaying labels
kept). It needs high contrast too: the same grating with permittivities 1 and 2.25 moved by
4.2e-15. A thin uniform layer does not show it, because its orders do not mix, so a near-zero
diagonal entry of `a` only rescales its own column; a uniform layer cut in two, or a thick one
resting on the half-space of its own material, does (the end of this section).

**The rule.** `etm_mode_q` takes the half-space's root, `Re(q) > Im(q)` (Maystre's cut in `q`'s
variables, `q = -i*kz`). The exception is a root that grows across the layer by more than
`G = eps**-0.25` (8192 at double precision); there it keeps the decaying root. A growing root
costs the recursion about `eps*G**2`, because the reflection state carries the round trip. The
decaying root costs `eps/(r*G**2)`, with `r` the mode's reflection, which is at worst `1/G**2`.
The two cross at `eps**-0.25`, where either loses at most `sqrt(eps)`, about 1.5e-8. Measured on
two thick layers, as `|ETM - SMM|` against the cap:

| cap | 2 | e | 4 | 1e2 | **8192** | 1e6 | 1e8 | none |
|---|---|---|---|---|---|---|---|---|
| 50 um, `theta = 0.5+0.3j` | 6.8e-05 | 6.1e-14 | 2.0e-14 | 2.2e-14 | **2.2e-14** | 2.2e-14 | 2.2e-14 | 2.7 |
| 200 um, `theta = 1.2+0.5j` | 2.6e-06 | 2.6e-06 | 2.6e-06 | 2.6e-06 | **1.9e-12** | 2.7e-12 | 4.9e-11 | 1.6 |

Uncapped, near-cutoff modes grew by up to `e**167` across the 50 um layer. SMM's cascade keeps
`mode_q`'s labels: it needs none of this, and handed the uncapped labels it broke as well. Nor
does the field state SMM recovers for reconstruction, though it took a wrong turn to see that --
see the end of this section.

These and the 50 um row below were measured on SMM's gap of the time. On the gap of 2026-10-09
(§11) the cap-8192 column reads 2.1e-13 at 50 um and 6.3e-13 at 200 um, below either
algorithm's own floor there (the nonlinear part of the response to a 1e-14 nudge of `theta`):
1.1e-12 to 1.2e-12 at 50 um, under either gap, and 5.2e-12 to 7.7e-12 at 200 um. The 2.2e-14
was two rounding errors agreeing, not a bound.

**What it changed.** `|ETM - SMM|` in `r0`, with the decaying labels and with `etm_mode_q`:

| scene (100 nm unless noted) | before | after |
|---|---|---|
| 1D TE, `theta = 0.5+0.3j` | 2.5e-06 | 1.2e-16 |
| 1D TM, `theta = 0.5+0.3j` | 3.8e-10 | 1.1e-15 |
| conical, `theta = 0.5+0.3j` | 5.1e-05 | 3.1e-16 |
| conical, `theta = 0.5+0.03j` | 9.1e-06 | 2.0e-15 |
| conical, `theta = 1.2+0.5j` | 5.5e-06 | 8.5e-16 |
| conical, `theta = 0.5+0.3j`, 50 um | 6.8e-05 | 2.2e-14 |
| 2D, 6x6 cell, `truncation_order = (6, 6)` | 5.1e-06 | 1.1e-14 |
| evanescent, `Re(theta) = pi/2 - 7.5e-8` | 1.0e-05 | 3.8e-15 |
| evanescent, `Re(theta) = pi/2 - 1e-4` | 3.6e-05 | 7.8e-15 |
| evanescent, `Re(theta) = pi/2 - 1e-2` | 9.8e-06 | 8.2e-15 |

The evanescent rows are `theta = Re + i*arccosh(sqrt(1.6**2 + 1.2**2 + 1e-4))` at
`phi = arctan(1.2/1.6001)`. The first offset is what the engine's float32 clamp produces, and the
same point at complex64 went from 5.1e-02 to 1.9e-06 off double precision (largest over all
orders; SMM 3.4e-06), with no branch cutoff to override: the new label reads the sign of `Re(q) - Im(q)`,
which round-off on `Re(q)` cannot flip. Every real-angle solve is unchanged to the bit (24 checked,
TE, TM, conical and real-`kx` evanescent incidence), since the two rules then pick the same root and
nothing grows. `tests/rcwa/test_etm_layer_labels.py` pins the table, each case with a control that puts
the old rule back and must break it.

**What it needs from the half-space rule.** A layer can follow the half-space's root only if that
root does not grow in an evanescent order, or the layer's exponentials would. Maystre's cut keeps
every evanescent root decaying. The continuation rule it replaced on 2026-10-02 did not
(`docs/theory/rcwa/branch-cuts.md`), and under it the labels above left ETM 5.8e-06 off SMM at 100 nm. At
1 um neither algorithm was stable: SMM gave `r0 = 4.1191+3.5004j` and moved 3.2e-02 under the
nudge, where Maystre's cut gives `-0.6412-0.2681j` and 5.0e-15.

**SMM's field state is read off the gap.** Added 2026-10-09, rewritten 2026-10-10. Until 2026-10-10
the state SMM hands to field reconstruction (`scattering.py::_field_state`) was the ETM's: one
vector per layer, its `+` amplitudes at the top, carried down through the inverse of `M`, the map
from the gap below the layer onto them. Inverting `M` presumes those modes are the waves the
region below receives -- the presumption `a` makes, and the gap does not protect it here, because
`M` maps out of the gap into the layer rather than across it. On the cascade's decaying labels a
vacuum layer between vacuum half-spaces at `theta = 0.5+0.3j` had every `+` amplitude zero and
its whole field in the `-` amplitudes, which that state has no slot for: `A_i` came out at 1e15,
`T1` at zero, and the s-polarized field had `|E_z|/|E| = 6e-2` where it is zero, while `R` and
`T` were exact. Second-order ETM, and the first-order path under either algorithm, were right.

The first repair (429f4ac, 2026-10-09) rebuilt every layer where the two label rules may part on
the ETM's labels, for the state only. It treated the labels as the cause, and they were not:

- it ran a second `eig` on an identical operator, since labels are chosen only after `eig`: an
  SMM field solve on a two-layer 2D raster at `truncation_order = (6, 6)` cost 2.5x the ETM's at a
  complex angle against 1.6x at a real one;
- it kept the inverse of `M`, so `M`'s two O(1) terms still cancelled to about `1/G**2` where a
  root grows by `G` across a layer (4.1e-8 on a 4.8 um grating, 7.3e-11 against a closed form
  under a layer that grows by `e**8.66`), and were a rounding residue where a root past the cap
  meets an interface that reflects nothing (0.75 off, and 0.92 under a 1e-14 nudge of `theta`,
  on 4869 nm of `eps = 2.25` inside itself; on 9a92bf0's gap, `M` rounded to exactly zero for
  10 um of vacuum on vacuum and the field solve raised);
- it rebuilt at real angles too, wherever a truncated metal operator's spurious root or an
  active double negative parts the rules, and made fields that had been right to 1e-12 worse by
  up to four orders.

The state is now each layer's own amplitudes, read off `g`, the gap's down-going amplitude at
each split plane, whose up-going partner is `gamma g` with `gamma` the reflection of everything
below. `g` walks down by `F = (I - s22 gamma_below)^-1 s21`, read off the layer's own scattering
matrix, and a layer's amplitudes at a face follow from the gap there by the gap -> layer relation:
`(A + B gamma) g / 2` down, `(B + A gamma) g / 2` up. The `+` amplitude is the top face's down
one and the `-` amplitude the bottom face's up one. Nothing inverts a map into a layer -- the one
inverse is `I - s22 gamma`, the loop a Redheffer product closes -- so whichever root the cascade
labels `+` never matters, and each layer is built once. Two details are measured rather than
chosen:

- A mode with `|k0 q d| < 1` has its `-` amplitude read off the top face as well, carried down by
  `exp(k0 q d)`. Near a layer light line (`q -> 0`) its two amplitudes are each `O(1/q)` and cancel
  to an `O(1)` field; read off opposite faces their rounding did not cancel with them, and a first
  version of this walk lost `log10(1/q**2)` digits there -- 8e-7 to 7e-6 off the ETM at the
  `1e-12` landing `auto_detune` makes after an exact graze, where the ETM and both earlier states
  sit at 3e-11 to 1.6e-10 from an analytic continuation across it. Reading every mode that keeps a
  hundredth of itself across the layer off the top face fixed that too, and lifted the
  continuity floor below from 1e-14 to 2e-13, since the top face's rounding was then carried down
  by up to `exp(4.6)` on modes that do not cancel at all. The two costs cross near `|k0 q d| = 1`.
  The autodiff path carries the matching first variation (`modal_gradient.two_face`).
- `gamma` and `F` share one solve per layer, `gamma_p = s11 + s12 gamma_below F`, which makes the
  walk consistent with itself. Spelled apart, as `redheffer_star` spells its `S11` block, the pure
  TE/TM field of 10 um of vacuum at `0.5+0.3j` jittered 5e-10 under a 1e-9 change of the
  permittivity and its gradient sat 3.4e-4 off a difference quotient (shared: 3e-15 and 2e-9),
  and the 1D paths sat 100-1000x above every other path on the three past-cap rows below. What
  the separate spelling kept is the cascade's own rounding of `T`: at a growth of `7e7` the field
  at a layer's exit face now differs from the transmitted wave by up to 3e-3, less than either
  differs from the true field there (1e-2).

The SMM record keeps the amplitudes, one column per incidence, in a ninth slot the ETM leaves
`None`, and `None` in the ETM's two transfer slots; `fields.py` reads whichever it is handed, and
SMM's `T1` is the gap amplitude above the stack. It retains 2.25 blocks per 2D layer to the ETM's
4.25 (`what-a-solve-answers.md` §2), and an SMM field solve costs 1.4x the ETM's at a real angle
and at a complex one (1.6x under the first version of the walk, 2.5x at a complex angle under the
relabel). A field solve's amplitudes are the amplitude solve's to the byte, since the cascade is
the same call; at a real angle the field cells moved by rounding, 3.2e-14 at most (median 1.2e-14)
over 50 scenes -- gratings on all four paths, lit from either side at three angles and two
thicknesses, and a magnetic raster.

`studies/rcwa/smm_field_state/smm_field_state.py` prints every number below on this tree and on archives of b9957c8
(the `M` walk on the cascade's labels) and 07ae0f6 (the relabel, on 9a92bf0's gap). Worst
residual against a closed-form plane wave over s and p and all six components, relative to the
wave where it is sampled, or against the ETM where a row says so:

| scene | b9957c8 | 07ae0f6 | the walk |
|---|---|---|---|
| reflectionless layer, 100 nm, `0.5+0.3j`: vacuum / `eps = 25` / `eps = 4, mu = 2.25` / vacuum lit from below | 3.5 / 230 / 4.8 / 3.5 | <= 3.0e-15 | <= 9.0e-15 |
| reflectionless `eps = 4` on itself, real `theta = 0.5` (the wave is the layer's `+` mode) | 1.1e-15 | 1.1e-15 | 1.1e-15 |
| gain, `eps = 25-0.5i` on itself, real `theta = 0.5` | 1.5e6 | 3.0e-15 | 1.2e-14 |
| 10 um of vacuum on vacuum, `0.5+0.3j` (every other path: 1.3e-7) | 0.76 | `LinAlgError` | 7.1e-8 |
| 20 um of `eps = 2.13` on itself, `0.5+0.3j` (every other path: 5.3e-5) | 1.0 | 2.1 | 4.6e-5 |
| 4869 nm of `eps = 2.25` in itself, lit from below (every other path: 2.5e-7) | 13 | 2.4 | 1.9e-7 |
| two-layer gratings vs ETM, 160 nm / 4.8 um (worst of TE, TM, conical, 2D) | 1.5e5 / 18 | 1.3e-13 / 4.1e-8 | 1.1e-13 / 4.2e-11 |
| 8.5 um of vacuum under 500 nm of `eps = 4`, TE vs a 60-digit closed form (ETM: 3.8e-15) | 7.1e-16 | 7.3e-11 | 5.7e-16 |
| the 4869 nm layer at `truncation_order = 7` vs ETM; and under a 1e-14 nudge | 0.39; 1.8 | 0.75; 0.92 | 1.2e-12; 1.3e-12 |
| lossy metal raster at a real angle vs ETM, oblique / normal | 1.7e-12 / 1.4e-12 | 3.2e-8 / 1.2e-8 | 1.8e-12 / 4.9e-14 |
| active patterned double negative, real `theta = 0.5`, vs first-order | 4.0e-12 | 5.9e-11 | 5.4e-13 |
| complex64 at real angles vs the complex128 ETM (the complex64 ETM: 3.3e-6) | 1.4 | 3.3e-6 | 3.8e-6 |
| uniform double negative on itself, `theta = 0.5-0.3j`, vs ETM | 2.1 | 2.7e-16 | 4.7e-16 |
| an order on a spacer's light line, `auto_detune`d, vs ETM (worst of TE, TM, conical, 2D) | 1.6e-10 | 1.6e-10 | 6.0e-11 |
| label-free: continuity at every interface and at both ports, 10 um of vacuum on vacuum | 0.19 | 0.46 | 1.1e-12 |

The three rows past the cap are the problem's own floor rather than SMM's. The field grows by
`G = 2.7e4, 6.3e5, 2.8e4` across those layers, and relative to the wave at the lit face every path
sits near `eps * G**2` (1.6e-7, 8.9e-5, 1.8e-7); relative to the largest field, at the far face,
the same errors are `G` times smaller, which is how an earlier version of this table quoted them.
The complex64 row is the ETM's own single-precision level; at that width the cascade's labels
are round-off, which the `M` walk made an O(1) error at real angles. The last row needs neither
the ETM nor a closed form: inside a layer the modes satisfy Maxwell by construction, so a field
continuous at every interface and equal at the outer faces to the half-space fields its own `R`
and `T` imply is the truncated problem's unique solution (`studies/rcwa/smm_field_state/smm_field_state.py` section 9
has it on gratings too, where every tree passes). `tests/rcwa/test_smm_field_state.py` pins the table,
the oracle and the derivative past the cap -- SMM's and, since the labels below, the ETM's -- each
against a mutant or an old tree it catches.

**One decision per run.** Added 2026-10-09. The cap reads a thickness, and a layer cut in two
is two layers to it. A thin slice beside a thick one of the same material then kept the
half-space's root of a mode its neighbour had turned, and the plane between them, which reflects
nothing, had to turn one root into the other: a pivot on an exact zero. A uniform `eps = 12.75`
layer as a 1 um slice and a thick slice, under a grating of the same material
(`[1, X, 1, X, X, X, X, X]` with `X = 12.75`, period 2000 nm, 4.8 um, wavelength 1000 nm,
`truncation_order = 10`), vacuum on both sides, lit from below at `theta = 0.66+0.47j`, against
the uncut stack's SMM (largest over all orders, against the largest amplitude -- in the first
row a dark order came out at 0.50):

| split stack, ETM | each slice decides | the run decides |
|---|---|---|
| TE, 1 um + 8 um | 3.0e-01 | 1.9e-14 |
| TE, 1 um + 6 um | 1.2e-03 | 1.1e-13 |
| TM, 1 um + 4.3 um | 1.9e-07 | 4.9e-14 |
| conical, 1 um + 4.3 um | 1.7e-08 | 5.8e-14 |
| 2D, an `eps = 5` rod over 4 um + 0.5 um of `eps = 5`, `(3, 3)`, 1300 x 1100 nm, lit from above at `0.45+0.3j` | 4.8e-08 | 6.1e-13 |
| SMM's *field*, TE, 1 um + 8 um (the uncut ETM field: 2.6e-13) | 4.5e-15 | 4.5e-15 |

SMM's cascade, joined through its gap medium, stayed at 1e-15 to 3e-14 on every split, and the
uncut stack's ETM sits where the right-hand column does. The field row is SMM's field state,
which is read off the gap and takes no labels (above), so it does not care how the slices decide; while
it took the ETM's labels it met the same pivot, at 2.2e-5 and 2.3e-11.

The middle column is the LAPACK's as much as the rule's. Across the plane each turned row of `a`
is `((1 + Y) - (1 - Y))/2`, half the difference of two O(1) terms, which is that mode's `Y`;
in the first row that is 2e-13 for one mode and 1e-19 and 1e-31 for two more, which are rounding
alone. The numbers above are Accelerate's (macOS). OpenBLAS rounds those two rows to a residue that swamps them and lands on
the right limit, and only the 2e-13 mode's lost digits remain: 4.2e-10 and 4.1e-9 for the two TE
rows on arm64, 5.7e-10 and 6.8e-9 on x86-64; TM and conical read 5.4e-7 and 2.0e-8 on arm64.
The tests therefore ask a control only to break the bound, which those lost digits do on every
LAPACK. Two things now make a cut layer one layer:

- `layer_runs` joins adjacent layers whose slots agree to `sqrt(eps)` of the largest entry over
  all their slots, under the same double-negative verdict, and `run_k0_d` hands every slice of a
  run the run's `k0*d`, so the run takes one label. Not bit equality: the same material written
  twice decided apart. A tensor built as `R D R^T` beside `D` rotated by `R` differs by 4.4e-16,
  and a rectangle of a medium drawn on that medium by 5.6e-17; the second, a tilted uniaxial layer
  as 2.5 um + 1.5 um under a grating at `theta = 0.2+0.6j`, put first-order SMM 1.6 off where it had
  been at 1.2e-11. Nor one scale per slot: a slot that is exactly zero in one spelling and rounding
  noise in the other (the tensor rotated by `2*pi`) differs by all of its own size, and that
  80 um + 1.5 um slab put first-order SMM 22 off at `theta = 0.5+0.05j`. A label two neighbours take
  differently costs `eps/delta` at the plane between them, `delta` being how far their slots
  differ, so closer than `sqrt(eps)` they decide together. Slots can sit much further apart than
  the materials do: Li's inverse rule turned a 1e-9 change of a metal grating's `eps = 2.25`
  background into 3.6e-8 of the slot scale, so that grating at normal incidence, cut into two
  295 nm slices whose backgrounds differ by 1e-9, does not join. Both algorithms' fields then move
  1.4e-8 from the uncut one -- the physical change, 1.4e-6 at 1e-7 apart and 1.4e-4 at 1e-5 --
  and agree with each other to 2e-11 throughout. (The 2.4e-3 recorded here first, and the
  1.9e-4 jump just past the threshold, were SMM's field state while it took the ETM's labels.)
  A layer in no run reads its own `k0*d`, the expression passed before.
- Inside a run the ETM steps across the plane exactly. Its factors are written on the difference
  of the two slices' modes, `a = I + (dW + dV)/2` and `b = Y + (dW - dV)/2` with
  `dW = W^-1 (W_b - W) (I + Y)`, the same algebra as `(W^-1 F +- V^-1 G)/2`; slices of one layer
  have bit-equal modes, so `a = I` and `b = Y` exactly instead of through `W^-1 W`. That rounding
  was the one thing a run could not afford. A run of the far half-space's own material whose thin
  slice touches the half-space carries a `Y` of 4e17 at the top of that slice -- its capped
  label pivots on 1.7e-18 there, which only the whole run's `exp(-k0 q d)` balances -- and
  `W^-1 W (I + Y)` put an exact zero on the next slice's `a`: `LinAlgError` where the uncut layer
  is right to 2.4e-13 (TE, `eps = 5.79` on itself, 0.5 um + 60 um, `theta = 0.43+0.067j`; also
  TM, 2D, and gain at a real angle). Past `2**53`, `1 + Y` rounds to `Y`, so the plain form's
  diagonal is `Y` times the difference of two roundings of one: zero where they round alike, as
  under Accelerate, and finite noise where they do not, as under OpenBLAS on TE (31 there, which
  the mode, in its limit, never feels: 3.9e-14 from the uncut layer; TM still raises). Either way
  the identity is gone, and that, not the raise, is what the test reads. Stepped exactly, a split
  layer is the uncut layer, the derivative included: `W_b - W` stays zero along any direction that
  keeps the slices equal.

At a real `k_par` a passive layer's modes do not grow, with one exception, and it is the same
defect: a truncated metal operator can hold a spurious root with `Im(q**2) > 0`. A 295 nm
`eps = -27.25+0.22j` grating at normal incidence (2D, `(3, 2)`, 575 x 477 nm, lit from below)
has one growing by 7.0 nepers across it, under the cap; cut a 590 nm grating into two such
slices and each slice kept it growing, and the split ETM's field came out 1.5e-11 off the uncut
one. As one run of 590 nm it is capped, as the uncut layer is, and both algorithms' fields agree
with the uncut one to 1e-14. (This paragraph first recorded the ETM and SMM fields 1.9e-3
apart; that was SMM's field state, then rebuilt on the ETM's labels.) The exact step also changes
the last bits of any real-angle stack that holds a run (a split layer now matches the uncut one
to 8e-15..3e-13, the top of that on 2D double-negative runs, where it was at 2.4e-13); a stack
without runs is unchanged to the bit.
`tests/rcwa/test_split_layer_labels.py`.

**The first-order cap.** Added 2026-10-09. The first-order split (`split_forward_backward`) labels
by attenuation where decay dominates and by energy flow otherwise, and had no cap: at a complex
`theta`, or in a gain layer at a real one, both algorithms on this path were O(1) wrong from 10-50
um and raised `FloatingPointError` further on. It has no `±q` pairs to flip one at a time. ETM's `P`
and SMM's interface matrices need `2N` modes on each side, so a forward label can only trade places
with a backward one. Forward mode `a` and backward mode `b` meet in the reflection state with the
round trip `rt = k0 d (Im lam_b - Im lam_a)`, and swapping the pair is a pivot on the reflection
`R_ba` between them. The costs are the second-order ones with `G**2 = exp(rt)`, so the cap is
`rt = log(1/eps)/2`. Two constraints decide which pairs. `R_ba` is zero, whatever the
thicknesses, when `a` and `b` lie in different invariant blocks of the layer operator (each order
of a uniform layer, each row of orders of a y-invariant grating, TE and TM at `ky = 0`) and what
lies below shares that invariance, so a swap stays inside a block. Inside a block, ranking the
forward modes by `Im lam` ascending and the backward ones descending, and swapping ranked pairs
while `rt` exceeds the cap, is the fewest swaps that leave every round trip in the block within
it. `Im lam`, not each label's own growth: a z-coupled tensor shifts every `lam` of an order by a
common amount that cancels in the round trip. On a mirror-symmetric layer the ranked pairs are the
`±q` pairs and the rule is `etm_mode_q`'s. The blocks are the components of
`|M| > 4N*eps*max|M|`, found by label propagation with pointer jumping (Shiloach and Vishkin,
References); a graph that has not settled is taken as one block. ETM and SMM use the same rule,
on the run's thickness as above, and the ETM steps across a run's planes exactly
(`_run_pq`). Without the runs a 20 um + 1.5 um gyrotropic layer put first-order SMM 0.75 off the
uncut one: its interface matrix held 29 eigenvectors twice (cond 5.5e17), and this path's SMM has no
gap medium to join slices through. That is garbage on every LAPACK (3.1e5 under OpenBLAS arm64). The
first-order ETM pivots on rounding instead, and its error went from 1.4e-10 under Accelerate to 0.47
under OpenBLAS arm64 and 2.8e-14 on x86-64, at `theta = 0.5+0.3j`; what holds everywhere is that
the slices swap 58 modes apart, and that is what the test's control reads for the ETM. The coherent-source door (`excitation=`,
`illumination._cascade`) runs its own first-order SMM cascade and took no cap until 2026-10-10: the
gain row below was 1.1e-2 off there at 50 um and came back as `R = 5861` (for 3.659) at 200 um. It
now caps on the run's thickness as well, at 2e-15 and 7e-15 in `R`
(`tests/rcwa/test_first_order_round_trip_cap.py`).

Against exact-arithmetic transfer oracles (every order of `R` and `T`, relative to the largest;
`theta = 0.5+0.3j, 0.5+0.05j, 0.2+0.6j, 1.0+0.1j`; the last two rows against second-order SMM),
uncapped and capped:

| first-order scene | uncapped | capped |
|---|---|---|
| uniform gyrotropic and tilted-uniaxial layers, `(2, 2)`, 5-200 um (the gyrotropic one at `1.0+0.1j` is refused by the split itself, 51 forward modes of 50, capped or not) | up to 3e27 at 20 um and 7e44 at 50 um (the gyrotropic layer: 1e8 and 3e32), `FloatingPointError` from 100 um | <= 4e-10 |
| the same at `(0, 0)` | up to 1e+1 | <= 4e-12 |
| a thick tilted-uniaxial film over a thin y-invariant grating, 5-200 um | to `inf` | <= 4e-11 |
| the 1D grating above forced onto the first-order path, `(10)`, 50 um / 200 um, `0.5+0.3j` | ETM 13 / 1.2, SMM 1e2 / 33 | ETM 2e-11 / 1e-9, SMM 4e-12 / 3e-10 |
| that grating as gain, `eps = 25-0.5j`, real `theta = 0.5`, 50 um / 200 um / 1 mm | 3e-2 / 36 / `FloatingPointError` | 5e-13 / 2e-14 / 2e-14 |

Every real-`k_par` solve in passive media without a spurious root and without a run is unchanged
to the bit (88 and 124 scenes in two independent checks: a passive layer has
`Im lam_f >= 0 >= Im lam_b`, so no round trip is positive); a stack with a run changes the ETM's
last bits through the exact step, as on the second-order path (a split layer stays within 1.5e-14 of
the uncut one), and SMM's not at all. A truncated operator can break it too, as on the second-order
path -- a lossless gyrotropic disc under NVF at `(2, 2)` and real `theta = 1.0` has `Im lam_f` down
to -8.0e-3, swaps from about 150 um, and its bits change from 200 um, where the capped ETM and SMM
agree to 6.6e-13 and the uncapped ones were 4.8e-9 apart. The cap costs 2-5% of the `eig`.
`tests/rcwa/test_first_order_round_trip_cap.py`, with controls that remove the cap, rank over the whole
layer, rank by label growth, or let each slice decide alone.

**Labels from the state below.** Added 2026-10-15. The rule above decides from the layer alone,
and an etched grating whose teeth are the material of a thick slab beside it showed that it cannot
(the first bullet of "What is left" until this date): the wave the layer below hands up is the one
the cap's decaying label describes, not the half-space's root, and the pivot the runs remove for
identical layers came back. At a complex `k_par` the labels are now chosen from that state
(`maxvol_labels.py`). A layer's ETM state at its top face is the subspace `C = [X^-1 a; X b]` its
`+` and `-` amplitudes span, in the decaying labels; the labels say which rows of `C` ETM inverts,
and flipping one swaps a pair of rows. The labels taken are a locally maximum-volume pivot set under
single and 2x2 principal swaps (Mehrmann and Poloni, References), on `C~ = [a; X**2 b]` -- each pair
scaled by its own exponential, which keeps every volume ratio and forms no growing factor --
started from each pair's larger leverage in one QR, swapping while a swap gains more than 1.5,
at most 12 times (6 was the most any of 3,000 decisions took). At such a set Mehrmann and Poloni
bound every entry of a symmetric state by `sqrt(2)`, whatever the round trip; the state ETM carries
up is not symmetric, and over the 4,000 etched gratings below its diagonal stayed within 1.49 (the
1.5 threshold) and its largest entry was 1.4e3, where the rule's passed 1e15. The decision
reads stopped values, falls back to the rule where its start block is singular, leaves a
double-negative layer its own rules (§11), and is taken once per run, by the run's bottom slice.
Under `jit` the gate is traced and the swaps are `where` selections over all 12, so the program
does not depend on the angle.

Against SMM's response to a 1e-14 nudge of `theta`, on scenes built as that bullet described them:

| | the rule (with the cap) | maximum volume |
|---|---|---|
| 4,000 random etched gratings (teeth `eps` 2 to 120, slabs 0.3-200 um, `Im(theta)` 0.02-0.6): over 1e-6 above SMM's nudge | 184 (worst 9.1) | 0 (worst 4.9e-10) |
| three scenes built to the bullet's description (TM, teeth of `eps = 108`; conical, 58 and 78) | 0.21, 1.55, 2.66 | 4.5e-13, 1.8e-12, 2.4e-13 |
| 26,000 random complex-angle scenes, general and thick-layer: over 1e-10 above SMM's nudge | 8 (worst 2.6e-8) | 1 (2.0e-10) |
| the same 26,000: over 3x worse than the rule, SMM's nudge and 1e-14 all | -- | 0 |

This section's first table and the cap table read as they did within 1.6x (the 200 um cap row
1.0e-12 against 6.3e-13). Every real-angle solve keeps its bits -- 3,120 amplitude and field digests
over TE, TM, conical and 2D, metals, ETM and SMM, are develop's to the byte -- and the gate is
`transverse_k_is_real`'s, so a real angle in an absorbing medium (`imag(kx)` at round-off) keeps the
rule too. The derivative is the modes' and not the choice's: on three etched gratings JAX eager,
`jit(grad)` and PyTorch gradients of `r0` with respect to a thickness are SMM's and a central
difference's to 1e-8..6e-7, where the rule's were 5x to 1e15 off, and a traced `theta` under `jit`
is the eager solve to 2.4e-12. Past the cap the rule's field was right in value and wrong in its
derivative: on the four layers of `PAST_CAP` in `tests/rcwa/test_smm_field_state.py` (10 um of
vacuum, TE, TM and conical, and the 4869 nm chip) the ETM's `d sum|E|**2` with respect to the layer's
permittivity sat 3.7 (the wrong sign), 1.7, 0.16 and 0.021 off a fourth-order difference under JAX,
0.042 to 1.0 under PyTorch. With these labels it is within 7e-11 to 4.2e-9 on both backends, as
SMM's is; `test_without_maxvol_the_etms_derivative_past_the_cap_breaks` is the control. The cost is at a complex `k_par` only (eager NumPy, the decision's
inverses reused for the layer): TE +29%, conical +77% (its decision builds the `V` blocks twice),
2D +34-40%. The controls of `tests/rcwa/test_etm_layer_labels.py` and
`tests/rcwa/test_split_layer_labels.py` -- put the old rule back, let each slice decide -- run with
`maxvol_labels.MODE = 'off'`: at a complex angle the new labels need neither, so with them no
control could break.

**A layer of a half-space's own medium is that half-space.** Added 2026-10-15. The second bullet of
"What is left" until this date: a thick layer of a half-space's material, where the wave the
half-space receives grows across the layer past the cap and `a` is singular. Labels cannot fix it,
because the exact answer itself is a knife edge: against exact-arithmetic oracles (`mpmath`), 219
of 813 random such uniform stacks (those whose exact answer fits in double precision) and 349 of
600 TE gratings on such a layer move by more than 1e-6 when the layer's permittivity moves by 4
ulps -- Maystre's root is continuous there, but carries a
sensitivity near `1e64`. Every algorithm returned one side of it or raised. But the plane between
such a layer and its half-space reflects nothing, so the stack with the layer **is** the stack
without it, the reference planes moved back to the faces, and that is the theory value. The solver
now computes exactly that (`half_space_merge.py`). A layer whose every value -- permittivity and
permeability, every pixel or region, read from the scene's materials and never from a convolution
matrix, which carries Fourier round-off -- is the adjacent half-space's joins it at a complex
`k_par`; the kernels solve the rest; the incident wave reaches the remaining stack `d_in` deeper,
each reflected order climbs back `d_in` and each transmitted order runs `d_out` further, each with
its half-space's own root (the mirror root in a double negative). The efficiencies, the scattering
matrix (`S11' = Dl S11 Dl` and so on, `Dl` and `Df` the per-order phases of the lit and far
sides) and the field go with them; inside a merged layer the field is the half-space's plane waves,
written from the face each family is referenced at. Against the theory on every knife edge above
(TE, TM and conical, lit from either side; the TE gratings against a 60-digit solve of the stack
with the layer deleted, carried to the faces in the same precision):

| 568 knife edges | SMM | ETM, the rule | ETM, maximum volume |
|---|---|---|---|
| unmerged: over 1e-6 off, and raised | 516, 38 | 327, 229 | 405, 94 |
| merged, every amplitude: worst | 7.2e-13 | 7.6e-13 | 7.2e-13 |
| merged, field at 5 heights per layer: worst | 9.2e-13 | 9.2e-13 | 9.2e-13 |

The field there is checked against the stack with the layer deleted, solved as it is and carried
into the full stack by plane waves written separately from the solver's. At a real `k_par` an exact
layer is solved as one, so real angles keep their bits; the efficiency, amplitude and field rungs
answer with one set of bits; a merged layer's thickness differentiates (PyTorch and JAX eager against
central differences, 1e-9). A layer that equals a half-space only to rounding is a different material
and stays a layer. `half_space_merge_tolerance` widens that on request: a material within the
relative tolerance is taken **to be** the half-space's, at every angle, and the answer is that
snapped scene's (`result.diagnostics["half_space_merge"]` says which layers); a lossy medium
merged at a real angle absorbs between the faces, so the lit face's power is read again there.
Materials are compared at the solve's own precision, so `9` is `9.0`, and a float32 `2.2` is the
half-space's `2.2` in a single-precision solve and not in a double one. The tolerance is refused
where no merge can read it -- an `excitation`, `solve_conv`'s matrices, a coherent source solve, a
traced or differentiated material (below). `tests/rcwa/test_half_space_merge.py` pins it:
closed forms on knife edges where the unmerged solve is 0.4 to 1.0 off (each test running that
control), deletion on every path, the rungs, the ports and the continuity at the merged faces,
magnetic and double-negative half-spaces, the tolerance, and a mutant of every factor it caught.

**What is left.** The structural limits and the remaining numerical limits are distinguished below.

- *Independent traced materials and an `excitation` keep their layers.* The merge changes
  the number of layers solved, so a material's current value cannot decide it under a trace.
  A traced angle is fine: `jit` or `vmap` over `theta` merges concrete materials. Public
  `Prepared.run` also merges scalar region layers whose `Material` coefficients share the
  **same JAX input object** as the adjacent half-space. This is a proof of a shared dependency,
  recomputed from every run's declaration before conversion; it is not equality frozen at
  preparation. For example, constructing both `Material(eps)` declarations inside a function
  of `eps` preserves their common permittivity derivative through the half-space and the
  reference-plane shift. Issue #21's 20 um layer at `theta = 0.9+0.2j` then agrees with the
  shifted Fresnel interface to relative error below 1e-12 for both ETM and SMM, including a
  JIT sweep of the shared permittivity. The regression also checks its derivative against an
  independent finite difference of that closed form.

  Distinct traced inputs stay independent even when their values coincide. Expressions such as
  `eps + 0`, separate leaves of a traced `Problem`, raster values and dispersive models do not
  establish this sharing proof. A separate direct-interface path now handles independent scalar,
  nonmagnetic region stacks with no shapes under material transformations (single plane
  wave; either formulation since 2026-12-08, see the last item). It rationalizes TE reflection as `(epsilon_a-epsilon_b)/(q_a+q_b)^2`,
  and the corresponding TM difference of squares, retaining a nonzero contrast tangent at
  zero contrast. A two-face recursion uses decaying exponentials and supplies R/T, fields
  and both SMM ports consistently. No independent input is merged or detached. For the
  20 um slab, values and material tangents are checked against ordinary Fresnel formulas at
  120 decimal digits, including the adjacent binary64 permittivities; ordinary finite
  differences cannot resolve the equality case's approximately `4e51` relative condition
  number. The reference generator and values live in
  `tests/fixtures/rcwa/uniform_interfaces/`; `test_uniform_interfaces.py` also checks
  two-layer fields/ports and PyTorch gradients. Patterned/raster, magnetic/tensor,
  first-order and coherent-source cases retain their existing limits. Neither material
  independence nor extreme conditioning makes the exact-input problem inherently unsolvable,
  but this bounded path does not establish arbitrary-stack stability. JAX's internal
  `solve_field` now decides a merge
  from concrete materials before flattening the solver and carries that per-call plan into
  the compiled solve and field reconstruction. Outer material transformations still keep
  independent inputs separate; the plan is never frozen with geometry. A positive
  `half_space_merge_tolerance` still refuses live materials; sharing supports exact equality,
  not approximate snapping. Coherent `excitation` solves keep every layer too. See the
  [JAX input-sharing contract](../../guide/common/backends.md).

  A material only *written* inside a trace is not a traced one, though until 2026-10-20 it was
  taken for one. Inside `jax.jit` even `jnp.asarray` of a constant is staged, so a solver built in
  the trace -- every solver of a jitted prepared run, and a legacy solver constructed in the jitted
  function -- held its constant materials as tracers and merged nothing. On the knife edge above,
  the legacy solver built that way was 0.38 (ETM) and 0.89 (SMM) off the closed form, and a jitted
  prepared run 0.69 off the eager run (SMM) or `NaN` (ETM), while the same solver built before the
  trace was right to 8e-15. The material setters and the prepared run's adapter now keep a concrete
  material concrete in the trace (`jax.ensure_compile_time_eval`, as the device move already did),
  so such a run merges as the solver built before the trace does, and a positive tolerance applies
  there rather than being refused. Under a trace whether `k_par` is real cannot be read, so the
  merge then also takes a real angle's layers -- which is what turns a Rayleigh point inside a
  layer of the lit medium from `NaN` into the exact answer under `jit`
  ([`rayleigh-points.md`](rayleigh-points.md) §5). Eager solves are unchanged, to the bit.

  How far that reaches in ordinary scenes was measured for issue #268 on main `f1519d84`.
  The scene was a glass substrate (`eps = 2.25`) under air at 633 nm in a 500 nm x 500 nm cell.
  The permittivity of the layer on the glass was traced under `jax.jit` at exactly 2.25, as
  an input independent of the substrate's. Seven layer types were measured:
  - a uniform region stack;
  - 1 x 4 and 4 x 4 rasters;
  - a region layer under a 200 nm grating;
  - a layer with `mu = 1.3` on a substrate with `mu = 1.3`;
  - a diagonal tensor layer;
  - the forced first-order formulation.

  Both ETM and SMM were run. The jitted specular `r0` was compared with the eager run's. The
  `jit(grad)` of `Re r0 + Im r0` was compared with central differences.

  At real angles eager does not merge either, so both runs solve the same layer. The angles
  were 0.5 rad from the top and 0.9 rad, total internal reflection, from the substrate, at
  100 nm and 1 um. There `r0` agreed to 3.4e-14 on every type. The derivative agreed to
  1.1e-8, within the spread between the two central-difference steps. At complex angles up
  to 1 um, the merged eager run and the unmerged jitted run agreed to 4.4e-14, and the
  derivatives to 8e-8. There was one exception: ETM under the grating at `theta = 0.9+0.2j`.
  - At 100 nm and 300 nm the jitted run returned `NaN` with `numerical_finite = False`.
  - At 1 um it agreed. One part in 1e12 off equality it also agreed.
  - SMM agreed to 2.0e-14.
  - An eager `jax.jvp` at the same point refuses with `rcwa.singular`, because the modal
    derivatives are undefined for zero or opposing square-root modes.

  The run is flagged, not silently wrong.

  The error follows the growth of the layer's exponentials, which shows as eager `|r0|`. On
  the 1 x 4 raster lit from the substrate:

  | `theta` | Thickness | Eager `\|r0\|` | Error |
  |---|---|---|---|
  | `0.9+0.2j` | 2 um | 2.4e4 | 1.5e-12 |
  | `0.9+0.2j` | 5 um | 3.2e10 | 4.9e-7 |
  | `0.9+0.2j` | 10 um and up | 5.0e20 at 10 um | `NaN` (ETM), 1.0 (SMM) |
  | `0.5+0.05j` | up to 20 um | 4.9e5 at 20 um | below 2.2e-11 |

  The limit is therefore a complex in-plane wavevector with growth past about 1e10, as in a
  pole search or a leaky-mode analysis. Ordinary scenes do not reach it.
  - A coherent-source run cannot reach it. It is eager only and takes a real `kx`.
  - Take an exact Rayleigh graze of the substrate inside such a layer under the grating. Eager
    merges the layer. `jit` returns `NaN` with `numerical_finite = False`, per the contract of
    [`rayleigh-points.md`](rayleigh-points.md) §5.
  - Under the grating, `0.5+0.05j` at 20 um is already the next item's patterned knife edge.
    One part in 1e12 off equality moves the eager `r0` by 0.46, and the jitted run is 0.46 off.
  - The first-order formulation gets the derivative wrong at exact equality; see the last item.
- *1 mm, and any knife edge in a patterned layer.* The scene that opened this section moved `r0` by
  7.3e-2 (SMM) and 9.3e-2 (ETM) under the nudge at 1 mm and `theta = 0.5+0.3j`. That is the same
  knife edge, in a layer the merge cannot take, since a grating is not its substrate: its
  `eps = 25` block rests on the `eps = 25` substrate, one combination of its confined modes crosses with a
  reflection of 4e-15 (exact arithmetic), and their round trips reach 1e14 and more. One ulp of
  the substrate's permittivity moves the exact `r0` by 1.2e-2; ETM is 2.8e-2 off the exact `r0`
  and SMM 7.5e-2, within 2.3 and 6.3 times of that (on SMM's gap before 9a92bf0, 3.9e-2 under
  the nudge and 2.6e-2 off: at the knife edge a gauge that moves rounding moves the answer). A 1 nm `eps = 1` film between
  grating and substrate, or `bot = 24.9`, removes it.
- *On the first-order path, a wave the substrate takes unreflected.* A uniaxial layer whose ordinary
  index equals its substrate's passes that wave without reflection, and a swap involving it divides
  by the zero, which the per-layer cap cannot see. At `truncation_order = (0, 0)`,
  `theta = 0.2+0.6j`, 10 um, uncapped SMM was 5.5e-7 off (the data's own sensitivity 1.9e-7) and
  capped SMM is 7.3e-3 -- absolute, in the kernel's basis, whose largest amplitude is 2.1e3; at
  `(2, 2)` every labelling, uncapped included, is O(1) off there. And a thick uniform layer with a
  complex z-coupled tensor at several orders has round trips *between* orders that no balanced
  labelling bounds: a lossy tilted uniaxial layer at `theta = 0.3+0.1j` and `(2, 2)` reached 9.4 at
  100 um against a data sensitivity of 2e-13, where uncapped raised `FloatingPointError` or did
  worse.

  The same mismatch reaches a scalar layer of the substrate's own medium. It does so whenever a
  trace keeps that layer; `jax.grad` is enough, eager included. The two sides label their
  modes differently:
  - the layer's modes are split by decay;
  - the half-space's seed is labelled by the branch.

  At a complex `k_par` the two labellings disagree, so the interface is singular to the
  difference of the permittivities. Its `|S|` is 4e15 at bit equality and 6e11 one part in
  1e12 off. The value survives, because the singular part cancels in the cascade. Its tangent
  does not.

  The scene was `theta = 0.5+0.05j` from the substrate, 20 um, SMM, at exactly 2.25. The
  derivative of `r0` was wrong by:
  - 0.36 (eager `jax.grad`) and 0.44 (`jit(grad)`) at `truncation_order = (2, 2)`;
  - 1.5 at `(0, 2)`;
  - 1.1e-6 or less at `(2, 0)`, `(1, 0)` and `(0, 0)`.

  One part in 1e12 off equality, the error was 1.3e-6 or less, and at 10 um it was 2.1e-6.

  Since 2026-12-08 a forced `formulation='first_order'` takes the direct interface path for
  every scene that path covers, as `'auto'` does. Those scenes are independent scalar,
  nonmagnetic, shape-free region stacks under one plane wave. The first-order kernel was left
  out of that path by scope, not for a reason in the physics: a scalar stack is the same
  problem in either formulation. Before the change the 20 um, `eps = 9`, `theta = 0.9+0.2j`
  slab of `tests/rcwa/test_uniform_interfaces.py` came out of the first-order kernel at
  `|r0| = 4.9e15` against an exact 6.8e51. It now matches the 120-digit values and tangents to
  1e-12 at `truncation_order = (2, 0)` and `(2, 2)`, ETM and SMM, from either side.

  `formulation_assigned` then reads `'second_order'`: the direct path stores its field records
  in that layout, and the attribute names the reconstruction that ran. The mismatch remains
  wherever the direct path does not reach: a first-order stack that also holds a tensor, a
  magnetic or a patterned layer keeps its kernel's labels.

## 11. Double-negative layers: the label follows the power

Written 2026-10-04. NumPy, float64 unless noted.

§10 gave every ETM layer the root a half-space of the same medium takes, Maystre's cut. A
half-space whose permittivity and permeability both have negative real parts takes the *mirror*
of that cut ([`branch-cuts.md`](branch-cuts.md) §9), because such a medium carries its power
against its phase (V. G. Veselago, *Sov. Phys. Usp.* **10**, 509 (1968)). Its layers kept
Maystre's cut until this section, and that was wrong for the same reason. The rest of the
subject -- the half-space root, the signed index, the incidence angles, refusals and evidence --
is [`negative-index-media.md`](negative-index-media.md).

**Words used below.** A *double negative* (DNG) is a medium with `Re(epsilon) < 0` and
`Re(mu) < 0` -- for a tensor, every diagonal entry of each in the lab frame (the principal
values when the tensor is diagonal). A layer is *uniform* when its material is the same
everywhere in the cell (its convolution matrices are `c*I`), *patterned* otherwise. The *flux* of a mode is the time-averaged Poynting `z` component it carries on its own.

### What went wrong

At a real `k_par`, a passive double negative puts `q**2 = k_par**2 - eps*mu` in the closed
*upper* half plane, since `Im(eps*mu) = Re(eps) Im(mu) + Im(eps) Re(mu) < 0`. There Maystre's root
(`Re(q) > Im(q)`) is the one that advances its phase downward -- and in a double negative that
wave carries its power *up*. So a double-negative layer's `+` modes were the waves leaving the
region below, not the ones it receives, and `a = (W^-1 F + V^-1 G)/2` (§10) was the projection of
the received field onto waves going the other way. A layer resting on a medium that receives its
waves without reflection -- the same medium -- made `a` exactly singular.

| uniform DNG layer on its own DNG half-space, 720 scenes | ETM `LinAlgError` | SMM `LinAlgError` |
|---|---|---|
| `(-2, -1)`, lossless | 63 | 12 |
| `(-6, -1.5)`, lossless | 105 | 0 |
| `(-2+0.1i, -1+0.1i)` | 3 | 0 |
| `(-3+0.1i, -0.5+0.05i)` | 0 | 0 |
| after this section, all four | **0** (worst ETM-SMM 8.7e-16) | **0** |

The scan ran the TE, TM, conical, 2D and first-order paths, vacuum and glass superstrates, three
(period, wavelength) pairs, 37/150/900 nm, real and complex angles. By path the ETM failures were
63 TE, 66 TM, 24 conical, 18 2D, and none on the first-order path, which has always split its
modes by flux (`solve_2d_first_order.py::split_forward_backward`). Where the zero did not come out
exact the answers were still right -- a uniform layer's orders do not mix, so a tiny diagonal
entry of `a` only rescales its own column -- which is why this stayed hidden behind the cases
that raised.

**SMM met it too, at its gap.** SMM's labels are free in exact arithmetic (§10), and
`mode_q` spends the freedom on keeping `exp(-k0*q*d)` bounded: `Re(q) >= 0`, ties broken by
`Im(q) <= 0`. That tie is the phase-down root, so a lossless double negative's propagating modes
were labelled against their power. SMM joined every layer through a gap of `eps = 1 + kx**2`,
`mu = 1`, whose `kz` was 1 on every order; for `eps = -2`, `mu = -1` at `kx = 1` the layer's mode
has `kz = 1` as well, the layer was the gap's exact mirror, and the gap-to-layer factor `A` was
exactly singular. Period 1000 nm at 500 nm puts orders +-2 there at normal incidence: the 12 SMM
failures above. Every gap has such mirrors -- the gap of 2026-10-09 ([SMM's gap](#smms-gap-a-floor-that-was-not-a-label))
has `(-3, -1)` in TE and `(-1, -3)` in TM at `kx = 1` -- but a mode labelled by its power can
never make `A` singular: the gap's downward wave carries power down, and no combination of
upward-power modes can match it.

**A patterned layer holding a double negative** has modes of both kinds and modes between them.
On 360 random patterned scenes (TE, TM, conical, 2D; double-negative backgrounds with ordinary
inclusions and the reverse, fill 0.03 to 0.97, one or two layers, on double-negative, glass or
vacuum half-spaces, either side lit), ETM against SMM:

| | scenes | before: `LinAlgError` | before: worst finite | after: `LinAlgError` | after: worst |
|---|---|---|---|---|---|
| oblique, real or complex angle | 274 | 15 | 2.7e-09 | **0** | **6.1e-13** |
| exactly normal incidence | 86 | 9 | 1.4e-03 | **0** | 1.4e-03 (see below) |

And on §10's own scene with its `eps = 25` block made the double negative `(-25, -1)` --
permittivities `[1, X, 1, X, X, X]` over 2000 nm, 100 nm thick, on a half-space of `X`,
`truncation_order = 30`, 900 nm -- where the wide block rests on its own medium:

| `\|ETM - SMM\|`, all amplitudes | TE | TM | conical, `phi = 0.3` |
|---|---|---|---|
| `theta = 0.5`, before | 6.6e-07 | 1.0e-05 | 1.4e-05 |
| `theta = 0.5`, after | 1.2e-14 | 5.5e-15 | 6.4e-14 |
| `theta = 0.5+0.3i`, before | 7.5e-07 | 2.7e-04 | 1.2e-04 |
| `theta = 0.5+0.3i`, after | 4.0e-14 | 1.2e-14 | 1.5e-13 |

### The rule

| layer | ETM's `+` root | SMM's `+` root |
|---|---|---|
| no double-negative region (every layer before this section) | Maystre's cut, capped (§10) | decaying; tie `Im(q) <= 0` |
| uniform double negative | the **mirror**, `Re(q) + Im(q) > 0`, capped | decaying; tie `Im(q) >= 0` |
| patterned, holding a double-negative region | **per mode**: propagation-dominated (`\|Im q\| > \|Re q\|`) with resolvable flux, the root whose flux is positive; otherwise the decaying root; capped | decaying; tie broken by the flux |

SMM's column is its cascade's, and its field state reads no labels (§10, "SMM's field state is read off
the gap").

* **Uniform: the half-space's own rule.** `etm_mode_q(..., mirrored)` is
  `conj(etm_mode_q(conj(q**2)))` before the cap, to the bit, and equals `-i*kz` of the
  half-space's mirrored root (`boundary_kz` with the medium) on every order, real or complex
  `k_par`. So a layer of the half-space's own medium has `a = I` again, as an ordinary layer on
  its own substrate does. `mode_q(..., mirrored)` mirrors only the tie: a lossless propagating
  mode is labelled `Im(q) >= 0`, by its power.
* **Patterned: the flux.** `power_down_labels` reads each mode's flux,
  `-Im(sum(X * conj(Y)))/2` with `(X, Y) = (H_s, E_s)` for an s wave and `(F_p, H_p)` for a p
  wave -- the boundary variables a substrate seed is written in, so a downward wave of a lossless
  half-space comes out at `Re(kz/mu)/2` and `Re(kz/eps)/2`, positive (`solve_1d.py::mode_flux`,
  and `solve_2d.py::mode_flux_2d` for the unrotated 2D pair). "Resolvable" is the first-order
  split's own threshold, `|flux| > 1e-12 * sum(|psi|**2)`. Where decay dominates the flux is not
  read: a truncated operator can give an evanescent mode a small flux of either sign, which is the
  reason the first-order split reads attenuation there, and following it would hand ETM a growing
  root. ETM then applies §10's cap; SMM never takes a growing root and lets the flux break only
  `mode_q`'s tie.
* **Everything else is untouched, structurally.** The engine reads each layer's materials
  (`engine.py::CoreFactorizationMixin._layer_double_negative`: does the layer hold a point
  where both real parts are negative, and is it one medium) and hands the kernels a
  `DoubleNegativeLayer(holds, uniform)` per layer. A layer that holds none takes the very
  arithmetic it had: the builders get `(mirrored, patterned) = (None, None)` from
  `layer_label_rule` and make the call they always made.

**Why per mode, and why the flux.** A patterned layer has no one medium to mirror. Each single
cut fails one limit: Maystre's sends a backward mode up, which is everything above, and the
mirror sends a forward one up -- a glass layer with one pixel of double negative, labelled by
the mirror, resting on glass. Labelling by decay, which is what SMM does, is right for every
lossy mode at a real `k_par` (a mode's flux decays in the direction it travels) but leaves the
lossless tie open and, at a complex `k_par`, sends propagating modes up: §10's failure. Measured
on a 1D harness that swapped only the labels of double-negative layers (400 scenes: blocks of
double negative on their own medium, ordinary blocks with double-negative inclusions on theirs,
near-uniform layers of both kinds, lossless mixtures, real and complex angles, 150 nm and
1.5 um), `|ETM - SMM|`:

| labels for a double-negative layer | `LinAlgError` | worst otherwise | `(-25, -1)` block, `0.5+0.3i`, TE / TM |
|---|---|---|---|
| Maystre's cut (before) | 14 | 1e-10 | 7e-07 / 3e-04 |
| decaying, `Im(q) <= 0` tie | 12 | 1e-10 | 1e-10 / 4e-11 |
| decaying, tie by flux | 4 (uniform, complex angle) | 9e-12 | 1e-10 / 4e-11 |
| mirror cut for any layer holding one | 0 | 9e-12 | 3e-14 / 1e-14 |
| **mirror if uniform, else the flux per mode** (shipped) | **0** | 2e-10 | **4e-14 / 1e-14** |

The mirror for every layer measured well, but it is the wrong cut for the ordinary modes of a
layer that is mostly ordinary, and is saved there only by the cap; the flux has no such limit.
Its one cost is the cap's: on lossless double-negative/glass mixtures at `theta = 0.3+0.05i` it
takes power-down roots that grow, up to `eps**-0.25`, and lost 2e-10 where decaying labels lost
2e-12 -- the trade §10 made for ordinary layers, made the same way. (At the real `theta = 0.5`
the block's lossless modes also show why the tie matters: decaying labels with `mode_q`'s tie
were 2e-06 / 1e-05 off.)

### What it costs, and what stays the same

* **Every scene without a double-negative layer is byte-identical** to develop (`0dfc4ce`):
  108,640 NumPy arrays of magnetic-layer scenes (ordinary magnetic, lossy, gain, magnetic metal,
  mu-negative, eps-negative beside mu-negative, the `Re = 0` seams; TE, TM, conical, 2D, first-order
  and an oblique lattice; ETM and SMM; real, normal, complex and grazing angles; both sides; fields,
  scattering blocks and `solve_conv` relays), 38,652 eager JAX and 38,652 eager PyTorch, and 48
  `jax.jit` arrays: 24 with the raster itself traced, 24 with `theta` traced over a concrete
  raster. The engine reads materials under the JAX backend's compile-time evaluation, so a
  concrete raster gives a Python `False` even inside a trace and no `where` is staged for an
  ordinary layer.
* A traced double negative (`jax.jit` over the raster) is selected with `where`, never branched
  on: ETM through the trace matches NumPy to 6.1e-14 on uniform and patterned layers.
* Cost: a patterned double-negative layer pays for its modes' flux, `O(n**2)` (plus two matrix
  products on the conical path, whose partner blocks are formed later); a uniform one pays
  nothing; no other layer pays anything.
* `solve_conv` takes matrices, not materials. It reads the scene's own materials when the layer
  counts match, so `solve_conv(*eps_conv_matrices(), mu=mu_conv_matrices(), ...)` is `solve()` to
  the bit for a double-negative scene too; a layer the scene calls ordinary says nothing there, and
  a uniform double negative is then read off its matrices (`c*I`). A label moves no exact answer,
  only conditioning, so a matrix that is not the scene's costs digits at worst, never the answer.

### Pendry's pair: a double negative beside its exact negation

A uniform layer of `(eps, mu)` next to a medium of `(-eps, -mu)` -- the textbook perfect lens,
`(-1, -1)` in vacuum, is one (J. B. Pendry, *Phys. Rev. Lett.* **85**, 3966 (2000)). On every
evanescent order the two decaying roots are equal and the admittances `kz/mu` and `kz/(-mu)` are
each other's negatives.

**Is it singular?** The *single interface* is: `r = (Y1 - Y2)/(Y1 + Y2)` has a pole at every
evanescent `k_par`, a surface mode on each. A *layer* of it is not. A finite layer on its mirror
carries only the mode that grows toward the mirror, and transmits an evanescent order as

```
t = 2 ka/(ka + kn) * exp(kn * k0 * d),    ka, kn = sqrt(k_par**2 - eps_above*mu_above), sqrt(k_par**2 - eps*mu)
```

finite at any thickness -- Pendry's amplification. SMM's scattering matrix has it order by order
(`(-2, -1)` on `(2, 1)`, wavelength 600 nm, period 700 nm, vacuum above): every evanescent order
to 2e-15 relative at 30 and 100 nm and to 5e-10 at 300 nm (amplification 4.3e4, round-off growing
with `exp(2*kn*k0*d)`); at 600 nm the highest orders fall short of the closed form (7.4e8 against
1.9e9), where `exp(2*kn*k0*d)` passes `1/eps`. The plane wave on uniform layers excites none of
those orders, and its answer is finite, exact, and the limit of the lossy one: loss `delta` in
both parameters moves the amplitudes linearly, by 0.27, 0.92 and 2.8 times `delta` at 30, 100
and 300 nm. What is *not* finite is the limit over orders. The amplification grows without
bound with `k_par`, so wherever a patterned layer excites evanescent orders the lossless answer
does not converge in `truncation_order` -- specular `R` of a grating on a 100 nm lens went
0.1011, 0.0921, 0.0873, 0.0856 at truncation 5, 10, 20, 40 -- and loss is what bounds it: at
`delta = 1e-3` the same sequence settles at 0.0861. Each loss cuts the amplification off where
`delta * exp(2*kn*k0*d)` reaches 1 (D. R. Smith et al., *Appl. Phys. Lett.* **82**, 1506 (2003)).
So the pair is physical with loss, a lossless answer is a fixed-truncation answer, and SMM gives
that answer.

**What ETM does.** Its `a` for the layer is `(1 + Y_below/Y_layer)/2`, and that is zero on every
evanescent order under the decaying label, the mirror's included. The growing label would make
it 1, but it grows by `exp(kn*k0*d)` -- the amplification itself -- which passes §10's cap at
high orders, where the recursion would then lose `eps*G**2`. Floating point usually leaves `a` a
round-off away from zero, and then the answer is still SMM's: to 1e-13 on every configuration
measured (1D and 2D, conical, lit from either side, the pair at the exit or inside the stack, with
and without a grating, 30 nm to 2.5 um). Where the zero comes out exact -- uniform stacks with
the mirror at the exit on the pure TE/TM path, the lens with its mirror on both sides, the 2D
path at some truncations -- the inversion fails, and the solve now says why instead of retrying
the wavelength (the zero does not move with it):

```
ValueError: layer_algorithm='ETM' could not solve this stack: layer 0 is a uniform double
negative (eps = -2+0j, mu = -1+0j) beside the bottom half-space, made of its exact negation --
the perfect-lens pair ... layer_algorithm='SMM' solves it ...
```

raised from the `LinAlgError` (NumPy, PyTorch) or the non-finite result (JAX) it explains. The
double negative may be the substrate instead: an ordinary layer of `(2, 1)` on `(-2, -1)` is the
same pair, ETM's `a` for the layer is zero in the same way, and the message then says "the bottom
half-space is a uniform double negative ... beside layer 0" (until 2026-10 it looked only for a
double-negative *layer*, and this stack raised a bare `LinAlgError` on the TE, TM and 2D paths).
SMM's answer there is a closed form: the layer cancels an equal thickness of the substrate (J. B.
Pendry and S. A. Ramakrishna, *J. Phys.: Condens. Matter* **15**, 6345 (2003)), so the stack
reflects exactly as vacuum onto `(-2, -1)`, which is the `R` of vacuum onto `(2, 1)` and of the lens
the other way round. It is read off the convolution matrices and the half-spaces, so `solve_conv`
gets it too; under
`jax.jit` there is nothing to read and ETM returns what the inversion gave. A pair with any loss
is not exact and is solved (1e-9 of loss: ETM to SMM 1e-13).

**Both members semi-infinite is another problem, and it is refused where it has to be.** Two
lossless half-spaces that are each other's negation, with nothing between them but uniform layers of
the two media, have no scattering matrix at all: the single interface's pole at every evanescent
`k_par` is the whole stack's (B. Gralak and D. Maystre, *C. R. Physique* **13**, 786 (2012); M.
Cassier and P. Joly, arXiv:2504.00235 (2025)), and a layer of either medium only moves it (a layer
of `(-eps, -mu)` cancels an equal thickness of `(eps, mu)`). Neither algorithm answered it -- NumPy
raised `LinAlgError` without a layer, and with layers SMM returned evanescent amplitudes that were
round-off -- so the pair is refused before either runs, with the reason and its sources, wherever
the truncation retains an evanescent order. A truncation of propagating orders only never meets the
pole: uniform layers couple no two orders, every retained order is matched, and both algorithms
solve it, `r = 0` and `t = 1`. [`negative-index-media.md`](negative-index-media.md) §9 has the
measurements.

### SMM's gap: a floor that was not a label

Written 2026-10-09. NumPy, float64. Every number here is printed by
[`studies/rcwa/smm_gap_waves/smm_gap_waves.py`](../../../studies/rcwa/smm_gap_waves/smm_gap_waves.py).

A seeded sweep after this section landed found SMM losing digits ETM kept, on patterned
double-negative TM gratings at a *real* angle -- so not §10's complex `k_par`. The *floor* of a
solve is the nonlinear part of its response to a 1e-14 relative nudge of `theta`,
`max |d14 - d12/100|` over every amplitude, `dN` the change under a `10**-N` nudge: what is left
once the linear response is taken out is rounding. Grating A -- `eps = -1.68`, `mu = -0.54+0.05i`
on 5 of 20 pixels of a 432 nm cell, `eps = 1.69` on the rest, 299 nm thick, 1089 nm, `n = 1.5`
below, `truncation_order = 22`, `theta = 0.0963` -- had an SMM floor of 4.5e-10 against ETM's
1.3e-13. TE was clean; TM, conical and 2D were not.

**It was the gap, not the labels.** Three mechanisms were candidates: the gap SMM joins layers
through, the flux tie `power_down_labels` breaks (a flux near `_FLUX_FLAT`), and Li's inverse
rule where `1/eps` changes sign. Each was swapped out alone, on the gap SMM had then:

| floor | ETM | SMM | `_FLUX_FLAT` 1e-6, 1e-9, 1e-15 | gap's `kz/eps` x10 | x0.1 | Laurent: ETM / SMM | SMM, today's gap |
|---|---|---|---|---|---|---|---|
| A | 1.3e-13 | 4.5e-10 | 4.5e-10 | 1.8e-11 | 1.3e-09 | 1.2e-13 / 5.4e-11 | 1.1e-13 |
| B, 100 nm at 1000 nm | 6.6e-15 | 1.1e-10 | 1.1e-10 | 7.7e-12 | 1.5e-09 | 1.0e-14 / 1.3e-11 | 8.6e-15 |
| C, 14 of 20 pixels | 1.5e-14 | 6.8e-11 | 6.8e-11 | 2.2e-12 | 6.0e-10 | 1.9e-14 / 2.6e-12 | 2.9e-14 |
| D, lossless `(-3.55, -1.41)` beside 3.64 | 6.2e-13 | 9.0e-12 | 9.0e-12 | 1.5e-12 | 4.5e-11 | 1.6e-15 / 1.2e-14 | 4.9e-13 |

The flux threshold moved no floor, to the bit: SMM lets the flux break only the tie of a mode
whose `Re(q)` is flat, and no such mode sat near the threshold. Laurent's rule left SMM's excess
in place (A: 5.4e-11), so the inverse rule is not the difference between the algorithms; on D it
removes a floor both of them have, which is another matter ([below](#what-it-does-not-cover)).
The gap's p impedance moved SMM's floor by about the factor it was scaled by.

**Why the gap.** SMM joins layers through a gap of zero thickness, which cancels from every exact
answer whatever its waves are. Until 2026-10-09 it was `eps = 1 + k_par**2`, `mu = 1`, `kz = 1`:
s admittance `kz/mu = 1`, p impedance `kz/eps = 1/(1 + k_par**2)`. A layer sits between two gaps,
and a mode whose own `kz/eps` differs from the gap's by a ratio `M` is nearly totally reflected
at both: the gap-embedded layer matrix carries a transmission of order `1/M`, the star product
recovers the physical one by summing bounces with what is below, and rounding grows by about `M`.
An evanescent mode is damped across the layer and carries none of it; a propagating one does. An
ordinary layer has propagating modes only at `|k_par| < n`, where `1/(1 + k_par**2)` is not far
from `kz/eps`. A layer that sets negative permittivity beside positive also has *propagating*
high-order modes, plasmonic and backward, whose `kz/eps` grows like `|k_par|`: A's reach
`q = 0.12-16.6i` with `|kx|` up to 55.6, where the gap's p impedance had fallen to 1/3087. ETM
never meets the gap. Nothing double-negative is needed: lossless metal TM gratings (`mu = 1`) stood
up to 8.6e-10 off ETM. Loss damps those modes; lossy metals were clean.

**The gap now.** `scattering._gap_waves` gives both polarizations `sqrt(1 + |k_par|**2)`, as the s
admittance and as the p impedance. It grows like `|k_par|`, as every medium's high-order waves do.
It is never zero, which is what `kz = 1` was for, so the gap's `W` and `V` always invert. It is
real, so the gap's downward wave carries power down and the argument [above](#what-went-wrong) --
no mode labelled by its power can make `A` singular -- holds as it did. And `|k_par|` keeps it
real at a complex `k_par`, where `1 + k_par**2` vanished at `k_par = +-i`: at `theta = i*asinh(1)`
the old gap gave non-finite efficiencies on the TM and conical paths, and today's agrees with
ETM to 5.1e-16 and 2.7e-15. Median / worst over random scenes:

| scenes | ETM floor | SMM floor, old gap | today's | SMM off ETM, old gap | today's |
|---|---|---|---|---|---|
| 40 TM gratings of the sweep's double negative | 3.6e-14 / 8.7e-13 | 7.6e-13 / **5.5e-09** | 3.8e-14 / 8.7e-13 | 4.8e-13 / **3.4e-09** | 1.7e-15 / 6.4e-14 |
| 12 double negatives, TE / TM / conical | 2.0e-14 / 2.3e-13 | 5.2e-14 / 1.1e-12 | 1.7e-14 / 2.4e-13 | 4.8e-14 / 8.1e-13 | 4.3e-15 / 2.0e-14 |
| 12 double negatives, 2D | 1.4e-13 / 2.5e-10 | 3.2e-13 / 2.5e-10 | 1.5e-13 / 2.5e-10 | 2.7e-13 / 1.3e-11 | 2.1e-14 / 3.8e-13 |
| 12 lossless metal gratings, TM | 2.8e-14 / 9.3e-14 | 7.5e-14 / **1.1e-09** | 2.7e-14 / 2.2e-13 | 3.8e-14 / **8.6e-10** | 2.1e-15 / 7.4e-14 |
| 12 lossy metal gratings, TM | 2.0e-14 / 7.0e-14 | 2.5e-14 / 1.1e-13 | 2.0e-14 / 6.9e-14 | 3.5e-15 / 9.1e-14 | 6.9e-16 / 3.3e-15 |
| 12 `eps = 9..16` gratings, TM | 9.2e-15 / 1.4e-13 | 8.9e-15 / 1.4e-13 | 8.8e-15 / 1.4e-13 | 1.1e-15 / 1.0e-14 | 1.3e-15 / 4.4e-15 |
| 12 lossy dielectric gratings, TM | 4.9e-15 / 6.9e-14 | 4.7e-15 / 6.6e-14 | 5.0e-15 / 6.9e-14 | 4.9e-16 / 2.4e-15 | 4.3e-16 / 1.3e-15 |
| 12 stacks of 2 to 20 um layers, TM | 3.1e-13 / 5.5e-12 | 3.2e-13 / 5.5e-12 | 3.1e-13 / 5.5e-12 | 8.6e-16 / 1.1e-14 | 4.6e-16 / 1.8e-15 |
| 12 at truncation 25 to 40, TM | 9.7e-14 / 3.9e-13 | 9.7e-14 / 4.0e-13 | 9.7e-14 / 3.9e-13 | 3.6e-15 / 2.5e-14 | 1.2e-15 / 2.9e-15 |

Of the 40, 10 had an SMM floor above 1e-11 and 24 one above ten times ETM's; today, none. The 2D
row's worst floor, 2.5e-10, is ETM's own and both algorithms share it.

**What it costs.** Near a layer mode's cutoff, `q -> 0`, the mode's `kz/eps` goes to zero, and a
larger gap impedance is a larger mismatch. On high-index gratings swept to within 1e-8 of a
crossing (`q**2` of 5e-8 to 8e-8), SMM's floor went from 1.4e-14 to 1.2e-13 (TM, `eps = 4`) and
from 1.4e-13 to 2.1e-13 (TE, `eps = 12`); at `eps = 12` in TM it fell, 1.5e-13 to 5.6e-14. ETM's
floor there is 1.3e-14 to 5.2e-14. Further from the crossing (`q**2` of 5e-6 and more) the two
gaps' floors differ by at most 5e-15.

**Every SMM answer moved, by rounding.** The gap is a gauge: with both its waves scaled by 2.7
the observables moved at most 4.1e-15 and the whole-stack blocks 3.6e-15 to 7.0e-15, on a TM, a
conical and a 2D stack, while a gap-embedded layer block moved 0.44 to 0.80 of its own size.
Develop's gap is restored in the study (and in the tests' controls) as `(1, 1/(1 + k_par**2))`,
and that control is develop to the byte on 24 of 24 arrays of the TE, TM, conical and 2D paths lit
from either side; against develop, today's gap moved those amplitudes by up to 1.7e-10, which
was develop's error. `tests/rcwa/test_scattering_core.py::test_negative_permittivity_is_no_harder_for_smm_than_for_etm`
pins SMM to ETM within 1e-13 on a TM, a conical and a 2D double-negative grating and a lossless
metal one, where develop's gap stood 4.4e-11 to 1.0e-10 off, and
`::test_the_gap_has_waves_at_an_imaginary_k_par` the `theta = i*asinh(1)` scenes; each has the
control that restores develop's gap and must break it.

### What it does not cover

* **At and near normal incidence, a lossless double negative beside an ordinary region can be
  numerically singular on both algorithms.** Three of the 86 normal-incidence scenes above
  disagree by 2e-07 to 1.4e-03, identically before and after this section. Two of them fall below
  1e-9 at `theta = 1e-9` while the amplitudes themselves jump (0.97 to 0.73, 3.5 to 0.77): a
  nearly defective pair of modes at `kx = 0`. The third, a lossless `(-2, -1)` layer patterned
  with a metal, stays 6.9e-05 apart up to 1e-6 rad off the normal and is 5.6e-10 apart at 1e-4,
  also identically before and after. Not a labelling question, and not caught by `auto_detune`,
  since nothing raises. (Measured on the gap of 2026-10-04 and not rebuilt since: random
  `(-2, -1)` layers patterned with metals away from half fill stood within 8.4e-13 of ETM at
  `theta = 0`, 1e-6 and 1e-4 on that gap and within 1.4e-13 on today's.)
* **Lossless mixtures of exact opposites at exactly half fill** -- `(-2, -1)` beside `(2, 1.5)`,
  fill 0.5, on the conical path -- put the cell average of `1/eps` (and of `eps`) at zero, so
  Li's `[[1/eps]]` (and Laurent's `[[eps]]`) is singular to rounding and puts eigenvalues near
  `1e9` in the second mode family. Neither algorithm answers there. This section measured 1e-11 to
  1.5e-10 between them on its scenes; over 32 rebuilt ones they stood up to 1.8e-05 apart at
  truncation 5 and 1.9e-03 at 10 (2.0e-04 and 9.0e-02 on the gap before 2026-10-09). The
  amplitudes swing by a factor of three with `theta` at 1e-9. Moving the fill to 8/20 or the
  positive permittivity to 2.2 brings them to 9.6e-13 at truncation 10, and 1e-6 of loss to
  4.2e-12 (5.1e-13 at truncation 5).
* **Li's inverse rule on a lossless high-contrast mixture** can leave a floor both algorithms
  share: D of [SMM's gap](#smms-gap-a-floor-that-was-not-a-label), 6.2e-13 on ETM and 4.9e-13 on
  SMM, is 1.6e-15 on ETM under `factorization='laurent'`. Not a connecting-algorithm question.
* **Anisotropic double negatives** count only when every lab-frame diagonal entry of both
  tensors is negative; a hyperbolic layer keeps Maystre's labels -- unless it is rotated so that
  its lab-frame diagonal is all negative, which the test reads as a double negative. So do its backward modes, if it has any,
  and so does any ordinary layer -- a plasmonic grating, say -- whose modes run backward: the
  per-mode rule is only switched on where a double negative was named.
* **An active double-negative layer** is labelled like a passive one. Unlike a half-space it is
  not refused: a finite layer keeps both roots, and only the conditioning depends on the choice.

## References

- M. G. Moharam, D. A. Pommet, E. B. Grann and T. K. Gaylord, "Stable implementation of the
  rigorous coupled-wave analysis for surface-relief gratings: enhanced transmittance matrix
  approach", *J. Opt. Soc. Am. A* **12**(5), 1077 (1995).
- L. Li, "Formulation and comparison of two recursive matrix algorithms for modeling layered
  diffraction gratings", *J. Opt. Soc. Am. A* **13**(5), 1024 (1996).
- R. Redheffer, "Difference equations and functional equations in transmission-line theory",
  in *Modern Mathematics for the Engineer*, McGraw-Hill (1961).
- V. G. Veselago, "The electrodynamics of substances with simultaneously negative values of
  epsilon and mu", *Sov. Phys. Usp.* **10**(4), 509 (1968).
- J. B. Pendry, "Negative refraction makes a perfect lens", *Phys. Rev. Lett.* **85**(18), 3966
  (2000).
- D. R. Smith, D. Schurig, M. Rosenbluth, S. Schultz, S. A. Ramakrishna and J. B. Pendry,
  "Limitations on subdiffraction imaging with a negative refractive index slab", *Appl. Phys.
  Lett.* **82**(10), 1506 (2003).
- J. B. Pendry and S. A. Ramakrishna, "Focusing light using negative refraction", *J. Phys.:
  Condens. Matter* **15**, 6345 (2003).
- B. Gralak and D. Maystre, "Negative index materials and time-harmonic electromagnetic field",
  *C. R. Physique* **13**, 786 (2012).
- Y. Shiloach and U. Vishkin, "An O(log n) parallel connectivity algorithm", *J. Algorithms*
  **3**, 57 (1982).
- V. Mehrmann and F. Poloni, "Doubling algorithms with permuted Lagrangian graph bases",
  *SIAM J. Matrix Anal. Appl.* **33**(3), 780 (2012), doi:10.1137/110850773.
- M. Cassier and P. Joly, "An operator approach to the analysis of electromagnetic wave
  propagation in dispersive media. Part 2: transmission problems", arXiv:2504.00235 (2025).
