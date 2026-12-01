# Known limits of the normal field

> **Historical API:** snippets and descriptions using `wavebit.compat` on this page require a historical checkout.
> The namespace is absent from current installations; the pre-retirement baseline is
> [revision `3c8a50f8`](https://github.com/fieldalgo/wavebit/tree/3c8a50f8a6506240169538957e99648a4b18ca3a).
> Reproduce recorded experiments with their own cited commit and environment; their measurements have not been rerun.


Written: 2026-09-03. Measured on CPU, NumPy backend, float64, unless a row says otherwise.

This file collects the places where a normal-vector field this solver builds is **knowingly not
the field the geometry implies**. Each entry says what is wrong, how far wrong, how to tell
whether a given scene is affected, and what to do instead. It exists so that a number that moves
for one of these reasons can be recognised as such rather than chased.

The normal field is a **geometry** quantity: it says which direction is perpendicular to the
nearest material interface at each sample point, and the factorization uses it to decide how much
of Li's inverse rule to apply along which direction. It never enters the permittivity
coefficients. That is what makes every defect in this file quiet — `R + T` conserves, nothing
raises, and the only symptom is convergence that looks like a property of the modeling path.
See `parametric-modeling.md` and `nvf-normal-methods.md` for the constructions themselves.
§9 is the case table: every scene the piece field was designed on, lettered A to L, with its
status as of 2026-09-11 and where it is measured.


## 1. Polygon internal and periodic seams — FIXED (2026-09-07)

The resolved polygon route now extracts **actual interface intervals** before building its
nearest-boundary-point field. Previously `conv_mats` flattened every region's loops and lost
the material labels. A clockwise hole and the inclusion filling it were both distance
candidates even when their materials were equal. A face against its periodic image survived
for the same reason. Removing either seam only in a band around it would still leave the
wrong nearest boundary in the cell interior.

`interfaces.plan_interfaces` instead partitions each edge at the endpoints of every
collinear overlap, including translated edges. It sums oriented coverage **per region** before
assigning the left and right material. This also cancels zero-area out-and-back spurs in a
clipper contour: an opposed spur must not erase a third, genuine exterior edge. The frozen plan holds source-edge and endpoint
references, neighbor-region indices, the reduced-basis image offsets, and bounded image groups.
`replay_interfaces` recomputes the interval endpoints from traced vertices and the traced
lattice, then compares the values on the two sides. Equal values exclude the entire interval
from the distance minimum at **every** sample. Unequal values retain it. Since 2026-09-13,
the production extension also uses a continuous contrast weight; see section 1a below.
The binary mask remains available to the legacy nearest-interface probes. Uncovered intervals
compare against the background. The comparison includes the imaginary part of a lossy value.
The permeability pass uses the same geometry record with `mu_value` in the material slots;
`mu=None` consequently means 1, rather than a different physical permeability.

This is not a whole-edge mask. On the 700-high, 500-wide box in a cell with
`a1=(700,0), a2=(200,700)`, each horizontal face loses only its 300-unit shared run and keeps
its exposed 200-unit end. Multiple covering images partition the same edge before equality
is evaluated. An empty interface set returns `(1,0)`; a closed periodic set of parallel
interfaces has its exact line normal, including at the artificial segment joins of a grating.

The periodic distance search is bounded by the edges' fractional extents, rather than an
assumption that 3x3 images suffice for arbitrary segments. A second, conservative distance
bound drops impossible **segment/image combinations** so a long edge does not multiply every
small curved facet's cost. Sample folding, frozen basis-reduction replay, and the JAX
`scan`/`checkpoint` body remain in use.

There was a second representation dependence: one loop used centered Fourier quadrature,
while several loops used the original grid. Even after seam removal, an off-center inclusion
therefore changed the matrices merely by being painted before or after its host. The resolved
route now centers the **unwrapped painted union's area centroid** and applies the shift
phase for every partition count. One canonical, oriented representative of each unwrapped
exterior interval contributes to that centroid; internal cuts and spurs cancel structurally
before the floating-point sum. Periodic abutting faces still belong to this unwrapped area
integral even though they may be absent from the normal field. This is a common quadrature convention, not a change to the
permittivity transform or a claim that off-interface extensions are unique.

The closed form got the same convention on 2026-09-11. A layer of several disjoint shapes
used to be sampled where it sat, so the un-phased projector coefficients of two 250 x 300
boxes spread 1.074e-2 / 4.056e-3 / 1.592e-3 over sub-pixel translations at `shape_nvf_grid_size`
64 / 128 / 256 and `sum(T)` by 1.242e-3 / 6.395e-4 / 1.560e-4; `parametric.normal_projector_coeffs`
now builds the layer with its first shape at the centre of the cell and the others at their
offsets from it, and carries it by the phase, and both rows are at rounding (3e-17, 3e-13;
`studies/rcwa/nvf_placement_spread/nvf_placement_spread.py`). The first shape, not the area centroid the polygon route
anchors a painted union on: the centroid of unfolded centres moves by a fraction of the period
when one shape is named a period over, so the same torus structure was sampled at a different
offset and the case-G total moved 3.2e-5 where 1e-9 is promised; folding the centres instead
puts a step of that size wherever a shape crosses the fold line; and no continuous,
translation-equivariant, period-invariant centre of several points on a torus exists (two
shapes half a period apart have no canonical midpoint). One shape's centre shifts by a lattice
vector or not at all, which the fold and the periodic grid cannot see, so periodicity and
continuity both survive. Moving one shape alone is not made exact by this -- its staircase
moves against the grid as it always did, and leaves a sampling ripple across a pixel of about
five times the legitimate change over that pixel: 1.2e-3 / 7.9e-4 / 1.6e-4 in the largest
coefficient at `shape_nvf_grid_size` 64 / 256 / 1024, against 2.1e-4 / 1.7e-4 / 7.9e-5, which is what
`shape_nvf_grid_size` is for. In the total at the default grid it is small: moving one of the two boxes
across one 1024-grid pixel changes `sum(T)` by 1.3e-3, monotonically, and the difference
between the 1024 and 2048 grids varies by 1.5e-5 along the way -- about 1% of the change.

**The unsampled projector is not the cure, measured.** Exact Fourier coefficients exist for a
field that is piecewise constant on polygons; the blend is not, and the field that nearly is --
the nearest-interface extension the polygon route samples, constant on each edge's Voronoi
region and radial on each vertex's -- carries a value step at every same-material merge. As
two 250 x 300 boxes close from a gap of 20 to 0.01, the blend's coefficients approach the
merged 500 x 300 box's (largest deviation 0.081 -> 0.027, reaching 0.024 at contact, which is
case D's split-spelling residual), while the nearest-point field's deviation plateaus at 0.086,
at `shape_nvf_grid_size` 256 and again at 512 so it is not sampling: the gap face's Voronoi cell is a
triangle of a quarter of the box reading `n = +-x` until the face dies. The pair records of
`_piece_field` exist to remove exactly that step. The Voronoi regions are also not polygons in
general -- the bisector between a vertex and a non-adjacent edge is a parabola, so the polygon
transform would not cover them either. The extension stays and only its sampling origin moved.

**Regression evidence.** `tests/rcwa/test_polygon_interfaces.py` covers nested and partial overlap,
a hand-written union contour over the whole cell, different and lossy materials, x/y exchange,
rotation with the cell, partial periodic contact on positive and negative shear, long segments
against a much larger image set, multi-image face coverage, zero-area spurs, three-material
contacts, empty interfaces, the epsilon/mu split, frozen JIT and
geometry/material derivatives, and changed-contact staleness. It also replaces the production
contrast weights with ones
as a negative control. The original 400-square / rotated 200-square reproducer on a 700-square
cell retains its raw-loop control: the old `nnT` differs by 0.5 on more than 17% of the 128x128
samples; the actual-interface field matches the outer contour throughout the cell. Before the
fix, the two initial matrix regressions failed (maximum nested-order matrix difference
0.02271616, and cross-component magnitude 0.01149332 in the spanning case).

A 350-wide grating with an internal same-material cutter is additionally checked against
integrated raster Li factorization at orders 1, 3, and 5. At each order, `(n,0)` and `(n,n)`
transmission agree to the test's 2e-11 absolute tolerance, as does the Li result. This is an
exact 1D invariant and an order-for-order check, not a convergence claim for resonant 2D
geometries. The 1e-5 transverse-order violations this section recorded before the fix described the old field.

The reduced-basis regression now checks its two-bar layer against a separately written
500x300 union contour instead of pinning the old internal-seam field's transmission.
The even respelling remains bit-identical. Odd respellings use a different Fourier quadrature
grid: the k=0 versus k=1 gap is 1.11589e-3 at grid 64 and 9.19375e-5 at grid 128, more than
an order smaller (1.51224e-5 at grid 256). Each spelling is also checked against its own independent union contour to
1e-12. The former 2e-4 allowance was measured on the defective field, not a basis-invariance
bound. This is quadrature convergence at a fixed RCWA order set.

**Still outside this fix.** Oversized/interpenetrating periodic shapes remain subject to the
existing geometry refusals: extracting normals does not implement a periodic painting union
for the material Fourier transform. Corners and medial-axis ties need not have a unique normal
or derivative. Frozen topology must be rechecked eagerly when geometry changes; JIT replay
assumes that topology still fits. Resonant truncation convergence and contact cusp/ramp
behavior in the parametric builder remain open. The separate `solve_field` string pytree
issue is fixed in §8d.


### 1a. Painted material-equality limit (2026-09-13)

**Historical construction:** this section records the earlier nearest-interface material weighting. The current scalar painted extension is the boundary integral in §1c; its positive contrast weighting retains the material-equality limit.

Removing an interval only at exact material equality created a finite step in the
default painted extension. An arbitrarily weak internal interface still owned its
whole nearest-point region until the two materials became equal. The exact material
Fourier coefficients themselves were continuous.

The production field now uses each interval's live relative contrast
`c = abs(eps_left-eps_right)/(abs(eps_left)+abs(eps_right))`, with zero for two
zero values. For each unordered pair of region labels, retain its nearest point:
a farther interval of the same contrast cannot contribute to the envelope below.
Order these candidates by geometric distance, and let `a_i = c_i^4/d_i^4`.
The positive increments of the prefix maximum of `a_i`, divided by its final
maximum, are the weights of the nearest-point normal vectors. An equivalent
description is averaging the nearest candidate over all influence thresholds.
Distances are scaled by their minimum before taking powers, avoiding poles in
the actual arithmetic; on an interface only coincident candidates contribute.
Normalize the resulting real vector and form its rank-one projector. (Since 2026-10-15 the
candidates' projectors are averaged rather than their vectors, and every nearest choice is
averaged over half a sample step: §1b.)

Equal nonzero contrasts recover the existing nearest-point projector. An invisible
interval contributes zero throughout the cell, so equal-material partitions and
their common centroid convention remain invariant. A weak interval loses its
influence with material contrast away from its interface. The same construction
uses the full complex material difference, retains real projector arrays, and
transports under physical rotations and reflections. It adds no material ranking
or discrete equality-dependent choice of extension. Candidates sharing a foot
point carry the same vector; their tie order cannot change the weighted sum.

The `painted` section of `studies/rcwa/nvf_seam_contrast/nvf_seam_contrast.py` reproduces the change on
two 300-square boxes centered at x = -150 and +150, each rotated by 0.3 radians.
They overlap. Other settings match section 8e, with order 4. The table gives
`T(base + delta*direction | base) - T(base | base)` at normal grid 128.

| base, direction | old, delta=1e-7 | new, delta=1e-5 | new, delta=1e-7 |
| --- | ---: | ---: | ---: |
| 9, 1 | -1.70284e-3 | +2.29905e-7 | +2.29904e-9 |
| 4+0.4i, i | -2.99729e-4 | -2.84151e-6 | -2.84152e-8 |
| -4+0.3i, 1 | -1.34443e-3 | +3.47185e-7 | +3.47200e-9 |

The 64 and 256 grids show the same removal of a fixed material-equality step.
The before/after runs are recorded with source hashes in the existing result log.
`test_painted_material_continuity.py` checks the material ramps, exact interface
normals, the projector's trace and eigenvalues (its rank, one, until §1b), rotation/reflection,
passivity, chunking and JAX/Torch derivatives. Existing tests retain independent union contours, 1D Li invariants,
painted geometry gradients and periodic-basis mutation controls. The close-mode
derivative exposed by this extension also required the separate
[eigenvalue reciprocal correction](nvf-scattering-doubling.md).

This fixes the recorded equality step, not every regularity or accuracy problem.
Nearest-point switches at medial axes and a zero-vector tie remained, until §1b. At a sample
exactly on an interface that disappears, the normal field itself need not have a
pointwise material limit. Complex or metallic optical convergence is not inferred
from these material ramps, energy balance or representation invariants.

### 1b. Medial-axis switches averaged at the sample spacing — FIXED (2026-10-15)

**Historical construction:** the scalar interval average described here was replaced by the boundary integral in §1c on 2026-11-13. The measurements below describe that earlier extension.

**Status: fixed** for the painted scalar route; the tensor shapes keep §1a's field
(`average=False`, below). §1a chose its candidates hard: within each pair of region labels the
nearest interval, and across pairs the nearest of the influential ones. Both choices switch across
a medial axis, where the direction turns by up to a right angle, and a shape parameter moves the
switch. Every normal-grid sample a switch crossed therefore stepped, and autodiff of the sampled
field saw none of the steps -- only the smooth part of the field around them. Pointwise, autodiff
and a sub-pixel central difference agree on such a field by construction; integrated across a
window several pixels wide, the derivative fell short of the change by the steps' share. Every
painted layer and every `rcwa.Polygon` had it.

**The construction** (`boundary.material_projector_fields`). Every hard choice is a soft minimum
over half the longer sample step `w`, read on the reduced basis (`_SWITCH_WIDTH`,
`_sample_spacing`). A candidate weighs `exp(-b / w)`, where `b` is its distance to its bisector with
the nearest candidate, to first order: the gap between their distances over the norm of the
difference of their directions. The nearest weighs one. What is averaged is the projector `u u^T`,
never the vector, and the threshold average of §1a becomes `sum_j (I_j - I_{j+1}) S_j / I_1`, with
`S_j` the averaged projector of the `j` most influential pairs. Strengths, ordering, the
on-interface pole, the parallel-interface line normal and the zero-strength rule are §1a's.

**What it bought.** `studies/rcwa/painted_switch_average/painted_switch_average.py` section 1: the
derivative integrated across a window against the change of the observable across it, as
`(integral - change) / change`, against a `git archive` of the solver before the change: release
0.0.3 (`v0.0.3`; the record's run archived `3d20221b`, whose `src/` differs from it only in the
version string).
Total transmission across four pixels of the 128 grid at eight samples a pixel (s, theta 0.35, phi
0.6), or, for the second L -- 250 x 200 nm with 90 nm arms, turned by 0.3 rad, permittivity 5.76,
600 nm thick, on glass and lit from it at 633 nm with polarization (1, i) -- its zeroth transmitted
order across 4 nm at 61 samples:

| window | grid | orders | before | now |
| --- | ---: | ---: | ---: | ---: |
| tilted L, reflex vertex x | 64 / 128 / 256 / 512 | (3, 3) | -16% / -11% / -9.0% / -9.7% | -0.22% / -0.15% / -0.24% / +0.11% |
| tilted L, reflex vertex x | 128 | (6, 6) / (9, 9) | -6.9% / -3.5% | +0.055% / -0.078% |
| rectangle as corners, corner 3 x | 64 / 128 / 256 | (3, 3) | +17% / +13% / +13.5% | +0.014% / +0.001% / +0.007% |
| rotated rectangle painted under a second one, cx | 64 / 128 / 256 | (3, 3) | +18% / +19% / +19.5% | -0.045% / -0.12% / -0.22% |
| L on glass, zeroth order, reflex vertex x | 256 | (3, 3) / (6, 6) | -89% / -35% | +0.25% / -0.24% |

Section 4: a square sitting on its own medial axis (its diagonals through the samples of a 128
grid) read a central difference of 0.144 / 0.261 / 0.146 / 0.146 / 0.146 at `h` = 1e-3 to 1e-7 --
a step straddled at 1e-4 -- and reads 0.1476 / 0.1478 / 0.1477 / 0.1477 / 0.1477.

**Two rejected averages** (section 5, at the shipped half step):

- *Signed vectors.* The direction from an interface toward the sample turns over as the sample
  crosses the interface. Averaged as vectors, a corner's two directions sum differently on the two
  sides of the interface wherever both carry weight, and the sample steps as the edge sweeps across
  it. The painted pair's window then misses 0.68% (0.12% averaged as projectors), and the
  axis-aligned L below reads 0.451701 at grid 1024, 3.5e-4 above its limit.
- *The plain distance gap.* Beside a corner the corner point and the edge next to it are almost
  equidistant over a strip `sqrt(d w)` wide, where the field is continuous and needs no average.
  Averaged on the gap, the corner leaks into that strip on one side, a first-order bias in `w`: the
  same L reads 0.451469 at grid 1024, three times the bisector distance's distance from the limit.
  The bisector distance over that strip is half the distance along the edge, so the strip is a
  sample wide.

**What it cost.**

- *Rank.* Inside a switch, and wherever two pairs of unequal contrast both carry influence, the
  projector is a convex combination of dyads: real, symmetric, of unit trace and rank two (section
  3: trace to 9e-16, both eigenvalues in [0, 1]) -- the average a pixel straddling the switch would
  see. On the painted pair the rank-two share falls from 0.90 of the samples at grid 64 to 0.28 at
  1024, toward the mixing regions' own share. The factorization reads the three components
  linearly.
- *One pair, or pairs of equal contrast: the same limit, approached smoothly* (section 2). On the
  axis-aligned L at normal incidence near a resonance -- the scene
  `test_the_default_solve_lands_on_an_exact_pixel_li_reference` holds -- total transmission at
  orders (4, 4) reads 0.4514497 / 0.4513898 / 0.4513681 / 0.4513575 at grids 512 / 1024 / 2048 /
  4096, monotone, where the hard field read 0.4514323 / 0.4513060 / 0.4512489 / 0.4513198; at
  orders (8, 8), 0.4509134 / 0.4509167 / 0.4509231 / 0.4509253 against 0.4509464 / 0.4509168 /
  0.4509076 / 0.4509221. The two meet within the hard field's own scatter between grids, and the
  test's exact-pixel Li reference still holds.
- *Unequal pairs: a different extension where they mix.* The hard field summed the pairs' signed
  vectors and formed one projector; the projectors are averaged now. They differ only where a
  weaker pair is nearer than a stronger one, by a grid-independent amount that falls with the
  truncation order: the painted pair reads -4.9e-5 against the hard field at orders (4, 4) and
  +1.5e-5 at (8, 8) at every grid; two overlapping boxes of 4 and 4.84, +6.8e-7 and +3.1e-6 at grid
  1024. Against Li's rule on a raster that draws an axis-aligned painted pair (6.25 under 3)
  exactly, at the same orders, neither field is the nearer one: the averaged field reads -2.9e-4,
  -2.6e-4, -2.1e-4, +7.7e-5 and -2.3e-5 from Li at orders 4 to 12, the hard one -1.7e-4, -2.9e-4,
  -2.0e-4, +1.0e-4 and -6.7e-6.
- *A straight interface under two labels is visible, falling about tenfold per fourfold grid.*
  The hard field could not see where the clipper split a straight interface; the average sees a
  split where the interface passes from one material pair to another, within a sample of the
  split point. Two overlapping boxes of one material arrive under two region labels, so the box
  they make no longer reads the same matrices to rounding: 4.3e-4, 4.3e-5 and 3.0e-6 at grids
  64, 256 and 1024 (section 3, rerun 2026-10-16; the record's run read 1.3e-3, 1.2e-4 and
  8.1e-6, see next).
- *A split within a pair is no corner* (fixed 2026-10-16, `boundary._continued_endpoints`).
  The clipper also hands one pair's straight interface in pieces -- split where a hidden
  outline crossed it, a painted sliver's edge three times, once reversed -- and the average as
  first written weighed every piece's endpoint as a candidate: a sample past the split along
  the interface saw the piece's endpoint, at a distance exceeding the perpendicular one by
  second order in the overhang but with a direction tilted by it, at weight `exp(-s / 2w)` for
  overhang `s` -- order one within two samples of every split, tripled by the repeats. On three
  axis-aligned rectangles of unequal contrast (`tests/rcwa/test_fit_geometry.py`'s design, a
  0.5 nm painted sliver at each contact, `shape_nvf_grid_size` 16, orders (1, 1)) the sampled
  field lost the structure's mirror symmetry and `sum(T)` read 0.63 / 0.68 / 0.14 / 0.35 / 0.11
  at widths 1.21 to 1.30, where the hard field reads 0.27 to 0.28 and the averaged field at
  grid 256 reads 0.18 to 0.27. An endpoint that another interval of the same pair runs straight
  through, and a repeat of an earlier interval, are no candidates now, not even the nearest
  (the continuation's foot is at least as near, and the same point where they meet), so the
  pair's distance is unchanged and no tie between copies is left to an ulp. The field is
  mirror-symmetric again (6e-9 at the samples farthest from the shapes, where the planned image
  rings of the two edges differ in which copies they carry at weights `exp(-18)`), and the
  two-boxes identity above tightened threefold. Zeroing the *other* pair's candidate at a
  junction as well was tried and withdrawn: two pairs meeting at one point sit at one distance
  to rounding, so the zero came and went with an ulp (a 6e-5 spike in `sum(T)` at one width in
  2e-7), and across the junction's perpendicular it would have stepped by the two pairs' own
  mixing.
- *A third candidate* is weighed against the nearest, which itself switches: within about a sample
  of a point where three candidates meet, that weight can still step. The windows above include it.
  Measured 2026-10-21 (`fc040e4`, NumPy) on the case that shows it most plainly, one
  interface pair: a square polygon of permittivity 9, 0.2 on a side, alone in a unit cell (orders
  (3, 3), grid 128, s light at theta 0.2 and wavelength 1.3). On its diagonals the two nearest
  edges tie exactly, `argmin` picks one with the last bit of the vertices, and the other two
  edges -- opposite and perpendicular to the one picked -- trade their weights. Moving the square
  rigidly by 1e-9 moves only those vertex bits (at most 3.3e-16 after centring), yet `xx` steps
  between 0.476 and 0.524 at the nine samples near the centre, where all four edges are within
  a few widths, and by 1e-6 to 1e-4 along the rest of the diagonals; `sum(T)` steps by 4.6e-8,
  and by 9.2e-8 for a shift of one period (an irregular quadrilateral: 3e-15). The step is a
  thousand times smaller than the same kind of scene's grid error (an L polygon moves 5.6e-5
  between grids 128 and 2048) and leaves the derivative alone (section 4's square). Two
  symmetric weights were tried and withdrawn: each interval weighed against the nearest *and* the
  second nearest, taking the larger distance past either bisector, and the same with the second
  term blended in by the second nearest's own weight. Both remove the step (at most 4e-15), but
  they change the extension wherever near-ties are common: by 1.6e-5 on that L at grid 128,
  shrinking with the grid to 6e-8 at 2048 onto the same limit, which the current field approaches
  slightly faster; and by 2.5e-4 / 1.6e-4 on a 256-gon over a rectangle at grids 128 / 256, where
  every facet's neighbours nearly tie. Neither is an improvement worth that, so the step stays.
  The cross-pair average has the same structure and was not measured (issue #36).

  **No longer reproduced (2026-11-21).** The step belonged to this interval average, which weighed each candidate against the one `argmin` picked. The boundary integral of §1c (`131afb25`) picks no reference: on `e11b057` the square above moves by at most 2.2e-15 for every shift listed. Three multi-material scenes with their cross-pair ties on samples (squares 0.25 on a side, two touching, one painted inside another, three in a row) stepped by 3e-9 to 2.7e-8 under the average, from both stages; on `e11b057` they move by at most 5.9e-15 for shifts from 1e-13 to 1e-7 and of one period. The last commit with the step is `131afb25`'s parent.
- *Time and memory.* The field at the default grid 1024 costs 1.8 to 2.3 times the hard one
  (section 6, NumPy: 6.6 s against 3.7 s on the tilted L's 96 interval images, 14.0 s against
  6.6 s on the painted pair's 176, 484 s against 215 s on a disc painted over a rectangle, whose
  256-gon makes 5920), and a whole solve 1.6 times at orders (4, 4) and (8, 8), 1.3 times at
  (12, 12). Under PyTorch's reverse mode each chunk of samples now runs under
  `torch.utils.checkpoint` (`boundary._chunked`): autograd otherwise keeps every chunk's
  (samples x intervals) temporaries at once. Measured once, outside the study, on one backward
  pass through the scene of `test_the_lifecycle_replays_moved_vertices_and_refuses_a_changed_painting`
  (the tilted L beside a circle, which this route draws as a 256-gon; orders (3, 3), grid 128): the
  averaged field unchecked passed 10 GB before the process was stopped; checkpointed it peaks at
  0.73 GB, against 3.1 GB for the hard field, which was never checkpointed, and takes 3.3 times as
  long (23 s against 7.1 s). At grid 64 the checkpointed gradient is the unchecked one, bit for
  bit.

**The tensor shapes keep the hard field.** `tensor_shapes._projector` passes `average=False`, which
is §1a's field bit for bit (`boundary._nearest_projector_fields`). Their curves are exact candidates,
one each, while the same curve drawn as a polygon is many intervals, and the average blurs a
polygon where its facets meet: averaged, the polygon route stopped converging onto the exact
curve, which `tests/rcwa/test_tensor_curve_normals.py` holds it to. Their derivatives keep the
steps on their polygonal pieces.

### 1c. Clipping-plan continuity through a boundary integral (2026-11-13)

Two defects affected overlapping polygonised curves. A short shared facet could be labelled as an exterior boundary because normalising its edge amplified endpoint rounding. The planner now tests transverse extent on the shorter edge and line displacement against the longer edge, with the existing spatial tolerance. Around rectangle angle 0.313 rad, this removes the alternating rectangle/background and rectangle/ellipse labels.

The previous scalar average also gave each interval a finite distance-based vote as its length vanished. The scalar painted route now integrates positive normal dyads over the actual material interfaces. For interval i, its weight is `contrast_i**4 * integral (1/r**2 - 1/R**2)**2 ds` over points with `r < R`, where r is distance from the sample and R is half the longest diagonal of the reduced cell (a property of how the cell is written: a supercell of the same structure has a larger R and a different field, §10; since 2026-11-29 `shape_normal_method='interfaces'` reads a measure without that radius, §1e, and since 2026-11-30 so do the default's painted layers and polygons, so no solve reads this weight any more). Divide the weighted sum of dyads by the total weight. The field is positive semidefinite with unit trace; it need not have rank one away from an interface.

Line integration makes straight subdivision additive and makes a disappearing interval contribute zero away from its endpoint. At an exact interface sample the inverse-distance pole selects its line normal; an endpoint owns half the pole so splitting at a sampled junction is also invariant. Corners and genuine material junctions need not have a unique physical normal. No finite interval-length cutoff is introduced.

The radial kernel and its first derivative vanish at R. Existing periodic image bounds include every interval within that support, so changing an image record does not truncate a nonzero contribution. An exact bounding-box exclusion avoids evaluating zero contributions. JAX uses a fixed-capacity gather and falls back to the full sum when it is exceeded; this does not limit the number of physical interfaces. Independent adaptive quadrature, periodic translation, straight subdivision, the support boundary and JAX value/shape-derivative comparisons exercise these rules in `tests/rcwa/test_integrated_normal.py`.

On NumPy the field is evaluated from live pairs only, with the same values bit for bit. Samples are taken in 8 x 8 tiles, whose boxes keep fewer intervals than runs of consecutive samples; within a tile only the (sample, interval) pairs inside the support are evaluated, each branch only where it is selected; and each row's sums rebuild NumPy's own pairwise summation tree around the live pairs, since a zero added to a partial sum changes nothing. Whether the installed NumPy still sums that way is checked once per interval count against `numpy.sum`; on a mismatch the dense evaluation runs. The repeat and continuation test that precedes it compares only endpoint-interval pairs whose boxes can meet. On two painted circles (radii 150 and 120 nm on a 600 nm cell, 8864 imaged intervals) a solve at the default grid 1024 took 236 to 248 s before and 95 to 102 s after at orders (3, 3) to (9, 9) on one Linux core, with byte-identical R and T arrays, and peak memory rose by 24 to 142 MB. The facing sub-intervals of a sliver below the blend width share each row's minimum and are summed in their own reduction, as in the dense evaluation; `tests/rcwa/test_integrated_normal_live_pairs.py` compares both against the dense evaluation with `array_equal`. JAX and PyTorch keep the dense evaluation.

A reproducible scene uses a 700 nm square cell, air above, epsilon 2.25 below, and a 300 nm layer with background epsilon 1. Paint a rectangle of size (420, 210) nm, centre (-60, 0) nm, angle 0.3 rad, epsilon 12.25, then an ellipse of radii (160, 100) nm, centre (90, 40) nm, angle -0.4 rad, epsilon 4. Use wavelength 900 nm, theta 0.2 rad, phi 0.3 rad, p polarisation and orders (4, 4). The tested plan changes are rectangle angle 0.30354672169878616 rad and ellipse centre x = 91.87187983049787 nm.

On normal grid 1024, Linux and float64, the transmission differences at offsets +/-1e-8 are 2.27e-10 for angle and 4.83e-13 for centre position. At +/-1e-10 they fall to 2.31e-12 and 2.04e-14, respectively. The JAX one-sided angle derivatives are 0.01132924 and 0.01137746; the centre derivatives are -2.419739e-5 and -2.428738e-5. Small slope kinks, about 0.43% and 0.37%, remain at these polygon-facet events. A projector-coefficient offset ladder from 1e-6 to 1e-10 converges to distinct one-sided slopes. Removing the finite value steps does not make the discretised objective globally C1; full-window derivative integration and resolution convergence remain separate checks.

With the same default grid and orders, 41-point Simpson integration of JAX derivatives across rectangle angle 0.3 +/- 0.02 rad gives 4.100232252e-4 against a transmission change of 4.107640908e-4 (0.180% relative error). Across ellipse centre x = 90 +/- 5 nm it gives -2.075338644e-4 against -2.072941870e-4 (0.116%). Both changes exceed 1e-4 and both errors meet the unchanged 1% criterion. Eleven points around angle 0.313 +/- 1e-5 rad have monotone transmission, one plan transition without alternating labels, and a largest-to-smallest derivative ratio of 1.00291. These measurements use Python 3.12, NumPy 2.5.1 and JAX 0.11.0 on Linux.

The two public regression cases require transmission differences below 1e-9 across offsets of +/-1e-8, followed by proportional decay at +/-1e-10, on normal grid 64. The independent exact-pixel Li comparison retains its original 2e-2 tolerance and improvement over Laurent. Tensor shape fields retain the nearest extension. The new scalar extension changes finite-order results, so convergence must be checked for each scene. Reprepare after a topology change; this repair does not promise differentiability through physical contact or eliminate polygon and normal-grid discretisation error.

### 1d. A closing sliver: facing intervals blended toward contact (2026-11-18)

Until 2026-11-18 the boundary integral of §1c stepped when a sliver of one region closed: a gap between two shapes, a shape meeting its own periodic image, or a slot in one shape. While the sliver was open, its two bounding intervals X|Y and Y|Z were weighted `contrast**4` each. At contact the plan replaced them by one X|Z interval with its own contrast. For epsilon 4 and 9 boxes in air the pair's weight fell at once from 0.6**4 + 0.8**4 = 0.54 to 0.385**4 = 0.022. The normalised field therefore changed wherever that pair carried weight, by up to 0.66 in a diagonal projector entry. Laurent's rule builds no normal field and stayed continuous; contact to overlap was already continuous.

The cause was checked directly. At a gap of 1e-8 nm, replacing only the two facing weights by half of the closed interval's weight each made the sampled field agree with the contact field to 6.0e-9. The transmission difference fell from 2.58e-4 to 5.2e-12. Nothing else in the layer changed at contact.

The planner now records facing pairs. Both intervals have the same region on their right, run in opposite directions, overlap in projection and are separated by less than `ell`, which is 2**-10 of the longest reduced basis vector (about one sample of the default normal grid of 1024). The separation is the largest distance from an end of either whole interval to the other's line, so a pair that is not parallel enters only when both intervals lie within `ell` of each other. Measured over the common extent alone, a short piece leaving a crossing point beside a longer one read as a thin sliver while its length, not a gap, shrank: on 2026-11-21 that made a frozen plan stale under a plain move of a shape (`tests/rcwa/test_frozen_geometry.py`). A vanishing interval already loses its weight continuously, so only a closing gap needs the blend. Over its common extent each interval is weighted `s*contrast**4 + (1 - s)*c_XZ**4/2`. Here `c_XZ` is the live contrast of the two outer materials and `s` is the C2 smootherstep of the separation divided by `ell`, zero at contact and one at `ell`. The difference from the interval's own weight is added on that sub-interval; straight subdivision is additive, so this is the split the contact plan makes. At contact the two halves add to the single interval's weight. Across a slot in one shape X and Z agree, and the closed weight is zero.

A pair whose separation reaches `ell` carries no correction and its sub-intervals are left out. A layer whose slivers are all at least `ell` wide therefore gives the same field and the same results bit for bit. Crossing `ell` changes the frozen plan, so a prepared calculation reports stale geometry there, as it does at contact; the correction is zero at `ell`, so replanning does not move the result. The tensor shapes' nearest extension and the explicit circular projector do not use this blend. A painted overlap thinner than the planner resolves is still refused, as before.

Measured on Linux with Python 3.13, NumPy 2.5.5 and JAX 0.12.0, against main `aa7a462` before the change. The scene has a 600 nm square cell, a 240 nm layer with background epsilon 1, substrate epsilon 2.25, wavelength 840 nm, theta 0.25 rad, phi 0.4 rad, p polarisation and orders (5, 5) on the default normal grid. Two polygon boxes of epsilon 4 (painted first) and 9 face each other across a gap g along the x axis, or along an axis turned by 0.3 rad. The boxes are 180 nm squares; the partial case uses a 120 x 270 nm second box shifted 60 nm along the shared edge. Each entry is T(g = h) - T(g = 0):

| scene | h | before | after | Laurent |
| --- | ---: | ---: | ---: | ---: |
| boxes | 1e-8 | 2.581e-4 | 5.1e-12 | 2.9e-12 |
| boxes | 1e-10 | 2.581e-4 | 6.5e-14 | 5.7e-14 |
| turned boxes | 1e-8 | 3.994e-4 | 5.8e-12 | 3.5e-12 |
| turned boxes | 1e-10 | 3.994e-4 | 5.6e-14 | 5.4e-14 |
| partial | 1e-8 | -1.103e-4 | 3.3e-12 | 3.4e-12 |
| partial | 1e-10 | -1.103e-4 | 5.7e-14 | 6.3e-14 |
| turned partial | 1e-8 | 1.259e-5 | 1.6e-12 | 1.5e-12 |
| turned partial | 1e-10 | 1.259e-5 | 3.5e-14 | 1.6e-14 |

At normal grid 64 and orders (3, 3), a 180 nm high box of epsilon 4 meeting its own periodic image beside an epsilon 9 disc stepped by 1.62e-4 before and 4.5e-13 after (h = 1e-8). A square of epsilon 4 with a slot of width 1e-8 nm differed from the filled square by 2.01e-4 before and 2.6e-12 after. Under `shape_normal_method='interfaces'`, two 0.3-period `rcwa.Rectangle` boxes of epsilon 4 and 9 in the scene above, moved from a gap of 1e-8 of the period to an overlap of 1e-8, changed transmission by 2.581e-4 before and 3.490e-9 after (3.994e-4 and 3.946e-9 turned by 0.3 rad); at 1e-10 of the period the change after is 3.49e-11 and 3.94e-11. The default `'per_shape'` is unchanged (6.444e-9 and 4.916e-9).

Results change only below `ell`, here 0.586 nm. Total transmission of the two axis-aligned scenes above, before and after, at gap g:

| g / ell | boxes before | boxes after | change | partial before | partial after | change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.989148276359 | 0.989148276359 | 0 | 0.985051598667 | 0.985051598667 | 0 |
| 0.10 | 0.989436787071 | 0.989189483148 | -2.47e-4 | 0.984948840901 | 0.985057311434 | +1.08e-4 |
| 0.25 | 0.989481148111 | 0.989295784336 | -1.85e-4 | 0.984959956490 | 0.985013726360 | +5.38e-5 |
| 0.50 | 0.989552003212 | 0.989466455436 | -8.55e-5 | 0.984977804153 | 0.984990511952 | +1.27e-5 |
| 0.75 | 0.989619236113 | 0.989603125154 | -1.61e-5 | 0.984994953238 | 0.984997208562 | +2.26e-6 |
| 0.90 | 0.989658009023 | 0.989656710256 | -1.30e-6 | 0.985004910671 | 0.985005108569 | +1.98e-7 |
| 1, 1.5, 2, 4 | | | 0 | | | 0 |

Two 256-vertex polygon circles of radius 100 nm and epsilon 4 and 9, 0.1 nm apart, plan four facing pairs; their transmission at orders (3, 3) and grid 256 moved from 0.950802146661 to 0.950738213356 (-6.4e-5). The same circle 0.1 nm above a polygon box plans none and is unchanged (0.655153214189). Planning a layer of three polygonised circles over a box, 1463 intervals, took 0.159 s instead of 0.123 s.

JAX differentiates through the blend. For the turned boxes at grid 256 and orders (3, 3), the derivative of transmission with respect to the gap at g/ell = 0.2, 0.5 and 0.8 agrees with central differences to 3.0e-8, 8.1e-9 and 4.7e-9. Across the whole blend window, from 1e-6 `ell` to 2 `ell`, 41-point Simpson integration of the JAX derivative gives 9.281430601e-4 against a transmission change of 9.281129448e-4 (0.003%), within the 1% criterion of §1c.

The §1c acceptance scene plans no facing pair at any of its 41 angle points, 41 centre points or 11 points around 0.313 rad, so it runs the unchanged arithmetic.

`tests/rcwa/test_integrated_normal.py` requires, at normal grid 64 and orders (3, 3), a transmission difference below 1e-9 at h = 1e-8 with proportional decay at 1e-10 for the boxes, turned boxes, partial and own-image cases, and a slot that meets its filled square to 1e-9. Before the change these differences were 4.3e-4, 5.7e-4, 6.0e-4, 1.6e-4 and 2.0e-4. Field-level tests check the plan at the gap, bit-identity at `ell`, agreement with the contact field, and a JAX derivative through the blend.

### 1e. A measure with no length of the cell: the lattice sum (2026-11-29)

The weight of §1c stops at R, half the longest diagonal of the reduced cell, so one structure written in two cells has two fields (§10). Since 2026-11-29 `shape_normal_method='interfaces'` reads the same interfaces through a measure without that radius: interval i of every periodic image weighs `contrast_i**4 * integral 1/r**4 ds`. It is the limit of the weight of §1c as R grows, and a function of the structure alone. The pole on an interface and the half pole at an endpoint, the repeat and continuation rules and the facing blend of §1d are as before. Until 2026-11-30 the default's painted layers and polygons kept the measure of §1c, and a painting answered differently under the two settings. Since that day they read the lattice sum too: the boundary route has one measure, a painting answers alike under the two settings, and the default's answers on those layers moved by the difference of the two measures (last item below). A layer of disjoint rectangles, circles and ellipses is built in closed form and did not move.

The sum is evaluated in two parts about a radius ρ, an eighth of that half diagonal (a quarter until 2026-11-30), which does not enter the answer. Inside ρ, `1/r**4` less its ninth-order Taylor polynomial in `r**2` about ρ is integrated along each interval in closed form. That difference vanishes at ρ with nine derivatives and is never negative inside. What is left, the polynomial inside ρ and `1/r**4` outside, is bounded and nine times differentiable, so its sum over the lattice is a Fourier series over the reciprocal lattice, kept to `|k| ρ <= 80` (60 until 2026-11-30). A straight interval's coefficient in that series is closed form, the kernel's transform is stored as two Chebyshev series, and the samples' phases are exact, so the series is the same arithmetic on NumPy, JAX and PyTorch, and it follows a traced cell. Only the orders of a half plane are summed, since the term of `-k` is the conjugate of the term of `k`; and an order's phase is one phase per lattice direction added, so its cosine and sine are products of two tables and the trigonometric work is the orders along one direction times the intervals. On a square sample grid the series is summed on the reduced basis, whose own grid the samples are whichever basis the cell was spelled with (at other indices, and half a pixel over for some spellings): two spellings of one lattice then add the same terms in the same order, so a painted layer answers the same on them to the bit wherever it did on the measure of §1c (§8c). Each physical interval enters the series once per cell. The clipper can hand one interface over twice, and which listing is live differs from image to image, so each live copy is weighed by a window of its midpoint that adds to one over the lattice. The corrections of a facing pair enter the series the same way.

Measured on Linux x86-64 with Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.0.1 and PyTorch 2.15.0, in float64 unless said. The pillar is a circle of radius 0.25 of the period and permittivity 6.25 in a square cell, in a layer 0.4 of the period thick with background 1 on a substrate of 2.25, at wavelength 1.4 periods, theta 0.25 rad, phi 0.4 rad, p polarisation.

- **Against a direct sum.** The field of a quadrilateral and a wedge of different permittivities against `1/r**4` summed in closed form over 61 x 61 images, with the continuum beyond: 6e-9 on a square cell and 4e-9 on a skewed one, and 4e-10 and 3e-10 with 121 x 121 images. That is the reference's own error.
- **The radius does not enter.** Fields built with ρ at an eighth, a quarter, a half and the whole of the half diagonal agree within 5e-10 on four layers: two overlapping painted circles, whose shared interface the clipper lists twice; boxes on the sample grid beside an ellipse; a facing pair beside a circle; and a circle and a rectangle in a skewed cell. The truncated series leaves a projector entry 4.0e-11 from its limit. At a quarter and `|k| ρ <= 60`, as first shipped, it left 2.3e-10, and an eighth at that reach would leave 2.8e-10: a smaller radius leaves more to the series. A third-order polynomial leaves 3.8e-7 at the shipped radius and reach (`studies/rcwa/normal_field_lattice_sum/series_truncation.py`).
- **The cell does not enter.** A layer in its own cell and in a supercell of two or three copies has the same field at shared samples within 5e-10, where the measure of §1c differs by more than 1e-3. In a solve, the pillar's own cell and its 2 x 1 supercell differ in T by -1.20e-8 and -1.24e-8 at orders 5 and 7, where the measure of §1c gave -2.03e-5 and -1.87e-6. With the samples shared (the pillar's cell at 512 samples a side against a 2 x 2 supercell at 1024) they differ by -5.3e-14 and -4.3e-14. What remains at equal `shape_nvf_grid_size` is the sample grid's share: the grid is counted per side of the cell, so a supercell samples the structure more coarsely (§10).
- **Contact stays continuous.** The four closing-sliver scenes of §1d meet the same 1e-9 under `'interfaces'`. The two boxes of §1d moved from a gap of 1e-8 of the period to an overlap of 1e-8 change T by 3.49e-9 (3.93e-9 turned by 0.3 rad), and by 3.49e-11 and 3.92e-11 for a move of 1e-10.
- **How far the answers of `'interfaces'` moved.** On the pillar, on a 0.53 x 0.3 rectangle turned by 0.3 rad, and on a circle and a turned rectangle apart, T under the setting moved by -3.7e-5, +6.1e-5 and -7.9e-6 at orders (5, 5); by -3.0e-6, -2.1e-5 and -2.3e-6 at (9, 9); by -1.1e-6, -2.1e-6 and -1.6e-6 at (13, 13); and by -6.2e-7, +3.4e-6 and -1.9e-7 at (17, 17) (`studies/rcwa/normal_field_lattice_sum/measure_change.py`). The two measures are truncations of one limit, and their difference falls with the order as the truncation error does.
- **Backends.** The NumPy live-pair evaluation equals the dense one bit for bit on those four layers, two grids and both precisions. JAX equals NumPy within 2e-12 under `jit`, on the fixed-capacity gather and on the dense fallback, and batched over materials with one lane optically empty. Its derivatives with respect to a shape parameter and to a traced cell agree with central differences to 2e-5, and so does PyTorch's with respect to a shape. In float32 a jitted JAX gradient through a painted layer is finite at length units from 1 to 1e-10 and within 2e-6 of the float64 slope.
- **Cost.** One solve of the pillar at orders (5, 5) on the default normal grid took 16.8 s where the measure of §1c took 59.8 s; the reciprocal series is 0.5 s of that. A circle and a turned rectangle apart took 17.5 s against 61.5 s, a turned rectangle alone 7.2 s against 8.9 s, and a circle painted inside a square 22.1 s against 65.6 s (one process, NumPy, with a profiler attached). Since 2026-11-30 the same four solves take 2.5 s, 2.7 s, 0.8 s and 3.4 s, where the day before they took 11.9 s, 12.6 s, 4.8 s and 16.6 s on the same footing (warm, one process, no profiler, an idle four-core machine); a 2 x 2 supercell of the pillar at orders (10, 10) takes 10.1 s against 39.8 s, of which the field is 6.7 s against 36.0 s. The reciprocal series is 0.4 s of the pillar's 2.5 s. What changed: ρ and the reach as above, the half plane and the product tables, and larger tiles of samples in the live-pair evaluation, which does not move a bit. The answers moved within the truncation: T by at most 1.0e-13 on those five layers and a field entry by at most 4.3e-10, most of it the 2.3e-10 the earlier series left. Peak memory did not grow: 0.20 GB against 0.24 GB on the pillar and 0.55 GB on the supercell both times. That change left the default's painted layers, which still read the measure of §1c then, bit for bit as they were, in the same time (a circle painted inside a square: 52 s both ways) and in less memory, 0.15 GB against 0.20 GB, because the summation no longer holds each tile's array until the collector runs.
- **The default's layers on the route (2026-11-30).** A layer the default paints and a layer holding a polygon read the lattice sum since that day. Under the default settings, against the same solve held on the measure of §1c, T moved by -1.18e-4, +1.55e-6 and +9.29e-6 at orders (5, 5), (9, 9) and (13, 13) on a block with a strip painted over it; by -1.06e-4, +1.07e-5 and +1.11e-5 on a circle painted inside a square; by +4.36e-5, +7.44e-6 and -2.10e-6 on a circle painted across the edge of a turned rectangle; by +4.82e-5, -1.96e-5 and +3.47e-7 on a triangle; by -6.82e-6, +1.15e-7 and -2.57e-7 on an L-shaped polygon; and by -8.95e-7, -9.81e-7 and +1.62e-7 on a triangle and a circle apart (`studies/rcwa/normal_field_lattice_sum/measure_change.py --part default`). A layer with a curve solves faster, since the near part covers an eighth of the radius the measure of §1c integrated over: the circle in the square took 3.8, 6.4 and 21.4 s at those orders against 59.4, 60.7 and 78.6 s, and the triangle beside a circle 2.8, 5.8 and 21.4 s against 55.1, 57.3 and 75.8 s (NumPy, four cores). A painted layer in its own cell and in a 2 x 2 supercell with the samples shared now differs by rounding under the default (5.6e-14 at orders (2, 2) on a circle painted over a turned box, where the measure of §1c gives 6.2e-5), and a painting answers the same under the two settings to 1e-12 (`tests/rcwa/test_interfaces_lattice_sum.py`). A layer of disjoint rectangles, circles and ellipses never reaches the route and did not move.

Not measured: lossy or metallic materials, s polarisation, orders above 17, macOS and Windows. The blend width `ell` of §1d and the distance within which a sample reads as on an interface are still lengths of the cell, and so is the sample grid.

`tests/rcwa/test_normal_field_lattice_sum.py` checks the kernel's transform and the near weight against quadrature of their definitions, the series against its terms written one by one over the whole reciprocal plane, the field against the direct sum, the radius and the cell at the tolerances above, the live pairs, JAX, PyTorch and float32. `tests/rcwa/test_integrated_normal_live_pairs.py` checks that the tile size does not move a bit under either measure. `tests/rcwa/test_interfaces_lattice_sum.py` checks the solves: the supercell with shared samples to 1e-11, the four closing slivers to 1e-9, and that a painted layer and a polygon layer under the default read this measure while a layer of disjoint shapes never reaches the route. `studies/rcwa/normal_field_lattice_sum/` holds the generator of the stored coefficients and the two measurements cited here.

## 2. A face the fold cannot merge is refused, not built — FIXED (2026-09-06)

**Status: fixed.** Every scene below builds now, and the refusal is gone. The parametric field
is built from **pieces** — a box is its four faces, each a segment evaluated at every periodic
instance that can be its nearest, and a plan (`parametric.plan_gamma`, `GammaPlan`) records
which face lies on which image's face, opposed, over what run. Over the run the two pieces'
distances are bitwise one number and their normals cancel exactly; beyond it the neighbouring
image's face is simply one more candidate, which is exactly the face "no closed form over one
box" could reach. Measured against the exact interface oracle (`overlap.interfaces_of`) over a
band of 1.5 pixels, N = 512: the sheared cell at `lx = 500` reads **0.16 deg** mean with 0.11%
of samples past 45 deg, the tilted box at `lx = 640` **0.18 deg** / 0.15%, where the one-box
field read 90 deg along the whole run (1.4 to 17 deg averaged over the band).

Through the solve the picture is coarser, and it is worth saying exactly how coarse. The same
tilted box, the same operating point as the table below (its "shape path" row is reproduced
digit for digit by the fold's field injected into today's solve), against the exact-interface
field of the oracle injected in place of the built one -- a Voronoi extension, no staircase,
the same permittivity transform:

| truncation order | 6 | 9 | 12 |
| --- | ---: | ---: | ---: |
| pieces | 0.845760 | 0.850379 | 0.857004 |
| exact-interface field | 0.829832 | 0.838456 | 0.846136 |
| gap | 1.6e-2 | 1.2e-2 | 1.1e-2 |
| the fold's gap (same instrument) | 3.1e-2 | 3.0e-2 | 2.6e-2 |
| control: the same box at `lx = 500`, no contact | 8.8e-3 | 9.0e-4 | 1.3e-3 |

Half the fold's gap and falling, but not gone by order 12 -- and the control says why the
instrument cannot say more here: with no contact at all, where the fold was right on Gamma too,
the two fields still sit 1e-3 apart at orders 9-12, and pairwise the three extensions available
(the blend, the Voronoi field, a `'contour'` raster) disagree at 1e-2 on this box. A box of this
size at `eps = 12.25` is that sensitive to what a field does *off* the interface at these
orders. **The solve-level decay gate is not an instrument for B and L at this order, and the
field-level gates stand in for it.** Injecting an exact Voronoi field of the interface set into
the same shape-path solve at N = 512, the piece field sits +1.2e-2 / -8.1e-4 / +4.0e-3 / +2.1e-3
/ +2.1e-3 from it at orders 4 / 6 / 8 / 10 / 12 on the sheared box, +4.5e-3 / +1.43e-2 /
+1.04e-2 / +1.11e-2 / +9.2e-3 on the tilted one and +1.6e-2 / +7.2e-4 / -5.5e-4 / +2.2e-3 /
+1.4e-3 on the L box -- and so does every other exact-on-Gamma extension: the blend at exponent
2 or 8 plateaus at the same levels (tilted at order 12: +1.14e-2 / +7.2e-3), an image-aware
`'contour'` raster at N = 1024 sits +5.7e-3 / +1.0e-2 / +8.2e-3 / +6.0e-3 from the pieces at
orders 6..12 with its own staircase, while the one positive control, the one-box field that is
90 deg wrong along the run, reads -3.2e-2 / -3.4e-2 / -2.6e-2 / -2.5e-2. A box this large at
`eps = 12.25` is that sensitive to what a field does *off* Gamma below order 12: the piece and
Voronoi fields differ by more than 10 deg on a third to a half of the cell, mostly farther than
60 units from any interface, and the tilted box's near-Gamma disagreement is *smaller* than the
350 box's (0.48 against 0.72 deg mean within 5 units), whose own gap decays to 2e-4 by order 8.
So the decay of `sum(T)` cannot separate a wrong interface from a different extension on these
scenes under the order cap, and the gates that answer are on the field: exact on Gamma at
explicit points of every live segment (0.0 to 1.2e-6 deg, the oracle's own rounding) and the
interior band error, both in `tests/rcwa/test_nvf_self_coincident_faces.py`. A solve-level gate,
if one is wanted, needs a scene the raster resolves exactly -- an axis-aligned box on a
rectangular cell with its edges on pixels -- or a positive-and-negative control pair as above.
The rest of this section is the record of what the fold could not do and why, kept because the
tables are what the fix was measured against; §8 says what moved when it landed.

The fold (§4) merged a face family when a lattice vector ran **along one of the shape's own
axes**. That is not the condition for a family to merge, only the condition the fold could act
on, and the true condition is strictly weaker.

A face is a *segment*. Its images under a lattice vector `t` land on a parallel line offset by
`t . v` (perpendicular) and slid along itself by `t . u` (tangential). Two opposite families
coincide over positive measure when some `t` has `|t . v|` equal to the face separation **and**
`|t . u|` short enough that the segments still overlap. The fold requires `t . u == 0`, which is
that condition's zero-shift special case. `overlapping_pairs` cannot see the rest: the boxes only
*touch*, so it reports a gap of zero and passes them — the right answer to the question it asks
(does the layer need a periodic image to be *built*) and the wrong one to this one.

Two families of scenes reach it, and both were accepted and silently wrong:

**A box on a sheared cell.** `a1 = (700, 0)`, `a2 = (200, 700)`, rectangle `ly = 700`, angle 0.
`a2 . v` is 700, which is `ly`, so the top face's images sit on the bottom face's line; `a2 . u` is
200, so they overlap whenever `lx > 200`.

**A rotated box on any cell, including a square one.** On a plain 700 x 700 cell, a rectangle at
`atan(1/2)` = 26.57 degrees with `ly = 700 sin(theta) = 313.0495` has `a1 . v = ly` and
`a1 . u = 626.10`, so any `lx` above that overlaps. Spell `ly` to full precision —
`700*np.sin(np.arctan2(1., 2.))`, not a rounded 313.05 — or the equality never fires and the case
looks inert. "Square cell" is not a safe category.

The boundary-band error against an exact nearest-interface oracle tracks the coincidence and is
zero at the onset in both families:

| shear, `ly = 700` | `lx` 100 | 200 | 300 | 500 | 690 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mean angle, deg | 0.197 | 0.266 | 1.435 | 4.551 | 17.438 |

| tilted, square cell | `lx` 500 | 626 | 640 | 660 | 690 |
| --- | ---: | ---: | ---: | ---: | ---: |
| coincidence | 0 | 0 | 13.9 | 33.9 | 63.9 |
| mean angle, deg | 0.143 | 0.148 | 1.362 | 3.019 | 5.777 |

**Historical finite-order comparison of the earlier builder.** `sum(T)` for the tilted box at
`lx = 640` — 13.9 of a 640-long face, 2% of one face — against two independent instruments that
agree with each other to 1.2e-4: an exact nearest-interface field injected into the same
shape-path solve, and a raster of the 3x3 image union on the same lattice.

| truncation order | 6 | 9 | 12 | 15 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| shape path | 0.801261 | 0.811221 | 0.823352 | 0.832240 | 0.838137 |
| exact-interface field | 0.832096 | 0.841068 | 0.849004 | 0.853464 | 0.856906 |
| image-aware raster | 0.832010 | 0.840954 | 0.848972 | 0.853461 | 0.856791 |
| error | 3.1e-2 | 3.0e-2 | 2.6e-2 | 2.1e-2 | 1.9e-2 |

The gap falls from 3e-2 to 1.9e-2 over these orders. That finite sequence does not prove
non-convergence or separate truncation effects from the choice of off-interface extension.
The independently measured wrong direction on the interface establishes the earlier builder's
geometric defect. Energy is conserved and the material transform is shared, so this comparison
isolates the effect of the different normal fields at the listed finite orders.

**Why no closed form over one box reaches it.** Along the dead run the material continues into the
neighbouring image, so the nearest interface there belongs to *that image's* face — which a field
built from this box alone never looks at. Masking the run therefore removes the wrong normal
without supplying the right one. Measured, with the mask applied to the exact dead intervals:

| | shear `lx=300` | shear `lx=500` | shear `lx=690` | tilted `lx=690` |
| --- | ---: | ---: | ---: | ---: |
| unmasked | 1.435 | 4.551 | 17.438 | 5.777 |
| masked | 1.552 | 4.580 | 17.543 | 5.838 |

Face-level aliveness is the wrong knob rather than too coarse a knob, and there is a separate
measurement that says so outright: at `lx = 500` on the sheared cell the raster truth (0.8394)
sits **outside** the span of every aliveness answer — all-alive 0.8788, all-dead 0.8520,
geometrically-correct partial gate 0.8837. A better gate is not the fix; a working one would have
to blend face *segments* over several images, which is a different builder.

So the geometry *was* refused, by `overlap.partial_self_coincidences` from `check_layer_shapes`,
naming how much of the face was covered. That is the "different builder" the paragraph above
asks for: `overlap.face_pairs` is the sweep that finds every run (the runs and their union per
face are what the refusal computed), and `parametric._piece_field` blends the face *segments*
over their images. The refusal and its sweep were deleted with it; the interpenetration refusal
(larger than the period, overlap through an edge) is unchanged and still asked first.

### 2a. The union of images, not any single one

A per-image test gets this wrong in the direction of over-refusing, and the case is not exotic —
**Li's checkerboard cell reaches it with an ordinary rectangle.** On
`a1 = (1.25, 1.25), a2 = (1.25, -1.25)`, a 2.5 x 1.25 bar has each horizontal face covered by
`a1` and `-a2` taking **half each**. No single lattice vector covers the face, so a per-vector
test reports a partial coincidence and refuses; the face is in fact covered end to end and there
is no interface along it at all.

That shape tiles the plane — cell area `|det|` = 3.125, shape area 2.5 x 1.25 = 3.125, and the
3x3 image union covers the cell with no hole. And that is not a coincidence of the example: full
union coverage of a face pair forces the covering images to abut along that axis at exactly the
shape's own width, because anything closer interpenetrates and is refused upstream. **Full
coverage therefore implies the shape tiles**, its permittivity is uniform, and every convolution
matrix is `eps * I` whatever the normal field says. Refusing it would refuse an exact answer.

That the field is inert there was checked rather than argued, on the other session's tree:

| | `sum(T)` |
| --- | ---: |
| the tiling bar, 2.5 x 1.25 | 0.858800690221 |
| a uniform slab of `eps = 4` | 0.858800690221 |
| the tiling bar with its normal field replaced by the constant `(0.6, 0.8)` | 0.858800690221 |

An arbitrary constant field gives the same answer to the last digit, which is what "every conv
matrix is `eps * I`" means in practice.

**And it exposed a floor under the candidate-set argument.** `_axis_lattice_periods` (deleted
2026-09-06 with the fold, §8b) asked which lattice vectors ran *along* a shape axis, and matching
`overlap._IMAGES` fixed **which images exist** — it did not fix **how many it takes to cover a
face**. A face covered by two off-axis vectors taking half each was outside what a per-vector
search could express, which was the same shape of limitation as missing `t . u != 0`, one level
up. `test_a_rhombic_cell_spans_along_the_sum_of_its_basis_vectors` argued for the candidate set
more broadly than the set could deliver.

The planner accordingly unions the covered intervals per face (`overlap.covered_length`) and
calls a face dead only when the union covers it; a layer whose every face is dead is `empty`,
and its field is the constant `(1, 0)` — `tests/rcwa/test_gamma_plan.py` pins that the tiling bar's
projector coefficients equal an empty layer's and its solve equals the slab's. Neither the fold
nor the first refusal had this: the fold read `merged_v = False` there and kept two faces that
are not interfaces, which is harmless for the reason above but is not what the geometry says.

## 3. Removing a face pair left a null normal on the survivor's midline — FIXED

**Status: fixed.** Recorded because of how it was found and because the first causal account of it
here was wrong.

Removing one face pair leaves the other two exactly opposed, so on their own centre line they carry
equal weight and cancel to `(0, 0)`. A blend of four faces has no term left to break that tie, and a
null normal is a null projection rather than a harmless one. On the Li checkerboard
`a1 = (1.25, 1.25)`, `a2 = (1.25, -1.25)` with `lx = 2.5` (`= |a1 + a2|`), `ly = 0.8`, angle 0, that
was 128 / 256 / 512 null normals at `N` = 128 / 256 / 512 — one line, not a shrinking set.

**A square cell cannot see it.** There the survivor's centre line is `x = cx`, and a centred
`(i + 0.5)/N` grid with even `N` never samples it; the same shape on a 700 square cell gives zero
null normals at every `N`. The checkerboard's skewed grid crosses the line once per row.

**How it was found, which is the reusable part.** A sibling session implemented the same
`t.u == 0` correction by a different mechanism — an explicit face-pair drop rather than this
distance fold — and asked which of the two avoided a degeneracy it had hit. Neither did, and the
counts were identical, which is what established that the cause is the *removal* rather than how
the removal is spelled.

**The first control run here was wrong and the conclusion drawn from it was too.** Forcing
`merged_u` / `merged_v` to False left the count unchanged, and this file briefly said "it is the
fold, not the equality test". That control disabled the *decision* but not the mechanism the
decision drives: with `2a == Pu` the fold still equalises the two u distances, so the pair was
still gone. Disabling the fold outright — which also clears the gate, since `merged_u` requires
`Pu > 0` — restores the pair and puts the count back to 0 with `max|n_x|` back to 1.000000. The
sibling's control did this correctly first.

**The fix breaks the tie instead of changing the removal.** Where the blend lands on zero,
substitute the axis of the pair that did *not* cancel there — read off the plan's pair records
by array equality of the two members' distances (since 2026-09-06; the fold's version read a
static "which pair merged" flag) — and `(1, 0)` when both cancelled or neither did. It needs no
sign, because the factorization reads `n n^T`. Array-only, so it survives `jit` and `grad`, and
the exact-zero comparison is safe because the tie is an exact symmetry rather than a near-miss.
On the sheared cell the two v runs overlap over a strip, and on the box's midline inside it the
tie reads the u axis — turned with the box, which is what kills a `(1, 0)`-always mutant. With
several shapes in the layer (§8a) the records are read across shapes: for each box in turn,
the axis whose records did not cancel where the other axis's did, and a cross pair whose
materials differ never counts as cancelled, since it did not.

Measured bit-identical on a small box, a box above half the repeat, an ellipse, the 1-D grating,
its 90-degree mirror, a cell-filling slab and a two-shape layer; the checkerboard scene goes
256 -> 0 null normals with `max|n_x|` still 0.000000, which is correct — that direction genuinely
has no interface. Pinned by
`tests/rcwa/test_nvf_period_spanning_shape.py::test_a_merged_pair_leaves_no_null_normal_behind`.

**What the drop was worth even before this.** At those same points the pre-removal field was
`(±1, 0)` — pointing hard along the one axis that has no interface at all, so `n n^T` was `x x^T`
where the truth is `v v^T`. Removing the pair moved them from confidently wrong to null, which is
already an improvement for a factorization that reads the outer product; the tie-break finishes it.


## 4. The lattice-direction test is a threshold, not an exact question — REPLACED (2026-09-06)

**Status: replaced by a threshold one level down.** The fold this section describes is gone; the
piece field's one threshold is whether two face lines are *one line*, at 1e-12 of the longer
basis vector (`overlap.COLLINEAR_TOL_REL`, 7e-10 on a 700 cell), and whether two normals are
opposed at `|n_p + n_q|^2 <= 1e-24`. Both are rounding-scale for the reason below, and both
step: just above the collinearity threshold two opposed faces `delta` apart cancel only outside a
band of depth `(4 delta D^4)^(1/5)` — about two units for `D = 350` — and at it they cancel
identically. Through a solve that is a step in the value of 1.4e-5 on the square grating at
order 5 and 1.7e-4 on the sheared box (N = 256) -- not the ~1e-7 first estimated -- at a
rounding-scale location, and on the sheared cell it does not decay with order (1.8e-5 / 1.9e-5 /
5.2e-5 at orders 4 / 8 / 12, against 1.1e-5 / 4.1e-6 / 1.4e-6 on the square; at N = 512 and
order 5, 1.4e-5 and 4.9e-5), because the band's depth is independent of the grid and the number
of samples it holds grows with N. The rest of the ladder is monotone on both cells, and
`tests/rcwa/test_gamma_field.py::test_the_ladder_through_the_pair_threshold_is_monotone` walks
`ly = 700 - gap` on the sheared cell down through rungs at 7.1e-10 and 6.9e-10 to 0 and requires
the approach to be monotone. The paragraphs below are the fold's record.

The parametric fold (§5) has to ask whether a lattice vector runs **along one of the shape's own
axes**. That question cannot be asked exactly, because `pi/2` is not a representable angle:
`cos(pi/2)` is 6.1e-17 rather than 0, so a shape turned a quarter turn misses an exact test by
4.3e-14 on a 700 cell. `parametric._LATTICE_DIR_TOL2` draws the line at 1e-12 relative — the same
place `lattice.is_axis_aligned` draws its diagonal test, for the same reason.

Being a threshold, it steps. A shape **more than half a repeat long** folds on one side of it and
does not on the other:

| rectangle, angle | field vs `angle = 0` |
|---|---|
| 1e-12 rad | 8.1e-11 |
| 1e-11 rad | 1.19e-1 |

Through a solve that is `sum(T)` 0.976583641 against 0.976535505 — 4.8e-5, the same size as the
correction the fold itself makes, with the **better** of the two values at `angle = 0`.

Three things bound it. 1e-11 rad is 5.7e-10 degrees. A shape at or below half a repeat does not step
at all, because the fold is arithmetically inert there. And the step is in the value, not in the
slope: `d(sum T)/d(angle)` at zero is -1.2e-14 by AD against 2.1e-11 by central differences at
`h = 1e-4`, both of them the zero symmetry requires — so nothing an optimiser descends walks into
it. A test pinned it while the fold existed and went with the fold; the threshold that replaced
it is pinned by `tests/rcwa/test_gamma_field.py::test_the_ladder_through_the_pair_threshold_is_monotone`.


## 5. Which parametric scenes changed when the fold landed (2026-09-03)

**Status: fixed.** Recorded here because it moves published numbers, and the rule for *which*
numbers is not the obvious one.

Before this landed, a box as long as the cell repeat along one of its axes had that pair of faces
read as material interfaces. `ly = period` is the only way to write a 1-D grating on the
parametric path — above it is refused by name, below it is a 2-D structure — so the boundary value
was the one value in the family that was accepted and then mishandled. It gave `|n_y| = 1` over a
third of the cell where the raster builder for the same grating gives 0. The fix measures each
face distance to the nearest **image** of that face; at the span the two opposite face families
become the same set of lines, so their distances are equal and their normals cancel identically.

**What the fixed scene is worth, and it is not accuracy.** A normal field is a numerical device:
away from an interface any admissible continuation converges, so "closer to the reference at order
10" does not decide which is right. Measured against a converged reference the fix is 2.2x to 3.4x
closer on the factorization-sensitive polarization (9.4e-3 -> 4.3e-3, 2.7e-3 -> 9.4e-4,
1.2e-3 -> 3.4e-4 at order 6 / 10 / 14) and about 1.4x further on the other. That is not the case.

The case is that two spellings of one structure now give one answer. A rectangle with `ly = Py`
*is* a lamellar grating, whose exact field is the constant `(±1, 0)`, and under a constant field
the NVF projector reduces to Li's 1-D rule outright. So the parametric path and a raster of the
same grating factorized by `'li'` must be the same calculation:

| truncation order | 6 | 10 | 14 |
| --- | ---: | ---: | ---: |
| `\|sum(T) parametric − sum(T) raster+Li\|` | 7.4e-15 | 1.2e-13 | 6.1e-13 |

They were 5.6e-3 / 1.3e-3 / 4.6e-4 apart, which reads as an ordinary truncation residual and is
not one.

`examples/rcwa/shapes_1d_verification.py` is the shipped scene that shows it — two `ly = 300` rods on a
300 period against a raster of the identical permittivity function, the rods landing on pixel
boundaries on purpose so the two paths describe the *same* geometry:

| | order 3 | 10 | 20 | 40 |
| --- | ---: | ---: | ---: | ---: |
| before, `norm(T_shapes − T_raster)` | 4.7e-3 | 3.7e-4 | 1.7e-4 | — |
| after | **3.6e-16** | 2.1e-15 | 6.9e-14 | 1.5e-13 |

That file carried a paragraph reading the old gap as a factorization difference "converging to the
same answer from different sides, so the gap is a truncation error rather than a disagreement" —
with the sweep that refutes it printed three lines below. 4.7e-3 -> 3.7e-4 -> 1.7e-4 across a
near-sevenfold rise in order is a plateau. The paragraph has been replaced.

**A scene's answer moves iff all three hold.** Spanning is the extreme of (3), not the condition —
checking for spanning shapes alone will miss cases.

1. the shape is a **box** type (`rectangle`, `square`). Round types are never affected, at any
   size.
2. one of the shape's **own axes runs along a lattice vector** — within the tolerance of §4, and
   counting `a1`, `a2`, `a1 + a2` and `a1 - a2`. A box turned off every lattice direction is never
   affected, at any size.
3. its length along that axis is **strictly greater than half** that lattice vector's length.

Measured against a control that keeps everything else and deletes only the distance fold, so the
rows isolate the fold rather than mixing it with the frame move that landed the same week.
Rectangle `lx = 350` at angle 0 on a 700 period, field compared at **N = 256**:

| `ly / P` | change |
|---|---|
| 0.40, 0.49, 0.499999, 0.50, 0.500001 | bit-identical |
| 0.51 | 6.5e-10 |
| 0.60 | 8.1e-5 |
| 0.90 | 1.2e-1 |
| 1.00 | bit-identical |
| the same shapes at 30 degrees, and ellipses at every size | bit-identical |

**The grid is part of those rows and has to be named.** Just above half, the fold's correction is
smaller than the spacing between samples, so whether it shows at all depends on N: `ly/P = 0.51`
is bit-identical at N = 64 and 96, and 5.0e-10 / 6.5e-10 / 7.8e-10 at N = 128, 256 and 1024. That
is also why `0.500001` reads as bit-identical here while rule (3) below counts it as affected —
the rule is about the arithmetic, the table is about what a finite grid can see.

**And `1.00` is bit-identical for a different reason**: at exactly the span the equality test
(`merged_v`) drops the pair in the control too, so there is nothing left for the fold to do. The
fold's whole job is the open interval between half and the span.

Through a solve, `truncation_order` `(6, 6)`, `|delta sum(T)|` against the same control: 4.9e-10 at
0.55, 2.0e-8 at 0.60, 4.8e-6 at 0.80, 1.2e-5 at 0.95, 0 exactly at 1.00, and 0 exactly at 0.90
turned 30 degrees. The largest movement is reached before spanning, not at it.

**The frame move that landed the same week moves nothing here, and it is worth being able to
say which change did what.** Shape centres and sample grids went from an internally corner-based
frame to the cell centre on 2026-09-04; the public spelling of a centre did not change, only the
plumbing. Compared against `git archive HEAD` on the same scene written the same way, the
parametric normal field is **bit-identical** on a centred box, a rotated box, a box near the cell
edge, two shapes, a large ellipse, and both of those on a sheared cell. The one scene that moves
is the spanning grating — by 2.0 over half the cell, which is this section's subject and not the
frame's doing. An audit of this change initially read that difference as a frame effect; the
control that separates them is any non-spanning shape, where the frame move is exactly zero.

**Condition (2) counts `a1 + a2`, and that is not decoration.** Writing it with the two basis
vectors alone was tried and is wrong. On the Li checkerboard basis `a1 = (1.25, 1.25)`,
`a2 = (1.25, -1.25)` the sum is `(2.5, 0)`, which runs along an unrotated box's x axis, and
`check_layer_shapes` accepts `lx` there right through the span — to 2.500001, since the overlap
check carries a `OVERLAP_TOL_REL` slack of 1e-6 relative; 2.5000025 is refused. The two-vector version left
`max|n_x| = 1.000`, with |n_x| above 0.01 over 46.9% of that cell. The candidate set matches `overlap._IMAGES`, the same
3x3 the layer check tests against, so the fold and the refusal cannot disagree about which images
exist; a shape able to reach across a longer direction is one whose images that check never looked
at either.

**A predicate**, reading the same values the fold read so it could not drift from it. It is
the fold's, kept as the record of what this section measured: `_LATTICE_DIR_TOL2` and the fold
went on 2026-09-06 (§8), and every box this predicate answered `None` for moved then anyway.
**A historical listing, not a runnable one**: the import below raises `ImportError` on any tree
since that day, and the fence says so rather than `python`.

```text
# HISTORICAL (2026-09-03 to 2026-09-06): `_LATTICE_DIR_TOL2` no longer exists; this does not import.
import numpy as np
from wavebit._common import overlap as _overlap
from wavebit.rcwa._engine.parametric import shape_geometry, _LATTICE_DIR_TOL2

def affected(shape, lattice):
    """None, or [(key, length, half_repeat)] for each axis whose answer moves."""
    stype, _, _, lx, ly, angle = shape_geometry(shape)
    if stype not in _overlap._BOX_TYPES:
        return None
    ca, sa = np.cos(float(angle)), np.sin(float(angle))
    a1x, a2x, a1y, a2y = (float(lattice[0][0]), float(lattice[0][1]),
                          float(lattice[1][0]), float(lattice[1][1]))
    Pu = Pv = 0.0
    for tx, ty in ((a1x, a1y), (a2x, a2y),
                   (a1x + a2x, a1y + a2y), (a1x - a2x, a1y - a2y)):
        length2 = tx * tx + ty * ty
        on_u, on_v = tx * ca + ty * sa, -tx * sa + ty * ca
        if on_v * on_v <= _LATTICE_DIR_TOL2 * length2 and (Pu == 0 or abs(on_u) < Pu):
            Pu = abs(on_u)
        if on_u * on_u <= _LATTICE_DIR_TOL2 * length2 and (Pv == 0 or abs(on_v) < Pv):
            Pv = abs(on_v)
    hits = [(n, l, P / 2) for n, l, P in (('lx', float(lx), Pu), ('ly', float(ly), Pv))
            if P > 0 and l > P / 2]
    return hits or None
```

**What the fold leaves behind at the span is a slow approach, not a step.** `sum(T)` is
continuous into `ly = P` but reaches it sub-linearly: measured downward from the span at
`truncation_order` `(5, 5)`, `|delta sum(T)|` is 6.7e-6 at `delta ly = 1e-3`, 2.9e-6 at 1e-5,
1.1e-6 at 1e-7, 4.1e-7 at 1e-9 and 1.2e-7 at 1e-11 — monotone, and about eight decades of
`delta ly` for under two decades of value. Below roughly 1e-11 it stops being monotone and sits
at the 1e-7 level: there the two folded distances agree to within a few ulp and their difference
has no significant digits left. So there is no cliff to climb, but an optimiser pushing `ly`
into the last picometre of the span is reading rounding. For scale, the systematic step
the fold *removes* is 4.3e-5 at the same operating point — measured by keeping the `merged_u` /
`merged_v` equality and deleting only the distance fold, which gives 0.976311243 at `ly = P`
against 0.976268339 one ulp below, where the equality no longer fires.

Measuring any of this requires clearing `parametric._PROJECTOR_CACHE` between builds.
`normal_projector_coeffs` reuses coefficients across solves, so a builder swapped in after the
same structure has been solved once is never called, and the two arms report identical numbers
with nothing wrong in either.

The **Li checkerboard itself does not move**: `lx = ly = 1.25` is exactly half of
`|a1 + a2| = 2.5`, and (3) requires strictly greater, so the fold is inert and the field is
bit-identical. Boxes above 1.25 on that cell do move — 2.2e-8 at 1.30, 7.8e-5 at 1.50, 3.4e-1 at
2.40.


## 8. Which scenes changed when the piece field landed (2026-09-06)

**Status: landed.** Recorded because it moves published numbers, and this time the rule for
which numbers is simple: **every lone box that is not a grating moves, by ~4e-4 in `sum(T)` at
order 6**, and nothing else does.

The corner-radial extension of the fold's box branch — outside a corner, the normal pointed
from the corner — gave way to fixed face normals: a face piece's direction is its outward
normal at every sample, inside or outside its tangential extent, and outside a corner the two
adjacent faces are equidistant and the blend reads their diagonal. That was measured before it
was chosen: the foot / corner-radial rule beyond a piece's extent breaks the 1-D grating
(`max|n_y|` 0.76 where it must be 0, because a covered face and its partner share endpoints and
their foot directions reinforce instead of cancelling) and puts a ~4e-4 non-decaying step at
every merge; fixed normals give the grating exactly, a zero step at every merge, and solve the
sheared and tilted scenes of §2 at 0.16–0.19 deg. The price is off-interface, and an admissible
continuation replaced by another -- and it has a size. A lone box that touches nothing reads a
higher band error than it did, by 0.06 to 0.34 deg in the mean, because every corner quadrant
now reads the diagonal of its two faces: at equal grid against the exact interface oracle the
350 box goes 0.358 -> 0.473 deg at N = 256 and 0.179 -> 0.237 at N = 512, the 120 x 150 rod
0.099 -> 0.279 and a 200 x 150 box at 25 deg 0.249 -> 0.587 (N = 512), with the fraction of the
band past 45 deg falling to zero on the 350 box and rising to 0.13% on the other two. The
`'contour'` raster instrument the goldens are booked against sits nearer the fold at every order
on every lone-box golden -- the rod, the 350 box, the two-shape pair of `test_lattice_pytree.py`
-- which is a resemblance of extensions (`'contour'` is distance-based and extends the way the
corner-radial rule did) and is recorded as what the measurement shows, not as a verdict; each
test carries its rows. Li's rule on a box with its edges on pixels does not say the same at every
order: on the 350 box it sits nearer the fold at orders 6 and 9 (6.3e-4 against 1.03e-3, 2.74e-3
against 3.02e-3) and nearer the *pieces* at order 12, by four times (1.1e-4 against 4.7e-4).

| scene, order 6, `shape_nvf_grid_size` 512 | fold (2026-09-03) | pieces | change |
|---|---|---|---|
| 350 x 350 box on a 700 square | 0.891888043 | 0.892284142 | +4.0e-4 |
| L box, 689 x 200 at atan2(117.9, 690) | 0.918790794 | 0.918264766 | -5.3e-4 |
| 600 x 650 at 10 deg | 0.545259776 | 0.519815227 | -2.5e-2 |
| 1-D grating, 350 x 700 | 0.627676664 | 0.627676664 | 0 |
| stripe along x, 700 x 200 | 0.969594227 | 0.969594227 | 0 |
| checkerboard span, 2.5 x 0.8 on Li's cell | 0.898529436 | 0.898529436 | 0 |
| the span golden, (5, 5), 550 nm | 0.9763112427108831 | 0.9763112427108831 | 0 |

The 600 x 650 row is not a free-region shift: its faces were 1.7 deg wrong on the fold with 1.9%
of the boundary band past 45 deg (the box leaves its Wigner-Seitz cell, and the nearest interface
for part of the band belonged to a neighbour), against 0.14 deg / 0.04% now. The gratings are
bit-identical because both mechanisms are exact on them, and round shapes inside their
Wigner-Seitz cells are untouched (the `'arc'` piece is the old round branch verbatim there; one
that leaves its cell is carried over a ring since the same day, case L). Multi-shape layers holding a box move by the
same class through their per-shape field; the cross-shape blend is the ratio form, which is
direction-identical to the product it replaced (a lone round shape bit-identical; on round-only
layers 3e-14 at N = 256 -- 2.5e-14 on two circles, 1.5e-14 on a circle and an ellipse on a hex
cell -- not the 1e-15 first written).

Two goldens outside the parametric files moved and were re-derived rather than re-baselined:
the 120 x 150 rod of `test_a_length_is_a_size_and_the_transform_carries_its_sign` and the
circle-plus-rectangle pair of `test_the_parametric_spelling_has_no_frame_to_declare`; each
test carries its reference rows.

### 8a. The second half: several shapes, one blend, and the materials decide the seam

Landed the same day. A layer of several shapes was two blends -- each box's four faces into
one `(distance, normal)`, then the shapes by the ratio of those distances -- and the second
stage switches extension at the moment two shapes come into contact, measured as a 1.1e-2 step
in `sum(T)` at order 6. There is one sum now, over the faces of every box and the arc of every
round shape (`parametric._piece_field`); a lone round shape is one piece and keeps its own
field.

Two boxes that abut share a face line over a run, inside the cell or against the other's
periodic image, and the plan records that pair too. Over the run the two faces' distances are
one number by the construction a lone box uses across its own images -- every instance is
named by its *absolute* image, fold plus offset, and the partner's normal coordinate is the
primary's expression at the coincident image, so the two shapes' folds cancel out of the
arithmetic -- and the pair cancels over the run (the material runs on). Until 2026-09-11 the
**material slots decided a sign** on that record, per pair and per run, as a window in the
tangential coordinate rebuilt from the traced geometry: equal materials cancelled, different
ones co-oriented so the seam's normal survived. Since then every record cancels and a seam
between different materials is put back after the sum by its contrast (§8e), which is what
removed the contact and material-equality steps row K recorded. Beyond the run the two keep
their opposed normals, which is right for both materials. The permeability pass reads its own
slots, so the interface set is per quantity. What it measured on the day:

| scene | before | after |
|---|---|---|
| **D** two same-material bars, stacked / side by side, against the one bar they make | two-stage: a step at contact | `(n,0)` vs `(n,n)` at `psi = 0`, `(0,n)` vs `(n,n)` at `psi = pi/2`, and two-bar vs one-bar, all 4e-15..2.4e-14 at n = 3, 5, 7 (one-bar floor 4e-15) |
| **D** one 350 box against its two halves, `sum(T)`, orders 4..12 | -- | 1.09e-3, 5.11e-4, 4.73e-5, 1.51e-4, 8.05e-5: an order down, not monotone |
| **K** `eps 4 \| eps 9` bars spanning the cell | a null band on the seam, `\|n_y\| = 0.03` | `(+-1, 0)` exactly, no null; 1.4e-14 / 1.0e-13 from raster + Li at orders 6 / 10 |
| **K** two 300 boxes of different material abutting inside the cell, band vs the material-aware oracle | -- | 0.22 deg, 0.09% past 45 deg (0.33 deg against the oracle with the seam dropped) |
| the same two boxes of one material, band vs the oracle | -- | the 600 x 300 box's own numbers to 1e-7 |
| the two-rectangle position gradient, AD vs central differences at h = 1e-7 | 2.6e-6, 9.3e-5, 9.7e-5 | 1.9e-5, 3.8e-5, 8.7e-6 (the values moved with the extension: 6.90e-3 -> 8.69e-3 at d = 0.02) |

A weight's derivative moved with it, and this is worth a line because it was wrong before the
rewrite too: the ratio weight `where(d == d_min, 1, (d_min / d)^4)` gave every piece *tied*
with the nearest one a zero derivative, and such ties sit on lines a grid samples (`5 j - 7 i =
97` on the sheared cell's grid). The lone sheared box's `d(sum T)/dlx` at `lx = 350` read
5.2e-3 relative from every central difference down to `h = 1e-6`, constant in `h`; the honest
ratio (the winner's is `d / d`, exactly 1.0) leaves every value bitwise where it was and brings
it to 7e-7.

### 8b. What was deleted, and what stands in its place

Gone with the piece field, in the two commits that landed it: `_axis_lattice_periods`,
`_fold_by`, `_shorter_period`, `_reciprocal_or_zero`, `_LATTICE_DIR_TOL2`, the box branch of
`_shape_surface_normal` (its round half is `_round_field`), `_blend`, `_blend_tiled`,
`_refuse_partial_self_coincidence` and its call, `overlap.partial_self_coincidences`; and with
the second half, `_ratio_blend`, `_box_field` and `_folded_frame`. The cache key's scale-free
normalisation of a lone round shape went ahead of the round piece's ring. What stands in their
place: `overlap.face_pairs` (the sweep), `overlap.covered_length` (the union per face),
`overlap.interfaces_of` (the oracle, material-aware through `groups`), `parametric.plan_gamma`
/ `GammaPlan` / `Piece` / `Pair` (the record), `_Frame`, `_run_window` and `_piece_field` (the
replay), `_blind_plan` (a jitted solve with no record) and `check_gamma_plan_still_fits`.
`_fold_to_nearest_image` stays because the round piece reads it.

**The record is frozen.** `freeze_geometry` records every layer's plan beside its painting
plan (`StaticGeometry.gamma_plans`, in the content key), both quantities replay the one record,
a jitted solve with it builds the planned field where one without it gets the blind plan (every
piece on a ring read from the basis, no pairs -- and a basis that cannot be read, a solver built
inside the trace, is refused with the freeze message since 2026-09-06: the fixed 7x7 ring it fell
back to lacked 460 of the 479 planned instances on an unreduced basis and solved 6e-3 off; since
2026-09-06 that basis plans as its reduction, §8c, and a traced *ellipse* is refused there too,
its instance list being a size the trace cannot read), and
the eager replay re-derives the plan and refuses by name a pair that appeared or vanished, a
face gone dead or live, an image list that grew across a ring boundary, a basis whose reduction
changed. A material sweep is
never a staleness: the contrast is an array op on the slots at build time (the sign was, until
2026-09-11). The projector cache keys on the plan and, for a layer of several shapes, on every
shape's material value (`parametric._material_key`; until 2026-09-11 on each cross pair's
*equality bit*, which was every material fact the field then read), so a lone shape's sweep
hits as it always did and a multi-shape layer's rebuilds per value.

### 8c. Every image is counted on the reduced basis (2026-09-06)

**The fold was wrong on an accepted basis, and had been since it was written.** The round
piece finds the nearest image by rounding the fractional coordinates and sweeping one cell a
side (`parametric.py::_fold_to_nearest_image`), and its docstring said one cell a side was
enough for any basis the solver accepts. `as_lattice` accepts `a2 = k a1 + (50, 700)` for any
`k` -- the cell of `a2 = (50, 700)`, spelled with a longer second vector -- and on it the
Wigner-Seitz cell of the origin reaches `|s| ~ (1 + k) / 2` in fractional coordinates, past the
3x3 from `k = 3`. Measured on a lone 693 circle (0.99 of the period) against its own boundary
and level set, 4000 points: `k = 0 / 1 / 2` read 2.5e-7 deg mean, 1.2e-6 max; `k = 3` reads
**8.89 deg mean, 69.9 max**, 900 of 4000 points past 1 deg; `k = 4` 31.7 / 90.0; `k = 10` --
the basis the F1 refusal enshrined as accepted -- **43.8 / 90.0**, 3224 of 4000. Identical digits
on the fold tree (8bfc6aa): pre-existing, on every backend, on the eager path, with nothing
said. The box path was right on the same spellings (every face is carried over a size-only
ring, 441 and 479 instances there) and so was the ring ellipse (419 instances) -- at a price:
479 offsets per face for a structure whose reduced spelling needs 21, ring 14 against 3, and a
readable blind ring of 1559 under which a jitted lone box did not finish compiling.

**The fix is contained to the geometry.** `lattice.py::reduction_transform` is Gauss /
Lagrange reduction of the two vectors -- subtract the nearest multiple of the shorter from the
longer until `|a1 . a2| <= min(|a1|^2, |a2|^2) / 2`, within 1e-9 relative so that a hexagonal
cell reached through `cos(2 pi / 3)` stays itself -- returning the integer unimodular `T`;
`lattice.py::reduced_basis` applies it, and returns the *same object* when `T` is the
identity. Every enumeration of periodic images goes through it: the fold, `_Frame`'s
instance offsets, the ring and arc lists of the planner and the blind plan, `_run_window`,
`overlap.overlapping_pairs` (whose 3x3 on the basis as given accepted a 100 x 800 box on the
`10 a1` spelling that overlaps its `(50, 700)` image over a 50 x 100 patch), `face_pairs` and
the oracle `interfaces_of`. The plan records `T` (`GammaPlan.reduction`, in the content key),
so a jitted replay on a traced basis reduces with the recorded integers rather than reading
the tracer, and `dR / dA = T` exactly under `jax.grad`. Nothing on the Fourier side sees it:
`order_kxy`, the truncation window, `periods_of`, the sample grid and the origin a centre is
measured from are the basis as given, because a window on a different spelling is a different
set of retained orders. Why the 3x3 is enough on a reduced basis: with `|mu_i| <= 1/2` for both
projections, a point of the Wigner-Seitz cell has `|s1 + s2 mu1| <= 1/2` and `|s2 + s1 mu2|
<= 1/2`, hence `|s_i| <= 1`; the rounded residual sits within `|s_i| <= 1/2`, so its nearest
image is at most 3/2 cells away per index -- an integer in `{-1, 0, 1}`.

**Gates.** The circle ladder `k = 0..10` reads the `k = 0` value, 2.4e-7 deg mean and 1.2e-6
max, at every rung, and the 720 x 200 ellipse keeps its eleven instances and 1e-7 on every
spelling (`test_gamma_plan.py`); the 350 box, the 500 x 700 box, the circle and the ellipse
build one field at the same physical points on the `10 a1` and the reduced spellings to 1e-9
deg; the plan on the `10 a1` spelling is the reduced spelling's plan up to the recorded
transform (ring 3, 21 offsets, the pair at `(0, 1)`), the blind ring 25 from 1559; and on the
square, the rectangle, both hexagonal spellings, the `(200, 700)` shear and Li's checkerboard
-- reduced already -- 75 of 75 field and projector-coefficient arrays are byte-identical to the
tree before the change. The solve on the two spellings is deliberately *not* compared: the
retained order sets differ by the window, not by geometry, and at any affordable order that
difference dominates. One thing is outside this: the *tolerance scale* of the overlap check
(`OVERLAP_TOL_REL * max(|a1|, |a2|)`) is still read off the basis as given, so the `10 a1`
spelling tolerates touching ten times more loosely than its reduction -- a scale, not a
geometry.

**The boundary route carried the same fold, and the port took two folds, not one.**
`boundary.py::periodic_segments` -- the painted (overlapping) layers -- was a copy of the same
fold and 3x3 on the basis as given: two overlapping 300 x 300 boxes on the `10 a1` spelling
read `sum(T)` 0.810615440141 against 0.948626126969 on the reduction at the one window where
both spellings retain the same order set (`u = 0`, `v = 6`; `b2` is shared), the same at
`shape_nvf_grid_size` 64 / 128 / 256 -- geometry, not resolution -- while the disjoint control, the
closed form, read bitwise the same on both. For one revision that was *refused* by name on a
painted layer. The refusal over-reached: `test_oblique_lattice.py` pins that a painted overlap
survives the `k = 1` respelling `a2 = (400, 400)` of the 400 square, a genuine invariance the
sweep as given happens to satisfy for `k <= 2` (the Wigner-Seitz argument fails from `k = 3`),
and the refusal broke it. So the reduction is ported (2026-09-06): `periodic_segments` folds
and sweeps on `reduced_basis`, and the painting plan records the integer transform beside its
loops (`plan_layer` returns `(records, regions, reduction)`, in the content key), taken on the
concrete basis at the freeze so a jitted replay on a traced basis reduces with the recorded
integers, as `GammaPlan.reduction` does; a record taken on one spelling and replayed on
another is refused as stale (`check_plan_still_fits`, naming the basis). Folding the
*segments* alone moved the `10 a1` answer from 0.810615440141 to 0.985549487763 -- a different
wrong number, as unmoved by the grid as the first -- because the sample points are laid out on
the basis as given, and on that spelling that is a sliver reaching ten cells along `a1`, where
no image of a segment folded into the reduced cell exists. So the sample points are folded
into the reduced cell by the same rule (`fold_into_cell`); on a basis that is reduced to begin
with the fold is `x - 0.0 * a`, and the field is the field it was, to the bit. Pinned in
`test_boundary.py`: the nearest distance and normal at 4000 identical physical points agree on
`k = 0 / 1 / 3 / 10` to 1e-13 and 2e-6 deg; the solve on `k = 10` reads the `k = 0` value
**bitwise** (the structure moves by `5 a1`, a lattice vector, and the sample grid folds onto
the same points); `k = 1` and `k = 3` read one value, within 1.2e-4 of it (their sample grids
fold half a pixel off -- a sampling difference of the size of the route's own moves between
`shape_nvf_grid_size` 64 / 128 / 256, 3e-6 to 9e-5, and the same at every `k` of one parity, which is
what says it is the grid and not the fold); the jitted replay over a traced lattice equals the
eager one to 1e-12; and three mutants -- the reduction dropped, the point fold dropped, the
plan recording the identity -- are each killed by the bitwise pin.

### 8d. JAX shape `solve_field` — FIXED (2026-09-07)

The solver pytree now carries shape strings (such as `type`) as static declarations,
while shape dimensions and Material values remain dynamic leaves. The internal
`_ShapeStructure` view preserves the original list/dict/Material tree on reconstruction.
Changing a declaration changes the treedef; changing a numeric value does not freeze it
into a compilation key. Previously every parametric call failed before tracing because
JAX tried to accept the shape's `type` string as an array argument.

The supported recipe is:

```python
solver = wavebit.rcwa(..., answers='field')
geometry = solver.freeze_geometry()
result, field = solver.solve_field(4, 4, 3, geometry=geometry)
```

The frozen geometry requirement and eager staleness checks are unchanged. Regression
coverage in `tests/rcwa/test_parametric_field_jit.py` compares the compiled field with eager
JAX and NumPy for lone and overlapping magnetic shapes on square and sheared cells,
checks static declarations versus dynamic values, and differentiates the reconstructed
field with respect to width and permittivity. The raster field and solver round-trip
regressions remain applicable too.

Since 2026-10-13 this recipe is the compatibility interface, `wavebit.compat.legacy`. The
public lifecycle, `rcwa.prepare(...)` then `prepared.run(problem)`, refuses a shape dimension
traced under `jax.jit` (`prepared.host_topology`) and differentiates one under eager `jax.grad`.


### 8e. The seam contrast (2026-09-11)

**Corrected 2026-09-13: material phase and positive-gap evidence.** The first contrast
implementation ranked materials by `|eps|`. That rank flips when distinct materials have
equal moduli, although their contrast stays nonzero. It caused a finite jump in both the
projector coefficients and transmission, including for passive complex materials and for
the real pair `4 | -4`. The claim that this could not happen for real materials was wrong.

The correction uses the complex material difference directly. After the signed piece sum,
each opposed pair of different owners adds

```text
delta = eps_b - eps_a,           scale = |eps_a| + |eps_b|
c = (|delta| / scale)^4,         q = delta / |delta|
h = 2 w_a w_b / (w_a + w_b)
S += c h max(0, -n_a.n_b) q (n_a - n_b)
n = S / sqrt(|S_x|^2 + |S_y|^2), P = n n^H
```

Zero difference sets `q = 0`; two zero slots set `c = 0`. For nonzero scale the product
`c q = delta |delta|^3 / scale^4` is continuous through material equality. Exchanging owners
reverses both `q` and `n_a - n_b`, preserving their product. No modulus ranking remains.
On a live seam, the two weights are one and every other piece has zero weight, so `S` is a
nonzero complex multiple of the real interface normal. Its phase cancels in `P`: the exact
normal projector survives, including at equal moduli. The field is allowed to be complex
away from the interface; no geometry or material is changed.

Real input types keep the real field and three symmetric projector components. Complex
inputs keep both parts of the normal and four Hermitian components `(xx, xy, yy, yx)`.
`yx` is the conjugate of `xy` **before** the Fourier transform; conjugating a coefficient
without reversing its Fourier index would also reverse its translation phase. NumPy tiling
preserves the field's dtype, and the coefficient cache distinguishes real and complex input
representations even when their values coincide. Positive real materials recover the old
orientation, and equal materials add exactly zero. The separate circular dyad construction
is unchanged.

**Why retain the fourth power.** The seam competes against inverse-fourth-power distance
weights. With the fourth power on material contrast, the shrinking seam band is linear in
the material difference. The K equality ramp below still follows the explicit Li rule
within 4% from `d = 1e-7` through `1e-2`, rather than keeping the old equality-bit step.

**The opening correction.** `opened` previously subtracted `gap/2 * sign(cx)`, moving
centres `-150` and `+150` inward. Its requested `+1e-9` was a physical gap of `-1e-9`, an
overlap. The historical `production` and `before` log headers now label that mistake; their
ladder and matrix contact columns must not be read as positive-gap evidence. The helper now
adds that displacement, and a geometric test checks both edge spacing and unchanged sizes.
The separate `three` experiment already moved the outer shapes apart.

All tables below use the corrected instrument `studies/rcwa/nvf_seam_contrast/nvf_seam_contrast.py`. The JSON log
records source digests and run tags: `pre-contrast-positive-gap` imports the `b92e85a` package
(landed as `4cbfa56`), `modulus-ranking` imports `77cf5dd` (landed as `bbb4216`), and
`material-phase-positive-gap` runs the fixed package.
The two historical inward-opening runs remain in the log for provenance.

**Crossing equal moduli.** Two touching rectangles of heights 300 and 280, widths 300,
centres `(-150,0)` and `(150,0)`, in a 700 square cell. Background/top/bottom are `1/1/2.25`,
thickness 300, wavelength 900, theta/phi/psi `0.2/0.13/0.2`, order `(2,2)`, N=128.
`eps_a=4`, `eps_b=base*(1 +/- h)`. The table reports the signed two-sided transmission
change. Li is a continuity control at the same order, not an infinite-order reference.

| base | h | magnitude ranking (`77cf5dd`) | material phase | explicit Li |
|---|---:|---:|---:|---:|
| 2 + sqrt(12)i | 1e-04 | +4.456e-04 | -2.792e-05 | -2.656e-05 |
| 2 + sqrt(12)i | 1e-06 | +4.733e-04 | -2.792e-07 | -2.656e-07 |
| 2 + sqrt(12)i | 1e-08 | +4.736e-04 | -2.792e-09 | -2.656e-09 |
| -4 | 1e-04 | +3.401e-02 | -1.289e-03 | -4.691e-04 |
| -4 | 1e-06 | +3.583e-02 | -1.289e-05 | -4.778e-06 |
| -4 | 1e-08 | +3.585e-02 | -1.289e-07 | -4.778e-08 |
| 4i | 1e-04 | +1.263e-03 | -2.487e-05 | -2.533e-05 |
| 4i | 1e-06 | +1.287e-03 | -2.487e-07 | -2.533e-07 |
| 4i | 1e-08 | +1.287e-03 | -2.487e-09 | -2.533e-09 |

The old coefficient jump stays at `3.074e-2` for the first pair as h shrinks. It now falls
from `2.736e-6` to `2.736e-8` to `2.736e-10`. For `4 | -4`, it changes from a fixed
`1.456e-1` to zero. The transmission changes likewise shrink with h. JAX eager/JIT and
PyTorch agree with NumPy, and material derivatives through the crossing agree with central
differences. Tests also cover exact normals on a horizontal seam, projector Hermiticity,
unit trace, rank one, equal-modulus listing swaps and real/complex material equality.

**K order ladder, with an actual positive gap.** Two 300-square boxes, `eps 4 | 9`,
phi=psi=0; otherwise the same operating point. Contact uses gap `+1e-9`, N=512;
equality uses `T(9+1e-7 | 9)-T(9 | 9)`, N=128. Before is `b92e85a` (landed as `4cbfa56`),
after is the material phase. The equal-material control uses `4 | 4` on both trees.

| order | positive-gap step: before -> after | same-material control | equality step: before -> after (Li) | distance to Li at contact: before -> after |
|---:|---:|---:|---:|---:|
| 4 | -2.742e-03 -> +2.182e-12 | +8.378e-07 | -5.019e-03 -> +2.357e-09 (+2.274e-09) | +2.070e-03 -> +1.065e-04 |
| 6 | -8.709e-04 -> +1.436e-12 | +1.843e-06 | -4.820e-04 -> +2.144e-09 (+2.194e-09) | -4.860e-04 -> -1.682e-03 |
| 8 | -2.099e-04 -> +1.205e-12 | +7.837e-07 | -5.981e-04 -> +2.216e-09 (+2.204e-09) | +2.635e-04 -> +5.815e-04 |
| 10 | -7.198e-04 -> +1.452e-12 | +2.749e-07 | -1.414e-04 -> +2.214e-09 (+2.210e-09) | +6.325e-04 -> +3.185e-04 |
| 12 | -3.429e-04 -> +1.262e-12 | -7.392e-07 | -4.000e-05 -> +2.194e-09 (+2.207e-09) | -1.123e-04 -> +5.905e-05 |

The K contact step is about `1e-12`. The same-material 2-D control still has a roughly
`1e-6` residual; it is not a rounding-level contact result and this change does not fix it.
The material-equality ramp ratio to Li at order 4 is 1.036 from `d=1e-7` through `1e-2`,
1.082 at 0.1 and 1.117 at 1. The listing swap at N=504 (216 whole anchor pixels) is below
`2e-14`; N=512 keeps the first-shape anchor's sampling difference of `4.38e-5`.

**Held-out matrix, corrected positive gap.** Order 4 unless named, N=512. The equality ramp
uses `T(eps_b+1e-3 | eps_b)-T(eps_b | eps_b)` on each cell's own geometry. The band compares
the field against the material-aware exact-interface oracle over 1.5 pixels.

| cell | positive-gap step: before -> after | equality ramp: after / Li | band: mean degrees / fraction over 45 degrees | distance to Li at contact: after |
|---|---:|---:|---:|---:|
| 4\|9 | -2.742e-03 -> +2.182e-12 | +2.366e-05 / +2.274e-05 | 0.230 / 0.0018 | +1.065e-04 |
| 2.25\|12.25 | -2.307e-04 -> +9.251e-13 | -7.078e-05 / -7.795e-05 | 0.202 / 0.0009 | -1.854e-02 |
| 4\|4.4 | -6.156e-05 -> +3.163e-11 | +5.724e-06 / +5.847e-06 | 1.050 / 0.0100 | +7.280e-05 |
| lossy 4\|4+0.5j | -6.663e-04 -> -1.023e-10 | -1.122e-05 / -1.108e-05 | 0.830 / 0.0073 | -7.877e-04 |
| metal 12.25\|-10+1j | -3.159e-01 -> -2.587e-10 | -4.762e-06 / -3.881e-06 | 0.258 / 0.0009 | -1.754e-01 |
| heights 300\|280 | -2.768e-03 -> +2.309e-12 | +2.916e-05 / +2.882e-05 | 0.524 / 0.0042 | -1.691e-04 |
| rotated 0.3 (overlaps: polygon route) | -1.767e-13 -> -1.767e-13 | -1.674e-03 / -- | 0.390 / 0.0015 | -- |
| box\|circle | +7.688e-13 -> +6.362e-13 | +2.562e-05 / -- | 0.317 / 0.0014 | -- |
| theta 0 | -2.403e-03 -> +1.936e-12 | +2.989e-05 / +2.929e-05 | 0.230 / 0.0018 | -6.951e-04 |
| 700 nm | -1.397e-02 -> +2.064e-12 | -4.805e-05 / -4.477e-05 | 0.230 / 0.0018 | +6.226e-03 |
| order 8 | -2.099e-04 -> +1.205e-12 | +2.219e-05 / +2.204e-05 | 0.230 / 0.0018 | +5.815e-04 |

All eleven requested displacement changes are below `1e-9`; the rotated row already
overlaps and remains a polygon-route control, not a contact-opening validation. The three
touching boxes `4 | 9 | 12` give below `5e-12` when either outer box moves outward by `1e-9`.
These are finite-order continuity measurements, not proof of optical convergence.

**Limits that remain.** Complex material phase removes the magnitude-ranking discontinuity;
it does not choose a uniquely accurate extension off the interface. At order 4 the lossy
and metal cells still differ from Li by about `-7.9e-4` and `-1.75e-1`. Weak seams retain
larger band errors than strong seams; the contrast term remains windowless and extends past
a seam endpoint. On K the direct column above the endpoint has `|n_x|` about 0.022--0.024.
J's closing-gap cusp and the same-material control's contact residual remain.
The polygon route's material-equality step in this historical table (the rotated
row's `-1.67e-3`) was subsequently removed by section 1a's contrast envelope.

The [experimental passive closure](nvf-passive-closure.md) subsequently identified
negative constitutive dissipation in these metal and lossy matrices. Its normalized
energy form removes that defect and improves the order-12 metal comparison, but
worsens the same-material contact control. It remains explicit and does not replace
the ordinary closure. Neither that prototype nor a power-balance check closes the
remaining optical convergence question.

The pair loop is still quadratic in the number of pieces. Real inputs retain the original
real arrays and three components. Complex seams require complex arrays and a fourth Fourier
component; the previously measured 2026-09-11 runtime ratios do not quantify this extra cost.

### 8f. A sample on the Wigner-Seitz edge read its image by rounding — FIXED (2026-11-10)

**Measured on main at `b2f30f3`, CPU, float64, all three backends.** Eager `jax.grad` of
`sum(T)` for a radius-0.28 circle on `Lattice.hexagonal(1.)` (orders `(3, 3)`) missed PyTorch's
reverse mode and a NumPy central difference at many `shape_nvf_grid_size` values: 1.9e-3
relative at 13, 5.7e-4 at 14, 1.3e-3 at 21, 7.6e-5 at 65, and agreed only at grids such as
15, 16 and 128. PyTorch matched the central difference to ~1e-9 everywhere. No derivative
term was missing. JAX solved a slightly different structure (`sum(T)` 6e-6 apart at grid 13),
and its gradient was the exact gradient of that structure.

**Cause.** A grid commensurate with the hexagonal cell puts samples exactly on the
Wigner-Seitz edge, where two images of the centre are equally near: four of 169 at grid 13.
`_fold_to_nearest_image` picked the image with a strict `<`, so rounding decided the tie.
JAX's array division `(i + 0.5) / N` is an ulp off NumPy's and PyTorch's for some `i`, which
put its samples an ulp away and flipped the normal at those samples. The square and oblique
cells in the report showed no mismatch at grids 13, 32 and 64.

**Fix, in two parts.** `6ab2520` (2026-11-10) made `lattice.py::sample_grid` divide the
fractions in NumPy float64 before handing them to the backend, so the samples sit at the same
bits on every backend; that settled eager JAX
(`test_a_hexagonal_shape_gradient_agrees_on_grids_with_samples_on_a_cell_edge`). It left
`jax.jit` open: XLA fuses the fold's `d2` arithmetic and rounds one of two tied candidates an
ulp apart, and `jit(grad)` of `sum(T)` by the circle's permittivity still missed PyTorch by
2.6e-6 at grid 21 and 5.5e-6 at 65. The second part, `parametric.py::_fold_to_nearest_image`,
now replaces its best image only when a candidate is nearer by more than a rounding bound,
`64 eps (|a1|^2 + |a2|^2 + |d|^2)`. A tie therefore keeps the lowest absolute image index on
every backend, eager or jitted, and an exactly tied sample keeps the image a strict `<` kept.
The tensor curve candidates share the fold through `_nearest_centre_displacement`.

**What moved.** Near-ties that NumPy and PyTorch had been resolving by their own rounding are
now resolved by the rule, so NumPy's `sum(T)` for the scene above moved by 5.0e-6 at grid 13,
2.9e-7 at 64, 7.6e-8 at 256 and 1.8e-8 at 1024. The jitted permittivity gradient now agrees
with PyTorch to 4e-13 at grids 21 and 65. Pinned by
`tests/api/test_eager_grad_parity.py::test_a_hexagonal_layer_reads_the_same_cell_edge_image_under_jit`
and by the two `test_the_fold_reads_*` tests in `tests/rcwa/test_gamma_plan.py`: one nudges
every grid-13 sample one ulp each way, the other compares NumPy, PyTorch, eager JAX and jitted
JAX.

**Still outside this fix, then closed (2026-11-15): two instances of a round shape.** Two more
hard minima chose a direction by a strict `<` between two distances: `_round_instances`, the
ring of an `'arc'` piece whose shape leaves its Wigner-Seitz cell, and
`tensor_shapes.py::_curve_candidate`, the tensor curve candidate, which searches that ring or,
for a single-image ellipse, the 3x3 around the fold. A grid lands exactly on their switching
locus too. A mirror of the lattice that maps the shape to itself carries one instance onto
another, so every sample on that mirror is equidistant from two boundaries whose normals are
each other's mirror images. On `Lattice.hexagonal(1.)` an ellipse with radii `(0.6, 0.15)` at
`angle=pi/2` leaves its cell (support 0.525 along `a2`), and odd grids sample both mirror lines
through its centre: 2, 4 and 10 exactly tied samples at grids 13, 21 and 65. Both distances come
from `_ellipse_distance`, a bisection polished by Newton, and are computed from displacements
that round apart, so rounding chose the winner. Against NumPy, `jax.jit` read the other instance
at one sample at grid 21 and PyTorch at one at grid 65, in the ring and the tensor candidate
alike. A 1.1 x 0.3 ellipse at 30 deg, which stays in its cell, flipped under `jax.jit` at one
sample at 21 and one at 65 in the tensor 3x3. The rounding also moved with the shape. NumPy's
`sum(T)` (orders `(3, 3)`, the scene of the circle above with this ellipse in place of the
circle) jumped by 3.7e-6 between `b = 0.15` and `0.15 + 1e-6` at grid 21. Its central
difference of `d sum(T) / d b` read +1.69 there, where `jax.grad` and PyTorch both read -0.320.
The difference missed both by 9.3e-5 relative at grid 13, 1.2 at 21 and 0.31 at 65, while the
two exact derivatives agreed with each other to 2e-11.

The fix is in `parametric.py::_nearer_instance`, which both loops now call. A candidate takes over
when it is nearer by more than a margin, and within the margin the lower absolute instance
index `(M, N)` wins, compared lexicographically. The index counts cells of the reduced basis
from the shape's centre (`_instance_displacements`), and the rule does not depend on the order of
`imgs`. That order differs between a planned ring, the 3x3 and a frozen record that searches a
superset of either, and the record must replay the fresh build. "First in the sweep" would
not do. The margin covers the error of `_ellipse_distance` rather than one ulp:
`1024 eps (|a1x| + |a1y| + |a2x| + |a2y| + |a| + |b|)`, 7.1e-13 on this scene. That is about 100
times the tested accuracy of `_ellipse_distance` (5e-13 on a 360 nm ellipse). On NumPy, PyTorch
and jitted JAX, across hexagonal, square and rectangular cells at periods 1 and 700 and grids
13, 21 and 65, exactly tied distances were within 0.5 eps of the scene's length scale. The
nearest untied pair was 5.9e-6 of it. Afterwards no backend differs from NumPy at any sample,
reversing `imgs` changes nothing, and a one-ulp nudge of every sample either way changes nothing
off the shape's own centre. The central difference meets `jax.grad` to 7.9e-11, 6.3e-9 and
2.1e-9 at grids 13, 21 and 65, and the derivatives agree to ≤ 6.3e-12. NumPy's `sum(T)` is
unchanged at grid 13 and moved by -1.0e-6 at 21 and -8.8e-7 at 65, at the ties its rounding had
given to the higher index. On a disjoint tensor layer (that ellipse with a diagonal tensor,
beside a radius-0.1 circle at `(0.5, 0)`), `sum(T)` is bit-identical before and after at all
three grids. The default grid (1024, even) does not sample these mirrors for a lone shape, whose
field is built at the cell centre. Pinned by
`tests/api/test_eager_grad_parity.py::test_a_hexagonal_ellipse_that_leaves_its_cell_differentiates_alike_on_every_backend`
(grids 13, 21 and 65) and
`tests/rcwa/test_gamma_plan.py::test_a_round_shape_reads_one_instance_where_two_tie_on_every_backend`
(the ring and the tensor candidate at grids 21 and 65, against PyTorch, eager JAX, `jax.jit`,
reversed `imgs` and one-ulp nudges). Both fail under a strict `<`.

**Then audited and closed (2026-11-15): the segment candidates.** `boundary.py` chose the nearest
segment with `argmin` in two fields. One is `_nearest_projector_fields`, the hard nearest field that
tensor layers read (`average=False`). The other is `distance_gradient_normal_field`, which a solve
reaches only when a layer's interface plan has no pieces. Inside `_nearest_projector_fields`, a
stable `argsort` of the squared distances also ordered the material pairs, and that order decides
which pair the blend gives its mass to first (a prefix maximum). The scalar painted route reads
the boundary integral of §1c, which has no hard minimum, and is unaffected. Two edges that meet at
a corner tie with one shared foot, so the pick does not matter off the interface. On a medial axis
the feet are distinct and the normals are mirror images, and a symmetric outline puts its medial
axis on the grid. Both fields run in a `lax.scan` body on JAX, compiled whether or not the caller
jits, and that body rounds the two squared distances apart from NumPy and PyTorch. On a square of
side 0.5 turned 45 deg on the unit square cell, JAX read the other edge at 4, 8 and 25 samples at
grids 13, 21 and 65, and the dyad's `xy` changed sign there. A regular hexagon of radius 0.3 on
`Lattice.hexagonal(1.)` differed at 1, 3 and 17 samples at grids 21, 64 and 65. PyTorch matched
NumPy everywhere, and axis-aligned boxes never differed, since their ties stay exact. The
material-pair order flipped as well: two 0.3 x 0.15 boxes of permittivity 4 and 9, tilted +-0.3 rad
either side of the square cell's mid-line, read a dyad 0.17 away at one sample at grid 65. The
end-to-end scene puts the turned square in a tensor material `[3.8, 4.2, 4.5]` beside a
radius-0.08 circle (permittivity 2) at `(0.42, 0.42)`, in the slab of the scenes above (orders
`(3, 3)`). There JAX's `sum(T)` sat -1.0e-3, -1.5e-3 and -1.5e-4 from NumPy at grids 13, 21 and
65. The tie also moved with the shape: NumPy's central difference of `d sum(T) / d side` read -88,
+116 and +128, where `jax.grad` and PyTorch both read -0.254, -0.266 and -0.267. The two exact
derivatives agreed with each other to 7e-13 throughout.

`boundary.py::_nearest_index` now counts every segment within `64 eps (S d_min + d2_min)` of the
minimum as tied, with `S = sqrt(|a1|^2 + |a2|^2)`. A squared distance `|p - foot|^2` rounds as
twice its length times the few ulps of `S` its coordinates carry. The fold's
`64 eps (|a1|^2 + |a2|^2 + d2)` is too wide here, because a sample near an interface is much nearer
than a cell. On a 600 nm cell it called two adjacent facets of a 256-gon a tie, with feet 6e-5 nm
apart and a genuine gap of 4.1e-9 nm^2 (270 eps of `S d + d2`). The pick then changed between two
angles of a central difference, and
`tests/rcwa/test_boundary.py::test_a_numpy_scalar_beside_a_traced_parameter_keeps_its_gradient`
read the 6.5e-13 step as 4.6e-4 of the slope (2.2e-6 with this margin, 9.8e-6 before the change).
Among the tied segments, the foot with the lowest `x` wins, then the lowest
`y`, each compared within `64 eps S`. That rule applies only to a medial-axis tie, where some tied
foot lies more than `32 sqrt(margin)` from the `argmin`'s. Elsewhere the plain `argmin` stands,
because feet that nearly coincide carry nearly one direction and the nearer is the geometry's
answer. Beyond a box's corner, on the line of one of its edges, the corner and the foot on the
edge sit `h` apart when the box moves by `h`, and their squared distances only `h^2` apart. Taking
the lowest foot there turned the direction by 5e-8 rad at `x - h` alone, and
`tests/rcwa/test_tensor_shape_integrated.py::test_painted_shape_and_cell_gradients` read that as
1.4e-3 of its central difference (1.6e-6 now, as before the change). Tied feet on a medial axis are distinct
points, a facet or more apart, so their order is far outside rounding. The lowest *index* would
also have been backend-neutral, but reversing a loop renumbers its edges, and
`tests/rcwa/test_boundary.py::test_the_normal_field_does_not_care_which_way_a_hole_is_wound` read
the cost: under that rule a hole's coefficients moved by 1.6e-5 between its two windings. A
reversed edge has the same foot, so with the foot rule they move by 7e-18, and the field by
1.1e-14. Until then that test had pinned 20 pixels moving by one facet angle at exact `argmin`
ties, and it now pins that no pixel moves. `_nearest_first` orders the material pairs the same
way: a pair precedes another when nearer by more than the margin, or when tied within it and
first in label order, the candidates now being listed by their sorted region labels. On NumPy,
PyTorch and jitted JAX, across the square and hexagonal cells at periods 1 and 700 and grids 13
to 65, tied squared distances were within 2.2 eps of `S d + d2`. The nearest untied gap was 1.1e-8
of `|a1|^2 + |a2|^2`. Afterwards no backend differs from NumPy at any sample of
these scenes, in either field. JAX's `sum(T)` meets NumPy's to 2.8e-15, the central difference
meets `jax.grad` to 2.1e-10, 1.0e-8 and 4.7e-9 at grids 13, 21 and 65, and the derivatives agree
to 8.6e-13. NumPy's `sum(T)` for the tensor scene moved by -6.6e-4, -8.5e-4 and -4.3e-5 at those
grids, because many of its diagonal samples are tied and NumPy's rounding had decided them. The
diagonals of that square run through the cell's centre, so an even grid, including the default
1024, does not sample them. Pinned by
`tests/rcwa/test_boundary.py::test_a_medial_axis_sample_reads_one_segment_on_every_backend` (the
turned square at grids 13 and 65, the hexagon at 21, the mirrored pair at 65; both fields against
PyTorch, eager JAX and `jax.jit`) and
`tests/api/test_eager_grad_parity.py::test_a_tensor_polygon_on_its_medial_axis_differentiates_alike_on_every_backend`
(grids 13 and 21: `jax.grad`, torch backward, NumPy central difference, and JAX's `sum(T)`
against NumPy's). All 6 cases fail under the strict `argmin` and `argsort`. The jaxpr marker of
`test_the_jax_path_is_one_loop_and_not_one_copy_per_chunk` is now the one `argmax` that
`_nearest_index` leaves per body, in place of the `argmin` it replaced.

**Still outside this fix.** An odd grid also samples the shape's own centre, where the level set
has no gradient. The normal there is whatever `_hypot_safe` leaves, and a one-ulp nudge turns it
arbitrarily. Every backend reads the same value unnudged. This is a degeneracy of one instance,
not a tie between two, and it is not changed here.

## 9. The cases, A to L, as of 2026-09-11; rows updated through 2026-10-01

The letters are the design's. "Exact" means the field equals the geometry's on the interface
set; a band error is against `overlap.interfaces_of` over 1.5 pixels at N = 512, and the gate a
scene is held to is the scene's own -- the fixed-normal wedge beyond a run's end reads 0.22 deg
on the K seam, 0.27 on the A|B|C scene and 0.32 on two same-material boxes 300 and 400 tall
(identical whether the taller one is upright or turned a quarter turn, so the wedge, not a
defect), and a new contact scene is gated by comparison with its one-shape spelling or by its
separation from the mutants that must fail it (`tests/fixtures/rcwa/gamma_instruments.py::band_error`).

| case | scene | status | measured in |
|---|---|---|---|
| A | a 1-D grating written on a 2-D cell, `ly = P` | exact; `max\|n_y\| == 0.0`, raster + Li to 1e-11, the (5, 5) golden bit-identical to the fold | `test_nvf_self_coincident_faces.py`, `test_gamma_field.py` |
| B | a box on a sheared cell, a tilted box meeting its own image part way | built (refused until 2026-09-06): 0.16 deg / 0.11% and 0.18 deg / 0.15%; rotation with the frame an invariance to 5e-12 | `test_nvf_self_coincident_faces.py`, `test_gamma_field.py` |
| C | the bar that tiles Li's checkerboard cell | the plan is empty, the field the constant `(1, 0)`, the solve the slab's to 1e-12 | `test_gamma_plan.py` |
| D | two touching same-material bars; a box against its two halves | the one bar they are, to float noise (§8a); the 2-D residual an order down by order 8 | `test_gamma_layers.py` |
| E | a shape whose material equals the background | its faces are kept; a pair-free field is bit-identical across any material sweep, and so is a multi-shape field whose materials sweep *together* (equal materials read a contrast of exactly zero, and the sum is bit for bit what it was before 2026-09-11); a touching or nearby pair of *different* materials varies continuously with their contrast since 2026-09-11 (§8e), where its field depended on the equality bit alone | `test_gamma_layers.py` |
| F | a shape nested in another | **fixed 2026-09-07** — actual polygon interface intervals; equal-material inner contours are absent throughout the cell (§1) | `test_polygon_interfaces.py` |
| G | a shape named a period over | exact: the plan is position-free and a lone shape rides a phase; a multi-shape layer is periodic to 1e-9 | `test_gamma_plan.py`, `test_shape_position_gradients.py` |
| H | a shape larger than the period | **refused**, as before (§1) | `test_parametric.py` |
| I | ties: a dead pair's line, a surviving pair's midline, a box's centre | the axis of the pair that did not cancel, across shapes; `(1, 0)` when both or neither did; zero null normals at N = 128 / 256 / 512 on the checkerboard | `test_nvf_self_coincident_faces.py`, `test_gamma_field.py` |
| J | merges: a face approaching its partner's line, two shapes coming into contact | **Closing-gap sensitivity remains unresolved.** On the square grating at order (5,5), normal grid 256, central secants with `h=gap/10` are +0.010405 / +0.73117 / +50.640 at gaps 1e-2 / 1e-4 / 1e-6. The corresponding transmission differences from contact are -8.0e-4 / -3.6e-4 / -9.2e-5. This finite ladder records a large slope in the current blend, not an established physical divergence or a universal power law. Smaller gaps require normal-grid refinement; that refinement changes the measured ladder. Separating the derivative at gap 1e-4 shows the large positive contribution comes from the changing normal projector. Freezing it also disagrees with the independent Cartesian Li reference, so that is not a gradient fix. An attenuated-field candidate likewise fails the reference comparison and remains excluded. Earlier claims that a tuned ramp is the only remedy, or that these measurements prove an unbounded physical slope, are withdrawn. Historical B-onset one-sided secants at `lx=200` differ relatively by +4.2e-4 / -1.1e-3 / -1.6e-3 / -1.3e-3 / -1.5e-3 at orders 4..12; this finite range also does not prove persistence at infinite order. See `nvf-contact-followup.md` for grids, reference convergence, and the reproducible derivative decomposition. A wavelength scan over 864-936 nm at this order (2026-09-11) shows no structure resonance -- only the fixed substrate `(1, 0)` Rayleigh cutoff at 910.93 nm -- and the difference from contact negative at every wavelength, so the step is a genuine finite-order step and not a resonance-shift artefact (`nvf-contact-followup.md`). | `test_gamma_field.py::test_closing_gap_has_large_slopes_on_the_documented_grid`, `test_contact_reference.py`, `test_gamma_frozen.py` |
| K | abutting boxes of different material, spanning the cell or finite inside it | The spanning seam reads the exact 1-D Li normal. The finite seam uses contrast to the fourth power and the complex phase of the material difference (corrected 2026-09-13), followed by a Hermitian normal projector. K's corrected positive-gap ladder is about 1e-12 over orders 4..12; the equality ramp follows Li within 4% for d=1e-7..1e-2. The magnitude-ranking jump at distinct equal-modulus materials is removed. Listing swaps agree below 2e-14 at an integer-pixel anchor; arbitrary anchor offsets retain sampling error. The run-end transfer was removed as algebraically neutral; the field is continuous beyond the substitution. See §8e for regenerated positive-gap tables, complex-material crossings, and the remaining finite-order errors. | `test_gamma_layers.py`, `test_gamma_frozen.py`, `test_nvf_seam_materials.py` |
| L | a lone box or ellipse leaving its Wigner-Seitz cell without touching anything; a lone round shape on an unreduced spelling of its cell (§8c) | the box reads its neighbour's face: 0.19 deg / 0.05% (0.65 / 0.64% on the fold). The ellipse too, since the second commit of 2026-09-06: while its support stays inside the cell (`h(t) <= \|t\| / 2` for every lattice vector, `parametric._arc_offsets`) the nearest centre's level set is the only one whose interface enters the cell, and the `'arc'` piece keeps its single instance and its field bit for bit -- off the curve a neighbour's tip can be nearer, and the piece reads its own instance's level set there by design (a disjoint tensor layer's curve candidates search the 3x3 around the fold instead); once it leaves, a neighbour's boundary is inside the cell and the piece is carried over a ring with the **exact** Euclidean distance to each instance (`parametric._ellipse_distance`, the nearest point's angle bisected on the sign of the tangency condition, then Newton-polished: 5e-13 against brute force, the gradient implicit). The 720 x 200 ellipse at 10 deg read 7.0 deg mean and 89.9 max on Gamma and 3.09 deg / 3.73% over the band on the fold; over its eleven instances it reads 2.5e-7 deg on Gamma and 0.194 deg / 0.00%, the same as the 690 control that stays inside. **What the threshold costs.** The fold switches instance on the cell's edge where the nearest boundary switches on the Voronoi curve between two tilted tips, so an ellipse *hugging* its edge is wrong in the sliver between the two: 0.47 deg / 0.42% at 0.9 short of the edge (`lx = 708`), 0.71 / 0.77% at 0.1 short, clean from 2.4 short out (the same shape forced over the ring reads 0.19 / 0.00% throughout). Through a solve at order 6 / 9 the fold and the ring differ by 2.6e-5 / 2.9e-5 on a 400 x 200 (the sliver is an extension there), 8.9e-4 / 3.3e-5 at 600, 1.6e-3 / 2.5e-4 at 690, 3.9e-3 / 1.9e-3 at 705 and 4.8e-3 / 2.7e-3 at 709.8 -- and that difference is the **step** `sum(T)` takes when the support crosses the threshold: +4.6e-3 from 709.8 to 710.0 at order 6, against -1.8e-4 per 0.2 of `lx` on either side. The fix that removes the step is the ring for *every* ellipse, whose price is every tilted ellipse's extension (2.6e-5 at order 6 on the 400 x 200) and eleven exact distances per build (6 ms -> 470 ms at N = 512, 1.9 s at 1024); not taken, so the step stands as a plan-level event, refused by name when a frozen record is replayed across it. **Beside another shape it stands too** (recorded 2026-10-01): there the piece's distance is its weight in the blend, and the single image reads the algebraic `\|f\| / \|grad f\|` at its nearest centre (`parametric._round_field`) where the ring reads the exact distance to the nearest boundary. Beside a 160 disc (permittivities 12.25 and 4, the operating point of `test_gamma_field.py`) `sum(T)` steps +3.879e-3 at order 6, `N = 256`, from `lx` 709.90 to 709.95, against -2.888e-5 and -2.191e-5 per 0.05 on either side (the same ellipse alone: +4.759e-3). Reading the single image's nearest boundary exactly, over the 3x3 around its fold as the tensor curve candidates do, removes that step, and was measured and not taken: it puts the ellipse's own instance switches on the Voronoi curves between its boundaries, which move with it, and the algebraic distance had kept them out of the weights. The gradient integrated over a window (Torch, order 2) then came to 0.874 of the change in `sum(T)` over +-20 nm of the position of a 480 x 150 ellipse beside a 120 disc on a 600 hexagonal cell (`N = 64`, 161 points; 0.975 at the nearest centre) and to 0.914 over +-0.1 rad of the angle of a 420 x 200 ellipse beside an 80 box on a 600 square (`N = 128`, 81 points; 1.001), so removing the step at one threshold traded it for a gradient 13% and 9% short over a translation and a turn on these two scenes. A circle never leaves: `R > \|t\| / 2` is the overlap the layer check refuses -- and since 2026-09-06 the fold finds its nearest centre on any spelling of the basis, every image being counted on the reduced one (§8c: 8.89 deg mean on Gamma at `a2 = 3 a1 + (50, 700)` before, 2.4e-7 after) | `test_nvf_self_coincident_faces.py`, `test_gamma_plan.py`, `test_gamma_frozen.py`, `test_gamma_field.py` |

**The fixed-normal decision and its price, in one place.** A face piece's direction is its
outward normal at every sample, inside or outside its tangential extent (C3 of the design's
corrections). The foot rule beyond the extent -- the corner-radial direction the fold's box
branch used -- was measured first and rejected: it breaks A (`max|n_y|` 0.76 where it must be
0, because a covered face and its partner share endpoints and their foot directions reinforce
instead of cancelling) and puts a ~4e-4 non-decaying step at every merge. Fixed normals give A
exactly, a zero step at every merge, and B and L. What they cost: ~4e-4 in `sum(T)` off the
interface on every lone box golden at order 6 (§8's table), the two-spellings residual of D in
two dimensions (a cut face weighs twice near the cut, decaying), and J's slope kink at contact,
which is the same wedge near a run's end seen through a derivative. J's cusp is not on this
list: it is the blend's, older than the pieces, and the fold had it to four digits.

## 6. What is *not* an instrument for any of this

**Translation invariance does not detect a non-periodic normal field.** Translating a whole
structure changes only phases, so `sum(T)` must be invariant, and a field blind to periodic images
ought to break it. It does not. Measured on the pre-fix parametric builder, box at angle 0,
`cy = 0` against `cy = P/4`, `truncation_order` `(8, 8)`, at `ly/P` of 0.40 / 0.50 / 0.55 / 0.60 /
0.80 / 1.00: `|delta sum(T)|` between 3e-15 and 7e-14 at every size, and at 30 degrees too. The
field was translation-covariant while still being wrong.

**Comparing one angle against another at fixed length is not an instrument either** — those are
different structures, so the difference is physics.

**Energy conservation cannot see any of it**, since the permittivity coefficients are untouched.

What does work, in order of how little it asks you to trust:

1. **The y-order invariant.** A layer that does not vary in y must give the same answer at
   `truncation_order` `(n, 0)` and `(n, m)`, because orders along a direction with no variation can
   only carry zero. It needs no second builder and no reference value, and it states its own
   correctness criterion. It requires a genuinely invariant layer, so it reaches the spanning case
   and not the merely-large one.
2. **The other modeling path, order for order**, on a geometry both spell exactly — e.g. a bar
   whose edges land on the raster's pixel grid. Any gap is factorization rather than geometry.
3. **The raster field as an oracle**, which is independent but asks the reader to accept that the
   other builder is right.


## 7. What the mutation pass reached

The piece field carries its own harness: `tests/rcwa/test_gamma_field.py::test_the_mutant_is_killed`
applies each mutant to the source (`gamma_instruments.mutated`, which says DID-NOT-APPLY and
NO-OP out loud and restores by md5), reloads, and asserts that the named instrument fails —
the flush substitution, the pair substitution, the tie and its axis, the image lists of the u
and of the v face family (killed by the L box and its transpose through the oracle band), the coverage union, and
the blend exponent. The second half added its own: the seam sign forced opposed (killed by the
K scene turned with its cell, whose seam axis the tie's `(1, 0)` fallback is 17 deg from -- a
mutant of the record's sign, which the seam contrast retired on 2026-09-11, §8e; the three sign
mutants in this paragraph describe the pass as it was run on the 2026-09-06 code, and the
mutants over the contrast -- its power, its orientation, its pair filter -- are the test file's
to list), the
winner's weight reverted to the synthesis's `d_min^4` (the 350 golden), fixed normals replaced
by the foot direction (the grating's exact zero), one face's image list emptied (the L box),
the pair sweep reading a fixed 3x3 instead of the ring (a bar along `2 a1 + a2` on the square,
as long as that vector, whose flush contact sits at `(m, n) = (2, 1)` -- it stood on an unreduced
spelling's `(-2, 1)` contact until §8c made that spelling plan as its reduction), and `mu = None`
read as unequal to 1.0 -- that one run in
a fresh interpreter, because `domain.py` then defined `Material`, which `as_material` type-checked
against and `engine` imported by name, so a reload would leave two classes of that name in one
process. Fourteen then; the verifiers' round added eight more -- the self substitution keyed by
instance alone (the double-covered face), the arc ring dropped and the ring picking by the
algebraic distance (the ellipse that leaves its cell), the sign window always open, the sign
keyed on the p piece, the sign keyed on the q piece and the run window built from the partner's half-length (the A|B|C
scene and the column above the K seam's end), and the cross-pair substitution removed (the
off-centre stacked bars, exact) -- twenty-two, all killed, none DID-NOT-APPLY. The reduced basis
(§8c) added two: the replay folding on the basis as given (killed by the 693 circle on the
`3 a1` spelling, 8.89 deg on Gamma) and the planner reducing nothing (killed by the `10 a1`
box planning on ring 14 with 479 offsets where its reduction has 3 and 21). What follows is
the record of the pass over
the fold it replaced.

Eighteen mutants over the fold, the refusal and the tie-break, each run against
`test_nvf_period_spanning_shape.py` and `test_nvf_self_coincident_faces.py`, with the source
restored and md5-checked afterwards. **Seventeen killed, one survivor, and the survivor is
explained rather than outstanding.**

Killed: fold disabled; `floor` for `round`; the reciprocal genuinely unguarded (`1/0 -> inf`);
`merged_u` forced True; `merged_v` forced False; `a1 ± a2` dropped from the candidates; `on_u` /
`on_v` swapped; the direction tolerance to 1e-2 and to 0; the fill constant `(0,1)` for `(1,0)`;
the blend exponent 4 -> 2; the x-face pair's fold deleted; the `near` reduction collapsed to a
plain minimum; the merged test turned into a 7e-4 window; the tie-break removed; the coverage
test taken per image instead of per union; and the refusal made never to fire.

**The survivor is `_shorter_period` ranking the longer candidate instead of the shorter.** Its
own docstring says the branch never has two live candidates to rank, and that is checkable rather
than assertable: align a shape axis with each of `a1`, `a2`, `a1 + a2`, `a1 - a2` in turn over
800,000 random non-degenerate cells and exactly one candidate is ever live, never two. The
algebra says the same — if two of those four lie along one axis then so does their difference,
every such difference is `2*a1`, `2*a2` or `a1 ± a2`, and that forces `a1 ∥ a2`, i.e. a degenerate
cell that never reaches here. So the branch is unreachable and the `where` is an
order-independence guard, not a ranking anybody uses. A test for it would have to build a cell
the solver refuses.

Two of the eighteen had to be re-stated before they meant anything, which is the reason to record
the pass rather than only its score. "Reciprocal without its guard" first replaced the zero branch
with a one — but `P * round(s * 1)` is still zero when `P` is zero, so the mutation was inert and
"survived" said nothing; the mutation that bites is the unguarded division itself. And "refusal
never fires" was first written with its before and after identical, which the harness reported as
a no-op rather than counting as a kill. A mutation that does not apply, or applies to nothing, is
indistinguishable from a passing test unless the harness says so out loud.

## 10. Copies of one shape in a supercell are a different description (2026-11-24)

Measured 2026-11-24 in a shared cloud container (four logical cores of an Intel Xeon at 2.10 GHz;
the `--part cause` runs on one at 2.30 GHz), NumPy, float64. The instrument and its
printed output are in `studies/rcwa/supercell_normal_field/`.

**What.** The closed-form field (`shape_normal_method='per_shape'`, the default) treats the
periodic images of one shape and different shapes differently. For one shape it takes the normal
of the nearest image, switching on the Voronoi boundary between images (`_round_instances`); it
blends different shapes by the ratio weights `(d_min / d) ** 4` (`_piece_field`, both in
`src/wavebit/rcwa/_engine/parametric.py`; the blend is §8a). A primitive cell holding one pillar
is one piece. The same array written as the supercell `(N*a1, a2)` holding N copies of the pillar
is N pieces, and a neighbour that was an image becomes a different shape. At the interfaces the two
fields agree; between the pillars they do not. The structure, the retained primitive orders and
the permittivity coefficients are the same in both cells, so the normal field is the only input
that differs.

**How far.** TiO2 pillars (n = 2.43) on fused silica, hexagonal pitch 350 nm, height 600 nm,
diameter 150 nm, 532 nm, normal incidence, s. The supercell keeps `|m| <= N*M, |n| <= M`, which
contains the primitive cell's `|m|, |n| <= M`.

N = 4 against the primitive cell: the difference in T, and in the zero-order phase in radians.
*Laurent* is `factorization='laurent'`; *interfaces* is `shape_normal_method='interfaces'`.

| | T, M = 3 | phase, M = 3 | T, M = 4 | phase, M = 4 |
| --- | --- | --- | --- | --- |
| default NVF | -3.3e-5 | +1.2e-2 | -7.1e-5 | +7.3e-3 |
| Laurent | -1.9e-15 | +3.1e-14 | -1.4e-15 | +2.0e-13 |
| interfaces (the lattice sum of §1e, since 2026-11-29) | +1.6e-8 | -1.4e-6 | +1.1e-8 | -1.2e-6 |
| interfaces on the measure of §1c (until then) | +3.7e-7 | -6.1e-4 | +3.2e-7 | +5.5e-5 |

Laurent's rule reads no normal field, and with it the two cells agree to rounding. The default
NVF difference does not move with the field's sample grid: -3.22e-5, -3.28e-5 and -3.28e-5 in T at
`shape_nvf_grid_size` 512, 1024 and 2048. The field itself, evaluated at the same physical points
by the builder the solve uses (241 x 241 points over one primitive cell about a pillar):

| from the nearest pillar boundary | largest angle (deg) | mean angle (deg) |
| --- | --- | --- |
| 0–1 nm | 0.000 | 0.000 |
| 1–5 nm | 0.000 | 0.000 |
| 5–20 nm | 0.028 | 0.002 |
| 20–60 nm | 87.5 | 1.0 |
| 60–200 nm | 90.0 | 13.4 |

The primitive cell's field is the radial normal of the nearest pillar image at all but 56 of the
58081 points, 55 of them within 1 nm of equidistant from two pillars and one at a pillar's centre.
The four pillars of the supercell carry the same field as each other.

Both cells converge to one value. For N = 2 against the primitive cell at M = 3 to 9, with the
primitive cell at M = 14 as the reference:

| M | T(1) - ref | T(N=2) - ref | T(N=2) - T(1) | phase difference (rad) |
| --- | --- | --- | --- | --- |
| 3 | +3.2e-4 | +4.7e-4 | +1.5e-4 | -7.3e-3 |
| 4 | +4.2e-4 | +4.4e-4 | +1.3e-5 | -1.3e-3 |
| 5 | +1.9e-4 | +1.3e-4 | -6.0e-5 | +2.0e-3 |
| 6 | +1.9e-4 | +1.7e-4 | -2.8e-5 | +3.4e-3 |
| 7 | +5.9e-5 | +8.1e-5 | +2.2e-5 | +9.2e-4 |
| 8 | +7.2e-5 | +9.1e-5 | +1.8e-5 | -1.2e-3 |
| 9 | +3.5e-5 | +4.1e-5 | +5.3e-6 | -1.8e-3 |

The gap in T is the size of each cell's own distance from the reference, changes sign, and falls
from 1.5e-4 to 5.3e-6. The phase gap stays between 9e-4 and 7.3e-3 rad over this range. The
reference is the primitive cell itself, so this shows a common limit, not its value.

**Under `'interfaces'`, on the measure of §1c.** This is what the setting read until 2026-11-29,
and what the default's painted layers and polygons read until 2026-11-30; no solve reads it now,
and `--part cause` holds its solves on that measure. The boundary-integral field of §1c neither picks nor blends shapes, yet
two of its inputs are read off the cell rather than the structure. Its kernel radius R is half the
longest diagonal of the reduced cell: 303.109 nm for the primitive cell, 630.971 nm for the
supercell, whose reduced basis is `(4*a1 + 2*a2, a2)`. Its sample grid is `shape_nvf_grid_size`
per side of the cell, so the supercell takes a quarter of the samples per primitive period along
`a1`. `--part cause` solves the primitive cell with neither, one or both of the supercell's inputs,
and the supercell with the primitive cell's R, and compares the projector coefficients each solve
builds at the primitive orders. R(1) and R(4) are the radii of the primitive cell and the
supercell; grid / 4 keeps 1024 samples along `a2` and takes 256 along `a1`, the supercell's
density. Each row is the difference from the primitive cell as it runs by default; *coefficient* is
the largest difference over the three projector coefficient arrays (`n_u**2`, `n_u*n_v`,
`n_v**2`), with the largest difference of their constant terms in brackets.

At M = 3:

| arm | T | phase | coefficient |
| --- | --- | --- | --- |
| supercell | +3.739e-7 | -6.129e-4 | 1.1e-2 (4.3e-7) |
| primitive, R(4) | +3.582e-7 | -6.116e-4 | 1.1e-2 (1.5e-14) |
| primitive, grid / 4 | +1.573e-8 | -1.359e-6 | 5.5e-7 (4.3e-7) |
| primitive, R(4), grid / 4 | +3.739e-7 | -6.129e-4 | 1.1e-2 (4.3e-7) |
| supercell, R(1) | +1.573e-8 | -1.359e-6 | 5.5e-7 (4.3e-7) |

At M = 4, with the coefficient column as at M = 3 to the digits shown:

| arm | T | phase |
| --- | --- | --- |
| supercell | +3.165e-7 | +5.486e-5 |
| primitive, R(4) | +3.052e-7 | +5.604e-5 |
| primitive, grid / 4 | +1.133e-8 | -1.184e-6 |
| primitive, R(4), grid / 4 | +3.165e-7 | +5.486e-5 |
| supercell, R(1) | +1.133e-8 | -1.184e-6 |

Given both of the supercell's inputs, the primitive cell reproduces the supercell to 1.3e-14 in T,
9e-14 in the zero-order amplitude and 6e-17 in the projector coefficients; given the primitive
cell's R, the supercell reproduces the primitive cell on the coarser grid to 5.6e-14, 3.5e-13 and
3e-17. With these two inputs matched nothing else differs between the cells. The radius carries 96%
of the difference in T and nearly all of the phase: the wider kernel moves projector coefficients
by up to 1.1e-2 and leaves the constant terms alone. The grid carries the rest; it moves the
coefficients by up to 5.5e-7, the constant terms by 4.3e-7. The two parts add: their interaction is
at most 2e-11 in T. Each arm took 18 to 523 s here; the run takes
about 40 minutes.

**Under `'interfaces'` now.** The lattice sum of §1e has no radius to read off the cell, so the
radius part is gone and the sample grid's part is what is left. `--part lattice_sum` solves the
primitive cell, the supercell, and the primitive cell on the supercell's sampling (grid / 4 along
`a1`), measured 2026-11-30 on four logical cores of an Intel Xeon at 2.10 GHz (the first two rows
read the same on 2026-11-29, before ρ was halved; the third is rounding and read -5.8e-15,
+9.2e-14, +1.1e-14 and +1.0e-14):

| difference | T, M = 3 | phase, M = 3 | T, M = 4 | phase, M = 4 |
| --- | --- | --- | --- | --- |
| supercell minus primitive | +1.577e-8 | -1.358e-6 | +1.133e-8 | -1.183e-6 |
| primitive on grid / 4 minus primitive | +1.577e-8 | -1.358e-6 | +1.133e-8 | -1.183e-6 |
| supercell minus primitive on grid / 4 | +4.7e-15 | +4.5e-14 | +1.3e-15 | -1.1e-13 |

The supercell differs from the primitive cell by what the coarser sampling alone does to the
primitive cell, and on one sampling the two cells agree to rounding: within 4.7e-15 in T, 8.8e-14
in the zero-order amplitude and 1.0e-14 in the projector coefficients at the primitive orders. The
first two rows are the grid rows of the tables above to 0.3%. A pair of solves takes about 20 s
(about 90 s on 2026-11-29), where the measure of §1c took about eight minutes.

**How to tell.** Any comparison, under the default NVF, between descriptions of one structure that
split it into a different number of shapes per period: a supercell against its primitive cell, as
in the anchor of [the deflector study](deflector-supercell.md), or copies of a shape against one
shape with its images. The difference is at the truncation error, so it looks like convergence.

**What to do.** Compare at matched descriptions, or at orders where both have converged. When the
comparison itself is the point, `factorization='laurent'` makes the two cells agree exactly, at
the cost of its slower convergence on high-contrast boundaries.
`shape_normal_method='interfaces'` reads no length of the cell and leaves only its sample grid's
share, 1.6e-8 and 1.1e-8 in T here: `shape_nvf_grid_size` counts samples per side of the cell, so the
supercell samples each pillar more coarsely. An N x N supercell at N times the grid shares its
samples with the primitive cell and then agrees with it to rounding (§1e); an `(N*a1, a2)` supercell
cannot, since the grid is one number. The setting is experimental and slower than the default on
curved shapes (about 20 s per pair of solves here).

**Status.** Open for the default. The answers are not wrong; they are two truncations of one limit.
Whether the closed form should blend a shape's own images the way it blends different shapes, which
would make its field independent of the description and would also change every closed-form answer
at the truncation level, is a design question this entry does not decide. The radius question is
settled for `'interfaces'`: on 2026-11-29 its measure lost the radius (§1e), which removed that part
of the difference and moved every `'interfaces'` answer at the truncation level. The default's
painted layers and polygons followed on 2026-11-30, which moved the default's answers on those
layers at the same level; a layer the closed form builds did not move. The grid part comes from sampling each cell
on its own grid; how it falls with the grid size is not measured here.

## Explicit Cartesian alternative for rectangular contacts

Axis-aligned rectangular paintings can now select `factorization='li'` to bypass
the NVF normal blend and integrate live edge intervals exactly, including zero-width
contact gaps. See [supported geometry and JIT usage](../../guide/rcwa/parametric-modeling.md#cartesian-rectangles-with-explicit-li-factorization).
This is an explicit alternative for those geometries, not a change to the open J/K
NVF findings above or a claim of Fourier-order convergence for every structure.

## Rectangular contacts with circular NVF

`factorization='nvf', nvf_projector='circular'` now provides the non-cancelling
normal-dyad construction for rectangular shapes. It passes the period-gap, unequal-
material contact, material-equality, and frozen-contact JIT derivative checks.
See [usage and accuracy limits](../../guide/rcwa/parametric-modeling.md#complex-nvf-projection-for-rectangular-contacts).
The earlier J/K measurements describe the default linear field. Circular NVF
retains an open finite-order split/merged representation discrepancy and does not
close the curved-shape or resonant-convergence investigations.

### Curved circular extension, 2026-09-08

Disjoint circles and ellipses now have a circular NVF construction with compact
periodic level-set dyads and an isotropic extension away from the boundaries.
Tangent circle/ellipse and mixed rectangle/circle fixtures pass contact and JIT
derivative checks. The centre and periodic-image direction defects are checked
directly on the projector. See [the supported curved path](../../guide/rcwa/parametric-modeling.md#disjoint-circles-and-ellipses).
Overlapping curves now also have a polygon-facet correction of this extension;
see [curved painting support](../../guide/rcwa/parametric-modeling.md#overlapping-circles-and-ellipses).
The rectangular split/merged representation and tilted resonant-convergence
questions remain open. Crossing from disjoint analytic curves to polygon-resolved
painting also retains a finite polygon approximation difference; the correction
does not make that geometry switch exact. Earlier restricted scopes above record
the prior integration stages.


### Independent check of tilted resonant convergence, 2026-09-08

The optional S4 bridge now checks the actual square reciprocal-order set and
matches Wavebit's direct-rule transmission on the tilted contact fixture to
1.25e-12 or better at orders 6, 10, 14. This isolates the remaining difference
from the direct-rule Maxwell solve and the physical input conventions. The
circular projector also matches the exact normals on the regular visible faces
of this fixture, including periodic images. These checks do not certify Fourier
convergence: at order 22, grid 512, circular NVF gives T=0.853755019 and S4 direct
gives T=0.890772020 (difference 0.037017001). Neither is a converged reference. See the
[comparison, rejected alternatives and reproducible commands](nvf-contact-followup.md#independent-tilted-fixture-comparison-2026-09-08).

The [resonance-position study of 2026-09-11](nvf-contact-followup.md#resonance-position-convergence-on-the-tilted-fixture-2026-09-11)
settles what that difference is: a reflection resonance riding the substrate
`(1,0)` Rayleigh line at 910.93 nm, with 900 nm on its flank. Both order
ladders approach one resonance position from opposite sides at about `1/N`
(peak `914.5 +- 0.1` nm; `T(900) = 0.867 +- 0.003` by common-limit
extrapolation through order 26, with the degree-4 Rayleigh FEM at 0.866 and
its own wavelength scan putting the peak at 914.60 nm).
Neither order-22 value is the answer; circular NVF is nearer by a factor of
about two at the same decay rate.

The newer [independent FEM study](nvf-independent-fem.md) caught a separate
reference-boundary bias: a short PML appeared stable under mesh refinement but
reflected a near-grazing substrate diffraction order. Its 0.876 transmission
plateau is excluded as a reference. The study now also checks a Rayleigh/DtN
boundary with both modal and volume flux readouts.

A [material-defined energy closure](nvf-harmonic-energy.md) is being evaluated
separately. It removes the tested split/merged difference and approaches the
independent p-polarized contact derivative as its internal electrostatic order increases,
but retains inner-order and resonant convergence errors. Its opt-in JAX study
now verifies first derivatives under JIT against independent NumPy secants,
including zero gap, zero contrast and a movable equal-material seam. At inner
order 255 that p derivative still differs from the independent reference by
about 0.54%. The expanded s-polarized check fails much more strongly: its slope
is about 12.25 times too small at every tested inner order. A conforming 2D cell
calculation now narrows the static energy enclosure by about 1,100 times,
separating the auxiliary-field error from the missing thin-gap normal-field
variation. [Measurements and remaining limits](nvf-cell-corrector.md).
A subsequent [conforming thin-gap formulation](nvf-thin-gap-energy.md) passes
both polarization contact checks on the rectangular control: the s derivative
error decreases to about 0.001% with interface refinement. It retains the gap
field in the actual forward energy and supports JIT gap/material/width
derivatives. General primitive partitions and tilted interfaces are not yet
supported by that new study.
A further [material-jump extension](nvf-partitioned-gap-energy.md) now preserves
equal-material partitions in the same contact model for translated horizontal
rectangle tilings. Its material and seam derivatives remain live at equality,
and both polarization contact gates continue to pass. A real interior material
interface away from mesh nodes still has measured cell error; nested mesh
refinement reduces it while retaining representation invariance.
The new independent static check also finds inaccurate one-sided derivatives
when an unequal material seam moves through a mesh node. This has its own strict
expected-failure gate and prevents adopting the new model as a general method.
These research instruments do not change the production NVF dispatch or close
its open limits.

The latest [material-harmonic coordinate study](nvf-harmonic-coordinates.md)
resolves the closed mixed-bar static seam error by moving the field jump
inside each fixed element and changing the affine lift and forward energy
consistently. Closed static and optical seam/material derivative checks now
pass against independent controls, alongside the partition and p/s contact
gates. At a positive gap, a smaller mesh-node sensitivity discrepancy remains:
the tested s one-sided slopes differ by 1.76e-6 per nm at the default mesh and
8.87e-7 after four x subdivisions, above the 1e-7 target. This has a separate
strict expected-failure test. General geometry and production adoption remain
open; the previous model's failure is retained as a control.

The subsequent [integrated continuous-flux basis](nvf-continuous-flux.md)
also makes the body displacement continuous across artificial mesh nodes.
The same positive-gap seam gate now passes: at the stated order-2 fixture,
the one-sided derivative difference is 2.26e-9 per nm. JIT agrees with both
sides, and the partition, contact and independent closed-laminate checks
remain passing. The old local-coordinate failure is retained for that old
model. Nested refinement still changes positive-gap transmission, so optical
convergence, general geometry and production NVF integration remain open.

The [finite-gap convergence extension](nvf-gap-convergence.md) now resolves
interior gap variation with hierarchical bubbles, defaulting to degree 4,
and supports nested body refinement. Contact and partition checks remain
passing. At the measured order-16 mixed rectangle, its p transmission differs
from the independently fitted cell projection by about 4.2e-6 instead of the
linear-gap model's 3.8e-5. The s difference remains about 6e-5 after the recorded
body refinement. The fitted reference's static enclosure is below 8e-7, but
outer-order transmission changes are still larger. Static bounds and interface
derivative checks do not close that optical convergence question; production
NVF and general geometry remain separate outstanding work.

The opt-in [material-defined mesh extension](nvf-interface-resolution.md)
now narrows the tested static enclosure by about 64% with the same number of
unknowns while preserving redundant partitions and contact/material/seam
derivatives. At 5183 unknowns and outer order 16, the s discrepancy against
the fitted-cell control decreases from 5.99e-5 to 4.45e-5. Independent controls
now reach outer order 20, but the fitted-cell p/s transmission still changes
by 2.50e-4 / 8.24e-5 from order 16. Thus the improved cell resolution has not
closed optical convergence, general geometry or production integration.

The [directional follow-up](nvf-directional-convergence.md) now varies the x/y
Fourier half widths independently and reaches square order 24. It finds that
the small s change from 20 to 24 contains opposing x/y contributions, so the
square sequence alone can mask unresolved error. A better allocation of cell
unknowns reduces the order-16 s difference against the fitted cell by another
60%, using 5039 instead of 5183 unknowns. The contact-edge setting also needs
refinement: edge_fraction=1e-4 misses the existing s contact gate, while 1e-5
passes it. Diagonal equilibration of the same equations removes the resulting
conditioning warnings without changing the forward formulation or stopping
gradients. These improvements retain the open optical and general-geometry
questions; they do not complete production NVF development.

The [polynomial body implementation](nvf-polynomial-body.md) now improves the
research model's forward potential with conforming interior y bubbles. At the
same 5039 unknowns it narrows the static enclosure by another 37% and reduces
the order-16 s discrepancy against the fitted-cell control by about 82%.
Independent integration, partition, JIT and contact criteria remain passing.
A finer 59969-unknown FEM cell changes the comparison values by only about
1e-8, so the measured improvement persists. The implementation remains in
`studies/`; it does not update the production NVF dispatch or establish outer
optical convergence or general-geometry support.

The [x polynomial-flux comparison](nvf-polynomial-flux.md) adds a tested
experimental space but finds no equal-dimension static advantage over more
intervals in the original linear-flux model. A finer setting of that original
model reduces the order-16 p/s fitted-cell discrepancy by another 55% / 49%,
using 50% more unknowns. Another allocation halves the static enclosure while
slightly worsening the s transmission comparison, emphasizing that the static
interval is not an optical error bound. Production behavior and the unresolved
outer-order/general-geometry gates are unchanged.

The [mirror-sector implementation](nvf-mirror-convergence.md) now reduces the
cost of the same finite NVF closure and propagation, with a measured 3.47
speedup at outer order 16. Directional and square measurements extend through
order 40. The p square increment is still about 5.3e-5, and the smaller s
square increment hides opposing x/y contributions. A separate Cartesian
factorization control shows similar drift; neither sequence is declared
converged.

The [scattering-doubling implementation](nvf-scattering-doubling.md) separately
addresses the approximately 6 ppm material-gradient bias in the existing
regularized eigenvector derivative. A short-slice series and scattering
composition avoid eigenvectors entirely; the recorded s difference from the
first NumPy secant falls to about 0.028 ppm and the original two-step gate
passes. Its opt-in polynomial-body adapter also passes JIT gap/seam/material,
partition, translation and independent p/s contact controls. Exact layer
graze is checked against an independent Jordan-limit slab calculation.
This remains a lossless single-layer research path: production derivatives,
the old Fourier auxiliary field's separate contact failure and the general
geometry/outer-convergence limitations are unchanged.

The [combined mirror/doubling path](nvf-mirror-doubling.md) now restricts the
same live closure and propagation under JAX, with unchanged symmetry and
physical acceptance criteria. It matches the modal values through order 24
and the refined slice count, and retains contact, material, partition and
layer-graze controls. The measured order-8 warm value-plus-material-scale
derivative time falls from 1.922 to 0.513 seconds; this excludes a new cell
solve and is not an end-to-end optimization speed claim. The tested NumPy
forward sweep is still faster with modal mirror propagation, which remains
the default. Production NVF, general geometry and outer optical convergence
remain open.

The [rigid-pose extension](nvf-posed-gap.md) adds laboratory translation,
rotation of the pattern together with its lattice, live incidence angles and
complex diffraction amplitudes to the conforming research model. Independent
phase, tensor-rotation, slab and ten-parameter derivative checks pass. It does
not rotate independent objects within a fixed periodic cell. Extending the
contact control to mixed materials exposed an additional cell-resolution
error at real interior seams. A [localized basis](nvf-local-flux.md) preserves
the same space while allowing sharper grading; the stated mixed-material JIT
contact fixture now passes both polarizations under the original 1e-7 per nm
criterion. Default coarse grading, other contact geometries and high-order
optical convergence are not certified by this result. Production integration
remains open.

The localized model's [expanded contact sweep](nvf-local-flux.md) now passes
27 profile/angle/order combinations, including two real material seams, after
explicit x refinement. A fixed exterior basis pivot avoids a further
conditioning problem on stronger contrasts. Factored integral assembly lowers
the measured component's peak process memory from 3.77 GB to .37 GB and its
time from 6.55 s to .75 s; this is not an end-to-end solver speed claim.
Sharper grading still worsens the tested positive-gap s comparison even when
its static energy enclosure improves. No universal grading setting or
converged optical reference is inferred from the contact results.

The [lower-memory energy closure](nvf-energy-closure.md) now avoids an explicit
NumPy inverse and bounds temporary Fourier assembly storage. The measured
order-32 closure peak process memory falls from 2.24 GB to .99 GB with an
action difference below 2.39e-13. Sparse parity exchange and an equivalent
bottom-interface elimination also reduce dense Maxwell work. The 59 passing
controls include complex/non-Hermitian algebra, unchanged contact and JAX
checks, and independent zero/thick slab limits. These are computational
improvements to the same finite research model, not an optical convergence
certificate or a production integration.

Square measurements now reach order 48: the p/s changes from order 40 are
-1.85e-5 / +1.25e-5, both above 1e-5. The s sequence reverses direction
again. The four-corner check finds partial p cancellation and reinforcing s
increments; both fail the combined finite increment criterion. A new
[half-cell FEM reference](nvf-mirror-reference.md) removes the
previous symmetry obstruction to independent high-order auxiliary-field
controls by solving the exact even/odd boundary spaces. Its cap-96 export
passes the original guard, quadrature refinement changes coefficients by
less than 8e-15, and order-16 transmission agrees with the earlier full-cell
FEM calculation within 7e-9. This adds an independent cell discretization;
it does not supply a 3D Maxwell reference or close optical convergence.

That independent cell comparison now reaches orders 40 and 48. The
candidate/FEM p/s transmission differences stay below 9.58e-7, while both
discretizations retain 40-to-48 changes above 1e-5. The observed remaining
drift in this fixture is therefore dominated by outer Fourier truncation.
The FEM optical process peaks at 6.95 GB. These measurements identify the
next refinement priority; general geometry, production integration and a
certified optical error bound remain outstanding.

The subsequent [modal/interface storage change](nvf-mirror-modal-memory.md)
reduces measured order-32 full p-sector peak memory from 2.12 to 1.43 GB,
with T differing by 3.27e-13. It retains every finite mode while eliminating
dense modal and boundary intermediates. The 76 passing modal/closure tests
include direct coupled-interface systems and propagating-root sign changes.
Directional checks now reach 56: p-x at fixed y=40 changes by -7.15e-6 from
48, but s-y at fixed x=40 changes by +1.19e-5. The latter still fails the
1e-5 finite increment criterion. These selected checks are not a completed
square/four-corner convergence study.

A further [FEM integration correction](nvf-mirror-reference.md#element-ownership-at-high-quadrature)
removes incorrect neighboring-material lookup at four high-quadrature points.
Both full- and half-cell reference exporters now retain each point's known
triangle. At cap 112, q32-to-q36 coefficient drift falls from 3.39e-11 to
3.11e-15; the old q32-based optical controls remain consistent within 4.87e-12
at order 16. The 13 optional FEM tests pass, including exact material Fourier
controls through order 112 on both domains. There are 89 distinct passing
checks across these two validation runs. This corrects the auxiliary
reference integration; it does not certify the remaining optical truncation
or supply a 3D Maxwell solution.

The s-y continuation now reaches `(40,64)` with T=0.9415489501558668 and
lossless residual 4.92e-13. Its last increment falls to +2.93e-6, but the
48/56/64 window still spans 1.48e-5. The small last interval does not resolve
the earlier oscillation or complete a two-axis convergence check. The
combined coefficient/optical process peaks at 6.04 GB of observed RSS. A
wider s-y window, the p-x window and missing mixed-order corners are
conditional precision-study followups, as recorded in the
[directional continuation](nvf-mirror-convergence.md#the-next-s-y-interval-through-64).

The subsequent [criterion review](nvf-mirror-convergence.md#meaning-and-status-of-the-convergence-target)
clarifies that the reviewed records do not establish the 1e-5 transmission
increment as a product accuracy requirement. It remains a provisional
research target: neither exceeding it over a finite window nor passing it
on the latest step determines the true optical error. It must not by itself
block all NVF development or trigger unbounded order increases. Numerical
integrity checks retain their thresholds; accuracy qualification and
integration of the new conforming energy construction remain separate work.
The earlier circular shape NVF is already integrated in production.

The conforming energy construction now has an explicit
[engine integration](nvf-energy-engine.md): the public
`ConvMatrices.from_energy()` closure and
[`ConformingNVF`](../../guide/rcwa/conforming-nvf.md) construction from ordinary
rectangle layers. The cell kernels live in the library and are shared with
the research instruments. Nonoverlapping rectangle sequences along either lattice axis,
uniform layers, live backgrounds, independent orthogonal periods, translations,
common lattice rotations and unequal retained-order counts are supported.
The exported stack runs through the actual Wavebit engine on NumPy, JAX
and Torch; the auxiliary cell supports NumPy/JAX x64. The general closure
preserves loss and autodiff graphs, while the patterned cell builder requires
positive real parts and independent passive loss in every material.
Independent material integrals, contact controls,
slab formulas, basis invariance and layer splitting qualify the integration.
The [rectangular-cell metric](nvf-rectangular-cells.md) is present in both
the variational equations and projected energy. Period derivatives remain
live, including contact roundoff, with independent quadrature and
stationarity controls. The [layer-axis mapping](nvf-layer-axes.md) supports
mixed tiling directions in one stack and equivalent quarter-turn rectangle
representations, with a fixed axis during JAX replay. The
[background-interval extension](nvf-separated-rectangles.md) supports separated
rectangles with equal perpendicular extent and center, including live gap
closure. Signed log-jump grading removes the artificial interface left by
the earlier independent-jump density at a collapsed interval. Automatic projector
selection, general corrector geometry and optical accuracy qualification
remain open. The
[common-loss construction](nvf-common-loss.md) supports absorbing patterned
layers with a shared ratio and independent absorbing uniform layers, with
lossless-boundary and contact derivatives, passivity, analytic contact
matrices and independent slab controls.

The [complex-material construction](nvf-complex-material.md) now permits
independent loss ratios within one patterned layer, including a lossy
inclusion in a lossless background. It uses the complex weak equations and
sesquilinear energy projection; it does not discard loss or substitute a
Li factorization. Nonpositive real permittivities remain unsupported.

The [lattice-rebasing extension](nvf-lattice-rebasing.md) accepts skew basis
vectors that describe the same orthogonal point lattice. It preserves
physical rectangles, the supplied cell-center convention and the exact
original Fourier set. The internal [full-metric affine cell](nvf-affine-cells.md)
now handles affine images of reference strip profiles on genuinely
nonorthogonal lattices, including their mixed weak terms and exact laminated
contact lift. The separate public
[`AffineProfileNVF`](../../guide/rcwa/affine-profile-nvf.md) now accepts this explicit
fractional-profile contract, with live lattice, material and offset values.
Such a shear turns reference rectangles into parallelograms;
it is not applied to ordinary physical rectangle dictionaries. General
physical-rectangle input and oblique optical accuracy qualification remain
open.

The separate [Cartesian P1 cell](nvf-cartesian-cell.md) now constructs one
physical rectangle inside an oblique cell without shearing its edges. Its
positive triangle template retains live lattice, shape, offset and
complex-material derivatives, with independent weak-system and quadrature
controls. An explicit four-choice orientation plan admits additional
contained rotations while retaining one fixed triangulation during live
replay. This bounded experimental module supports separated rectangles
on the admitted templates; it does not prove general orientation coverage,
add contact or multiple shapes, or certify optical accuracy. The explicit
[`CartesianRectangleNVF`](../../guide/rcwa/cartesian-rectangle-nvf.md) builder now
exposes one such physical rectangle per patterned layer with a required
frozen plan; it does not broaden the other builders' geometry contracts.

The separate [`CartesianRectanglePairNVF`](../../guide/rcwa/cartesian-rectangle-pair-nvf.md)
now exposes the [finite pair cell](nvf-cartesian-pair.md) for exactly two
horizontal equal-height physical rectangles per patterned layer. Its required
plan fixes original input indices, cyclic mesh choice and strictly computed
positive-gap/exact-contact state. Native geometry and material mapping and
within-chart shared-height/shared-y/contact-preserving derivatives pass
independent controls. It does not snap contact, admit contact-opening or
arbitrary one-height/vertical-center tangents, add general pair geometry, or
certify patterned optical accuracy. The existing builders retain their scopes.

A separate [NumPy finite right-opening response](nvf-cartesian-pair-opening.md)
now constructs the contact limit analytically on admitted refinement-0/1
pair charts. Independent nodal, moving-triangle and closure equations verify
its per-length derivative. This does not widen ordinary contact-preserving
JAX tangents or establish general geometry or optical accuracy.

The separate [NumPy exact finite-gap family](nvf-cartesian-pair-gap.md) also
evaluates admitted positive gaps on the same frozen contact/open chart, using
finite rescaled equations and a per-length analytical derivative. Thirty
contact/positive-gap cases pass original nodal and moving-simplex controls;
this does not change ordinary contact JVP admission or certify optical accuracy.

The separate [finite-gap automatic differentiation evaluator](nvf-cartesian-pair-gap-autodiff.md)
qualifies the physical gap right-JVP at contact and local gap derivatives at
positive gap using ordinary JAX x64 operations. Fixed-chart values and gap
JVPs agree with independent original equations and selected closure references;
this does not qualify arbitrary live geometry/material gradients, higher
responses or optical convergence. Ordinary contact-preserving adapter JVPs
remain unchanged.

The earlier [global-degree-7 FEM attempt](nvf-independent-fem.md#resource-limited-global-degree-7)
on the vertex-.070 mesh stops at 32 of 324 boundary responses after its
8-GiB RSS guard is exceeded. A retry that recomputes internal elimination
blocks also exceeds that ceiling, reporting peak RSS 9.417 GB after
8 responses. Neither attempt produces an optical value, and the different
partial executions do not establish a memory or speed improvement. The separate
[edge-only degree-7 solve](nvf-independent-fem.md#completing-degree-7-on-the-smaller-edge-mesh)
completes at peak RSS 7.056 GB. Its p/s degree-6-to-7 transmission changes
are `+6.55835e-5` / `+6.89266e-5`; individual powers still move by up to
`8.38648e-5`. That smaller mesh branch remains a distinct finite
approximation, without an optical stopping rule or general memory bound.
The later [reference-release control](nvf-independent-fem.md#degree-7-reference-release-control)
completes all 328 original requests on the vertex-.070 degree-7 mesh and
passes independent full-result review. Its peak RSS is 8,578,875,392 bytes,
only 11,059,200 bytes (about 10.55 MiB) below 8 GiB. This supplies the finite
corner, with very little observed resource margin; it does not establish
optical convergence or a general memory guarantee.

The [local film-band degree-7 comparison](nvf-independent-fem.md#separating-the-film-band-and-exterior-at-degree-7)
reduces observed peak RSS to 6.465 GB, while individual powers still
differ from global degree 7 by up to `3.06867e-5` for p and `1.24043e-5`
for s. Exterior and boundary-degree contributions can cancel in total
transmission. The local space is not an established equal-accuracy
replacement, and this run does not show a speedup.

The [independent affine comparison](nvf-affine-convergence.md) now separates
auxiliary-cell refinement from directional optical truncation. A fitted
static FEM reference reaches a relative primal/complementary enclosure of
1.43e-7 after degree-10 refinement on the tested profile. At optical order
(24,24), the [further x-refined candidate](nvf-affine-convergence.md#refining-the-candidate-at-fixed-optical-orders)
with 7,775 unknowns differs from that reference by about 1.7e-6 in p
transmission and 3.6e-6 in s. These differences are about 61%/65% smaller
than for the earlier 3,887-unknown candidate, while the relative static
enclosure narrows by 76.5% to 3.36e-5. The fixed degree-8 reference's 20-to-24
order changes remain larger: about 2.0e-5 and 5.9e-5, respectively. The
complete directional rectangles still identify y as the largest measured
s-polarized optical limitation. These are comparisons, not an independent
three-dimensional optical error bound or a release criterion.

The affine continuation through y half width 32 exposes a reversal in the
s transmission sequence. At x=20, the y=24-to-28 change is `+6.45e-6`,
followed by `+2.92e-5` from y=28 to 32; the preceding y=20-to-24 change
was negative. x=24 confirms the pattern, with changes of `+6.50e-6`
and `+2.93e-5`. Thus the small change near y=28 does not establish a
monotone tail or a stopping criterion. The auxiliary field remains fixed.

The [completed x=28 comparisons](nvf-affine-convergence.md#completing-the-x28-comparisons)
give s changes of `+6.45087e-6` and `+2.92259e-5` over those same y
intervals, so the renewed y variation persists at three tested x orders.
At y=32, x=24-to-28 changes p by `-5.65747e-6` and s by `-2.10834e-6`.
The smaller x increments and mixed terms do not bound the remaining tail.
Both new optical rows use the same fitted field and the
[direct boundary solve](../../reference/common/what-a-solve-answers.md#11-solving-only-the-requested-boundary-columns);
their largest lossless balance error is `7.20e-12`. Independent optical
qualification remains open; the candidate endpoint comparison is extended
to `(24,32)` below.

At x=24, the [next y=32-to-36 edge](nvf-affine-convergence.md#extending-y-to-36)
changes p by `+1.17108e-6` and s by `+2.94453e-5`; the s increment is
slightly larger than in the preceding y window. The degree-8 field stays
fixed, with its Fourier export extended to cap 72 and the shared cap-64
coefficients unchanged. This still supplies no optical tail bound. The
independent FEM instrument has affine reciprocal-lattice boundary data
and a separately checked physical mesh with material and periodic-pair
controls. Its [full affine Maxwell connection](nvf-independent-fem.md#affine-maxwell-connection-and-independent-controls)
now passes independent p/s slab, source and flux checks while sharing
one sparse factorization. Patterned mesh and outgoing-boundary refinement
still prevent assigning an independent optical error bound.
Its first [patterned degree/mesh ladder](nvf-independent-fem.md#patterned-affine-boundary-and-degree-refinement)
reaches FEM degree 6 and Rayleigh cut 4 at two mesh sizes. The energy
budget can close to about `1e-11` after accounting for omitted Robin
power while degree refinement still changes transmission by about
`1e-4`. Per-order comparisons expose cancellation hidden in total R/T;
these measurements do not provide a converged golden reference.
An optional [physical-edge mesh target](nvf-independent-fem.md#refining-the-physical-dielectric-edges)
now reduces the observed degree-4-to-5 p/s transmission variation by
60.8%/88.4%, with smaller changes in individual R/T orders too. The
degree increments reverse sign between the original and refined meshes;
this finite comparison does not bound the remaining optical error.

The subsequent [fixed-mesh degree control](nvf-independent-fem.md#raising-the-film-degree-on-a-fixed-mesh)
still changes p/s T by `+1.09803e-4`/`+1.14131e-4` from global FEM
degree 5 to 6 on the target-.12 mesh. A film-band-only increase misses
individual-order changes up to `5.74162e-5`/`2.33078e-5` that appear
when the remaining space, including the outer boundary, also reaches
degree 6. These changes prevent assigning an independent optical
reference uncertainty from the small energy budget. Separate physical
vertex sizing supplies another mesh control; it does not certify an oracle.

The completed [vertex/degree comparison](nvf-independent-fem.md#separating-vertex-and-degree-refinement)
finds smaller degree-5-to-6 changes on the target-.070 mesh, but they
remain `+9.00952e-5`/`+7.22772e-5` in p/s T. Adding vertex sizing at
degree 6 changes individual powers by up to `5.90348e-5`/`1.53018e-4`.
The mixed difference does not bound the remaining error; independent
optical qualification remains open.

The [nearer .070/.065 vertex interval](nvf-independent-fem.md#checking-the-nearer-vertex-interval-at-both-degrees)
now has both global degrees 5 and 6. At .065, the degree increase changes
p/s T by `+9.50082e-5`/`+5.39352e-5`: p degree sensitivity grows while
s shrinks compared with .070. Individual spatial changes still cancel,
and modal/volume disagreements grow on the .065 degree-6 mesh. This
comparison does not supply monotone accuracy or a stopping criterion.

The separately completed [degree-6/7 vertex comparison](nvf-independent-fem.md#vertex-and-degree-refinement-at-degrees-6-and-7)
gives p/s degree increments `+5.23387e-5`/`+4.23733e-5` on the
vertex-.070 mesh. Adding that target at degree 7 changes s total T by
`+7.14124e-5`, but one transmission order moves by `+1.14586e-4` and
64.24% of the absolute transmission-order changes cancel in the total.
Both finite refinement directions remain relevant; the nonzero mixed
difference and small linear/energy residuals do not bound optical error.

The [reference-degree refinement at (24,32)](nvf-affine-convergence.md#reference-degree-refinement-at-y32)
raises the fitted field from degree 8 to 10 at fixed optical order. The
p/s transmission changes are about `1.2e-8`/`2.7e-8`; the latter is about
0.09% of the previously observed degree-8 y=28-to-32 increment. This
extends the reference-field check to the y=32 endpoint, where its measured
refinement effect is much smaller than that earlier optical-order change.
It does not reproduce the entire y interval with degree 10, bound the
remaining optical error, or establish an independent Maxwell reference.

The [candidate comparison at (24,32)](nvf-affine-convergence.md#candidate-comparison-at-y32)
now gives p/s transmission differences of `-1.52748e-6`/`-3.42893e-6`
from the degree-10 fitted auxiliary field. The shared cap-48 coefficients
are exactly preserved when extending the candidate export to cap 64.
Individual R/T differences reach `1.52750e-6`/`4.91228e-6`; transmitting
orders partly cancel in the s total. This is a finite auxiliary-field
comparison with the same Wavebit Maxwell runtime, not an optical tail
bound or independent 3D accuracy qualification.

The study's full-space closure now uses tiled assembly and an exact
two-sided solve, reducing measured order-24 closure peak memory from
3.43 GB to .96 GB. The memory result concerns that stage, not the full
Maxwell solve or improved optical accuracy.

The subsequent [runtime lifetime change](../../reference/common/what-a-solve-answers.md#9-releasing-transient-2d-matrices-after-their-last-use)
releases 2D Maxwell and ETM temporaries after their last use while preserving
field declarations and grazing treatment. On the affine fixture, the direct
order-8 core's peak traced allocation falls by about 37% for amplitude and
25% for field; the order-20 process RSS observations decrease by about 7%.
The same-order per-diffraction-order R/T change is below `6.68e-12`.
These memory measurements do not establish faster execution, higher optical
accuracy or a new convergence criterion.

A subsequent [diagonal-scaling change](../../reference/common/what-a-solve-answers.md#10-keeping-diagonal-actions-out-of-dense-matrix-multiplication)
replaces 24 dense matrix products per 2D layer with row/column scaling.
ETM and SMM retain only cosine/sine vectors, and reconstructing the left
blocks at a grazing guard now takes quadratic rather than cubic work.
The same-order comparison retains the earlier memory reduction; this
changes computational cost, not the optical convergence evidence above.

The affine cell now factors its vanishing body correction by the gap,
removing a source of contact-derivative roundoff. An
[independent contact variation](nvf-affine-cells.md#contact-fourier-variation-without-subtracting-nearby-solutions)
checks every projected component through coefficient cap 2 for four real
or complex profiles and mesh configurations. This verifies differentiation
of those finite cells; continuum derivative convergence and oblique optical
contact accuracy remain open.

The [contact x-refinement study](nvf-affine-cells.md#contact-opening-under-x-refinement)
now includes subdivisions 1, 2 and 4 under the same independent quadrature
and derivative guards. Forming element coordinates locally and compensating
the independent weak products and residuals resolves the original x4
roundoff failure. The x4 JVP/reference difference is `1.23021e-9`, below
the unchanged `3e-9` guard. The largest coefficient-derivative change from
x2 to x4 is still `2.71144e-4` per dimensionless opening fraction. This
checks the finite-cell derivative and measures its spatial sensitivity;
it does not establish a continuum error bound or an optical derivative.
