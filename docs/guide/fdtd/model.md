# How the FDTD solver models a problem

`wavebit.fdtd` solves Maxwell's equations in the time domain on a uniform Yee grid. This page
explains what happens to a declared problem on the way to a result: how the domain becomes
cells, how each structure is drawn into those cells, what the boundaries, sources and monitors
are on the grid, which accuracy rules are enforced before a run starts, and what the solver does
not do yet. It is the background for reading a `check` report and for deciding whether a result
can be trusted. For a first run, start with [the runnable pulse example](../../getting-started/fdtd.md);
for the declaration API, see [domains, sources and observations](general-fdtd.md) and
[the reference](../../reference/fdtd/index.md).

## At a glance

| Piece | What it is on the grid |
| --- | --- |
| `UniformGrid(spacing=dx)` | cubic cells of one size `dx` on all three axes |
| `Domain(size, center)` | the physical region, rounded **up** to whole cells about its centre |
| `SnappedSlab`, `SnappedBox` | **cell-snapped** structures: whole cells, faces moved to the nearest cell boundary |
| `Box`, `Sphere`, `Cylinder`, `Prism` | **smoothed** bodies: each boundary cell gets a mix weighted by how much of it the body fills |
| `Open()` face | a PML added **outside** the physical region, matched to the medium that reaches the face |
| `Periodic()`, `Bloch(...)` | the cell repeats; `Bloch` adds a phase and makes the run complex |
| `PEC()`, `PMC()`, `MirrorSymmetry(parity)`, `InvariantAxis(k, k_max)` | conducting walls, a mirror plane, and an exactly differentiated invariant axis; a PMC wall and a high-side mirror act half a cell from the declared face (`resolved["boundary_planes"]`) |
| `Numerics(courant=0.5)` | time step `dt = courant · dx / (c·√3)` |
| `TimeSeriesMonitor` | the time series of one component at its nearest Yee point |
| `FieldMonitor`, `FluxMonitor`, `DiffractionMonitor`, `FarFieldMonitor` | running Fourier transforms of the fields, accumulated during the run |

Runs use double precision with NumPy, JAX or PyTorch on CPU. A restricted Torch
CUDA route admits fixed-duration voxel scenes with Periodic/Open/PEC/PMC boundaries
and static Bloch faces. Bloch scenes allow only Bloch/Periodic/Open companions
and PlaneWave or initial-field excitation; Bloch with walls or CurrentDipoles is refused.
The route also supports PML, nondispersive Material/ConductiveMaterial, SnappedSlab structures, PlaneWave,
fixed-center electric/magnetic CurrentDipole (`bspline` or `tent`), or initial-field
excitation, and TimeSeriesMonitor/FieldMonitor/FluxMonitor observations. CurrentDipole center and stamp are
static; `current_moment` uses A·m/V·m rather than plane-wave V/m amplitude. Pass
`backend='torch', device='cuda:0'`; see the [CUDA scope and validation](../../validation/fdtd/general-cuda.md).
JAX and PyTorch runs are differentiable; see [Differentiating a run](#differentiating-a-run).

For CUDA, initial E/H patterns remain static host declarations (NumPy arrays,
CPU tensors without gradients, or host callables). Direct CUDA or differentiable
tensor patterns are not admitted; the separate `InitialField.amplitude` remains
a live differentiable input.

A separate SnappedBox scope admits one static cell-snapped body strictly inside all
six Periodic faces, with scalar real Material/ConductiveMaterial background and
body, no external sources, finite real full-grid NumPy initial patterns and
TimeSeriesMonitor/final outputs only. One initial field may be `None`; tensor patterns and
callables are excluded here. Scalar material values and real initial amplitude
may remain live; shape derivatives, multiple bodies, full-span/seam cases,
Open/PML, Bloch and FieldMonitor/FluxMonitor are excluded. See the
[interior SnappedBox scope](../../validation/fdtd/general-cuda.md#static-interior-snappedbox)
for the exact contract and independent discrete validation criteria.

A separate homogeneous ADE scope admits one full-grid SnappedSlab with one Lorentz or
Drude pole, six Periodic faces, fixed finite real full-grid NumPy initial arrays
and TimeSeriesMonitor and/or final-field outputs. One initial field may be `None`; CPU
tensors, callables and component lists are excluded from this ADE scope. There
are no interfaces or external sources. Scalar `epsilon_inf`, `mu`, `gamma` and Lorentz
`omega_0` are nondifferentiable (`mu=None` means 1); their concrete values may
change on compatible prepared reuse. Only real initial amplitude and Lorentz strength or Drude
plasma frequency are live differentiable inputs in this scope. Polarization
memories start at rest: the first electric update has no carried pole increment.
The tested raw continuum startup error is first order in time; a shifted-time
diagnostic is not a correction or a second-order accuracy claim. See
[homogeneous ADE scope and evidence](../../validation/fdtd/general-cuda.md#homogeneous-single-pole-ade)
for independent discrete, eager reverse-mode and double-backward qualification.

## Units and conventions

| Quantity | Unit |
| --- | --- |
| lengths, positions, vacuum wavelengths | the problem's `Units(length="m" \| "mm" \| "um" \| "nm")` |
| times, pulse delays (`delay_seconds`), `Duration(seconds=...)` | seconds |
| `GaussianPulse(frequency_sigma_hz=...)` | Hz |
| angles: `PlaneWave(theta, phi)`, `Box`/`Prism(angle)` | radians |
| electric field (`TimeSeriesMonitor`, final fields), plane-wave and TFSF amplitudes | V/m |
| magnetic field | A/m |
| `FieldMonitor` phasors | V·s/m and A·s/m (the Fourier transform of the field time series) |
| `FluxMonitor` | J/Hz, a two-sided spectral energy (J/(Hz·m) with one `InvariantAxis` face) |
| `ConductiveMaterial(conductivity=...)` | S/m |
| `CurrentDipole(current_moment=...)` | A·m (electric), V·m (magnetic equivalent) |

The time convention is `exp(-iωt)`: a wave travelling toward `+x` varies as `exp(+ikx)`, and a
`Bloch` phase `φ` means the field at `x + L` is `exp(+iφ)` times the field at `x`. Spectral
monitors transform with `∫ f(t) exp(+i2πft) dt` over the finite run, with no window. Internally
the engine works in normalized units (`c = 1`, H scaled by the vacuum impedance); every public
input and output is converted at the boundary of the module.

## The grid

**One spacing on every axis.** `UniformGrid(spacing=dx)` makes cubic cells. Cell `i` along x
covers `[x_lo + i·dx, x_lo + (i+1)·dx)`, and the same on y and z. There is no non-uniform grid
and no per-axis spacing.

**The domain is rounded up to whole cells about its centre.** A domain of size `s` gets
`ceil(s / dx)` cells (up to round-off), and its low corner is `center - n·dx/2`. `check` reports
the requested size, the size actually used (`resolved["physical_domain"]`) and the cell counts
(`resolved["grid_shape"]`).

**The six field components sit at staggered points (the Yee cell).** Within a cell, offsets in
half cells along `(x, y, z)` are

| Component | Offset | Component | Offset |
| --- | --- | --- | --- |
| Ex | (1, 0, 0) | Hx | (0, 1, 1) |
| Ey | (0, 1, 0) | Hy | (1, 0, 1) |
| Ez | (0, 0, 1) | Hz | (1, 1, 0) |

so each electric component sits half a cell along its own axis and each magnetic component half
a cell along the other two. This matters whenever a position is read back: a `TimeSeriesMonitor` samples its
component at that component's nearest point and reports both the requested and the sampled
coordinates, and `FieldMonitor` returns each component on its own points. Nothing is interpolated.

**Absorbing layers are added outside.** Each `Open()` face gets `PML(cells=12)` cells (the
default) beyond the physical domain, so adding PML cells never moves or shrinks the region you
declared (`resolved["padding_cells"]`, `resolved["allocated_domain"]`). Explicit
`Numerics(absorber=fdtd.ConductiveAbsorber(cells=...))` instead chooses graded conductivity
padding for supported media that PML cannot match; see [its attenuation floor and
scope](stopping-and-absorbers.md).

## Time stepping

E and H are updated alternately (leapfrog): E at whole steps, H half a step earlier. The step is
`dt = courant · dx / (c·√3)` with `Numerics(courant=0.5)` by default; `courant` must lie in
`(0, 1)`, the three-dimensional stability limit in vacuum. Materials can tighten that limit: a
medium with `ε·μ < 1`, or a dispersive pole, lowers the largest stable step, and a scene whose
`dt` would exceed it is refused with the bound in the message (lower `courant` then).
`check` reports `resolved["time_step_seconds"]` and `resolved["steps"]`.

`Duration` takes exactly one of `steps`, `seconds`, or `periods` with `source="name"` (that
many periods of the named source's centre wavelength). By default a run lasts that duration.
An explicit `Numerics(stopping=fdtd.DecayStop(threshold=..., window_seconds=...))` makes it a hard cap
for concrete forward CPU execution and may stop at an earlier completed decay window.
See [automatic stopping](stopping-and-absorbers.md) for supported sources, actual-prefix
results and why this policy refuses differentiation. End-of-run decay warnings remain
separate from convergence guarantees (see [Warnings](#warnings)).

## Structures: cell-snapped and smoothed

A scene is a background material plus an ordered tuple of named structures,
`Structure(name, shape=..., material=...)`. **Structures are painted in order: where two overlap, the
later one wins.** Each shape is drawn into the grid in one of two ways, and the difference is the
most important accuracy decision in a scene.

### Cell-snapped shapes: `SnappedSlab` and `SnappedBox`

- `SnappedSlab(z=(lo, hi))` is a layer: one axis bounded, the other two filling the domain.
- `SnappedBox(size=(sx, sy, sz), center=(cx, cy, cz))` is an axis-aligned block.

Both fill **whole cells**. Each face moves to the nearest cell boundary,
`i = floor((x - x_lo) / dx + 1/2)`, and every cell between the moved faces holds the material
entirely, for all six components. So a face is moved by up to half a cell, which is a first-order
error in `dx`, and any two spans that round to the same cells give identical results. At
`dx = 0.025` µm, 0.317 µm and 0.325 µm films run bit for bit alike:

```
cell boundaries (dx = 0.025):  0.275    0.300    0.325    0.350
                                 |--------|--------|--------|
requested interface 0.317 ----------------------^  runs at 0.325
```

A face exactly half way between two cell boundaries moves to the **higher** one (toward `+x`,
`+y` or `+z`). "Exactly" allows 1e-9 of a cell, so the same coordinate written in µm or in nm, or
with a different floating-point spelling, resolves the same way. The rule does not change when the
grid's origin moves by whole cells, so the number of PML cells added outside the physical domain
does not move a face either. Because both faces of a span move the same way at a tie, a span of a
whole number of cells keeps that number: with cell boundaries on multiples of `dx = 0.025`,
`SnappedSlab(z=(0.0125, 0.0375))` is one cell, from 0.025 to 0.05.

`check` reports every moved face as a warning issue with code `geometry.cell_snapped`, the
requested span in `expected` and the cell boundaries it runs at in `actual`; `report.ok` stays
true. Choose `dx` so that layer thicknesses are whole numbers of cells, and check convergence by
refining `dx`.

Even on a cell boundary a snapped face is not exact for every component. The tangential electric
field on the face's node plane takes the material over its whole surrounding cell, so for that
field a `SnappedSlab` sits half a cell low as a whole ([G5 in smoothed occupancy](../../validation/fdtd/fdtd-subpixel-occupancy.md)).
Moving a layer as a whole changes the phases of `r` and `t` measured at the declared planes, not
the efficiencies; when phases must match another solver, a smoothed `Box` layer puts its faces
where they were declared.

Cell-snapped shapes support these scopes without a smoothing declaration:

- **Continue into an absorbing face.** A `SnappedSlab` across the axis of an `Open()` face (a substrate,
  a superstrate) continues through the PML, and that PML is matched to the slab's material.
- **Hold any supported material,** including `ConductiveMaterial` and `DispersiveMaterial`.
- **Run the whole period.** A `SnappedBox` that spans a `Periodic()` axis is clipped to the cell,
  which is how a lamellar grating tooth is written. A `SnappedBox` that crosses a periodic seam
  without spanning the period is refused, because its image on the other side would be missing.

Their geometry is static: a size, centre or span is not differentiable (the material value is).

### Smoothed bodies: `Box`, `Sphere`, `Cylinder`, `Prism`

- `Box(size, center, angle=0, axis="z")` — a rectangular block, turned by `angle` radians
  counter-clockwise about `axis`.
- `Sphere(radius, center)`.
- `Cylinder(radius, height, axis="z", center)`.
- `Prism(vertices, height, axis="z", center, angle=0)` — a polygon extruded along `axis`.
  `vertices` are counter-clockwise `(u, v)` offsets from `center` in the plane across the axis:
  `(x, y)` for `"z"`, `(y, z)` for `"x"`, `(z, x)` for `"y"`. Non-convex outlines are allowed;
  a clockwise or self-crossing outline is refused.

A smoothed body does not snap. At each of the six components' own Yee points the engine computes
the fraction of that component's cell the body fills and the orientation of the surface there,
and mixes the body's material with whatever the cell already held using the anisotropic
effective-medium rule of Farjadpour et al. (*Opt. Lett.* **31**, 2972, 2006) and Kottke,
Farjadpour and Johnson (*Phys. Rev. E* **77**, 036611, 2008). A face between cell boundaries
therefore stays where it was declared: the 0.317 and 0.325 films above give different answers
when written as a `Box`.

The rule has limits, each enforced by `check`:

| Rule | Why |
| --- | --- |
| The smallest extent the body bounds must be at least 4 cells; 4 to 8 cells warns | across fewer cells, where the mixed cells fall decides the answer more than the body does |
| Material: `Material` with a scalar permittivity and permeability; no per-axis values | the mixing rule is applied per component and assumes an isotropic body |
| No `ConductiveMaterial` or `DispersiveMaterial`, except a flat film spanning the cell | lossy and dispersive mixing is validated only for those film scopes |
| Must not touch an `Open()` face unless an unturned, transversely uniform `Box` explicitly declares `Structure.continuation` | finite-body continuation is not inferred; see [smoothed substrates](substrate-gradients.md). A cell-snapped waveguide core may continue instead (see [General-scene limits](#general-scene-limits)) |
| Must not reach a `Periodic()` face, unless it runs the whole period reaching **more than** one cell past both faces | otherwise part of it would be lost at the seam |
| Two smoothed surfaces may share a cell only where the pair can be answered exactly (below) | the mixing rule describes two media and one surface per cell; other pairs are refused: separate them by a cell or write one body |
| A smoothed surface may not cut a cell that a cell-snapped face also cuts | the cell would hold three media (see below) |

A smoothed body may sit **inside** a cell-snapped structure, or on top of another smoothed body:
a `Cylinder` or unturned `Box` standing flush on the face of an unturned smoothed `Box` is handled
by `Numerics(junction="split")`, the default (`"staircase"` and `"refuse"` are the alternatives).

**Two bodies in one cell.** Where the surfaces of two smoothed bodies pass through the same
cell and the pair is not a flush junction, the engine computes in each such cell how much of it
each medium fills -- the two bodies and whatever the cell held before them -- and mixes the
three with one rule: harmonic across the interfaces, arithmetic along them, which is exact for
parallel layers. It does so only where the volume the two bodies share in that cell is computed
exactly:

- bodies that provably do not overlap: a sphere resting on a substrate or beside a box, two
  boxes or prisms side by side with a sub-cell gap;
- bodies whose surfaces are both flat in that cell;
- any body sunk into, or standing just above, the face of an unturned `Box`.

Everything else keeps the refusal, by name: a cell two curved surfaces share (two spheres, or a
sphere and a cylinder wall: a dimer with a sub-cell gap is refused, because its registered
convergence gate did not pass), a flush joint the junction rule does not cover (two
coincident faces, such as a `Prism` or a turned `Box` standing on a face), curved bodies that
overlap, overlapping bodies of one material (write them as one body), three smoothed surfaces in
one cell, a third structure reaching the cell unless it is listed earlier and fills the cell
whole, lossy, dispersive, magnetic or anisotropic media, `discretization="stencil"`, and a
ranged (differentiated) geometry on either body. Material values of the pair may be traced.
`check` lists each pair as `clip with structures[j]` in the body block, and the run's
`SubpixelAccuracyWarning` names it. What this was measured to do is in
[the polytope clip](../../validation/fdtd/fdtd-polytope-clip.md).

The global `Numerics.junction` policy is read only by the standing body of each
supported flush pair, using the engine's role selection after substrate continuation.
The substrate and unrelated structures retain their ordinary rule, regardless of listing
order. `"staircase"` selects the owning medium at junction points; `"refuse"` rejects the
actual shared interface. Invalid values and non-default policies with no supported flush
pair are errors at `numerics.junction`. The default `"split"` needs no junction, and
prepared traced junction geometry remains supported only with `"split"`. Prepared reuse
retains the recorded policy: a traced standing body explicitly rejects `"staircase"`
at `numerics.junction`, while unrelated traced bodies leave a static staircase pair
unchanged. `"refuse"` rejects the pair during preparation; it cannot prepare a split
fallback.

Invalid selector values are reported with the public `Numerics(junction=...)` or
`Numerics(discretization=...)` spelling and the supported choices. `check` returns
a `numerics.choice` issue and `prepare` raises `ValidationError` with the same issue:
`path` identifies the selector and `actual` retains the supplied value.

`check(...).resolved["numerical_policies"]` and `prepare(...).report.resolved` record
both requested selectors and actual per-structure application. The `discretization`
rows report `stencil` only for a prepared engine operator and `voxel` for an ordinary
built-in smoothed body. `rule=None` with `whole_cell_fill` means SnappedSlab/SnappedBox retain
whole-cell fills; `custom_shape_protocol` means the custom Shape owns its fill semantics.
The built-in public `SnappedSlab` and `SnappedBox` classes are recognised exactly; user subclasses
retain the custom protocol classification in check, prepare, validate, and run provenance.
The `junction` rows report a rule only for a recorded standing body, distinguish
`junction_face` from `no_resolved_junction`, and list each pair by stable structure names
and axis. A default split request with no pair therefore reports no application.
Invalid/unsupported requests return issues rather than successful application rows.
`Prepared.validate(problem)` refreshes this report for an accepted concrete reuse;
changed structure targets or invalid ranged contacts are refused, with no stale resolved
application rows. The preparation's policy records remain an immutable snapshot.

`Result.provenance["numerical_policies"]` carries the same resolved policy schema,
computed from that run's scene and executed plan, including when a runtime guard
invalidates the fields. It describes the applied operator, not numeric admission.
Reports expose `capabilities["runtime_validation"]`: `"concrete_inputs"` when the
lowered inputs can be checked concretely, or `"deferred"` when traced inputs cannot
be read on the host. An otherwise successful deferred `Prepared.validate` report
certifies structure and policies; use the run's `validity.checks["runtime_stability"]`
for its live numeric verdict. A concrete refused value returns issues and no
resolved policy rows. Validation and execution do not mutate earlier reports or
result policy records.

**Pillars on a substrate.** Because of the last rule, a smoothed pillar cannot stand flush on a
`SnappedSlab` substrate. The choices are:

1. a fixed, transversely uniform smoothed `Box` substrate with
   `Structure(..., continuation=('z-',))`, with the pillar flush on its interior surface;
2. a finite smoothed `Box` substrate that does not reach the `Open()` face, with the pillar flush
   on it (the junction rule above);
3. a cell-snapped `SnappedBox` pillar on a `SnappedSlab` substrate (rectangular, faces snapped);
4. a smoothed pillar raised at least half a cell above the `SnappedSlab` face;
5. a smoothed pillar sunk into a smoothed `Box` substrate, or raised above it by less than a
   cell (two bodies in one cell, above).

The first choice continues a half-space substrate through the absorber. See
[the physical example](substrate-gradients.md) for its geometric restrictions and the fixed
`PML.reference_media` needed when differentiating the substrate material.

**Accuracy of smoothing.** The default rule, `Numerics(discretization="voxel")`, converged at
order 2.02 on a controlled glass-sphere study, but has not passed the curved-interface accuracy
gate in general; every run with a smoothed body emits `SubpixelAccuracyWarning` saying so. The
alternative `discretization="stencil"` passed that gate for a sphere (order 2.24 for an
`ε = 12` sphere) but applies to `Sphere` only, takes plain numbers (no derivatives), and needs a
`PlaneWave` or `TFSF` source. The measurements are in
[the Mie validation](../../validation/fdtd/fdtd-mie-validation.md) and
[smoothed occupancy](../../validation/fdtd/fdtd-subpixel-occupancy.md).

The scene-wide `Numerics(discretization="stencil")` selector is forwarded only to
smoothed bodies. `SnappedSlab` and `SnappedBox` retain their whole-cell fills. `Box`, `Cylinder`,
`Prism`, other unsupported shapes, and scenes without an applicable `Sphere` are
refused at `numerics.discretization`. Only the exact built-in `Sphere`, `SnappedSlab`, and
`SnappedBox` types pass this selector gate; custom shapes and subclasses may change the
fill protocol and are refused. This does not extend the stencil's scope:
it still requires one lone sphere in vacuum and concrete, non-differentiated values;
adding a slab or region does not make a multi-structure stencil scene supported.

### Stencil preparation memory

`Numerics(discretization="stencil", memory_bound=2 * 1024**3, ...)` sets the
host preparation prediction limit in bytes (2 GiB in this example). Omit
`memory_bound`, or use `None`, to retain the engine's default of 6 GiB. A positive
finite real number is required; booleans, zero, negative and non-finite values
are refused at `numerics.memory_bound`. A value without `discretization="stencil"`
and an applicable `Sphere` is also refused, because no preparation would read it.

The guard compares the existing prediction with the limit **before** the sparse
assembly and solve. It is an estimate, not a cap on total process memory or a
guarantee against exhausting memory. Coarsen `UniformGrid(spacing=...)`, shrink
the sphere, or explicitly adjust the bound to the available resources. Raising
it does not extend the stencil's physical scope: the current operator requires
one sphere in vacuum. For multiple structures, use
`Numerics(discretization="voxel")` or reduce the scene to the supported single
sphere. Numerical policy belongs to `Numerics`, not `Structure`.

## Materials

| Model | Use |
| --- | --- |
| `Material(epsilon, mu=None)` | real, positive, non-dispersive; a scalar or one value per axis `(x, y, z)` |
| `ConductiveMaterial(epsilon, conductivity, mu=None)` | a constant conductivity in S/m |
| `DispersiveMaterial(epsilon_inf, poles, mu=None)` | passive `Drude`, `Lorentz` and `Debye` poles with SI rates |

Refused, each with a message: a complex permittivity constant (it is right at one frequency only
— use a pole model), a full 3×3 tensor, a tabulated or evaluated material. The background
material fills every cell no structure claims and continues into the PML on every `Open()` face
it reaches.

## Boundaries

Every face is declared; there is no default. `Boundaries(x=..., y=..., z=...)` takes one face
type per axis or a `(low, high)` pair.

| Face | Meaning |
| --- | --- |
| `Open()` | outgoing: a PML outside the physical domain, matched to the uniform medium that reaches the face. Only uniform media may reach it — the background, a `SnappedSlab` across that axis, an unturned `Box` that declares `Structure.continuation` and reaches more than one cell past both transverse faces, or a `SnappedBox` core that declares continuation through that face; any other finite body touching it, or a slab or continued `Box` crossing an orthogonal `Open()` face, is refused (see [General-scene limits](#general-scene-limits)). |
| `Periodic()` | both faces wrap with no phase; normal incidence in a periodic cell. |
| `Bloch(phase=φ)` or `Bloch(k=k)` | both faces wrap with a phase; the run becomes complex (twice the memory and work). `Bloch.from_source(source, units=...)` writes the faces an oblique `PlaneWave` needs. |
| `PEC()` / `PMC()` | tangential E / tangential H vanishes on the wall. A PEC wall is the declared face; a PMC wall is the half-cell plane next to it, half a cell **outside** a low face and half a cell **inside** a high face (below). A structure reaching past one is clipped, with `GeometryClippedWarning`. |
| `MirrorSymmetry(parity=±1)` | a mirror plane; `+1` makes tangential E even across it (a PMC-like plane), `-1` odd. On a low face the plane is the face; on a high face it is half a cell **inside** it (below). |
| `InvariantAxis(k=..., k_max=...)` | a one-cell invariant axis whose derivative is exactly `ik`: the uniform axis of a 2-D conical grating, without the one-cell difference's artificial dispersion. |

**Where each wall acts.** Tangential E lives on node planes and tangential H on half planes,
so a condition on tangential H, or a mirror that images the last E layer, sits on a half plane
rather than on the declared face:

| Face | Low face (`x-`) | High face (`x+`) |
| --- | --- | --- |
| `PEC()` | the face | the face |
| `PMC()` | `dx/2` outside the face | `dx/2` inside the face |
| `MirrorSymmetry(parity=±1)` | the face | `dx/2` inside the face |

The domain is not resized to compensate: a cavity between a PEC face and a PMC face is
`L - dx/2` long, not `L`, and a mode written from the declared faces is not a mode of the run.
This is a first-order effect in `dx`; set the domain from the effective planes when it matters. `check(...).resolved["boundary_planes"]`
reports, per face, `boundary` (the face type), `declared` (the declared face coordinate along
its axis, in `Problem.units`), `effective` (where the condition acts; `None` for `Open`,
`Periodic`, `Bloch` and `InvariantAxis` faces) and `offset_cells`, `(effective - declared) / dx`.

`Numerics(absorber=PML(...))` sets every `Open()` face's layer: `cells=12` (fewer is refused
unless `allow_thin=True`), `reflection=1e-8`, `wavelength` (the sources' shared centre wavelength
when omitted), `kappa_max=2`, and `stabilizing_loss`, an optional extra loss that can suppress
bound-mode growth but also change its physical decay (see `GrowingFieldWarning` below).

`kappa_max` is a finite static real number at least 1. The real coordinate stretch is
`1 + (kappa_max - 1) * fractional_depth**4`. It applies to this absorber declaration and
its incident-wave columns; it does not change a process-wide constant. For example,
`numerics.replace(absorber=numerics.absorber.replace(kappa_max=8))` explicitly selects 8
while retaining the other settings. The default remains 2, and jobs omitting it retain
their serialized form and key. Prepare again after changing the numerical policy;
`kappa_max` is not a differentiable parameter. Material derivatives retain their existing scope.

A larger stretch changes the finite PML/PEC termination, including the decay of a nearby
resonance. It is **not** an automatic stability or accuracy fix. Increase physical clearance
in `Scene.domain`, and converge PML thickness (`cells * spacing`), grid spacing and run duration
against an independent decay reference as well as the scattering observables. More PML cells
alone add padding outside the domain; they do not add clearance. Added `stabilizing_loss` can
suppress growth while overdamping the physical resonance. The measured loss table applies to
`kappa_max=2`; other values have no tabulated sufficient loss.

The existing grazing admission rules remain in force. Their continuum attenuation is
independent of the real stretch, but finite-grid reflection is not. For a stabilized face,
the exact discrete return and its pure-stretch comparison both use the requested `kappa_max`.
Passing these checks does not establish all-mode passivity or infinite-time stability.
In one measured cell a slab mode just below a light line kept growing slowly with
`kappa_max=8`, a deeper layer and doubled clearance, and stopped with
`stabilizing_loss=.003`; see the
[measurement](../../validation/fdtd/fdtd-planewave-acceptance.md#slow-growth-below-the-specular-light-line-2026-11-29).
This option belongs to the general FDTD API; the separate `fdtd.native` API is unchanged.

### Acting on a grazing refusal

`check`, `prepare` and `run` name the worst refused incidence or diffraction order,
its face, wavelength and return criterion, and list the other refused rows. The
public control is `Numerics.absorber`: its numerical settings apply to **every
Open face**, while each face keeps its physical or fixed reference medium.

When the diagnostic prints an `updated = numerics.replace(...)` candidate, use
the existing `numerics` value. Its nested `absorber.replace(...)` preserves
`wavelength`, `reference_media`, `allow_thin` and `kappa_max`. A duration change includes the
actual source name in `fdtd.Duration(periods=..., source=...)`. Stronger reflection
targets, deeper layers and already sufficient durations are retained. Increasing
the absorber depth adds padding **outside** the physical region automatically;
keep `problem.scene.domain` unchanged. More cells and periods cost memory and time.

Apply one candidate, then run `fdtd.check(problem, numerics=updated)` again. A
candidate for one face is not a guarantee for all faces, orders, media and
wavelengths. If refused faces have different resolved reference media, the
message asks for a common absorber change and a full recheck without offering a
numeric combination. Reducing `stabilizing_loss` can let a bound mode grow again; inspect
decay as well. Below the measured grazing floor, changing absorber controls or
duration is not an accepted remedy: change the period, angle or wavelengths.
These messages do not relax the return tolerance or the measured support limits.

## Sources

`Problem.sources` accepts `PlaneWave`, `CurrentDipole`, `TFSF`, `ModeSource` and
`GaussianBeam` declarations with
unique, nonempty string names and a `GaussianPulse`. `check` and
`Prepared.validate` report malformed declarations at `sources[i]`, invalid or
duplicate names at `sources[i].name`, and invalid pulses at
`sources.<name>.pulse`. `prepare`, `run` and `Prepared.run` raise the same
structured error before reading a duration's source or a reuse signature.
The pulse's numerical leaves keep their existing concrete and runtime checks.

`TFSF.box` must be a cell-snapped `fdtd.SnappedBox`, not a smoothed `fdtd.Box` or a
plane. Its type is checked at `sources.<name>.box` before reading the box bounds;
a valid `SnappedBox` still has to fit inside the physical domain.

Every source carries a `GaussianPulse(wavelength, frequency_sigma_hz, cutoff=1e-3)`: a sine at
the centre frequency `f0 = c / wavelength` under a Gaussian envelope whose **amplitude spectrum**
has standard deviation `frequency_sigma_hz`. The pulse starts at `cutoff` of its peak, and the
spectrum falls to `cutoff` at `f0 ± k·σ` with `exp(-k²/2) = cutoff`; the short-wavelength edge of
that band is the wavelength the resolution rule reads (next section). `amplitude`, `phase` and
`delay_seconds` shift and scale the waveform.

`Plane` names its normal with one scalar, for example `fdtd.Plane(z=.3)`.
`FieldMonitor` and `FluxMonitor` also accept finite transverse spans, such as
`fdtd.Plane(z=.3, x=(-.05, .05))`. `PlaneWave` and `DiffractionMonitor` require the
whole transverse cell: omit both transverse spans. Any explicit span, even
one matching the cell boundaries, is unsupported and produces a structured
`source.plane_span` issue at `sources.<name>.plane` or `monitor.plane_span` at
`outputs.<name>.plane`.
`check` reports the issue; `prepare` and `run` raise `UnsupportedFeatureError`.

| Source | What it does |
| --- | --- |
| `PlaneWave(name, plane=..., pulse=..., direction="-z", theta=0, phi=0, polarization="s")` | a one-way sheet at the node plane nearest `plane`, launching toward `direction`. `theta` is the polar angle from the propagation axis and `phi` the azimuth from the first transverse axis (x for a z wave); `"s"` has E perpendicular to the plane of incidence, `"p"` in it. The transverse faces must be `Periodic()` (normal incidence) or the `Bloch` faces from `Bloch.from_source`; the transverse wavevector is fixed at the pulse's centre wavelength, so an oblique broadband pulse is not constant-angle illumination. |
| `CurrentDipole(name, center=..., pulse=..., component="Ey", kind="electric", current_moment=1)` | a point **current** (A·m), or with `kind="magnetic"` its magnetic equivalent (V·m), spread over a smooth stamp (`"bspline"`, the default, or `"tent"`, each with a half-width of two cells) that keeps the moment and its centroid exact wherever the centre sits. It is not a dipole moment in C·m. |
| `TFSF(name, box=..., pulse=..., direction="-z", polarization="x")` | a plane wave inside a `SnappedBox` only (total field inside, scattered field outside), for a finite scatterer. Axis directions only; the two faces along its axis must be `Open()`. |
| `ModeSource(name, plane=..., pulse=..., direction="+z", mode=0, amplitude=1)` | a waveguide mode of `solve_modes`, launched one way from a sheet at the node plane nearest `plane`; see [Waveguide modes](waveguide-modes.md). |
| `GaussianBeam(name, plane=..., pulse=..., waist=..., focus=(0, 0, 0), polarization="x", direction="+z")` | a focused Gaussian beam launched one way from a sheet at the node plane nearest `plane`; see [Gaussian beams](gaussian-beam.md). |
| `InitialField(E, H, amplitude=1)` | the field the run starts from: E at `t = 0` and H at `t = -dt/2`, given as arrays or as callables evaluated at each component's own Yee points. |

`PlaneWave.plane` must be an `fdtd.Plane`, for example `fdtd.Plane(z=.5)`;
a scalar `.5` does not specify an axis. `check` reports invalid types at
`sources.<name>.plane`, and `prepare` and `run` raise `ValidationError` at the
same path before reading any plane coordinates. A valid Plane must still lie
inside the physical domain.

For oblique p polarization, the auxiliary incident column uses a two-node
current proportional to consecutive pulse differences. Its gain matches the
hard electric-field drive at the centre frequency. Away from that frequency,
the tangential incident field carries the discrete transfer ratio
`G(omega)/G(omega0)`, where
`G(omega) = -i sin(kappa dx/2) exp(i kappa dx/2)` and `kappa` is the column's
Yee longitudinal wavenumber. Raw broadband fields therefore depend on this
source transfer. Diffraction amplitude ratios use the measured incident field.
The centre frequency must propagate along the column on the selected grid;
preparation refuses a centre at cutoff or longitudinal Nyquist.

The s and exactly normal-incidence drives retain the hard electric-field
prescription. Consequently, the broadband raw p field need not approach the
exactly normal-incidence waveform continuously as the angle tends to zero.
When combining separate s and p runs, equal declared amplitudes specify their
relative excitation at the centre frequency; compensate their frequency
dependent transfers to prescribe a broadband polarization mixture.

## Outputs

Monitors are declared by name in `Outputs(monitors=...)` and read with `result[name]`; each
frequency-domain monitor accumulates its transforms during the run at the wavelengths it lists.

For finite monitor apertures, `FieldMonitor` returns each component's Yee points inside the
requested transverse intervals, including endpoints; its array axes are frequency,
z, y, x, and its coordinate arrays describe those samples. `FluxMonitor` instead snaps each
transverse endpoint to the nearest node and integrates the surface between those
nodes, using midpoint samples and half weights at end nodes. Its area can therefore
differ from the requested geometric area for a nonaligned aperture. No interpolation
or fractional edge-cell integration is performed. A finite `FluxMonitor` span must cover at
least one cell and end at or before the last stored node (the high domain face is
not stored); a `FieldMonitor` span must contain a point of every requested component.
Both refuse requested transverse intervals outside the physical domain, before
clipping or snapping, with `monitor.extent` at `outputs.<name>.plane.<axis>`.
Reversed or zero-width intervals are refused when constructing `Plane`.
A `FieldMonitor` plane with no span along a transverse axis covers the physical domain along
it: on an axis with an `Open()` face it stops where the absorbing layer begins, returning
exactly the samples and values of the explicit span of the physical domain, because the
stretched field inside the layer is not the physical one (a `FluxMonitor` plane across such an
axis is refused for the same reason). Along `Periodic()`, `Bloch`, wall and mirror axes it
keeps every point.

| Monitor | Returns |
| --- | --- |
| `TimeSeriesMonitor(name, at=..., component="Ey")` | the time series of one component at its nearest Yee point, in V/m or A/m, with the sample time axis `times_seconds` in seconds |
| `FieldMonitor(name, wavelengths=..., plane=... or box=..., components=...)` | Fourier phasors of the components on their own points (V·s/m, A·s/m) |
| `FluxMonitor(name, wavelengths=..., plane=... or box=...)` | the net Poynting energy through a plane (along its `+` normal) or out of a closed box, per unit frequency: a pulse spectral energy in J/Hz (`spectral_energy`), not watts. A closed box must enclose or exclude each structure whole. |
| `DiffractionMonitor(name, plane=..., wavelengths=..., source=..., wave=..., orders=None)` | the orders leaving a periodic cell as one wave (`"reflected"` on the incidence side or `"transmitted"` on the far side), as complex s/p amplitude ratios in each order's own frame (`amplitude_ratio_s`, `amplitude_ratio_p`, with no unit) and efficiencies, normalized by the named `PlaneWave`'s own measured incident field: its spectrum is `reference['incident_spectrum']` (V*s/m). A pulse has no single field in V/m, so `field_s`, `field_p` and `field_xyz` are None. Requires exactly one `PlaneWave`. `reference_plane` and `incident_plane` move the phase references; `raw=True` returns a `RawDiffractionSpectrum` instead, whose unnormalized `spectrum_s` and `spectrum_p` (V*s/m) are the ratios times that spectrum inside the pulse's usable band (`metadata['source_usable']`). `orders` is the retained window `(Mu, Mv)`, an explicit pair of nonnegative integers along the two lattice vectors (`None`: every order propagating at a requested wavelength); a bare integer is refused at construction with `monitor.orders`. Outside the usable band the ratios and efficiencies are NaN and the raw spectra stay finite, with `validity.checks["source_reference"]` false there. |
| `FarFieldMonitor(name, wavelengths=..., box=..., propagation="continuum")` | the radiation of an open scene: a closed box around everything, transformed to infinity. Every structure and every `CurrentDipole` stamp must lie strictly inside the box with one cell to spare; a dipole outside it is refused (`monitor.source_outside`), since the box would not radiate it. `intensity(theta, phi)` takes radians. Periodic cells are refused; their far field is the diffraction orders. `propagation="yee"` uses the lattice's own dispersion. |
| `Outputs(final_fields=True)` | the E and H arrays at the end of the run, with each component's coordinates |

(fdtd-model-accuracy-rules)=
## Accuracy rules enforced before a run

`check`, `prepare` and `run` share these doors; a refusal names the setting to change.

- **8 cells per wavelength in every material.** At the shortest wavelength of the source band (and
  at every `DiffractionMonitor` wavelength), each medium must be sampled at 8 cells per wavelength
  *inside that medium*, `λ / (n·dx) ≥ 8`. Below 8 the scene is refused; between 8 and 12 a
  `CoarseMeshWarning` says so. A structure of index `n` needs `n` times finer cells than vacuum.
- **4 cells across a smoothed body**, as in the table above.
- **The time step** stays inside the stability bound of the scene's materials.
- **The PML** is at least 12 cells unless `allow_thin=True`.
- **Placement.** Sources and monitors must lie inside the physical domain; a closed `FluxMonitor` box and
  a `FarFieldMonitor` box keep clear of structures as their rows above describe.

Passing these rules is an admission check, not a convergence result. Check convergence in your
own scene: vary the grid spacing `dx`, the run duration, the absorber's thickness and strength
(`PML(cells=..., reflection=...)`) and the way the source starts (`GaussianPulse(cutoff=...)` and
`delay_seconds`; a later start needs a longer `Duration`, which counts from zero), one at a time,
until the quantity you need stops changing. Two grids do not show convergence; check that the
trend holds over three or more. Conclusions can differ between quantities — time-domain field
maxima, energy through a plane, spectra — so check the quantity you actually need. If an error
does not fall as the grid is refined, the way the source starts and the absorber are worth
checking first.

## Warnings

Warnings describe the answer, not the spelling: the run produces numbers that are probably worse
than expected. `check` lists the planning ones in `report.capabilities["warnings"]`, and `run`
emits them as Python warnings from `wavebit.fdtd.diagnostics`.

| Warning | Meaning |
| --- | --- |
| `CoarseMeshWarning` | 8 to 12 cells per wavelength in a medium, or a smoothed body 4 to 8 cells across |
| `SubpixelAccuracyWarning` | the scene has a smoothed body; the default rule's accuracy gate is incomplete |
| `AbsorberProximityWarning` | a structure lies within half a wavelength (in its own medium) of an absorbing face, whose PML is matched to the medium that reaches the face rather than to the structure's near field. A `SnappedSlab` that continues into the absorber, or a `Box` whose `Structure` declares `continuation` through that face (a substrate), does not warn there: its PML is matched to it. Nor does a `SnappedBox` core declared to continue through the face: its layer stays matched to the background, and the reflection that costs is measured in [the waveguide-through-PML record](../../validation/fdtd/fdtd-waveguide-through-pml.md). |
| `GeometryClippedWarning` | a structure reaches past a `PEC` or `PMC` wall and loses that part |
| `UnsettledFieldWarning` | a monitored region still held field at the end; its spectrum includes the truncation — run longer |
| `GrowingFieldWarning` | the field still grows after every source ended; a longer run makes it worse. Usually a bound mode next to a PML: set `PML(stabilizing_loss=...)` to the value the message quotes |
| `PMLStabilityWarning` | a stabilized PML asks for less loss than was measured to stop such growth |
| `RadiationApproximationWarning` | `FarFieldMonitor(propagation="continuum")` need not match the discrete flux exactly |

## The lifecycle and the report

`check(problem, numerics=...)` validates and estimates without advancing any field. Its
`CheckReport` holds `issues` (errors, and warnings such as `geometry.cell_snapped`; `report.ok` is
false only for errors), `resolved` (grid shape, spacing, domains, padding, `time_step_seconds`, steps),
`capabilities` (backend, warnings) and `estimates` (memory of the main field and material arrays).

A declaration refuses a malformed value when it is built, before `check` sees it, with a
`ValidationError` whose `.path` names the field and whose message says what it takes:
`Domain` with `fdtd.invalid` at `scene.domain.size` or `scene.domain.center`; `SnappedSlab` and
`SnappedBox` with `shape.dimension` at `shape.<axis>`, `shape.size` or `shape.center`; `Plane`
with `fdtd.invalid` at `plane.<axis>`; `TimeSeriesMonitor` with `monitor.geometry` at
`outputs.<name>.at` and `fdtd.invalid` for its `name` and `component`; `MirrorSymmetry` and
`InvariantAxis` with `boundaries.face` at `MirrorSymmetry.parity`, `InvariantAxis.k`; and
`PML(reference_media=...)` that is not a mapping with `numerics.absorber`. A traced value where
one of these needs a static number is `prepared.static_input`. A `SnappedSlab` naming two axes
is still Python's `NotImplementedError`, and an unknown keyword `TypeError`.

`prepare(problem, numerics=...)` fixes the computational structure; `prepared.run(problem)`
runs a complete problem against it. Material values, source amplitudes, phases, delays and pulse
parameters, the initial-field amplitude and the geometry of bodies with a reserved range are
**live** and may change between runs (within the plan they fixed: a pulse wavelength that changes
a `Duration(periods=...)` step count is refused). Everything else — units, domain, boundaries,
shapes, monitor layout, the material model types — is fixed; changing it raises an
`IncompatibleProblemError`. `run` is `prepare` followed by one `run`.

A `Result` carries `validity.checks`: `admitted`, `runtime_stability` (false when a runtime guard
rejected a traced value, see below), `numerical_finite` (every monitor output and the final field
are finite; a `DiffractionOrders` output is judged only at the wavelengths its source can
normalize) and, per `DiffractionMonitor`, `source_reference`. `validity.convergence['decay']` and
`diagnostics['decay']` hold the per-monitor decay ratios. `result.provenance` records the
`solver`, the `execution` (backend, device, precision), the `numerics`, the `units`, the
`coordinate_frame`, the `time_convention` (`'exp(-i*omega*t)'`), `time_step_seconds`, the actual
step count and every domain. `SpectralFlux.metadata['invariant_axes']` and
`DiffractionOrders.reference['invariant_axes']` name the `InvariantAxis` axes, such as `('y',)`,
or are `()`.

A true `runtime_stability` reports that the implemented runtime certificates
passed; it is not a scan of every output or derivative for finite values.
Fixed-time sources also check the representability of sampled Gaussian
intermediates at each source row's endpoints. Concrete invalid values raise
`source.waveform_range`; carried invalid values fail runtime validity. This
conservative restriction can refuse huge finite pulses even when the ideal
envelope would be zero; the adaptive `DecayStop` path is unchanged. See the
[waveform representability contract](../../validation/fdtd/general-cuda.md#fixed-time-waveform-representability).

`admitted` describes the static declaration; it does not override a failed
`runtime_stability` check. In a differentiated run, `diagnostics['grazing']` marks a
traced physical medium as `skipped`: its index cannot be surveyed on the host.
Acceptance rows computed from the preparation's concrete material seed are not
reported as acceptance of the live material. The runtime guard supplies the live
validity verdict instead. A fixed PML `reference_media` entry fixes the numerical
stretch, not that physical material's grazing admission.

An off-design `DiffractionMonitor` wavelength can require an exit cosine at or above
one, even when that order is evanescent in the prepared material. A requirement
above one admits no propagating order. If a live material makes the order
propagate, the runtime guard refuses it just as `check` does for concrete values.
At or just below one, admission uses the same rounded cosine as the concrete
check, without clipping the requirement or relaxing the grazing tolerance.
For an explicit very small `InvariantAxis(k=...)`, an interval lower endpoint can round
to zero. Zero is an open-boundary sentinel only; the eager arithmetic for every
positive material index and all admission thresholds remain unchanged.

Each `prepared.run(problem)` starts a fresh field state and returns its own checks.
A guarded invalid value returns NaN with failed runtime validity; a host-only
unsupported trace raises explicitly. Neither outcome makes a later valid run
invalid or changes an earlier result. Reuse the complete valid problem to retry.

(fdtd-model-differentiating)=
## Differentiating a run

With `backend="jax"` or `backend="torch"`, a prepared run is differentiable in its live inputs:
material values, source amplitude, phase, delay and pulse, and the initial-field amplitude. JAX
needs `jax.config.update("jax_enable_x64", True)` before arrays are built.

A long run's gradient keeps every step's intermediates, so its memory grows with the step
count. For fixed-duration JAX or Torch runs (on CPU, or on the Torch CUDA route), set
`Numerics(checkpoint_steps=K)` to recompute segments of `K` steps during reverse mode
instead. `None` keeps the ordinary scan. The schedule is nested: a run of `K**L` steps
stores about `L * K` states plus one segment's intermediates and runs the forward sweep
`L + 1` times, so eight times more steps cost about one more level of memory, not eight
times as much. An explicit setting
must be a positive static integer; NumPy (which has no reverse mode) and `DecayStop` are
refused. Source and observation histories are part of every stored state, so the setting is
not a memory cap. A run no longer than `K` is an ordinary scan. The chosen schedule appears
in the check report's `resolved['checkpoint_steps']`, the prepared contract's
`resolved_checkpoint_steps`, and the result's `provenance['checkpoint_steps']`.
Prepare again to change the schedule. See the
[checkpointing validation](../../validation/fdtd/checkpointing.md) for gradient agreement,
second derivatives and measured memory ratios, and the
[CUDA checkpoint validation](../../validation/fdtd/general-cuda.md) for the CUDA route.
`None` is omitted from the Job, so a job that does not set it keeps its key;
explicit schedules round-trip with the Job.

Under `torch.no_grad()` or `torch.inference_mode()`, execution bypasses the
backward checkpoint segments and their copies. Policy metadata remains intact;
later prepared reuse with gradient recording enabled uses the requested schedule.

Float64 Drude susceptibility rescales large damping to preserve the tested frequency
values and tangents in both the public SI model and the normalized FDTD model.
Public calls carrying float32 retain their previous arithmetic and dtype; this
adds no extreme-value support for float32 or mixed precision. It does not change
Lorentz response or ADE coefficients, or certify every extreme finite input and
objective. See [the differentiation guide](fdtd-differentiation.md) for a normalized
example, SI/unit-conversion scope and intermediate-underflow limitations.

Geometry is differentiable only for smoothed bodies given a reserved support,
`Numerics(geometry_ranges={"name": ((x0, x1), (y0, y1), (z0, z1))})`: the whole body must stay
inside that box for every value it takes, the box must stay inside the domain and clear of
absorbing layers, its material must be an isotropic lossless `Material`, the reserved boxes of
differentiated bodies must not overlap, and the scene may not use an initial field. A cell-snapped shape's geometry is never differentiable.

Supported runtime guards check carried values such as the stability bound,
positive material parameters and ranged-body limits; an invalid guarded value
makes fields NaN and sets `validity.checks["runtime_stability"]` to false.
This is not a universal replacement for host scientific checks. In particular,
a carried wavelength or bandwidth now enforces finite carrier frequency `f0`
and cutoff width `k*frequency_sigma_hz`, with strict `f0 > k*frequency_sigma_hz`.
Here `f0=c0/wavelength` in SI units and `k=sqrt(-2*log(cutoff))`. Invalid carried
bands fail runtime validity; concrete constructor handling is unchanged.
For a carried band with no poles in any declared material, a separate runtime
certificate checks the shortest cutoff-band wavelength across every source and
material against the existing spatial floor (eight cells, including equality).
The host planning warning can remain because it cannot read the traced band.
Any declared pole retains the whole previous resolution path; that dynamic-band
gap remains. This floor is not an accuracy or convergence guarantee, and does
not bound all waveform intermediates. Refine the intended parameter range
independently. See the [pole-free spatial contract](../../validation/fdtd/general-cuda.md#live-band-pole-free-spatial-resolution).
See the [carrier cutoff contract](../../validation/fdtd/general-cuda.md#live-band-carrier-cutoff)
and [bounded pulse Hessian qualification](../../validation/fdtd/general-cuda.md#gaussian-pulse-wavelength-bandwidth-phase-and-delay-hessians)
for physical scaling and the fixed-delay/bandwidth dependence.
A derivative of the discrete solver is not a statement about convergence; compare it with a
finite difference and refine the forward solve as well. The [differentiation guide](fdtd-differentiation.md)
covers the measurements, using the compatibility spelling of the same engine.

On Torch, `prepared.run` differentiates under eager autograd and under `torch.func.grad`,
`vjp`, `jacrev` and `jvp`; they agree with `torch.autograd.grad` to rounding. `torch.func.vmap`
cannot batch a run, because the time step updates its fields in place: `prepared.run` refuses it,
and `torch.func.jacfwd` and `hessian`, which batch the run through it, with
`UnsupportedFeatureError` code `fdtd.torch_transform`. Loop over a batch in Python, take
`torch.func.jvp` per direction, or batch with `jax.vmap` on JAX. With `checkpoint_steps`,
`torch.func.grad` and `vjp` are supported; `jacrev`, which batches the pullback through `vmap`,
is refused with the same code at path `numerics.checkpoint_steps`.

On JAX, a ranged body's size, radius and centre are differentiated and batched by `jax.grad`,
`jacrev`, `jvp`, `jacfwd` and `vmap`, eagerly or under `jax.jit`; a batch agrees with a Python
loop of runs, and `jacfwd` with `jacrev`.

## Example: a coating on a substrate, against the closed form

Every interface here lies on a cell boundary, so nothing snaps; the substrate continues into the
bottom PML, which is matched to it.

```python
import numpy as np
from wavebit import Material, Units, fdtd

dx = .02                                       # um; 0.1 um coating = 5 cells
wavelengths = (.7, .8, .9)
problem = fdtd.Problem(
    units=Units(length="um"),
    scene=fdtd.Scene(
        domain=fdtd.Domain(size=(.1, .1, 1.6)),
        boundaries=fdtd.Boundaries(x=fdtd.Periodic(), y=fdtd.Periodic(), z=fdtd.Open()),
        structures=(
            fdtd.Structure("substrate", shape=fdtd.SnappedSlab(z=(-.8, 0.)),
                           material=Material(epsilon=2.25)),
            fdtd.Structure("coating", shape=fdtd.SnappedSlab(z=(0., .1)),
                           material=Material(epsilon=6.25)),
        )),
    sources=(fdtd.PlaneWave("light", plane=fdtd.Plane(z=.5),
                            pulse=fdtd.GaussianPulse(wavelength=.8, frequency_sigma_hz=2e13)),),
    outputs=fdtd.Outputs(monitors=(
        fdtd.DiffractionMonitor("r", plane=fdtd.Plane(z=.3), wavelengths=wavelengths,
                                source="light", wave="reflected"),
        fdtd.DiffractionMonitor("t", plane=fdtd.Plane(z=-.3), wavelengths=wavelengths,
                                source="light", wave="transmitted"),
    )),
)
numerics = fdtd.Numerics(grid=fdtd.UniformGrid(spacing=dx),
                         duration=fdtd.Duration(periods=60, source="light"))

report = fdtd.check(problem, numerics=numerics)
assert report.ok and not report.issues         # nothing snapped
print(report.resolved["grid_shape"], report.resolved["steps"])

result = fdtd.run(problem, numerics=numerics)
R = result["r"].efficiency[:, 0, 0]
T = result["t"].efficiency[:, 0, 0]


def airy(wavelength, n1=2.5, n2=1.5, d=.1):  # normal incidence, air / coating / substrate
    r01, r12 = (1 - n1) / (1 + n1), (n1 - n2) / (n1 + n2)
    t01, t12 = 2 / (1 + n1), 2 * n1 / (n1 + n2)
    phase = np.exp(2j * np.pi * n1 * d / wavelength)
    denominator = 1 + r01 * r12 * phase**2
    return (abs((r01 + r12 * phase**2) / denominator)**2,
            n2 * abs(t01 * t12 * phase / denominator)**2)


for w, r, t in zip(wavelengths, R, T):
    print(w, r, t, airy(w))
```

Measured on 2026-10-15: R + T is 1 to 5e-5 at each wavelength, and R at 0.8 µm is 0.3504 against
the closed form's 0.3420. Halving `dx` to 0.01 µm gives 0.3440: the error falls from 8.4e-3 to
2.1e-3, a factor of 4.1, second order as expected when no face snaps. The phase is another
matter: with `reference_plane=.1, incident_plane=.1` on the reflection monitor, `arg r` at the
declared top face differs from the closed form by 0.163 rad at 0.8 µm, and by 0.080 rad at
`dx = 0.01` -- about `k0·dx`, first order, because the snapped layers act half a cell low for the
tangential field (see [Cell-snapped shapes](#cell-snapped-shapes-snappedslab-and-snappedbox)). Written with a
coating of 0.105 µm instead, the same scene would warn `geometry.cell_snapped` and run as 0.1 µm.

(fdtd-model-general-scene-limits)=
## General-scene limits

- CUDA is limited to the [documented Torch scope](../../validation/fdtd/general-cuda.md);
  other GPU backends and single precision are refused. The grid is uniform and cubic.
- Per-cell sampled grids use `fdtd.native`; this general-scene formulation has no raster body.
  Constructive solid geometry (union, intersection, difference) and tilted extrusion axes are unsupported.
- Mode sources, mode monitors and the mode solver are described in
  [Waveguide modes](waveguide-modes.md), and Gaussian beams in [Gaussian beams](gaussian-beam.md).
- No smoothed lossy or dispersive bodies outside flat films.
- **Only a cell-snapped core continues into an absorbing layer.** Into an `Open()` face's PML
  continue the background, a `SnappedSlab` across that axis (or, declaring
  `Structure(continuation=...)`, through the faces of the axes it runs along), an unturned `Box`
  that declares `Structure.continuation` and reaches more than one cell past both transverse
  faces (a substrate; see [smoothed substrates](substrate-gradients.md)), and a `SnappedBox`
  core that declares `Structure(continuation=('z-', 'z+'))` (any one axis) and reaches those
  physical faces. The core is extended through the padding with its cross-section unchanged, so
  every layer of the PML sees the same medium; its measured guided-mode reflection is in the
  [validation record](../../validation/fdtd/fdtd-waveguide-through-pml.md). A smoothed core
  narrower than the cross-section — a `Box`, `Cylinder`, `Prism` or `Sphere` — is still refused
  at an `Open()` face, and so is a smoothed body that ends so close to the face that its
  smoothed edge reaches the layer, or a continued core that touches an `Open()` face of another
  axis.

Custom static geometry implements `fdtd.Shape`; prepared reuse checks its declared instance state.
Its cell support must stay clear of Open padding. See the [migration guide](../../migration/index.md)
for the protocol and [stopping/absorbers](stopping-and-absorbers.md) for numerical policies.

## Further reading

- [Domains, sources and observations](general-fdtd.md) — the declaration API with a short example.
- [Smoothed occupancy](../../validation/fdtd/fdtd-subpixel-occupancy.md) and [the Mie validation](../../validation/fdtd/fdtd-mie-validation.md)
  — how smoothing is measured, including the half-cell placement of a snapped slab's face.
- [A periodic metasurface against RCWA](../../validation/fdtd/fdtd-metasurface-validation.md) — what agrees with
  RCWA and at what convergence order.
- [The polytope clip](../../validation/fdtd/fdtd-polytope-clip.md) — two smoothed bodies in one cell, and
  what was measured.
- [The stage 4 report](../../validation/fdtd/fdtd-stage4-report.md) — the status of every stage-4 commit,
  including the gates not passed.
- [Radiation consistent with the Yee lattice](../../validation/fdtd/fdtd-lattice-radiation.md) — the far-field transform.
- The film studies (for example [one Drude or Lorentz film](../../validation/fdtd/fdtd-single-pole-film.md)) — the bounded
  scopes for lossy and dispersive layers.
- [Learning FDTD](../../learn/fdtd/index.md) — the order in which to establish a trustworthy result.

The default `memory_bound=None` is omitted from `wavebit.job/v2` serialization, so a job that does not set it keeps its key. Explicit bounds are serialized and round-trip with the job.
