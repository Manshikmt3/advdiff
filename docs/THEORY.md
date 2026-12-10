# Theory and design notes

This document explains the maths and the parallel design behind `src/advdiff.cpp`, in the order you would
present it in a report or viva.

## 1. The physical model

Let `C(x, y, t)` be the concentration of the pollutant (mass per unit area in this 2-D model). Two processes move it:

* **Advection**: the wind `u = (u, v)` carries the pollutant along.
* **Diffusion**: turbulence mixes it, so it spreads and thins. This is modelled as Fickian diffusion with a
  (turbulent) diffusion coefficient `D` [m^2/s].

Conservation of mass gives

```
dC/dt + d(uC)/dx + d(vC)/dy  =  D ( d2C/dx2 + d2C/dy2 ) + S(x, y)
```

`S` is an emission source (kg per m^2 per s). If the wind is divergence-free (`du/dx + dv/dy = 0`, as for
incompressible air) the advection term equals `u . grad(C)`, which is the form usually written.

### The wind field used here

```
u(x,y,t) = U0 cos(th(t)) + A sin(pi x/L) cos(pi y/L)
v(x,y,t) = U0 sin(th(t)) - A cos(pi x/L) sin(pi y/L)
th(t)    = theta0 + dtheta * sin(2 pi t / Tsw)
```

* The first term is a **uniform wind whose direction swings** with time (a front passing, a shifting breeze).
* The second term is an **eddy** derived from the stream function `psi = (A L / pi) sin(pi x/L) sin(pi y/L)`
  with `u' = dpsi/dy`, `v' = -dpsi/dx`. It is divergence-free by construction, varies in space, and has no
  flow through the domain walls. It stands in for the spatial variability caused by buildings and terrain.

So the wind is variable in both space and time, as the project description requires.

### Boundaries and source

* Open boundary: the ghost cells outside the domain hold `C = 0` ("clean air"). Wind blowing out carries the plume
  away freely; wind blowing in brings no pollutant. The diffusive flux at the boundary acts like a sink, so the
  plume should stay away from the edges.
* Source: a Gaussian-shaped footprint of radius `sig_s`, normalised so that exactly `Q` kg/s is released.

## 2. Numerical method

The domain `[0, L] x [0, L]` is covered by `nx x ny` square-ish cells (`dx = L/nx`, `dy = L/ny`). `C_ij` is the
average concentration in cell `(i, j)`.

### Finite-volume form of the explicit scheme

```
C_ij^(n+1) = C_ij^n - dt [ (F_(i+1/2,j) - F_(i-1/2,j)) / dx + (G_(i,j+1/2) - G_(i,j-1/2)) / dy ] + dt S_ij
```

with the flux through the east face (the others follow by symmetry)

```
F_(i+1/2,j) = max(u,0) C_ij + min(u,0) C_(i+1,j)      <- upwind advection
              - D (C_(i+1,j) - C_ij) / dx             <- central diffusion
```

* **Upwind**: the value taken for advection comes from the side the wind blows *from*. This is what keeps the
  scheme stable; a plain central difference for advection is unstable with forward Euler.
* **Central diffusion**: the standard 5-point stencil.
* **Explicit forward Euler**: the new value depends only on old values, so there is no linear system to solve and
  every cell can be updated independently. That is what makes the method easy to parallelise.
* **Flux form**: each face flux is used with opposite sign by the two cells that share the face, so the total mass
  changes only through the boundary and the source. The solver reproduces `mass = Q t` to round-off.

This is a finite-difference-style stencil (each cell uses itself and its four neighbours); writing it as fluxes just
makes the conservation property explicit.

### Stability and the time step

Every coefficient in the update must stay non-negative (this also guarantees no negative concentrations):

```
|u| dt/dx + |v| dt/dy + 2 D dt (1/dx^2 + 1/dy^2)  <=  1
```

The code takes `dt = 0.9 / ( Umax/dx + Vmax/dy + 2D (1/dx^2 + 1/dy^2) )` using an upper bound on the wind speed. Note
that the diffusion part scales with `1/dx^2`: once diffusion dominates, halving the cell size makes `dt` up to 4x smaller.
In the puff test the step count grew 3.3x from N=256 to 512 and 3.5x from N=512 to 1024, so a 2x finer grid costs
roughly 13-14x more work (4x the cells times about 3.5x the steps).

### Accuracy and numerical diffusion (modified equation)

Upwind + forward Euler is first-order accurate. Expanding the truncation error shows that the scheme actually
solves

```
dC/dt + u dC/dx + v dC/dy = Dx d2C/dx2 + Dy d2C/dy2 - u v dt d2C/dxdy

Dx = D + |u| dx/2 (1 - |u| dt/dx)        Dy = D + |v| dy/2 (1 - |v| dt/dy)
```

i.e. the scheme adds an artificial diffusion `|u| dx / 2` (reduced by the time-stepping term). On coarse grids this
is larger than the physical `D`, so plumes come out too wide and peaks too low. The error shrinks like `dx`
(first order). The validation script checks this prediction directly: the numerical solution matches a Gaussian
with the *enlarged* diffusivities to better than 1 % (see the report).

## 3. Parallel design

### Domain decomposition

`MPI_Dims_create` chooses a `py x px` process grid and `MPI_Cart_create` builds a Cartesian communicator.
Each rank owns a block of `lnx x lny` cells; the sizes differ by at most one cell when `nx` or `ny` is not divisible by
the process count. Each rank's array has a **one-cell halo**: `(lnx+2) x (lny+2)` values.

```
  rank (0,1)            rank (1,1)
 +----------------+    +----------------+
 | halo (ghost)   |    |                |
 |  +----------+  |    |                |
 |  | owned    |<-+--->|  halo cells    |   <- each step the owned edge cells are sent
 |  | cells    |  |    |  hold copies   |      to the neighbour and become its halo
 |  +----------+  |    |  of neighbour  |
 +----------------+    +----------------+
```

### Why a halo is needed

Updating a cell on the edge of a block needs the value of the neighbouring cell, which belongs to another rank.
Before each step every rank copies its edge rows/columns into the neighbours' halo cells. The 5-point stencil needs
no diagonal neighbours, so only 4 messages per rank per step are needed (no corner exchange).

* Rows (contiguous in memory) are sent directly.
* Columns (strided) are sent with a derived datatype `MPI_Type_vector`, so no manual packing is needed.
* At the domain edge the neighbour is `MPI_PROC_NULL`: the send/receive does nothing and the halo keeps its
  initial value 0, which is exactly the "clean air" boundary condition.

### Two communication strategies (`overlap=0|1`)

1. **Blocking** (`overlap=0`): four `MPI_Sendrecv` calls, then update all cells.
2. **Overlapped** (`overlap=1`): post `MPI_Irecv`/`MPI_Isend` for all four sides, update the **interior** cells
   (those whose stencil does not touch the halo) while the messages are in flight, `MPI_Waitall`, then update the
   thin ring of edge cells. Computation hides communication latency.

Both use a double buffer (`c` -> `cn`, then swap) so the data being sent is never modified during the step.

### Cost model: why 2-D blocks beat strips

For an `N x N` grid on `P` ranks:

* computation per rank per step: proportional to `N^2 / P` cells,
* halo data per rank per step: strips (`1 x P`): `2 N` values (two neighbours, full-width rows), independent of `P`;
  blocks (`sqrt(P) x sqrt(P)`): about `4 N / sqrt(P)` values, shrinking as `P` grows.

(Those are the counts for a rank with all its neighbours; ranks at the domain edge send less.) So the
communication-to-computation ratio is `~P/N` for strips and `~sqrt(P)/N` for blocks (surface-to-volume ratio).
Blocks scale to more ranks. The measured sizes at `N = 1024`, `P = 4` are 16 KiB for the busiest strip rank
(2 neighbours x 1024 values x 8 B) and 8 KiB for 2x2 blocks (every rank is a corner with 2 neighbours x 512 values
x 8 B). The `4N/sqrt(P)` advantage only fully appears for larger `P`, when interior blocks with 4 neighbours exist.

### Parallel output (MPI-IO)

Each rank writes its block directly into one global file with `MPI_File_set_view` (a subarray file type) and
`MPI_File_write_all`, so no single process has to gather the whole field. The file is simply `ny` rows of `nx`
values, readable with `numpy.fromfile(...).reshape(ny, nx)`.

### Reproducibility

Each cell update uses the same operands in the same order whatever the process layout, and the time loop contains
no reductions, so the field is **bit-for-bit identical** for any decomposition. Two details make this true in
practice: the code is compiled with `-ffp-contract=off` (stops the compiler fusing multiply-adds differently in
different loops), and diagnostics (mass, maxima) are computed outside the loop. The only effect of a reduction on
the field is the normalisation of the plume source (an `MPI_Allreduce` sum whose order depends on the process count);
it changes the field by about 1e-16 relative, which the validation suite accepts as round-off.

## 4. Verification and validation strategy

| test | what it proves |
|------|----------------|
| parallel result == 1-process result (puff: bitwise, plume: round-off), many layouts and non-divisible sizes | halo exchange, decomposition, MPI-IO and the overlap logic are correct |
| error vs exact Gaussian puff shrinks with refinement, observed order tends to 1 | the discretisation is consistent and converges at the expected rate |
| numerical solution matches the modified-equation Gaussian within 1 % | the remaining error is the predicted numerical diffusion, i.e. it is understood |
| mass on grid == `Q t` (plume), mass conserved (puff) | the flux form conserves mass |
| minimum concentration >= 0 | the stability bound is respected |

Exact solution used for the puff (uniform wind `(u, v)`, initial Gaussian of mass `M` and radius `sig0`):

```
C(x,y,t) = M / (2 pi s2) * exp( -((x - x0 - u t)^2 + (y - y0 - v t)^2) / (2 s2) ),    s2 = sig0^2 + 2 D t
```

## 5. What this model leaves out

No vertical dimension or atmospheric stability classes, no buildings (only a smooth eddy), no chemical reactions,
deposition or decay, no wind computed from the flow equations, constant `D`. Real dispersion tools (Gaussian-plume
models, Lagrangian particle models, CFD) cover some of these; this project is the numerical-and-parallel core that
such tools build on.
