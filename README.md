<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/quarz-logo-dark.svg">
    <img src="docs/logo/quarz-logo-light.svg" alt="QUARZ: Quasistatic Arbitrary-resolution RZ" width="600">
  </picture>
</p>

# QUARZ — Quasistatic Arbitrary-resolution RZ code

[![DOI](https://zenodo.org/badge/1405360222.svg)](https://doi.org/10.5281/zenodo.23472094)
[![arXiv](https://img.shields.io/badge/arXiv-2610.16910-b31b1b.svg)](https://arxiv.org/abs/2610.16910)

*Quasi-static PIC code in (r, θ, ξ) with azimuthal modes m = 0 … M and a flexible non-uniform radial grid.*
(Formerly QSRZ; renamed in October 2026.)
Nickname: **Q**, after the Q ring of its logo.

## Important changes from v1

QUARZ v2.0.0 changes the longitudinal coordinate. Decks and output files of v1.0.0 are not compatible,
and the code refuses or converts them rather than misreading them:

- **ξ = z − t (beams move towards +ξ).** All inputs and outputs use the co-moving coordinate ξ = z − t:
  the head of the box is at its *largest* ξ (`xi.max`), as in the openPMD output, HiPACE++ and other
  quasi-static codes. v1.0.0 used ξ = t − z, with the head at the smallest ξ. **The paper
  ([arXiv:2610.16910](https://arxiv.org/abs/2610.16910)) keeps the v1 convention.**
- **Every deck states `xi.convention = z-t`.** A deck without it (every v1.0.0 deck) is refused at the
  start, so that a mirrored box cannot run unnoticed. Convert a v1.0.0 deck with
  `tools/convert_deck.py old.in > new.in`, which adds the key; the converted deck gives the same results
  (bit-identical for all decks of the validation suite). Beam files of `profile = file`:
  `tools/convert_deck.py --beam-file old new` (text files and native dumps).
- **Output files.** Field files `fields_*.bin` are format version 3 (ξ increasing, the head last);
  `tools/quarz_read.py` and the GUI also read the version 2 files of v1.0.0, converted. Native beam
  dumps start with a `QUARZDMP` header (format version, columns per particle, count); header-less v1.0.0
  dumps are refused by the beam import and converted by `convert_deck.py --beam-file`. openPMD output is
  in the co-moving frame (v1.0.0: lab frame z = t − ξ); the beam import converts v1.0.0 openPMD files
  with the iteration time. The text outputs (`axis_*.txt`, `beams.txt`, `slices_*.txt`) give ξ = z − t.
- **Three dimensions** (`grid.geometry = xyz`): planar x grid (stretched) and Fourier modes in y, for flat bunches and laser
  sheets of finite length (section 1), with plasma ionization, trapping, openPMD output and LASY files. Field files of this
  geometry have format version 4; the GUI does not show them yet. Errors of the first version (merged 2026-12) are corrected:
  without plasma electrons (a gas before its ionization) and with walls on both sides (`x_boundary = wall`; also in `planar`) the
  y-averaged B_y, and with it E_x, had an arbitrary constant made of round-off; a short laser pulse in a long box could give NaN from the second step on (|â| below 10⁻⁶⁰ far ahead of the pulse), and the
  Coulomb scattering of beams took the plasma density at the edge plane y = −L_y/2 for every particle (wrong only if the density
  depends on y).
- **New since v1.0.0:** beams from native dumps and from openPMD files of QUARZ and other codes
  (`<beam>.profile = file | openpmd`), openPMD fields on the native radial nodes
  (`output.openpmd_grid = native`), stochastic radiation reaction (`pusher.rr_model`).

**Paper:** A. Pukhov and T. C. Wilson, *QUARZ: a quasi-static particle-in-cell code with non-uniform
radial grids for plasma wakefields*, [arXiv:2610.16910](https://arxiv.org/abs/2610.16910) (2026).
Please cite it if you use QUARZ (BibTeX at the end of this file). **Software:** archived on Zenodo,
DOI [10.5281/zenodo.23472094](https://doi.org/10.5281/zenodo.23472094) (all versions; v1.0.0:
[10.5281/zenodo.23472095](https://doi.org/10.5281/zenodo.23472095); v2.0.0:
[10.5281/zenodo.24531845](https://doi.org/10.5281/zenodo.24531845)). This is version 2.0.0. License: BSD 3-Clause (`LICENSE`).

QUARZ is a quasi-static particle-in-cell code for plasma wakefield
acceleration in the spirit of LCODE-2D, written in C++17 on top of
[Kokkos](https://github.com/kokkos/kokkos). One source compiles for CPUs
(OpenMP or Serial) and for GPUs (CUDA, HIP, SYCL). With MPI, the ξ box is
split between ranks (CPU cores or GPUs) and the time steps are pipelined,
as in QuickPIC and HiPACE++.

Its main addition over a uniform-grid code is the **radial grid**: any
monotone set of nodes can be used, from a region-based generator with a
growth-ratio limit or from a file. You can put 5·10⁻⁴ c/ω_p cells on the axis
to resolve a strongly pinched, low-emittance witness while keeping 0.05 c/ω_p
cells near the wall. On the pinched-witness test below, 512 stretched cells
give more accurate near-axis fields than 1600 uniform ones, at a third of the
cost.

The fields are decomposed in **azimuthal Fourier modes** m = 0 … M (`grid.m_max = M`, alias `modes`).
With M = 0 the code is purely axisymmetric, as in LCODE-2D. With M = 1 the m = 1
mode is added; M ≥ 2 adds the higher modes, the same approach QPAD uses. That covers offset, tilted and
hosing beams, beam–plasma misalignment, centroid dynamics and, with M ≥ 2, the deformation of the beam and
of the bubble in nonlinear hosing (elliptic, triangular, … shapes), at the cost of a truncated azimuthal
expansion that converges with M. Every mode uses the same non-uniform radial grid.

```
driver / witness beams (3D macro-particles, Vay/HC/IMP pushers, large Δt)
        │  deposit ρ_b, J_b on the (ξ, r) grid, modes m = 0 … M
        ▼
for each time step:  sweep plasma slice by slice from the head   ξ = ξ_max → ξ_min
        deposit plasma sources ─► ψ, E_z (Poisson) ─► B_z ─► S ─► B⊥ (Helmholtz) ─► push plasma (Adams–Bashforth in ξ)
        store E, B (ξ, r, mode)
        ▼
push beams with the stored fields, t += Δt
```

---------------------------------------------------------------------------

## 1. Physics model

**Units.** Densities are in units of n₀, time in 1/ω_p, lengths in c/ω_p,
momenta in m_s c (m_s is the mass of each species), and fields in
m_e c ω_p / e. Inputs and outputs use the co-moving variable **ξ = z − t**: the beams move
towards +ξ, the head of the box is at its largest ξ, and the plasma sweeps from large to small ξ.
**In this section and in §2–§3 (model and numerics), ξ denotes the solver's internal variable
ξ = t − z** (the negative of the user ξ): the head is at small internal ξ, the plasma sweeps from
small to large internal ξ, and ∂_ξ(internal) = −∂_ξ(user). The conversion happens only when the
deck is read and the output written (`src/Types.hpp`).

**Azimuthal modes.** Every real scalar is written as
f(r,θ) = f₀(r) + Σ_{m=1..M} 2 Re[f_m(r) e^{imθ}] = f₀ + Σ_m (f_cm cos mθ + f_sm sin mθ), f_m = ⟨f e^{−imθ}⟩.
Transverse vectors (J⊥, B⊥, E⊥) go through the complex combination V₊ = V_x + iV_y =
Σ_k v_k(r) e^{ikθ}, k = 1 − M … 1 + M. Here v₁ = V_r0 + iV_θ0 is the
axisymmetric part, while v_{1−m} and v_{1+m} carry mode m. Each coefficient satisfies a
scalar radial equation with L_n f = (1/r)(r f′)′ − n² f/r², n = |k|. The truncation
at m ≤ M is the only approximation beyond the quasi-static one; M = 1 is the code of QUARZ ≤ 2.0 bit for bit.

**Fields.** With ψ = φ − A_z, W⊥ = E⊥ + ẑ × B⊥ = −∇⊥ψ (the transverse force on
a particle with v_z = c):

| equation | modes | boundary conditions |
|---|---|---|
| ∇⊥²ψ = −(ρ − J_z) | ψ_m: L_m | regular / ψ_m(0)=0 (m ≥ 1); ψ(R) = 0 |
| ∇⊥²E_z = −∂_ξ(ρ − J_z) | L_m | E_z(R) = 0 |
| ∇⊥²B_z = −(∇⊥ × J⊥)_z | L_m | B_z(R) = 0 |
| (∇⊥² − χ) B₊ = i[(∂_x + i∂_y) J_z + S₊] | b_k: L_\|k\|, k = 1 − M … 1 + M | b_k(0)=0 (k ≠ 0); b_k = 0 at R (k ≠ 1), B_r0 = 0 at R; (1/r)∂_r(rB_θ0)\|_R = J_z0(R) |
| E₊ = W₊ − iB₊ | | |

The awkward term ∂_ξ J⊥ in the B⊥ equation is computed **explicitly from the
particle equations of motion**, following Baxevanis & Stupakov (PRAB 21,
071301, 2018), the scheme also used by HiPACE++'s explicit solver. Its part
proportional to B⊥ is −iχB₊, with χ = Σ q²w/(m(γ − p_z)) ≥ 0. The remainder,
S₊, is deposited from the particles:
S₊ = Σ q w [a₊ δ_p − u₊ (u⊥·∇⊥) δ_p], a₊ = (q̂/Δ²)(γW₊ − i p₊ B_z) − (p₊/Δ²) dΔ/dξ
(+ the ponderomotive force with a laser), u₊ = p₊/Δ, i.e. dJ₊/dξ along the orbits without −iχB₊:
acceleration by W⊥, B_z (and E_z through Δ) plus transport of the current.

- **m = 0:** the axisymmetric part χ₀ goes into the operator. The resulting
  Helmholtz problem is negative definite, so no iterations are needed.
- **m ≥ 1:** the products χ_m b_{k−m} + χ_m* b_{k+m} couple the modes. They are moved to the
  right-hand side and handled with a few Picard iterations (`solver.picard`,
  default 3; converged to < 0.3 % in the tests).
- **With `modes = 0`,** everything reduces to the familiar axisymmetric set
  (ψ, E_z, E_r = B_θ − ∂_rψ, B_θ with the Helmholtz term). It reproduces the
  previous ring-based version of the code to 10⁻¹⁰–10⁻¹³.

**Plasma macro-particles** are Cartesian in the transverse plane:
(x, y, p_x, p_y, Δ = γ − p_z, w).
- **modes = 0:** each particle represents a ring, and the fields are
  axisymmetric.
- **M ≥ 1:** every ring is split into `ntheta` particles at equidistant azimuths (default 4M + 4,
  at least 2M + 2). Each particle moves in the full 3D field Σ_m and deposits into all modes. Plasma
  particles (Cartesian), not rings carrying mode amplitudes, because in nonlinear hosing
  the plasma electrons cross the axis and the bubble boundary is sharp in θ; a ring with mode amplitudes would
  need its own nonlinear closure there. Accepted by Alexander Pukhov on 2026-12-10 ("I'd prefer stay with cartesian particles").

The equations of motion, with q̂ = q/m:

```
dx/dξ   = p_x / Δ                      dy/dξ   = p_y / Δ
dp_x/dξ = q̂ [ γ W_x/Δ + B_y + p_y B_z/Δ ]
dp_y/dξ = q̂ [ γ W_y/Δ − B_x − p_x B_z/Δ ]
dΔ/dξ   = q̂ [ (p⊥·W⊥)/Δ − E_z ]
```

These are integrated with Adams–Bashforth of order 1–5 (default 3). Each
particle deposits ρ − J_z = q w, J = q w p/Δ and χ, with azimuthal weights
e^{−ikθ}.

Two derivatives are deposited as the **exact ξ-derivatives of the discrete
deposits**; the radial and azimuthal motion of the particle both enter:
- ∂_ξ(ρ − J_z);
- ∂_ξ J₊.

This makes E_z the exact discrete ξ-derivative of ψ in every mode. Particles
cross the axis freely, since they are Cartesian, and are reflected
specularly at the wall. Particles whose Δ drops below `pusher.delta_min`, or
whose quasi-static weight γ/Δ = 1/(1 − v_z) exceeds `pusher.max_qsa_factor`
(default 35, as in HiPACE++), are trapped (v_z → c). Such particles cannot be
treated quasi-statically and would make the density and currents singular at
the closure of a strong bubble, so they are removed and counted.

**Trapped particles become beam particles** (`<species>.trap = 1`, off by default). Instead of
being dropped, the particles of that species that reach the quasi-static limit join the beam
`<species>.trap_beam` (default `<species>_trapped`, created automatically with the species'
charge and mass, initially empty) and are followed from then on with the full equations of
motion in t, like any beam. This is meant for injection: ionization injection (e.g. a
Trojan-horse laser that ionizes a neutral admixture inside the bubble) or self-injection.
- A plasma macro-particle of weight w (particles per unit length, the stream through the box)
  stands for the w Δt electrons that reach the limit during the time step: the beam particle
  gets the weight w Δt, with Δt = (Δt_{n−1} + Δt_n)/2 (the conversion at step n covers
  t_n − Δt_{n−1}/2 … t_n + Δt_n/2).
- It starts from the plasma particle's state at the slice where the limit is reached:
  (x, y, ξ), p⊥ and p_z = γ − Δ (γ incl. the laser quiver term, so p_z is the cycle-averaged
  momentum); the leapfrog momentum is then moved back by Δt_{n−1}/2 with the fields of the
  step. With `modes = 0` the ring is placed at a random azimuth (hash of its state, so MPI and
  restarts are reproducible) or split into `<species>.trap_nphi` equidistant particles; with
  M ≥ 1 it keeps its azimuth.
- The conversion point does not matter physically: in a stationary wake γ − p_z − ψ is
  conserved both in the quasi-static push (as Δ − ψ) and in the beam push, and the same
  electrons are trapped with `max_qsa_factor` 20, 35 or 70 (section 21). Electrons that reach
  the limit without being trapped simply slip out of the box as beam particles.
- The new particles deposit from the next step on (beam loading); during the step of their
  conversion their charge is missing behind the conversion point (an O(Δt) transient).
  `<beam>.passive = 1` makes the trapped beam (or any beam) a set of test particles.
- Low-energy trapped electrons need a time step that resolves their betatron motion; with
  `time.adaptive` the trapped beam counts for the step (switch it off with
  `<species>_trapped.adaptive_dt = 0`). All beam options (`pusher`, `spin`, `scattering`, …) apply
  under the beam's name. Self-injection at the closure of a strong bubble in a cold plasma is
  sensitive to the closure singularity (see `plasma.smooth_length`); ionization injection
  inside the bubble is not.

**Adaptive sub-slicing** (`pusher.max_cells_per_step`, off by default). On a grid with very
small cells near the axis, electrons converging on the axis at the back of a bubble can
cross many cells in one ξ step. Before each step the code finds the largest number of radial
cells any plasma particle would cross (straight path, cell size at its closest approach to the
axis). If it exceeds `max_cells_per_step`, the step is split into n sub-slices, each with a full
deposit and field solve; only the regular slices are stored. In a sub-slice the beam sources
are extrapolated from the slice with their ξ-derivative (the same one that enters E_z), and the
laser ⟨a²⟩ and ionization are those of the slice. The plasma push uses Adams–Bashforth
coefficients for non-uniform steps (Lagrange interpolation through the actual history points;
the classical coefficients when the steps are equal). After sub-slices the step grows by at
most a factor 2 per step, since multistep methods become unstable for larger jumps. Sub-slicing
is deterministic, so MPI runs stay bit-identical to serial runs.

What it does and does not do (section 13 of the validation): for the pinched-witness case
on the grid with h₀ = 5·10⁻⁴, the wake behind the bubble at Δξ = 0.01 improves from 2 % to
0.2 % (E_z) and 0.05 % (ψ), like Δξ = 0.00125 without sub-slicing at a third of the cost, with
no change around the witness. The E_z spike at the bubble closure itself is a near-singular
caustic (Lotov 2003): its height and fine structure depend on Δξ and on the cells at any step
size, and sub-slicing does not make them converge (use `plasma.smooth_length`, below). At the
default Δξ = 0.005 the wake behind the bubble is already accurate to about 0.3 % in this case.

**Regularization of the bubble-back singularity** (`plasma.smooth_length` = a, off by default).
For a cold plasma and a perfectly axisymmetric driver, the electrons closing the bubble converge
onto the axis at one point: the density and E_z there are singular, and on a grid with small
axis cells the spike grows without limit as the cells and Δξ are refined (peak E_z −20 → −77,
axis density ~10⁶ in the pinched-witness case). Real plasmas are not cold and real drivers not
perfectly cylindrical; the spike carries no energy and is unphysical. With a > 0 every plasma
source (ρ − J_z, its ξ-derivative, J_z, J⊥, χ, S, the densities; also the neutralizing
background) is smoothed radially in each slice as

    f ← (1 − a²∇⊥²)⁻¹ f,

which gives every ring a finite width a (2D Green's function K₀(r/a)/(2πa²)). It is solved with
the tridiagonal machinery of the field solver, per azimuthal component with its own L_n
(n = 0: lumped FEM with a zero-flux wall, so the charge is conserved exactly and a uniform
plasma is unchanged). The filter is linear and the same in every slice, so E_z stays the exact
ξ-derivative of ψ, and MPI runs stay bit-identical to serial runs. The beams are not filtered.
The fields acting on the particles are not filtered either.

What matters is the wake **after** the spike, not the spike itself. In the pinched-witness case
(section 14), the r.m.s. error of E_z(0) behind the bubble relative to Δξ = 6.25·10⁻⁴:

| Δξ | cold | a = 0.005 |
|---|---|---|
| 0.005 | 0.42 % (ψ 0.30 %) | 0.18 % (ψ 0.10 %) |
| 0.0025 | 0.36 % (ψ 0.21 %) | 0.08 % (ψ 0.012 %) |
| 0.00125 | 0.19 % (ψ 0.13 %) | 0.05 % (ψ 0.008 %) |

The cold wake converges slowly, because the spike leaves noise behind it; the smoothed wake
converges cleanly, and changes by 0.1–0.5 % between axis cells 10⁻³ and 2.5·10⁻⁴. The spike
itself becomes finite and bounded (peak E_z ≈ −8.5 for a = 0.005 on all these grids, axis density
~10⁴ instead of ~10⁶); its height is not a meaningful quantity either way. The smoothed solution
differs from the cold one in proportion to a:

| a | peak E_z at the closure | wake behind the bubble (E_z, ψ) | around the witness (E_z) |
|---|---|---|---|
| 0 (cold) | −20 … −77, grows with resolution | – | – |
| 0.0025 | −11.5 | 0.3–0.6 % | 7·10⁻⁵ |
| 0.005 | −8.8 | 0.4–0.8 % | 2·10⁻⁴ |
| 0.01 | −6.8 | 0.7–0.9 % | 6·10⁻⁴ |
| 0.02 | −5.0 | 2–4 % | 1.6·10⁻³ |

Recommended: a ≈ 0.005 (in k_p⁻¹), with the axis cell and Δξ not larger than a. A finite temperature
(`electrons.uth`) also bounds the spike, but its height then depends on the few particles that
pass closest to the axis (with uth = 0.01, peak E_z −41 or −5 for different seeds), so it is not a
reliable regularization by itself.

**Species.** Any number of species can be defined (electrons, mobile ions of
any charge and mass). Immobile species are added as a static background. If
no positive species is defined, a neutralising immobile background is built
from the *same* loaded electron rings, so the initial state is exactly
neutral.

**Beams** are 3D macro-particles (x, y, p_x, p_y, p_z, ξ, w) pushed in lab
time. The fields at a particle are the mode sums at its azimuth.
- **Quiet start:** `nsym` places every sampled particle at `nsym` azimuths
  around the centroid, which removes the sampling noise of a symmetric beam in every mode m that is not a
  multiple of `nsym`. With modes up to M use `nsym` > M (a warning is printed otherwise): with
  `nsym` = 4 and M = 4 the mode m = 4 gets the full noise of the beam and changes the hosing of the
  `examples/hosing.in` driver by 30 % at the head.
- **Offsets and tilts:** a beam can be given a transverse offset (`x0`,
  `y0`), a centroid tilt (`x_slope`, `y_slope`) and an angle (`xp0`, `yp0`).
- **Analytic rigid beams** (`analytic = 1`) are deposited noise-free directly
  on the grid. For a displaced Gaussian the m = 0 and m = 1 parts are exact
  (modified Bessel functions I₀, I₁).

The momentum pusher is selected with `pusher.beam` (see `src/Pushers.hpp`):

| `pusher.beam` | scheme | force-free E + v×B = 0 kept |
|---|---|---|
| `vay` (default) | Vay (2008): trapezoidal velocity average (v⁺ + v⁻)/2 | yes |
| `hc` | Higuera & Cary (2017) | yes |
| `imp` | A. Pukhov's note, eqs. (19)–(36): implicit midpoint in u, solved explicitly | yes |
| `imp_rr` | Pukhov's note, eqs. (2)–(18): trapezoidal velocity average plus implicit radiation-reaction damping −νp | yes |
| `boris` | Boris (1970), for comparison only | **no** |

`tests/test_pushers.cpp` verifies two identities to round-off: `imp` ≡ `hc`,
and `imp_rr` with ν = 0 ≡ `vay`.

Boris must not be used for these beams. An ultra-relativistic bunch sits in
its own huge E_r ≈ B_θ. For the matched pinched witness at Δt = 20, Boris
gives 8 % spurious emittance growth and 40 % error in r_rms. All the other
schemes agree with each other to ≤ 10⁻⁷.

**Radiation reaction** (`imp_rr` only) uses the leading Landau–Lifshitz term,
ν = (2/3) r_e k_p (Z²/M) (Z/M)² γ [(E + v×B)² − (v·E)²]. It is evaluated
from the momentum before the push and applied implicitly as in the note. To
enable it, set `pusher.rr_n0_cm3` to the physical plasma density.

**Stochastic radiation reaction** (`pusher.rr_model = stochastic`, any pusher; needs
`pusher.rr_n0_cm3`) replaces the deterministic drag by the quantum recoil of discrete photons, for
long-scale lepton acceleration where the quantum noise of the emission adds energy spread. In the
classical synchrotron limit (χ ≪ 1, local constant crossed field), with K = ħω_p/(m_e c²),
χ = K (|Z|/M²) γ [(E + v×B)² − (v·E)²]^{1/2}, a step Δt emits on average
Λ = (5/(2√3)) Z²α (M/K) χ Δt/γ photons with the one-photon moments m₁ = (4√3/15) χγ and
m₂ = (11/12) χ²γ² (units M c²), so that Λm₁ is the Landau–Lifshitz loss of `imp_rr` and Λm₂ the
Sokolov–Ternov quantum excitation. The loss S of the step is drawn from a zero-inflated Gamma law
(N. Elkina and A. Pukhov, *Aggregating soft-photon recoil with a positive finite-step sampler*,
[arXiv:2611.26402](https://arxiv.org/abs/2611.26402); here in its frozen-step form with the classical moments): S = 0 with probability e^{−Λ}, otherwise
S ~ Gamma(k, θ) matched to the conditional mean r₁ = Λm₁/q and variance
σ² = (qΛm₂ − Λ²m₁²e^{−Λ})/q² of the compound-Poisson sum (q = 1 − e^{−Λ}, k = r₁²/σ², θ = σ²/r₁).
Mean and variance are exact for every Λ, and S ≥ 0: a particle never gains energy by radiating.
The classical synchrotron photon spectrum is itself close to a Gamma law (k = 0.30 for one photon),
so the shape is good for any number of photons per step: the Wasserstein distance to the exact
compound-Poisson distribution is ≤ 0.025 σ for Λ = 0.3…100 (`test_radiation`). S is removed
along u after the Lorentz push; χ and Λ are taken from the momentum before it, as ν of `imp_rr`.
The random numbers are a hash of the particle state and the step (MPI and restarts bit-identical).
`pusher.rr_model = gaussian` draws S = Λm₁ + (Λm₂)^{1/2} N(0,1) (the Fokker–Planck model, which
lets particles gain energy) for comparison. Validity: χ ≲ 10⁻² (the quantum reduction of the
emitted power, ≈ 1 − 5.95 χ, is not included) and a loss per step small compared with γ.

**Multiple Coulomb scattering** on the plasma: on by default for every non-rigid beam when the
physical density `units.n0_cm3` is given (`<beam>.scattering = 0` switches it off; without
`units.n0_cm3` it is off). Cost: about twice the time of a beam push without it (1 thread, 10⁶
particles), i.e. a few per mille of a typical run, whose time is spent in the plasma sweep.
Each push adds a Gaussian random kick to p_x and p_y (elastic: |p| is kept) with, per axis,

  d⟨p_x²⟩/dt = k_p r_e (q/m)² [Z² n_i L_i + n_e L_e + (Z − ζ) n_i L_b]

(units m c, ω_p⁻¹; n_i, n_e the local ion and free-electron densities of the slice in units of
n₀, from the deposit, so the blowout's empty bubble and ion collapse are included). This is the
small-angle Rutherford result d⟨θ²⟩/ds = 8π n Z² r_e² L/γ², written for the momentum, in which γ
drops out. Z is the nuclear charge (`scattering.Z`), ζ the ion charge (`scattering.ion_charge`,
default Z: fully ionized); bound electrons (Z − ζ per ion) scatter like free ones. Coulomb
logarithms (computed per particle unless `scattering.coulomb_log_ions` /
`coulomb_log_electrons` are given): L_i = ln(b_max / max(ƛ_C/γ, R_N)) with R_N = 1.2 fm A^{1/3}
and b_max = c/ω_p for a fully ionized plasma or the Thomas–Fermi radius 0.885 a₀ Z^{−1/3} if bound
electrons screen the nucleus; L_e = ln(b_max / (ƛ_C √(2/γ))) (recoil of the target electron),
L_b the same with b_max = a₀. For a matched beam in an ion channel the emittance grows as
dε_n/dt = D/√(2γ) with D the bracket above (Kirby et al.). Example: hydrogen at 10¹⁷ cm⁻³,
L ≈ 23, gives D ≈ 4·10⁻⁹ and, at γ = 2·10⁴, dε_n/dz ≈ 10⁻¹¹ c/ω_p per c/ω_p (0.02 nm per metre):
negligible; for heavy, partly ionized gases (Z² large) it is not. The random numbers come from a
hash of the particle's state at the start of the step, so they do not depend on the particle's
memory index or on MPI ranks; with several OpenMP threads the round-off of the atomic deposits
changes the particle state and hence the random numbers (statistically equivalent runs).

**Spin** (Thomas–BMT): `<beam>.spin = s_x s_y s_z` gives every particle of the beam a unit spin
vector (the initial direction, normalised), which then follows

  ds/dt = (q/m) s × W,  W = (a + 1/γ) B − a γ/(γ+1) (β·B) β − (a + 1/(γ+1)) β × E

(units as for the momentum: m c, ω_p⁻¹, fields in m c ω_p/e; q/m in e/m_e). The anomalous moment
a = (g − 2)/2 is taken from the mass for electrons/positrons (1.15965·10⁻³), muons (1.16592·10⁻³) and
(anti)protons (1.79285), otherwise `<beam>.anomalous_moment` is required. Numerics: the spin lives
at half steps like the momentum; W is evaluated with the fields of the step and the mean of the old
and new momenta, and the rotation by Ω Δt is done Boris-style, so |s| = 1 to round-off and the
scheme is second order. Coulomb scattering (above) deflects in the electric fields of charges at
rest: each random kick also turns the spin about the same axis by κ θ, κ = γβ²(a + 1/(γ+1)) (the
T-BMT rate ratio for B = 0, E ⊥ β). A spin–field coupling back on the orbit (Stern–Gerlach force)
and radiative polarization (Sokolov–Ternov) are not included (both negligible for plasma
accelerators). Output: `spin.txt` (weighted ⟨s⟩ and the polarization |⟨s⟩| of every beam with
spin, at each step), s_x, s_y, s_z appended to the particle dumps and the openPMD record `spin`.
Cost: a beam-only test (10⁶ particles, 1 thread, no plasma particles) runs 17 % longer with spin;
in a run with plasma this is negligible.

**Beam particles of any charge and mass; unstable particles.** A beam is a set of particles of one
charge q and mass M, given by a name,
`<beam>.species = electron | positron | proton | antiproton | muon- | muon+ | pion- | pion+`
(short forms `e- e+ p pbar mu- mu+ pi- pi+`; PDG masses 105.6583755 and 139.57039 MeV for the muon
and the charged pion), or, for any other particle, by `<beam>.particle.mass` (a number in m_e or
with a unit: `m_e m_mu m_pi m_p u MeV/c^2 GeV/c^2 kg`) and `<beam>.particle.charge` (the charge of
*one* particle in e, any value except 0, default 1; e.g. 6 and `12 u` for C⁶⁺). These are the key
names of the whole VLPL family; `species` together with `particle.*` is an error. The older QUARZ
keys `<beam>.charge` and `<beam>.mass` (numbers in e and m_e) still work. Momenta are in M c, so that only q/M enters the equations of motion; M alone
enters the conversion of an energy to γ, the Coulomb logarithms, the radiation reaction and the
openPMD output (`mass`, `charge` records). Nothing in the beam part of the code assumes v ≈ c: the
slip against the box is 1 − v_z = (1 + u_⊥²)/(γ(γ + u_z)) (no expansion in 1/γ), the deposit uses
the true v_z, and a particle that falls back through the rear end of the box (or reaches the wall)
is removed, the run goes on.

Unstable particles decay in flight: with the proper lifetime τ (`<beam>.lifetime`, a time with its
unit, e.g. `2.2e-6 s`, or a number in 1/ω_p; the named muons and pions carry their PDG values,
2.1969811·10⁻⁶ s and 2.6033·10⁻⁸ s) a particle survives a step Δt with probability
exp(−Δt/(γτ)), γ at the middle of the step. `<beam>.decay = on` (also `1` or `remove`) removes
macro-particles at random with that probability; `<beam>.decay = weight` lowers every weight by the
factor instead (no random numbers, smooth beam loading, the number of macro-particles stays, no
decay products); `<beam>.decay = off` (or `0`) switches the decay off. Pions and muons leave their
charged daughters behind, see the next paragraph; for any other particle with a lifetime the charge
of the beam simply falls. The random numbers are a hash of the particle's state at the
start of the step, of the step number and of `<beam>.decay_seed`, so restarts and MPI runs remove
the same particles. Rigid beams do not decay. *Default (accepted on 2026-12-06): the decay is
on whenever a lifetime is known*, i.e. for `species = muon±, pion±` and for any beam with
`lifetime`; a lifetime in seconds needs the reference density `units.n0`, and a named unstable
particle without it stops the run with a message (set `units.n0` or `decay = 0`). For scale:
γτc is 3.8 km for a 500 MeV muon and 36 m for a 500 MeV pion.

**Decay products (`<beam>.decay_products`): π → μ ν and μ → e ν ν̄.** *Default: on for pion and muon
beams whose decay is on (accepted on 2026-12-06 for the whole VLPL family);
`<beam>.decay_products = off` gives the bare decay without daughters, as described above.*

*No macro-particles are bred:* a decayed macro-particle itself becomes the daughter, with the same
weight, charge sign and position, and moves to a daughter beam that is created automatically (do
not list it in `beams`). The daughter beams have the names of the VLPL family: `<beam>_mu` (muons
of the pion beam `<beam>`), `<beam>_e` (electrons or positrons of a muon beam), `<beam>_mu_e` (end
of the chain π → μ → e); `<beam>.decay_beam` gives another name. The number of live
macro-particles of a beam and its daughters together never grows, and the charge on the grid does
not change at a decay. The neutrinos are not followed.

- *π± → μ± ν_μ* (two-body, branching taken as 100 %; the true value is 99.988 %): in the pion rest
  frame the muon has p* = (m_π² − m_μ²)/(2 m_π) = 29.792 MeV/c in a direction drawn isotropically;
  it is boosted with the velocity of the pion.
- *μ∓ → e∓ ν ν̄*: in the muon rest frame the electron has the Michel spectrum
  dN/dx = 2x²(3 − 2x), x = 2p*/m_μ ∈ [0, 1] (drawn by inverting the cumulative x³(2 − x); mean
  energy (7/20) m_μ = 36.98 MeV), in an isotropic direction (unpolarised muons); it is on its mass
  shell and is boosted with the velocity of the muon.

The decay point is drawn from the exponential law within the step: the parent covers the first
part of the step, the daughter the rest. The decay probability of every particle over a stretch of time Δt is the exact
P = 1 − exp(−Δt/(γτ)) (not the linearised Δt/(γτ)); it depends on the proper time of that stretch
only, not on the history of the particle, so nothing like a decay time is stored. A muon born from
a pion therefore decays in the rest of its birth step with the same law, and it leaves its
electron like any other muon: the slot of the pion then receives the electron, which joins
`<beam>_mu_e` (38 of 72 000 muons in the test below, where τ_μ is shortened by a factor 10⁴;
until 2026-12-07 these muons were removed without their electron). A daughter beam is an
ordinary beam: the muons have the PDG lifetime and decay in turn into `<beam>_mu_e`, the electrons
are stable. It inherits `passive` and a switched-off `scattering` from its parent, and its own
keys apply under its name (`<beam>_mu.decay = off`, `<beam>_mu.lifetime` or the short form
`<beam>.product_lifetime`, `<beam>_mu.pusher`, …); it appears in `beams.txt`, in the particle
dumps and in the openPMD output as a species of its own. The random numbers (decay point,
direction, x) come from the same hash as the decay itself, so restarts and MPI runs make the same
daughters. `decay_products` needs `decay = on` (macro-particles removed at random); with
`decay = weight` every macro-particle would have to split, so that combination is an error.

*Limit of the quasi-static window: slow and backward products.* A beam particle is followed only
while it moves forward with the window. A decay electron emitted backward in the rest frame of a
slow muon is slow or moves backward in the laboratory; it would cross the whole box in a few steps
and cannot be stepped along z at all. Products born with v_z ≤ `time.vz_min` (default 10⁻³ c, with
steps in time and along z alike) are therefore removed at birth and **counted, with their charge,
in `decays.txt`** (columns `n_slow q_slow`), so the charge balance of a run stays closed. For
isotropic massless electrons the removed fraction of the decays is
(1 − β)(1 + v)/(2(1 − vβ)) with v = `vz_min` and β of the muon, about 1/(4γ²) for the default:

| γ of the muon | 2 | 3 | 5 | 5.73 (500 MeV) | 10 |
|---|---|---|---|---|---|
| removed, `vz_min = 10⁻³` | 6.7 % | 2.9 % | 1.0 % | 0.77 % | 0.25 % |
| removed, `vz_min = 0.8` (the value of GEM-PIC-RZ) | 39 % | 22 % | 8.4 % | 6.5 % | 2.2 % |

Electrons above the threshold are followed like any beam particle; those that are slower than the
window leave the box through its back end within the following steps (they slip by (1 − v_z) Δt
per step) and are then counted as lost in `beams.txt`. For muons from pions the threshold matters
only for pions slower than β = 0.27. Products born outside the box (`n_box`) are counted likewise.

Cost: that of pushing the same number of particles. 2 × 400 000 pions over 1.3 decay times take
9.5 s as stable pions, 10.6 s with decay and products (the 12 % are mostly the random draw of the
decay itself) and 8.0 s when the pions are only removed and the beam shrinks (8 threads; on an
RTX 5090: 6.8 s with products, 6.1 s without). Not included: the polarization of the muon (it is
born with helicity ∓1 in the pion rest frame, which correlates the direction of its electron with
its spin; a muon beam with `spin` starts with the direction given in the deck), radiative
corrections to the Michel spectrum, and the rare branches (π → e ν: 1.2·10⁻⁴).

**Steps in time or along z (`time.variable`).** By default a step is a snapshot of the box at the
time t: all beam particles advance by Δt, and the plasma of the whole box has the density at the
lab position of the box head, z = t + ξ_max. A slice a distance L behind the head is then given
the plasma that it will reach a time L/c later. For beams at v ≈ c in a slowly varying plasma this
makes no difference. For a slow witness far behind the driver in a tapered plasma it does: the wake
phase at the witness is off by Φ (L/ζ)(1 − β)/β ≈ Φ/(2γ²) (Φ = wake phase at the witness, ζ its
distance behind the driver); 1 rad for a 500 MeV muon nine plasma periods behind the driver.

With `time.variable = z` the slow variable
is s = z, with ξ = z − t: a step is the plane z = s, and the slices of the box are the same plasma
layer at successive times: first the driver crosses it, then the witness. The layer has one
density, n(s), so one density for the whole box is exact, and `plasma.z_table`,
`plasma.density(x,y,z)` are read at z = s. The beam particles are the crossings of the plane: each
advances by Δs = `time.dt` along z, i.e. by its own time Δs/v_z,

    dξ/ds = 1 − 1/v_z,   dx/ds = v_x/v_z,   du/ds = (q/M)(E + v × B)/v_z ,

with the same pushers (v_z of the kick is taken at the mean momentum of the kick: one predictor
push, second order in Δs); decay, radiation reaction, scattering and spin use the particle's time.
The weight of a macro-particle per ξ is then the flux through the plane, and the deposited density
is flux/v_z. Consequences for the input and output: the beam profiles of the deck describe the beam
as it crosses the first plane (ξ = −c × arrival time; `n0` is the flux, the density is `n0`/β_z);
`time.start` is the position of the first plane, and the time column of the logs and the time of
the dumps is s. Particles with v_z < `time.vz_min` (10⁻³) cannot be stepped in z and are removed.
Analytic and rigid beams are unchanged. Not available with a laser (the envelope solver steps in
time). For v_z → 1 the two choices agree: a γ = 1000 witness in a blowout differs by 8·10⁻⁸ in
⟨γ⟩ after 200 k_p⁻¹ (section 31).

Leapfrog start-up uses a half kick. The quantity 1 − v_z is evaluated as
(1+p⊥²)/(γ(γ+p_z)) to avoid cancellation.

**Laser driver (envelope model).** The laser vector potential is
a = Re[â(r, ξ, t) e^{−i k₀ ξ}] with k₀ = ω₀/ω_p. Dropping only the second
time derivative in the frame moving with c, the envelope obeys

```
[ ∇⊥² + 2 ∂_t (i k₀ − ∂_ξ) ] â = χ â ,      χ = Σ_s q_s² n_s / (m_s γ_s)
```

χ is the same quantity Σ q²w/(mΔ) per volume that the B⊥ solve uses. The
mixed term ∂_t ∂_ξ â keeps the group velocity, the pulse slippage and the
frequency shift (depletion).

- **Discretization** (`src/Laser.*`, m = 0 envelope on the non-uniform grid):
  - for the increment X = â^{n+1} − â^n over one beam step Δt, Crank–Nicolson
    in t gives dX/dξ = i k₀ X + (Δt/4)(∇⊥² − χ)(X + 2â^n);
  - this is integrated in ξ slice by slice, inside the plasma sweep from the
    head of the box, where the laser must vanish: by default with second-order
    backward differences (BDF2, as in QuickPIC, Meng et al., PPCF 2026), or with
    the trapezoidal rule (`laser.xi_scheme = trapezoid`, the default before
    2026-11-10);
  - ∇⊥² is the m = 0 operator L₀ of the field solver, so each slice is one
    complex tridiagonal solve.

  Both variants are second order. With the trapezoid both directions are
  centred: in vacuum every Fourier mode keeps its amplitude, and the march in ξ
  damps rather than amplifies. One-sided differences towards the head of the box
  (BDF2, backward Euler) are also stable: with
  Crank–Nicolson in t a ξ-Fourier mode of symbol d(θ) is multiplied by
  g = (q − c)/(q + c), q = ik₀ − d(θ), c = λΔt/4, where λ ≤ 0 is an eigenvalue of
  ∇⊥² − χ, and |g| ≤ 1 because Re d ≥ 0 (BDF2: Re d = (1 − cos θ)²/Δξ); the march
  in ξ is A-stable. They damp, the trapezoid does not; BDF2 is the default
  because it damps the short-wavelength modes in ξ that the trapezoid carries
  undamped, which matters in long runs with a strongly red-shifted pulse.
  `laser.xi_scheme = trapezoid | euler` selects the others; all give the same
  results in `benchmarks/quickpic_laser` (Euler is first order). Differences
  towards the back of the box, or a wrong sign of ∇⊥², are unstable.
- **Second derivative kept** (`laser.second_derivative = on`, default off; m = 0 envelope with BDF2 or Euler). The
  steps are then planes z = s, and the equation is ∂_s²â + 2D∂_sâ + Hâ = 0 with D = ik₀ − ∂_ξ, H = ∇⊥² − χ. The code solves
  its forward wave to the next order, ∂_sâ = −(2D − (2D)⁻¹H)⁻¹Hâ:
  - light of frequency ω gets the index (4 + 3χ)/(4 + χ) (exact: (1 + χ)^{1/2}; without the term: 1 + χ/2);
    here χ = −1/ω². This matters for strongly red-shifted light, ω of a few ω_p;
  - in the code: DX = −(Δs/2)H(â + X/2) + V/4, DV = HX, one more stored field per slice and still one tridiagonal solve;
  - both roots of the march in ξ are damped. The backward wave stays outside the model, and light with
    k⊥ close to 2ω is not described (as in GEM-PIC-RZ);
  - with the density and the drive constant in s the steps in t and in z are the same thing without this term. With it,
    compare with planes z = s, not with snapshots at fixed t. Do not combine it with beams that are compared at fixed t.
- **Ponderomotive force on plasma particles:** with ⟨a²⟩ = |â|²/2 (linear
  polarization; |â|² for circular):
  - γ = (1 + p⊥² + q̂²⟨a²⟩ + Δ²)/(2Δ);
  - dp⊥/dξ gets −q̂² ∇⊥⟨a²⟩/(2Δ), and the same term enters the explicit B⊥ source S₊;
  - Δ = γ − p_z is unchanged, because (∂_t + ∂_z)⟨a²⟩ = 0 for a function of ξ.

  Ions (q̂ = Z/M) feel it automatically, reduced by (Z/M)².
- **Ponderomotive force on beam particles:** the kick
  du/dt = −q̂² ∇⟨a²⟩/(2γ̄), with γ̄² = 1 + u² + q̂²⟨a²⟩ and ∂_z = −∂_ξ, is
  applied as two half kicks around the Lorentz push.
- **MPI:** a rank passes â^n of its last two slices and the ξ-integration
  carry (X, G) of its last slice to the next rank (8 M numbers per step; 8(2L + 1) M with the modes below).
- **Vortex lasers** (`laser.l = ℓ ≥ 1`): a Laguerre–Gaussian LG₀ℓ pulse with helical phase,
  a = Re[â(r, ξ, t) e^{iℓθ} e^{−ik₀ξ}]. |â|², hence the ponderomotive force and χ, stay
  axisymmetric (ring-shaped), so the plasma needs only m = 0. The envelope obeys the same
  equation with ∇⊥² → L_ℓ = (1/r)∂_r r∂_r − ℓ²/r², discretized by the finite-volume operator
  of the field solver (self-adjoint with the weights r dV, â = 0 on the axis); one complex
  tridiagonal solve per slice as before.
- **Comb of lines** (`laser.comb_a`): a sum of lines at frequencies ω_q = ω₀ + Δω_q, line q in the radial mode
  LG_p (ℓ = 0) of spot w with a common longitudinal envelope f (super-Gaussian of order `laser.sg` in the field),
  â = Σ_q a_q f(ξ − ξ₀) L_p(2r²/w²) e^{−r²/w²} e^{−iκ_q(ξ−ξ₀) + iφ_q}; a_q is the normalized vector potential of line q on
  the axis. Example: the luminal ladder of matched-channel LG modes (Pukhov, arXiv:2611.26032), five lines ω_c + qω_p
  in LG_{q+2}, whose neighbour beats drive the wake at v = c. The box holds a snapshot at t = 0, so a line is set by
  its wavenumber k₀ + κ_q, chosen such that the line has the frequency ω_q in the envelope model, 2ν(k₀ + κ) = −K,
  ω = k₀ + κ − ν, with K = χ₀ + 4(2p + 1)/w² the eigenvalue of LG_p in the matched channel χ = χ₀(1 + r²/R²),
  R = w²/2: κ_q = [ω_q + (ω_q² − 2K)^{1/2}]/2 − k₀ (exact for that channel, approximate in others).
  - **Accuracy for beat-wave work.** The beat of two lines moves at c when Δk_z = Δω/c; the envelope model drops
    ∂²_t and changes that by ~K²/(8ω³) per line, a beat slip of +0.003 rad/mm for the ladder at 6·10¹⁸ cm⁻³ (k₀/k_p = 13.2).
    Larger is the ξ discretization, ∝ κ³Δξ²: at Δξ = λ_p/40 BDF2 gives 0.013–0.12 rad/mm between the pairs of that
    ladder and damps the outermost lines by 2–3 % per mm; the trapezoid is neutral and 4× more accurate
    (λ_p/80: 0.003–0.011 rad/mm; λ_p/160: 0.003–0.006 rad/mm). The time step hardly matters (Δt = 20 → 5 µm changes the slips by < 0.003 rad/mm at λ_p/40, < 0.001 at λ_p/160).
    For combs use `laser.xi_scheme = trapezoid` and Δξ ≲ λ_p/160, and correct the remaining mean slip with the spot
    size if needed (validation section 11 checks the measured phase rates against the discrete dispersion relation).
- **Laser from a LASY file** (`laser.file`, `src/LaserFile.*`; needs a build with HDF5 1.12 or newer): the envelope of a
  [LASY](https://github.com/LASY-org/lasy) file (openPMD LaserEnvelope: `thetaMode` or `cartesian`, the electric field
  or the normalized vector potential at a plane versus time, any spectrum, chirp or radial structure) is turned into the
  box snapshot â(r, ξ) at t = 0:
  - every plane wave (ω, κ) of the file is propagated exactly in vacuum from the file plane to the position z = −ξ of
    each slice (at fixed retarded time it gains e^{i(k_z − ω)Δz}, k_z = (ω² − κ²)^{1/2}); a = E/(iω) per frequency, so
    broadband pulses are exact; the radial transform is a Hankel transform of order ℓ (GEM-PIC-RZ's quadrature, exact for
    an interpolant regular at the axis), and its inverse a Fourier–Bessel series in a disk of twice the file's plus the
    box's radius, evaluated directly at the nodes of the non-uniform grid (no background far from the axis: 4·10⁻⁸ of
    the peak at r > 18 for a pulse with w₀ = 3; the sum on uniform κ used before left 10⁻⁴);
  - placement: the file's time `laser.file_t_center_fs` (default the intensity centroid) sits at the deck position `laser.xi0` (user ξ = z − t), and the
    file plane lies `laser.file_z` ahead of the pulse centre at t = 0 (e.g. a file written at the focus: `laser.file_z` =
    the distance to the focus, as `laser.focus`);
  - the carrier k0 is the file's ω_L/ω_p (or `laser.k0` if given); the polarization comes from the file: linear, or
    circular (|p_x| = |p_y|, 90°; â is the amplitude of one component, ⟨a²⟩ = |â|²); `laser.l = ℓ` takes the file's
    e^{iℓθ} mode (other modes are reported and dropped); `laser.file_a0` rescales the peak |â| at the file plane;
  - needs `units.n0_cm3` (the file is in SI units). Tests: `ctest -R laser_file` (the snapshot against the spectrally
    resolved paraxial beam: 1.4e-4 at the focus, 9.4e-4 one Rayleigh length before it, LG₀₁ 2.2e-3, a cartesian file with
    circular polarization 1.8e-3, electric-field and vector-potential files alike) and validation section 11 (the vacuum
    pulse of `laser_vacuum.in` from a file: through the focus as the built-in pulse, spot size 8.7e-4, peak 1.1e-3).
- **Azimuthal modes of the laser** (`laser.m_max = L`, 1 ≤ L ≤ `grid.m_max`; added 2026-12-10): the envelope is
  â(r, θ, ξ, t) = Σ_{m=−L..L} â_m(r, ξ, t) e^{imθ}. Every â_m is complex and +m, −m are independent (â itself is
  complex). This covers lasers offset from the axis (`laser.x0`, `laser.y0`), tilted (`laser.angle_x`, `laser.angle_y`),
  their pointing and centroid oscillation in a channel, superpositions of vortices, and the laser hosing / filamentation
  seeded by an asymmetric plasma:
  - each mode obeys the envelope equation with ∇⊥² → L_|m| (â_m ~ r^|m|, â_m = 0 on the axis for m ≠ 0), discretized as
    the m = 0 envelope (one complex tridiagonal solve per mode and slice);
  - the modes couple through the azimuthal parts of χ: (χâ)_m = Σ_k χ_k â_{m−k}, χ_k = ⟨χ e^{−ikθ}⟩ for
    |k| ≤ min(2L, M) (χ_{−k} = χ_k*), from the plasma modes of the slice. χ₀ is implicit, as for m = 0; the coupling
    k ≠ 0 is iterated (`laser.picard` Jacobi sweeps over the modes, default 2, starting from the increment X of the
    previous slice);
  - ⟨a²⟩ = fac |â|² has the modes P_k = fac Σ_m â_m â*_{m−k}, k = 0 … min(2L, M); plasma and beam particles get its
    radial and azimuthal gradient, −q̂²∇⊥⟨a²⟩/(2Δ) and −q̂²∇⟨a²⟩/(2γ̄) as above; the ionization rate uses ⟨a²⟩ at the
    particle;
  - the initial Gaussian / LG₀ℓ pulse is centred at (`laser.x0`, `laser.y0`) and multiplied by
    exp(ik₀(θ_x X + θ_y Y)) (paraxial tilt: the centroid moves by θ_x t, θ_y t); it is sampled at max(64, 16(L + 1))
    azimuths on every radial node and decomposed into the modes; the summary prints the part of ∫|â|² outside |m| ≤ L.
    A vortex `laser.l = ℓ` (ℓ ≤ L) goes into the mode m = ℓ; a LASY file goes into m = 0;
  - a comb (`laser.comb_a`) goes into m = 0, unless `laser.x0`, `laser.y0`, `laser.angle_x` or `laser.angle_y` is
    given (added 2026-12-20): then it is sampled and decomposed like the Gaussian, every line q tilted with its own
    wavenumber, â_q × exp(i(k₀ + κ_q)(θ_x X + θ_y Y)), so that every line leaves at the angles θ_x, θ_y (pointing and
    offset of a ladder drive with respect to the channel axis; the lines then oscillate about the axis at their own
    frequencies 2/((k₀ + κ_q)w²) and separate transversely);
  - the ionization losses of the laser act as an absorbing χ on every mode with the azimuthal average of the loss;
  - `laser.m_max = 0` (default) is the m = 0 code above, bit-identical to the results before.

  Cost: the laser modes are cheap next to the plasma modes they need (vacuum test, M = L = 2: 18.4 s against 16.2 s
  with the axisymmetric laser). The modes needed for an offset x₀ grow with x₀ r/w0²: â ∝ Σ_m I_m(2 r x₀/w0²) e^{imθ}
  for a Gaussian, so a pulse displaced by a fraction of w0 needs L ≈ 4 – 8 (the summary line shows what is lost).
- **Limitations:**
  - without `laser.m_max` the laser stays axisymmetric (one azimuthal index per run: the m = 0 envelope, or one vortex
    e^{iℓθ}; it drives the plasma m = 0 only); with `laser.m_max` the modes |m| > L of â and |k| > min(2L, M) of χ
    and ⟨a²⟩ are dropped;
  - no second time derivative, so no backward-propagating light;
  - the ξ discretization assumes the local wavenumber stays close to k₀,
    |k − k₀| Δξ ≪ 1. Strongly depleted, red-shifted pulses need a finer Δξ.
    Benedetti's phase-corrected scheme would remove this restriction.

**Ionization** (`src/Ionization.*`; species with `<name>.element` or
`<name>.ionization_energies_eV`). An ionizable species is a gas of atoms or ions:
each macro-particle carries its own charge state z (charge z e, mass M), and neutral
atoms (z = 0) neither deposit nor feel forces. Ionization is done slice by slice in
the sweep, after the fields of the slice are known and before the push. Each
ionization event creates a macro-electron of the same weight at the ion's position, in
the product species (`<name>.ionization.product`, default `electrons`; `ppc = 0` makes
an initially empty species). Three channels:

- **Field ionization by the plasma and beam fields:** ADK rate for the static field
  |E| = (E_x² + E_y² + E_z²)^{1/2}, with l = m = 0 and l* = n* − 1 as in
  WarpX/HiPACE++ (Chen et al., JCP 236, 220 (2013)):
  W = Ip C² [2(2Ip)^{3/2}/E]^{2n*−1} exp[−2(2Ip)^{3/2}/(3E)] (atomic units),
  C² = 2^{2n*}/(n* Γ(2n*)), n* = Z/(2Ip)^{1/2}.
- **Field ionization by the laser (envelope):**
  - the ADK rate of the total field is averaged over the laser period:
    E(φ) = E_slow + E_L cos φ e_x (linear) or E_slow + E_L(cos φ, sin φ) (circular),
    with E_L = k₀|â|;
  - the average is a quadrature around each field maximum: Gauss–Hermite scaled with
    the Laplace width for narrow peaks, otherwise Gauss–Legendre over the lobe;
  - the usual closed form W(E_L)[3E_L/(π(2Ip)^{3/2})]^{1/2} is the Laplace limit of the
    same average. It is 5–40 % too high in the field range where the ionization
    actually happens, so it is not used;
  - an electron born in the laser gets the residual drift p⊥ = −a(φ_birth). The birth
    phase is sampled exactly from W(E(φ)) by rejection; Massimo et al., PRE 102, 033204
    (2020) use its Gaussian approximation. Its Δ = γ − p_z equals the parent's (Δ = 1
    for an atom at rest), so the cycle-averaged p_z follows from the envelope γ.
  - **Ionization losses of the laser** (`laser.ionization_losses`, on by default since 2026-11-25). Every
    laser-driven ionization z → z+1 takes from the laser
    - U_z f_L, the ionization energy times the laser's share of the rate, f_L = 1 − W(E_slow)/W (the wake and
      beam fields pay the rest); `laser.ionization_potential_loss = 0` drops this term, as in FBPIC and WarpX,
      which create the electrons at rest but do not take U_z from the field;
    - ⟨a²⟩/2, the quiver energy. Without it the cycle-averaged envelope *gains* this energy whenever the
      susceptibility χ grows behind an ionization front: the photon number is conserved and the frequency
      rises, while a tunnel electron is really born at rest and takes its quiver energy from the field;
    - p_d²/2, the drift energy of the residual momentum p_d = −a(φ_birth) given to the new electron.

    The sum (times γ/Δ of the parent, 1 for atoms at rest) is deposited on the radial nodes during the
    ionization of slice k. The envelope advance of slice k+1, where the new electrons first enter χ, removes it
    with an absorbing susceptibility χ → χ − iP/(k₀⟨a²⟩), which takes d(k₀²⟨a²⟩)/dt = −P from the
    cycle-averaged laser energy density (the same form as HyPsi's ionization current, J ∝ 2P E/|E|²). In MPI
    runs the losses of a rank's last slice travel with the laser guard. Test: `ctest -R ionization_losses`
    (validation section 12) compares the change of the laser energy W = Σ|i k₀â + ∂_ξâ|²/2 dV over 20 steps
    with the sum over the electrons the code wrote at birth (hydrogen, a₀ = 0.012, 3334 births):
    losses on −1.9686·10⁻³ W vs predicted −dt Σ w(U + p_d²/2) = −1.9689·10⁻³ (1.8·10⁻⁴); losses off
    +1.4240·10⁻³ vs +dt Σ w⟨a²⟩/2 = +1.4254·10⁻³ (10⁻³, photon number conserved to 9·10⁻⁸): the spurious gain
    is real and of the expected size; without Ip: 4·10⁻⁴ of the full loss; a pre-ionized plasma conserves W to
    1.4·10⁻⁷.
- **Impact ionization by the beams** (neutral → 1+):
  - Bethe cross-section in the form of Rieke & Prepejchal, PRA 6, 1507 (1972):
    σ = 1.874·10⁻²⁰ cm² z_b² β⁻² [M²(ln β²γ² − β²) + C],
    or a constant `<name>.impact.sigma_cm2`;
  - an atom at rest sees dP = σ n_b β dξ per slice, where n_b is the beam density in the box;
  - the beams deposit three target-independent sums Σz²βn, Σz²Ln/β and Σz²n/β,
    so every beam particle has its own γ;
  - built in (Rieke & Prepejchal, Table II, quality-A entries; σ_min at γ ≈ 3.4 and the primary
    ion pairs per cm at NTP, 20 °C and 1 atm, for a minimum-ionizing particle):

    | element | M² | C | σ_min (10⁻²⁰ cm²) | ion pairs/cm |
    |---|---|---|---|---|
    | He | 0.745 | 8.005 | 18.6 | 4.7 |
    | Ne | 2.02 | 18.17 | 43.3 | 10.8 |
    | Ar | 4.22 | 37.93 | 90.3 | 22.6 |
    | Kr | 6.09 | 52.38 | 126 | 31.4 |
    | Xe | 8.04 | 72.35 | 172 | 43.1 |
    | Rb | 5.89 | 65.8 | 152 | — |

    They reproduce the measured minimum cross-sections (Blum, Riegler & Rolandi, *Particle
    Detection with Drift Chambers*, Table 1.2) to < 0.3 % and the measured primary ionization
    (Ar ≈ 25, Xe ≈ 41–44 per cm) within its scatter. For a gas with these data the beam impact
    ionization is on by default (`<name>.ionization.impact = 0` turns it off). For other gases
    give `impact.M2` and `impact.C`, or `impact.sigma_cm2`; molecular gases from the same paper
    (give `ionization_energies_eV` and these): H₂ 0.695, 8.115; N₂ 3.74, 34.84; O₂ 4.20, 38.84;
    CO₂ 5.75, 55.92; CH₄ 4.28, 41.85. Rb vapour (AWAKE) has no gas-cell data: its values are the
    high-energy limit of the counting cross-section of Kim, Migdałek, Siegel & Bieroń, PRA 57, 246
    (1998) (5s binary-encounter-dipole, core binary-encounter-Bethe, 4p → 4d, 5s, 5p
    excitation-autoionization in the Born approximation; it agrees with the absolute data of Schappe
    et al., PRL 76, 4328 (1996) up to 500 eV), with the n = 1, 2 shells added: σ = 2.46·10⁻¹⁸ cm² at
    γ = 427, ±15 %. The dipole integral of the Henke photoabsorption tables gives M² = 6.01
    independently. Note: these are prompt atomic values; the gas-cell M² of Rieke & Prepejchal for
    He–Xe lie 9–50 % above the dipole M² from the same tables (He: 0.745 vs 0.49), so at γ ≫ 4 the
    built-in noble-gas rates may be 10–15 % high for ionization within a short bunch. No data for
    atomic H, C, N, O, Li, Cs.
  - these are *primary* ionizations (one ion pair per collision). dE/dx / W counts in addition
    the ionization by the delta electrons (3–4× more in Ar, 7× in Xe). By default the delta electron
    is born at rest; with `<name>.impact.secondary_energy = 1` it gets its energy and direction:
- **Delta electrons** (`impact.secondary_energy = 1`, off by default):
  - kinetic energy W from dσ/dW ∝ 1/(J² + W²) on [0, W_max] (Opal, Peterson & Beaty, J. Chem.
    Phys. 55, 4100 (1971)), normalised to the Bethe cross-section, so the ionization rate does not
    change. Sampled exactly: W = J tan(u·atan(W_max/J)). Built-in J: He 15.8, Ne 24.2, Ar 10.0,
    Kr 9.6, Xe 8.7 eV (`impact.J_eV` for other gases or to override);
  - W_max = 2mc²β²γ²/(1 + 2γm/M + (m/M)²) for a projectile of mass M; (γ − 1)mc²/2 for electrons
    (the slower of the two is the secondary), (γ − 1)mc² for positrons;
  - direction: binary collision with a free electron at rest, cos θ = κ √(W/(W + 2mc²)) with
    κ = (E_b + mc²)/(p_b c) (exact two-body kinematics; κ = 1/β for heavy projectiles), azimuth
    random; `impact.secondary_angle = isotropic` for isotropic emission;
  - with several beams the atom uses the rate-weighted W_max and κ of the beams at its position
    (the beams deposit Σz²n ln W_max/β and Σz²nκ/β; exact for one kind of projectile);
  - every delta electron is kept. Slow ones are plasma electrons of the product species; fast ones
    (γ/Δ > `pusher.max_qsa_factor`, mostly the forward tail of a few MeV and more) become beam
    particles of `<product>_trapped` through the trapping path: `<product>.trap` is on by default
    for a species that receives delta electrons. These beam electrons ionize the gas themselves
    (Bethe cross-section and their own delta electrons, with Møller kinematics);
  - inner shells of the heavy gases: the 1/W² tail of the fit carries the strength of ~21 free
    electrons in Ar (Z = 18), ~28 in Kr (Z = 36) and ~34 in Xe (Z = 54). For Kr (n = 1, 2) and Xe
    (n = 1–3) every inner subshell (n_i electrons, binding B_i; X-ray Data Booklet) adds the
    free-electron cross-section dσ/dE = 2πr_e²mc² z² n_i/(β²E²) for the energy transfer
    B_i ≤ E ≤ W_max; the electron gets W = E − B_i (the vacancy energy, Auger electrons, is not
    followed). This part (0.4 % of the ionizations in Xe at minimum ionization) is taken out of the
    total, so the rate stays the Bethe one. Mean delta energy at minimum ionization: Ar 88 eV (the
    measured N_T/N_P needs ≈ 76 eV), Kr 85 → 101 eV (≈ 119), Xe 78 → 112 eV (≈ 133; 117 eV with the
    vacancy energy). `impact.inner_shells = 0` turns it off; other gases: `impact.inner_shells_eV`
    and `impact.inner_shells_n` (lists);
  - not yet included: the energy loss of the beam projectile (Ip + W).
- **Electron-impact ionization by the plasma electrons** (`<name>.ionization.electron_impact = 1`, off
  by default; cascades): every level z → z+1 of the species, by all mobile electron species
  (`<electrons>.electron_impact_projectile = 0` excludes one):
  - cross-section of Lotz (Z. Phys. 206, 205 (1967)):
    σ = a {1 − b exp[−c(E/P₁ − 1)]} Σᵢ qᵢ ln(E/Pᵢ)/(E Pᵢ), E ≥ Pᵢ, with his fits to the measured
    cross-sections for the neutral atoms H, He, Li, N, O, Ne, Ar, Kr, Rb, Xe, Cs and for He⁺, Li⁺,
    N⁺, Ne⁺ (Xe: subshells 5p⁶, 5s², 4d¹⁰; σ = 4.9·10⁻¹⁶ cm² at 30 and 100 eV, 1.2·10⁻¹⁶ cm² at
    1 keV); for the other ions his high-charge form a = 4.5·10⁻¹⁴ cm² eV², b = c = 0 with the
    outermost subshell (P₁ = Ip, q₁ its electrons from the configuration; Lotz: ±30–40 %). Own
    data: `<name>.eimpact.table_<z>` = file with lines `E_eV sigma_cm2` (linear interpolation,
    ∝ ln(E/Ip)/E beyond the last point); custom gases: `<name>.eimpact.q` (outermost electrons per
    level);
  - rate of an atom at rest in the quasi-static slice: R = Σ_e n_e σ(E_e) v_e = Σ_e w_e |u_e|/Δ_e
    σ(E_e)/V. The electrons deposit it per target level, binned in E/Ip (factors of 2), with the
    rate-weighted energy of each bin; the ionization uses it like the beam impact rate (P = 1 −
    exp(−W dt − (R_beam + R_e) dξ)), picks the projectile energy E (bin ∝ rate) and gives the new
    electron W from dσ/dW ∝ 1/(J² + W²) on [0, (E − Ip)/2], isotropic (J of the gas, scaled with
    Ip for the ions);
  - **excitation** (`<name>.excitation`, on by default where data exist): energy loss of the
    projectiles without ionization. Built in for Xe: the 13 levels of Puech & Mizzi (J. Phys. B 24,
    4689 (1991)) as tabulated by Mukundan & Bhardwaj (arXiv:1604.08449, Table 3), Born–Bethe with a
    low-energy modifier, valid from threshold (8.3 eV) up; other gases: `<name>.excitation.table`
    (`E_eV sigma_cm2`) with `<name>.excitation.energy_eV`. Without excitation the cascade makes about
    40 % too many ions (W = 16 instead of 22 eV in Xe);
  - energy loss of the projectiles after every push, at fixed direction
    (`ionization.electron_loss`): `discrete` (default) draws every collision of every electron
    (ionization: Ip + W with W from its own spectrum, excitation: W_j), so the energy straggles as in
    reality; `continuous` subtracts the expected loss n[σ(Ip + ⟨W⟩) + Σⱼσⱼ Wⱼ] per unit path.
    Continuous slowing down underestimates the ionization by electrons a few eV above Ip (an
    ionization costs at least Ip): in a Xe cascade from 1 keV it gives W = 24.4 eV, the discrete
    collisions 22.5 eV, as the event-by-event Monte Carlo (22.6 eV) and close to the measured 22.0 eV.
    The ions and their electrons come from the rates on the ion side (unchanged); both sides agree on
    average (energy balance 1.015 ± 0.033 discrete, 0.996 ± 0.004 continuous);
  - not yet included: excitation of the ions, metastables and their radiation, elastic and Coulomb
    collisions, recombination.
  - `<name>.ionization.born_dump = 1` writes the electrons born in every sweep to
    `born_<name>_<step>.txt` (slice, x, y, p_x, p_y, Δ, w, impact-born flag; MPI: one file per rank).

**Monte Carlo.**
- Per slice, the transition z → z+1 happens with probability P = 1 − exp(−W dt − R dξ),
  where dt = dξ γ/Δ is the time the ion spends in the slice (dξ at rest).
- Several levels may be crossed in one slice. The ionization step at slice k represents
  [ξ_k − dξ/2, ξ_k + dξ/2].
- **Splitting** (`ionization.nsplit` = n > 1, first ionization of each loaded atom only):
  the expected ionized weight dN = wP of a slice is emitted as a new ion + electron pair.
  The pair has weight dN if dN ≥ w₀/n; otherwise it has weight w₀/n, with probability
  dN n/w₀ (unbiased). This resolves small ionization fractions without the
  all-or-nothing noise of whole rings; the AWAKE case has fractions of ~10⁻⁴.
- **Quiet ionization** (`<species>.ionization.quiet = 1`): no random choice of *whether* a particle ionizes.
  With splitting, every atom accumulates dN/(w₀/n) and emits a quantum each time the sum passes 1; whole
  particles accumulate the optical depth Σa and ionize when it passes a threshold τ = −ln(1 − u) (exact
  Markov chain per level: the ionized fraction at depth A is 1 − e^−A). The initial phases u are interleaved
  along the particle index (golden-ratio sequence, random offset per step), so the atoms of a region take
  turns. The draws of the new electrons (process, energy, angles) come from an R₇ low-discrepancy sequence
  over the electrons born in the slice. This removes the bias and most of the noise of the ionized
  *amount* (Bethe impact, ppc 32, nsplit 2000: total charge −9·10⁻⁴ vs +9·10⁻³ with random draws). The
  noise of the fields behind it is dominated by the sampling of the newborn electrons and still falls as
  1/√(number of electrons).
- Random numbers come from a counter-based hash of (seed, step, slice, species,
  particle, draw). New particles are appended at offsets from a prefix sum. Results
  therefore do not depend on the thread count or the MPI decomposition.
- Particles born in a slice, and ions whose charge changed, restart their Adams–Bashforth
  history.

**Planar geometry** (`grid.geometry = planar`). Instead of (r, ξ) the code solves the slab problem (x, ξ),
uniform in y: plasma and beam macro-particles are sheets (charge per unit length in y), and every transverse operator
is ∂²/∂x² on the same hat-function finite elements (weight 1 instead of r, no ℓ²/r² terms; node "volume"
V_j = ∫W_j dx per unit y; non-uniform x grids as for r). The field equations are those of m = 0 with
r → x: ∂²ψ/∂x² = −(ρ − J_z), the same for E_z with ∂_ξ(ρ − J_z), (∂²/∂x² − χ)B_y = ∂_xJ_z + S_x,
(∂²/∂x² − χ)B_x = −S_y, ∂²B_z/∂x² = −∂_xJ_y, W_x = E_x − B_y = −∂_xψ; the envelope equation has
∇⊥² → ∂²/∂x². The output keeps the RZ names: `r` is x, `er` / `eth` / `br` / `bth` are E_x / E_y / B_x / B_y.
Transverse boundaries (`grid.x_boundary`):
- `symmetric` (default): x ∈ [0, X], symmetry plane x = 0 (particles are mirrored there; ψ, E_z, B_x, â have zero
  slope, E_x, B_y, B_z vanish), conducting wall at X (as the RZ wall). Only even configurations: a plasma density
  cannot be odd, so drivers that are odd in x (e.g. the beat of HG_n and HG_{n+1}) need a full box.
- `wall`: x ∈ [−X, X] with conducting walls at both ends (the grid generated for [0, X] is mirrored).
- `periodic`: x ∈ [−X, X), period 2X (a lattice: the box is one period). Node N is the image of node 0; the
  tridiagonal systems become cyclic (Sherman–Morrison). Without χ the problems for ψ and E_z are singular: the
  transverse equations fix them only up to their mean over x. The mean of E_z follows from Ampère's law averaged over
  the period, ∂_ξ⟨E_z⟩ = −⟨J_z⟩ (internal ξ; ⟨(∇×B)_z⟩ = ⟨∂_xB_y⟩ = 0), integrated along the sweep with the
  trapezoid rule (and handed to the next MPI rank); ⟨ψ⟩ = ∫⟨E_z⟩dξ. This is the 1D (k_x = 0) part of the wake, which
  a box with walls gets from its boundary layer instead.

Not available in planar geometry (error at start): `grid.m_max` ≥ 1, `laser.m_max` ≥ 1, `laser.l`, `laser.file`, plasma declustering,
openPMD field output (native output only), two-stage runs (`boundary.read/write`) with a periodic box.
Comb lines (`laser.comb_a`) are Hermite–Gaussian modes in planar geometry: `laser.comb_p` = n of
HG_n(x) = H_n(√2x/w)e^{−x²/w²}/(2ⁿn!)^{1/2} (normalized so that a_q is the peak of an HG₀ line of the same power per
unit y), with the eigenvalue K = χ₀ + 2(2n + 1)/w² of the matched slab χ = χ₀(1 + x²/X²), X = w²/2. The Gaussian pulse
(`laser.a0`, `w0`) is the 1D-transverse Gaussian beam â = a₀(1 + is)^{−1/2}exp(−x²/(w₀²(1 + is))).
Beams: Gaussian sheets (`<beam>.sigma_r` is σ_x, `<beam>.n0` the peak density; offsets `x0`, `x_slope`, `xp0` only in
`wall` / `periodic` boxes; `nsym`, `mirror_y` not used; p_y = 0), parsed beams (`<beam>.density(x, y, xi)` at y = 0),
files (weights per unit length in y).

**Three dimensions: x grid and Fourier modes in y** (`grid.geometry = xyz`). For drivers and plasmas that are long and
smooth in one transverse direction: laser sheets and flat bunches of finite length in y, their ends, diffraction and
self-focusing in y. The x direction is the planar grid above (any non-uniform grid; walls or a symmetry plane), y is
periodic with period `grid.Ly` and has `grid.ny` uniform planes; the fields are Fourier series with K = `grid.ky_modes`
harmonics of 2π/L_y. For every harmonic k the planar problem gets one more term, ∂²/∂x² → ∂²/∂x² − k²:
- ψ, E_z, B_z: (∂²/∂x² − k²)ψ = −(ρ − J_z), the same for E_z with ∂_ξ(ρ − J_z), (∂²/∂x² − k²)B_z = −(∂_xJ_y − ∂_yJ_x);
  E_x − B_y = −∂_xψ, E_y + B_x = −∂_yψ. One tridiagonal solve per harmonic, no iteration.
- (∇⊥² − χ)B_x = −(∂_yJ_z + S_y), (∇⊥² − χ)B_y = ∂_xJ_z + S_x. A plasma response χ(x, y) that varies in y couples the
  harmonics. The operator is symmetric and positive, and the coupled system is solved by conjugate gradients,
  preconditioned with the direct solve for the y average of χ, started from the previous slice, down to
  `solver.tolerance`. With χ uniform in y the preconditioner is the exact solution (one iteration); weak wakes need 1–3,
  a bubble 3–7 at the default tolerance. A Picard iteration (as for the azimuthal modes of RZ) diverges when a
  dense electron sheath is localised in y, therefore it is not used here. The step line of the log shows the mean and the largest
  number of iterations, and how many solves ended above the tolerance.
- Laser: 2(ik₀ − ∂_ξ)∂_tâ = (−∇⊥² + χ)â, implicit in the time step as in RZ; the coupled complex symmetric system of
  a slice is solved by conjugate gradients in the same way (tolerance 0.01 `solver.tolerance`).
- Particles: hat functions in x and cubic B-splines in y; the Fourier factor sinc⁴(k Δy/2) of the spline is divided out
  in the deposit and in the gather. Products of two fields do not alias into the kept harmonics (3K + 1 ≤ n_y).

A run uniform in y reproduces the planar run to round-off. Choice of the modes: the shortest wavelength L_y/K must
resolve the steepest structure in y: a Gaussian of width σ_y needs K ≳ L_y/σ_y, a flat top with edges σ_e
needs K ≈ L_y/σ_e. Leave some k_p⁻¹ of empty space between a finite driver and its periodic image. Cost per slice ∝ (x cells)·n_y·(ppc·ppc_y); if nothing
depends on y, `planar` is n_y times cheaper.

Beams are Gaussian in x (`sigma_x`) and `y_profile` in y; a macro-particle is a point, it moves in x, y, ξ, and it is not
folded back at the ends of the y period.

**No or very little plasma between two walls** (`planar` and `xyz`, `x_boundary = wall`): the y average of B_y is fixed only by
the response of the electrons, which carry no net current J_x between the plates. Without electrons (⟨χ⟩X² < 10⁻⁹, X the width
of the box) the field between two plates of one potential is taken, ∫E_x dx = 0. As soon as there are some electrons, however
few, the uniform part of E_x adjusts to them. When a beam ionizes a gas without any other plasma, the first few macro-particles
therefore shift E_x noticeably (in the section 39 deck the first electron raises the largest field by 70 % for a few slices and
the ionization starts with a burst; the final ionized charge changes by only 0.04 %). With `x_boundary = symmetric` this uniform
component does not exist.

Ionization, trapping, LASY files and openPMD output work as in RZ (the sections below), with these differences:
- **Ionization** (field, laser, beam impact, electron impact, target density): a plasma particle is a point in (x, y), so the
  fields and rates are those at its own position; there is no ring to average over. Rates are deposited with hat
  functions in x and in y (always positive), the charge itself with the splines above. The laser is linearly polarized at the
  angle `laser.pol_angle` to x or circularly. The ionization losses of the laser enter its equation as an imaginary part of
  χ(x, y); the matrix stays complex symmetric. Give an ionizable species enough particles in y (`<species>.ppc_y`).
- **Trapping** (`<species>.trap`): one beam particle per converted plasma particle, at its own x and y (`trap_nphi` must be 1).
- **LASY files** (`laser.file`): cartesian files are used with their full (x, y) dependence, `thetaMode` files with all their
  modes. The pulse is propagated in vacuum plane wave by plane wave from the file's plane to the start of the run, with the
  y wavenumbers of the box. The log gives the energy beyond `grid.ky_modes` and, for `x_boundary = symmetric`, the energy of the
  part odd in x; both are dropped (warning above 10⁻³ and 10⁻⁶). `laser.y0` shifts the pulse in y.
- **openPMD output**: cartesian meshes with axes x, y, z; the x axis is interpolated to a uniform grid or, with
  `output.openpmd_grid = native`, keeps the nodes of the code.

Not available with `xyz` (error at start): `x_boundary = periodic`, azimuthal modes, comb lines with OAM, declustering, smoothing,
two-stage runs, and parsed profiles for beams of macro-particles (analytic beams can use them).

## 2. Numerics on the non-uniform grid

- **Nodes** 0 = r₀ < r₁ < … < r_N = R. All quantities live on the nodes.
- **Deposition and gather** use linear hat functions W_j(r) on the
  non-uniform cells.
- **Node volumes** are the exact hat-function volumes,
  V_j = 2π∫W_j r dr. This generalises Verboncoeur's cylindrical correction to
  non-uniform cells.
- **Plasma loading.** Every cell is split into `ppc` sub-rings, and each ring
  sits at the **volume centroid** of its sub-ring. With this loading a uniform
  plasma deposits an exactly uniform density on every node, including r = 0
  (unit test: error 5·10⁻¹³). Mid-point loading gives errors of order 10 %
  at the axis.
- **Laplacian.** Lumped-mass linear finite elements, which is the same as
  the conservative flux form, with the same V_j. The discrete Gauss law holds
  exactly.
- **Operators L_n, n ≥ 1** (for the modes m ≥ 1 and for B⊥, n ≤ M + 1). Conservative finite volumes
  on L_n f = r^{n−1} ∂_r[r^{1−2n} ∂_r(rⁿ f)], on the same non-uniform grid for every n. For n = 1 this is the usual
  ∂_r[(1/r)∂_r(rB)]. The axis row is f(0) = 0 for n ≥ 1 (a mode n field goes as rⁿ); the weights r^{1−2n}
  at the faces carry the rⁿ behaviour across the fine axis cells without special treatment.
- **Gradients.** 3-point, second order on non-uniform grids.
- **Tridiagonal solves.** Thomas on CPU. On GPU, a Thomas/PCR hybrid
  (partition method, Laszlo, Giles & Appleyard 2016): the matrix is cut into
  P ≤ 256 chunks of ≥ 8 rows, each GPU thread eliminates the interior of its
  chunk, the 2P chunk-end unknowns are solved by parallel cyclic reduction in
  shared memory, then the interior is recovered. P depends only on the grid
  size, so the result does not depend on the thread count. Plain PCR in one
  team (the earlier GPU default) does log₂M passes over global memory and
  dominated the GPU time on grids with thousands of radial nodes. All three
  are selectable with `solver.tridiag`.
- **Convergence.** Second order on uniform and smoothly stretched grids.
  Measured orders are 1.9–2.0 for L₀, L₁ and L₂, and 2.0 for L_n − χ, n = 1 … 6, on uniform and stretched grids;
  see `tests/test_solvers.cpp`.
- **Grid ratio.** Keep neighbouring cell ratios at or below about 1.1
  (`grid.max_ratio`). Abrupt jumps reduce accuracy locally to first order, and
  the code warns if the ratio exceeds 1.25.

## 3. Parallelization: GPU and MPI

### GPU (Kokkos)

- All particle loops (deposit, gather/push, beam push and deposit) are Kokkos
  `parallel_for` loops using atomics. They carry no host code, virtual calls
  or `std::` containers.
- **Data layout.** Particles are stored as structure-of-arrays. The fields
  for the whole box are stored as (ξ, r) arrays.
- **Host–device traffic.** Data moves between host and device only for
  loading the fresh plasma slice (once per time step), for diagnostics and
  for output.
- **Kernel count.** With M = 0, one slice takes about 12 kernels plus
  5 tridiagonal solves. With M = 1, it takes about 20 kernels plus
  ~25 solves (3 Picard iterations); every further mode adds about 4 + 2·(Picard iterations) solves.
  The plasma work grows with `ntheta` (default 4M + 4): in the linear hosing test one step costs
  1.7 s (M = 1), 3.4 s (M = 2) and 6.6 s (M = 3) on 6 cores; the blowout hosing example
  (`examples/hosing.in`) about 4, 8, 13, 19 and 36 s per step for M = 1, 2, 3, 4 and 6 on 4 cores. With
  M = 0 and 1 the general mode loops cost 3–4 % over QUARZ 2.0 (one thread, same results bit for bit). In
  2D the per-slice work is small (a few 10⁴ rings), so on a GPU the sweep is
  latency-bound. The big gains come from the beams (10⁶–10⁷ particles) and
  from many radial cells.

**GPU status:** the code (including the modes m ≤ M and the MPI versions) compiles and links for CUDA 13.4 /
sm_80 (A100) with Kokkos 5.2.2 (MPI: OpenMPI 4). It runs on NVIDIA Blackwell (GB202) and GH200
GPUs (T. C. Wilson, October 2026). AWAKE benchmark (20 M beam protons, ppc 128, box 1000 × 1/64,
R = 30, `inputs_nodiags`, uniform grid with 3841 nodes), seconds per sweep and rank:

| JUWELS node (2 × Xeon 8168) | 1 core | 48 MPI ranks | 24 OpenMP threads | 2 ranks × 24 threads |
|---|---|---|---|---|
| s/sweep | 1516 | 33 (96 % efficiency) | 274 (5.5×) | 83 |

| JUPITER GH200 GPUs | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| s/sweep | 108 | 55 | 27 | 13 | 7 |

MPI scales almost ideally on CPUs and GPUs; one GH200 was then (PCR tridiagonal solver) about
three times slower than a full 48-core node. The GPU time grew with the number of radial nodes
much more than with the number of particles (uniform 3841 nodes: 2310 s on 16 GPUs, stretched
404 nodes: 359 s), which points to the tridiagonal solves (PCR in one thread block, log₂M passes
over global memory). The partition solver replaces it as the GPU default (to be re-measured).
OpenMP threading on CPUs scales poorly beyond a few threads (see "CPU threads" below); prefer
MPI ranks per core. All physics tests were run on the OpenMP backend; PCR and partition were
tested on CPU and agree with Thomas to round-off. The first thing to do on a GPU machine is to run
`ctest` and `validation/run_validation.sh -q -c`.

**CPU threads.** Pin the threads: `OMP_PROC_BIND=close OMP_PLACES=cores` (with SLURM also
`--cpus-per-task` and `--cpu-bind=cores`), and keep the threads of one rank inside one NUMA
domain (on a 2-socket node: at least 2 ranks per node). One slice launches ~25 small parallel
loops, so thread wake-up and fork/join latency matter. `OMP_PROC_BIND=false` is only a workaround
for containers with a restricted CPU set.

**Possible next steps for GPU speed:**

- a persistent single-kernel slice sweep, with team-local scratch arrays for
  the sources and the tridiagonal solves;
- batching independent runs (parameter scans) into one launch.

### Optimal beam loading: the witness built slice by slice

`<beam>.optimal_loading = 1` lets the code find the current profile of a witness that keeps E_z constant along its
whole length, so that all its particles gain the same energy. A quasi-static sweep makes this possible in one pass:
the charge of slice k acts on the plasma electrons in the push from k to k + 1, and so on E_z at slice k + 1, while
nothing behind it is known or needed yet. For every slice of the witness the code tries two charges, corrects by the
secant method until E_z one slice behind has the wanted value (1e-7), and goes on. The idea is that of the SALAME
algorithm of HiPACE++ (S. Diederichs et al., Phys. Rev. Accel. Beams 23, 121301 (2020)).

- The beam of the deck gives the radius, the momenta and the range in ξ. Only the weights of its particles change, once,
  in the first step of a new run (not after a restart). Use `profile = flattop` (or a parsed profile without empty
  slices); its density `n0` is only a start value.
- The place of the **head** fixes the field: E_z found there is the wanted value for the rest. A head far in front gives
  a weak field, much charge and a high efficiency; a head close to the end of the cavity the opposite.
- The witness ends where the field stays weaker than wanted even without charge (or where the particles of the deck
  end). The particles behind it get the weight 0. A long flat-top bunch thus finds its own length.
- `<beam>.optimal_loading_target(xi,xi0,Ez0)`: another wanted field instead of the constant Ez0 found at the head xi0, e.g.
  `Ez0*(1 + 0.05*(xi0 - xi))` to accelerate the tail more strongly than the head.
- Output: one line in the log (field, deviation, charge) and `loading_<beam>.txt` with factor, charge per length and
  field of every slice.
- The first two or three slices differ from the smooth profile: they make up for the start of the multistep push
  (Adams–Bashforth) behind the jump of the current.
- `beams.xi_shape = ngp` keeps exactly the slices that were found (rms variation of E_z along the bunch 1e-5 in a new run
  with these particles); with `linear` the factor is interpolated between the slices (6e-4 at Δξ = 0.02).
- The field is flat for the driver of the **first** step. When the driver loses energy and changes its shape, it is no
  longer exactly flat: follow the witness through the whole stage before quoting an energy spread.
- The part of E_z that comes from the witness itself, ∂(ρ − J_z)/∂ξ ~ 1/γ², is left out of the search: use a relativistic
  witness (γ ≳ 100).
- One beam per run; any number of MPI ranks, a laser driver and modes M ≥ 1 are possible. Not available: geometry `xyz`,
  periodic box, ionization, `boundary.read`, analytic or passive beams.

Example: `validation/optload.in`.

### Sub-steps for slow beam particles

The global time step has to resolve the betatron period of the beam particles, T_β = 2π(2γ_eff/n)^{1/2}. A few particles
that have lost most of their energy (a depleted driver, electrons just trapped) would make it short for the whole run.
With `<beam>.substeps_per_betatron = N` every particle divides the global step into as many steps as its own γ needs at
N steps per period, and it slips by at most one slice in each. The method is that of the beam sub-stepping of LCODE and
of the sub-cycling of HiPACE++, with two differences:

- The momenta of a particle live half of **its own** last sub-step before its position, so the leapfrog stays second order
  when the number of sub-steps changes on the way.
- The fields at the time of a sub-step are **extrapolated linearly from the last two global steps**. Held fixed during the
  step they make the push of first order in Δt as soon as the wake changes, worse than the leapfrog without sub-steps.

What to know:

- The sub-steps cure the orbits of the slow particles, not the evolution of the wake. Check the global step by a run
  with half of it.
- The energy of a particle in a pure focusing channel or the phase after many periods has the error of N steps per period:
  about (2π/N)²/24 per radian (N = 20: 0.4 %).
- With `time.adaptive`, the global step still follows the slowest particle down to `time.adaptive_gamma_min`. Raise this
  value (or set `<beam>.adaptive_dt = 0`) and let the sub-steps take care of the particles below it.
- MPI: a particle that slips into the slices of the next rank during its sub-steps makes the rest of the step there, one
  step later, with the fields interpolated back to its time. Runs with ranks then agree with the serial run closely but
  not bit by bit.
- Memory: the fields of one more step, also in the checkpoints. A restart with the same number of ranks is bit-identical; with another
  number the first step after it takes the fields as constant.
- Not for rigid beams and not together with decay products.

### Beams from Twiss parameters or with a focus downstream

By default a Gaussian or flat-top beam starts at its waist. Two other starts (they need `emit_n` > 0):

- **Twiss parameters** at the start: `<beam>.twiss_beta` instead of `sigma_r`, σ² = β ε_n/(γ² − 1)^{1/2}, and
  `<beam>.twiss_alpha`, ⟨x p_x⟩ = −α ε_n (α > 0: the beam converges). `twiss_alpha` also works with `sigma_r`.
- **A focus at the plane z = `<beam>.z_focus`**: `sigma_r`, `emit_n` and the peak density `n0` describe the beam at the
  focus, and every particle is moved back to the start along a straight line. Particles of different energy are thus
  treated correctly. The distance counts from the lab position of the particle at the start, z = `time.start` + ξ (with `time.variable = z`: `time.start`).

Both assume a drift in vacuum: a plasma between the start and the focus changes the size there. The log gives σ, α and β
at the start and the place of the vacuum focus.

### Energy balance along the box

`output.energy = 1` writes, at every field output, the energy flux through each slice and the power that every beam and the
laser give to the plasma (K. V. Lotov, Phys. Rev. E 69, 046405 (2004); LCODE has the same diagnostic). In the window all
quantities of the wake depend only on ξ, and Poynting's theorem for fields and plasma becomes

    dΨ/d(−ξ) = −∫ j_b·E dA + ½ ∫ χ ∂⟨a²⟩/∂(−ξ) dA,     Ψ = ½ ∫ (E_z² + B_z² + |∇⊥ψ|²) dA + Σ w m (γ − 1),

with the weights w of the plasma macro-particles (the conserved flux n(1 − v_z) dA) and the response χ of the plasma to the
laser. Two uses:

- **Efficiency:** the header gives the energy per unit length that the driver leaves in the plasma, what the witness takes
  out, and their ratio.
- **Accuracy:** behind the beams Ψ must stay constant, inside them its change must equal the work. The column `work` is the
  integral of the powers; its difference from the change of `flux` is the numerical error. In a blowout it jumps where the bubble closes and
  falls with Δξ and the cell size.

Plasma particles that are removed (trapped, `max_qsa_factor`) take their energy out of Ψ, and electrons born by ionization
bring in the energy of their quiver motion: the balance then does not close. Not with geometry `xyz`.

### Two-stage runs: a stiff driver and a soft witness far behind it

A heavy driver (e.g. the AWAKE proton bunch) evolves slowly and can be pushed with large time
steps; a soft witness far behind it (low-γ electrons or positrons) needs much smaller ones.
Instead of running the whole box with the small step:

1. **Stage 1**, the driver box ending before the witness, with the large step and
   `boundary.write = drive.bnd`. The last rank pushes the plasma through its last slice as well and
   appends, every step, the plasma state leaving the box to the file: exactly the message the
   pipeline passes from one rank to the next (particles with momenta, weights and Adams–Bashforth
   history, and B⊥ as the starting guess of the next solve).
2. **Stage 2**, the witness box, starting at the next slice behind it (`xi.max` = stage-1 `xi.min` −
   `xi.step`, checked), with `boundary.read = drive.bnd`, its own beams and any time step (also adaptive).
   At each of its times t it takes the stage-1 state interpolated linearly in t between the stored
   steps (counts, flags and charge states from the nearer record; without interpolation if the
   particle numbers change, e.g. by ionization). The plasma density profile still refers to the
   head of the stage-1 box (its lab position z = t + ξ_head, user ξ), as in a single run.

The radial grid, `xi.step`, `modes`, the mobile species and `pusher.ab_order` must be those of
stage 1 (checked). Stage 2 sees no beam from stage 1: the driver must end inside the stage-1 box
(stage 2 warns otherwise). The witness cannot act back on the driver's plasma, which is exact in
the quasi-static model (information flows only backwards in ξ). Not available with a laser.

```bash
quarz awake.in xi.min=-600 beams=protons boundary.write=drive.bnd time.dt=200        # stage 1
quarz awake.in xi.min=-640 xi.max=-600.015625 beams=witness boundary.read=drive.bnd \
      time.adaptive=1 output.dir=witness                                            # stage 2
```

### MPI: decomposition along ξ with pipelined time steps

```
            head (user ξ_max) ─────────────────────────► tail (user ξ_min)
            │  rank 0   │  rank 1   │  rank 2   │  rank 3   │
 wall time  │ step n+3  │ step n+2  │ step n+1  │ step n    │
```

Each rank owns a contiguous block of ξ slices (rank 0 at the head of the box)
and keeps the beam particles of its slices. The plasma enters at the head, so
rank r can only sweep its slices for step n after rank r−1 has done step n;
but at that moment rank r−1 can already start step n+1. After a fill phase
of P−1 sweeps all ranks work at the same time, and the speed-up approaches P
for runs with many time steps (it is (N_steps+1)/(N_steps+P) × P).

**What is sent** (once per time step, from rank r to r+1, one message):

- the plasma particles leaving the last local slice: positions, momenta,
  weights, and the Adams–Bashforth history (`ab_order` previous derivatives);
- the B⊥ of the last slice (warm start of the B⊥ solve);
- ρ_b − J_z,b of the last slice (for ∂ξ of the beam sources in the next rank);
- the beam particles that slipped into the next rank's slices during the push
  (beam particles only move backwards in ξ, dξ/dt = 1 − v_z ≥ 0).

**Beam shape in ξ.** For the pipeline, the beam deposit and field gather of a
slice must not need slices of other ranks at other time levels. The beam
particles therefore use the nearest-slice (NGP) shape in ξ
(`beams.xi_shape = ngp`, the default when running with more than one rank).
The transverse (radial) shape is unchanged. A serial run with
`beams.xi_shape = ngp` does exactly the same arithmetic, so serial and MPI
runs can be compared directly (see Validation). The default of serial runs
stays `linear`, which gives somewhat smoother beam sources for coarse Δξ.

**GPUs.** One GPU per rank. A rank uses GPU number (rank within the node) mod
(GPUs per node), unless `--kokkos-device-id`, `KOKKOS_DEVICE_ID` or a per-rank
`CUDA_VISIBLE_DEVICES` says otherwise. Messages go through host buffers, so
any MPI library works (no CUDA-aware MPI needed). The message is small
compared with the sweep work (one plasma slice, ~10⁴ particles).

**Running.**

```bash
mpirun -np 4 ./quarz run.in                       # 4 CPU ranks (set OMP_NUM_THREADS per rank)
mpirun -np 4 -x OMP_NUM_THREADS=8 ./quarz run.in  # hybrid MPI + OpenMP
mpirun -np 8 ./quarz run.in                       # 2 nodes x 4 GPUs (CUDA build)
srun -n 8 --gpus-per-task=1 ./quarz run.in        # SLURM: each rank sees one GPU
```

Each rank needs at least 2 slices; in practice use blocks of ≥ 50 slices, so
that a rank's sweep is long compared with the message latency. The load is
balanced when the plasma work per slice is similar along the box, which is the
usual case (the plasma dominates). Beams concentrated in a few ranks make those
ranks slower; the pipeline then runs at the speed of the slowest rank.

## 4. Building

Requirements: CMake ≥ 3.18, a C++17 compiler (GCC ≥ 9, Clang ≥ 9), and Kokkos ≥ 4.0.
CMake uses the compiler `c++` found in the PATH; on clusters this is often the old system
compiler even with a newer gcc module loaded. Then set it explicitly in a fresh build
directory: `CXX=$(which g++) CC=$(which gcc) cmake -B build ...` (CMake stops with an error for
GCC < 9, whose `std::filesystem` is incompatible with newer runtime libraries). If Kokkos is
not found, CMake downloads Kokkos 4.4.01 and builds it with the options you
pass.

MPI is optional: if CMake finds an MPI library, the MPI version is built
(`-- QUARZ: MPI enabled` in the CMake output); otherwise a serial version is
built with a warning. `-DQUARZ_ENABLE_MPI=OFF` switches MPI off. Any MPI-3
library works (OpenMPI, MPICH, Intel MPI, Cray MPICH). The MPI executable also
runs without `mpirun` as a single rank.

openPMD output is optional too: if CMake finds
[openPMD-api](https://github.com/openPMD/openPMD-api) ≥ 0.15
(`-DopenPMD_ROOT=/path/to/install`), the openPMD writer is built
(`-- QUARZ: openPMD output enabled`). For MPI runs openPMD-api must be built with
MPI (`-DopenPMD_USE_MPI=ON`, and with parallel HDF5 or ADIOS2). `-DQUARZ_ENABLE_OPENPMD=OFF` switches it off.
Parallel HDF5 writes can be slow on an NFS file system (small test, 2 ranks: 3 s on a local disk, about a minute on NFS).

```bash
# CPU (OpenMP)
cmake -B build -DKokkos_ENABLE_OPENMP=ON
cmake --build build -j
cd build && ctest            # unit tests

# NVIDIA GPU: simplest is the script below (no root rights needed, see "GPU build" below)
tools/build_gpu.sh

# NVIDIA GPU by hand, e.g. A100 (use Kokkos >= 5 for CUDA 13; Kokkos 4.x is fine for CUDA 11/12)
cmake -B build-cuda -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON \
      -DCMAKE_CXX_COMPILER=$PWD/build-cuda/_deps/kokkos-src/bin/nvcc_wrapper
#   or with an installed Kokkos:  -DKokkos_ROOT=/path/to/kokkos -DCMAKE_CXX_COMPILER=<kokkos>/bin/nvcc_wrapper

# AMD GPU
cmake -B build-hip -DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_AMD_GFX90A=ON -DCMAKE_CXX_COMPILER=hipcc
```

**GPU build (`tools/build_gpu.sh`).** Kokkos' `nvcc_wrapper` is not a
separate compiler: it is a small script shipped inside the Kokkos sources
(`kokkos/bin/nvcc_wrapper`) that calls NVIDIA's normal `nvcc`. The one thing
you need is a CUDA compiler. The script handles that:

1. **Finding nvcc.** It uses an existing `nvcc` (from the PATH, `$CUDA_HOME`
   or `/usr/local/cuda`, e.g. after `module load cuda`).
2. **Installing nvcc if missing.** It installs NVIDIA's official CUDA 13
   compiler wheels from PyPI (`nvidia-cuda-nvcc`, `-runtime`, `-cccl`,
   `-crt`, ~0.5 GB) into `./gpu-deps`, in user space. These need an NVIDIA
   driver ≥ 580; for older drivers the script prints how to get a CUDA 12
   toolkit (module, conda, or NVIDIA runfile with `--toolkitpath`).
3. **Architecture.** It detects the GPU architecture with `nvidia-smi`
   (override with `QUARZ_ARCH=HOPPER90`, etc.).
4. **Building.** It builds Kokkos (5.2.2 for CUDA 13, 4.4.01 for CUDA 12)
   and QUARZ into `build-gpu/`.
5. **Checking.** It runs `ctest` and a short blowout run on the GPU.

Tested here from a clean copy in compile-only mode
(`QUARZ_COMPILE_ONLY=1 QUARZ_ARCH=AMPERE80`, no GPU in the test machine):
pip toolkit → Kokkos 5.2.2 → QUARZ with sm_80 device code, about 12 minutes on
2 cores. Running on an actual GPU has not been tested.

Run with `./quarz input.in [key=value ...]`. Any input key can be overridden
on the command line, for example `./quarz run.in grid.dr=0.005 time.steps=10`.
Threads are set with `OMP_NUM_THREADS`, and Kokkos options (e.g.
`--kokkos-device-id=1`) are passed through.

**Troubleshooting builds.**

- *Segmentation fault right after the start-up summary* (after the `Beam ...` lines), with a
  backtrace in `std::filesystem::path::~path` and headers from `/usr/include/c++/8`: the code
  was compiled by an old system GCC 8 but runs with the `libstdc++` of a newer GCC (e.g. from a
  loaded module, visible with `ldd quarz | grep stdc++`). GCC 8's `std::filesystem` is not
  binary compatible with GCC >= 9. CMake now refuses GCC < 9; build in a fresh directory with
  `CXX=$(which g++) CC=$(which gcc) cmake -B build ...` and check that CMake reports the
  intended compiler (`The CXX compiler identification is GNU 15...`).
- CMake caches the compiler of a build directory: after loading a different compiler module,
  always configure a new directory instead of re-running CMake in the old one.
- The MPI version is built whenever CMake finds MPI, also when you run without `mpirun`; use
  `-DQUARZ_ENABLE_MPI=OFF` for a purely serial (OpenMP-only) build.

## 5. Input reference

Input files hold `key = value` statements; `#` starts a comment. A statement ends at the end
of the line or at a `;`. The keys can be written flat or in blocks, also mixed in one file:

```
xi.step = 0.01                      # flat
xi { step = 0.01; min = -12 }       # a block puts "xi." in front of its keys; blocks may be nested
bunch driver {                      # named block: keys under "driver.", and "driver" joins the list `beams`
  n0 = 2;  sigma_r = 0.3;  gamma = 2e4
}
species electrons { ppc = 4 }       # joins `plasma.species`
diag light { every = 10 }           # keys under "diag.light.", joins `diag.names`
```

The block form is the common input standard of the VLPL family of codes (VLPL, GEM-PIC-RZ, QUARZ).
The flat form `block.key=value` is also the form of the command-line overrides.

**Units.** A number without a unit is in the normalized units of the code (lengths c/ω_p, times
1/ω_p, densities n0), as before. A number may carry a unit, with or without a blank
(`8 um`, `8um`): lengths `nm um mm cm m`, times `as fs ps ns s`, densities `cm^-3 m^-3`, angles
`rad mrad urad deg`, `%`. It is converted with the reference density, which then has to be given:
`units.n0 = 1e17 cm^-3` (the same as the older `units.n0_cm3 = 1e17`). The reference density is
part of the physics too: with it the Coulomb scattering of the beams is on by default
(`<beam>.scattering`). Pairs take a unit on each number (`grid.regions = 80um:0.5um`). The unit
decides the conversion; whether a key expects a length or a density is not checked yet, and
functions (`plasma.density(x,y,z)`) are in normalized units.

**Strictness.** A key given twice in the file is an error. After the run is set up and before the
first step every key is accounted for: a key that the code does not know at all (misspelt) stops
the run with `unknown input key(s): ...`; a known key that this setup does not read (the shape of
a bunch that comes from a file, a species taken out of `plasma.species`) is reported as
`WARNING: input key '...' was not used`. `input.allow_unknown = 1` turns the error into a warning.

**Common names.** The quantities that all codes of the family have can be written with the common
names; each is rewritten into the QUARZ key of the tables below before the run is set up. Giving
both names of one quantity is an error.

| common name | QUARZ key | remark |
|---|---|---|
| `grid.m_max` | `modes` | highest azimuthal mode |
| `grid.r_max` | `grid.rmax` | |
| `laser.wavelength` | `laser.k0` | with a unit: k0 = 2π/(k_p λ) |
| `laser.tau_fwhm` | `laser.L0` | FWHM of the intensity: L0 = c τ / √(2 ln 2) |
| `laser.waist` | `laser.w0` | |
| `laser.z_focus` | `laser.focus` | |
| `<bunch>.species = electron \| positron \| proton \| antiproton \| muon- \| muon+ \| pion- \| pion+` | `<beam>.charge`, `<beam>.mass`, and `<beam>.lifetime` for muons and pions | short forms `e- e+ p pbar mu- mu+ pi- pi+`; any other particle: `particle.mass` and `particle.charge` (and `lifetime` if it decays), see §1 |
| `<bunch>.particle.mass` (number in m_e, or `m_e m_mu m_pi m_p u MeV/c^2 GeV/c^2 kg`), `<bunch>.particle.charge` (in e, not 0) | `<beam>.mass`, `<beam>.charge` (numbers) | mass and charge of ONE particle, instead of `species` (both together: error) |
| `<bunch>.decay = on \| off`, `<bunch>.decay_products = on \| off`, `<bunch>.lifetime`, `<bunch>.product_lifetime` | the same keys (`1`, `0`, `remove`, `weight` also accepted for `decay`); `<beam>_mu.lifetime` | decay in flight and its charged products, §1; daughter beams `<name>_mu`, `<name>_e`, `<name>_mu_e` |
| `<bunch>.charge` **with a unit** (`fC pC nC`) | `<beam>.n0` | total charge of a `gaussian` or `flattop` bunch (inside its cut); needs the reference density. A plain number stays the charge number of the particles |
| `<bunch>.energy` (`eV … TeV`) | `<beam>.gamma` | kinetic energy: γ = 1 + E/(m c²) |
| `<bunch>.energy_spread` | `<beam>.espread` | |
| `<bunch>.sigma_x`, `sigma_y` | `<beam>.sigma_r` | must be equal: the beams of QUARZ are round |
| `<bunch>.sigma_z` | `<beam>.sigma_xi` | |
| `<bunch>.emittance_x`, `emittance_y` | `<beam>.emit_n` | must be equal |
| `<bunch>.zeta_center` | `<beam>.xi0` | counted from the rear end of the box: xi0 = `xi.min` + zeta_center |
| `<bunch>.macroparticles` | `<beam>.nparticles` | |
| `<bunch>.file_species`, `file_iteration` | `<beam>.openpmd_species`, `openpmd_iteration` | |

```
units { n0 = 1e17 cm^-3 }
bunch driver {
  species = electron;  charge = 150 pC;  energy = 1 GeV
  sigma_x = 8 um;  sigma_y = 8 um;  sigma_z = 17 um
  zeta_center = 135 um
}
```

**Command line.** `quarz input.in [key=value ...] [--check] [--restart <checkpoint dir | latest>]`:
`--check` reads the input, sets the run up, reports as above and stops before the first step;
`--restart` is the same as the key `restart.from`.

**Radial grid**

| key | default | meaning |
|---|---|---|
| `grid.type` | `uniform` | `uniform` \| `regions` (alias `stretched`) \| `file` |
| `grid.rmax` | — | outer radius R (conducting wall) |
| `grid.dr` | — | spacing for `uniform` |
| `grid.regions` | — | `r_end:h` pairs, e.g. `0.05:0.0005 2.5:0.01 8:0.05`. Spacing h is used for r < r_end. Transitions are geometric. A coarse→fine transition starts early enough to reach the fine spacing at the boundary. In boxes longer than about 300 c/ω_p keep the cells inside the plasma at 0.02–0.03 or below and coarsen only outside it: the field noise of clustering plasma macro-particles grows with the cell size. QUARZ prints a note at the first step when a box longer than 300 has plasma in cells above 0.03. |
| `grid.max_ratio` | 1.05 | maximum ratio of neighbouring cells |
| `grid.file` | — | text file with one node radius per line (first 0, last R) |
| `grid.geometry` | `rz` | `rz` \| `planar`: slab geometry (x, ξ), uniform in y (section 1, "Planar geometry") \| `xyz`: 3D, planar grid in x and Fourier modes in y (section 1, "Three dimensions") |
| `grid.x_boundary` | `symmetric` | planar and xyz (there not `periodic`): `symmetric` (x ∈ [0, X], symmetry plane x = 0) \| `wall` (x ∈ [−X, X], conducting walls) \| `periodic` (period 2X). `grid.rmax` is X; `wall` / `periodic` mirror the grid generated for [0, X]; a `grid.file` may give the whole box (first node < 0) |
| `grid.Ly` | — | xyz: period in y (y ∈ [−L_y/2, L_y/2)) |
| `grid.ny` | — | xyz: number of uniform planes in y (≥ 4) |
| `grid.ky_modes` | (n_y − 1)/3 | xyz: highest harmonic K of 2π/L_y; 3K + 1 ≤ n_y |

The generated grid is written to `out/grid.txt` (j, r_j, h_j, V_j).

**Box, time, pusher, solver**

| key | default | meaning |
|---|---|---|
| `grid.m_max` (alias `modes`) | 0 | highest azimuthal mode M: modes m = 0 … M (0 = axisymmetric; at most 16) |
| `solver.tolerance` | 1e-6 | xyz: relative residual of the conjugate gradients for B_x, B_y (the laser uses 0.01 of it) |
| `solver.max_iter` | 50 | xyz: largest number of these iterations per solve; solves that stop above the tolerance are counted in the log |
| `solver.picard` | 3 (M ≥ 1) | Picard iterations for the χ_m mode coupling of B⊥ |
| `xi.convention` | — (required) | must be `z-t`: states that the deck uses ξ = z − t (v2.0.0 and later). Decks without it are refused, so that a v1 deck (ξ = t − z) cannot run unnoticed; `tools/convert_deck.py` converts a v1 deck and adds the key |
| `xi.min`, `xi.max`, `xi.step` | —, 0, — | box (ξ = z − t; the head of the box is at `xi.max`) and slice spacing Δξ. The slices are xi.max, xi.max − Δξ, … |
| `time.dt`, `time.steps`, `time.start` | 0, 0, 0 | beam time step and number of steps (0 = one quasi-static solve). With `time.adaptive`, `time.dt` (if given) is the largest step |
| `time.variable` | `t` | slow variable of the run (section 1, "Steps in time or along z"). `t`: a step is a snapshot at the time t, the beams advance by Δt = `time.dt`, the plasma of the box has the density at the lab position of the box head. `z`: a step is the plane z = s, the beams advance by Δs = `time.dt` along z (each particle by its time Δs/v_z), the plasma is the layer at z = s; `time.start` is the first plane, the logs hold s in the time column. For slow witnesses (muons, pions, ions) in a tapered plasma. Not with a laser |
| `time.vz_min` | 10⁻³ | particles with v_z below this cannot be followed by the window: with `time.variable = z` they are removed; decay products born below it are removed at birth with steps in time and along z alike, and counted in `decays.txt` (§1) |
| `time.t_end` | — | end the run at this time instead of after `time.steps` steps (then only an upper bound); the last step is shortened to land on it exactly, without a tiny final step |
| `time.adaptive` | 0 | adaptive beam time step from the betatron period, see below |
| `time.nt_per_betatron` | 20 | steps per betatron period, 2π/(ω_β Δt) |
| `time.dt_max`, `time.dt_min` | `time.dt` or ∞, 0 | bounds of the adaptive step |
| `time.adaptive_gamma_min` | 2 | particles with smaller γ count as this γ (slow particles do not stall the run) |
| `time.adaptive_density` | from the profiles | density n for ω_β (overrides the profiles) |
| `time.adaptive_lag` | P + 1 (1 serial) | steps by which rank 0 knows γ late (≥ number of ranks P) |
| `<beam>.adaptive_dt` | 1 | include this beam in the adaptive step (rigid beams never count) |
| `pusher.ab_order` | 3 | Adams–Bashforth order 1–5 for plasma rings. 2–3 is most robust at bubble closure; 5 can blow up there. |
| `pusher.delta_min` | 10⁻³ | rings with γ − p_z below this are removed (trapped) |
| `pusher.max_qsa_factor` | 35 | rings with γ/(γ − p_z) above this are removed (trapped; the quasi-static weight diverges), or become beam particles with `<species>.trap` |
| `plasma.smooth_length` | 0 | a > 0: radial smoothing of all plasma sources, f ← (1 − a²∇⊥²)⁻¹ f, which regularizes the singular density/E_z spike at the closure of a bubble (§1, plasma push). 0.005 is a good value; the axis cell and Δξ should be ≤ a. |
| `pusher.max_cells_per_step` | 0 | adaptive sub-slicing: split a ξ step into sub-slices if a plasma particle would cross more radial cells than this (0 = off; 1 is a good value). The step line of the log reports the extra sub-slices (rank 0). |
| `pusher.substep_max` | 64 | largest number of sub-slices per step |
| `solver.tridiag` | `auto` | `auto` (Thomas on host, partition on device) \| `thomas` \| `pcr` \| `partition` |
| `beams.xi_shape` | `linear` (1 rank), `ngp` (MPI) | longitudinal shape of beam particles for deposit and field gather: `linear` (between two slices) or `ngp` (nearest slice). MPI runs need `ngp`; a serial run with `ngp` gives the same results as an MPI run. |
| `pusher.beam` | `vay` | beam momentum pusher: `vay` \| `hc` \| `imp` \| `imp_rr` \| `boris`. Can be overridden per beam with `<beam>.pusher`. |
| `pusher.rr_n0_cm3` | 0 | plasma density in cm⁻³. With `imp_rr`, a value > 0 switches on radiation reaction. |
| `pusher.rr_scale` | 1 | multiplies the radiation-reaction strength (testing only) |
| `pusher.rr_model` | `classical` | `classical` (deterministic Landau–Lifshitz drag, needs `imp_rr`) \| `stochastic` (quantum recoil of discrete photons, zero-inflated Gamma, any pusher) \| `gaussian` (Fokker–Planck recoil, for comparison), see §1. Can be overridden per beam with `<beam>.rr_model`. |
| `pusher.rr_seed` | 1 | seed of the stochastic recoil |
| `<beam>.scattering` | 1 if `units.n0_cm3` is given | multiple Coulomb scattering on the plasma ions and electrons (needs `units.n0_cm3`), see §1. The default Z = 1 is hydrogen: set `scattering.Z`, `ion_charge` for other gases |
| `scattering.Z`, `scattering.ion_charge`, `scattering.A` | 1, Z, 1 (2Z for Z > 1) | nuclear charge, ion charge state, mass number of the background ions |
| `scattering.coulomb_log_ions`, `scattering.coulomb_log_electrons` | computed | fixed Coulomb logarithms instead of the per-particle formulas |
| `<beam>.spin` | — | three numbers: initial spin direction (normalised); switches on the Thomas–BMT spin precession, see §1 |
| `<beam>.anomalous_moment` | by mass (e±, μ, p) | a = (g − 2)/2; required for other masses |
| `scattering.factor`, `scattering.seed` | 1, 1 | multiplies the scattering rate (testing only); random seed |

**Function parser (HiPACE++ style).** Profiles can be given as formulas.
- **Compilation.** Each expression is compiled once into a small stack
  program, which runs on the CPU and inside GPU kernels.
- **Constant folding.** Parts without variables are evaluated at compile
  time.
- **Syntax and names.** Quotes around expressions are optional. The variable
  names are taken from the key, e.g. `plasma.density(x,y,z)`.

```
my_constants.L    = 200            # user constants; may use each other, in any order
my_constants.kp   = 2*pi/L
plasma.density(x,y,z)   = "if(z < L, sin(0.5*pi*max(z,0)/L)^2, 1) * (1 + 0.2*(x^2+y^2)/4)"
driver.profile           = parsed
driver.density(x,y,xi)   = "6*exp(-(x^2+y^2)/(2*0.25^2)) * (xi > -4)*(xi < -1)"
witness.uz_mean(x,y,xi)  = "2000 + 40*(xi + 6.3)"      # energy chirp (gamma grows towards the head)
witness.uz_std(x,y,xi)   = "2 + 10*abs(xi + 6.3)"       # slice energy spread varying along the bunch
witness.ux_std(x,y,xi)   = "0.05*(1 + (x^2+y^2)/0.05^2)" # transverse temperature growing with radius
electrons.uth(x,y,z)     = "0.001*(1 + z/1000)"         # plasma temperature
```

| feature | details |
|---|---|
| operators | `+ - * /`, `^` or `**` (right-assoc.), unary `- + !`, `< > <= >= == !=`, `&&`, `\|\|` (true = 1, false = 0) |
| functions | `sqrt exp log log10 sin cos tan asin acos atan sinh cosh tanh abs floor ceil erf heaviside(=step)`, `pow atan2 min max mod`, `if(cond, a, b)` |
| constants | `pi`, `e`, and every `my_constants.<name>` |

Errors name the position, e.g. `parser: unknown symbol 'q' … at position 2 in "q*2"`.

**Plasma**

| key | default | meaning |
|---|---|---|
| `plasma.density(x,y,z)` | — | parsed density / n₀. It replaces `plasma.radial`, `rmax`, `channel_*` and the tables. z is the lab position of the box head (the plasma entering the box). With M = 0 its azimuthal average is used; with M ≥ 1 its value at each particle, so its modes m ≤ M are kept. |
| `<species>.density(x,y,z)` | — | the same, for one species only (e.g. a different ion profile) |
| `plasma.species` | `electrons` | list of species names |
| `plasma.radial` | `uniform` | `uniform` \| `channel` (n = 1 + depth·(r/r_c)²) \| `table` |
| `plasma.channel_depth`, `plasma.channel_radius` | | for `channel` |
| `plasma.radial_table` | | `r:n` pairs, piecewise linear |
| `plasma.rmax` | ∞ | plasma column radius |
| `plasma.z_table` | | `z:n` pairs; longitudinal profile at the lab position of the box front (with `time.variable = z`: at the plane z = s) |
| `plasma.neutralize` | yes if no positive species | add an immobile neutralising background |
| `plasma.seed` | 1 | RNG seed (thermal plasma) |
| `<species>.charge` | −1 | charge in units of e |
| `<species>.mass` | 1 | mass in units of m_e |
| `<species>.mobile` | 1 | 0 = static background |
| `<species>.ppc` | 4 | rings per radial cell. Fine cells automatically get more rings per unit volume. 0 = initially empty (mobile species, e.g. to receive ionization electrons). |
| `<species>.ppc_y` | 1 | xyz: particles per plane spacing Δy (`ppc` counts those per x cell) |
| `<species>.ntheta` | 1 (M = 0), 4M + 4 (M ≥ 1) | particles per ring, at equidistant azimuths (≥ 2M + 2) |
| `<species>.uth` or `<species>.uth(x,y,z)` | 0 | isotropic thermal momentum spread (m_s c): a number or a function of position (z = lab position). With M = 0, the rms over the ring is used. |
| `<species>.u_drift` | 0 0 0 | momentum (m_s c) added at loading (tests, e.g. mono-energetic electrons); the stream density is `density`, the lab density density·γ/Δ |
| `<species>.tail_dump` | 0 | 1 = write the particles at the end of the box to `tail_<species>_<step>.txt` (x y p_x p_y Δ w; last rank) |
| `<species>.trajectories` | 0 | n > 0: write every n-th macro-particle at every slice (`traj_<species>_*.txt`) at the field outputs; not with geometry `xyz` |
| `<species>.density` | 1 | density multiplier relative to the profile (e.g. 1/Z for ions) |

**Laser** (envelope model; switched on by `laser.a0`)

| key | default | meaning |
|---|---|---|
| `laser.a0` | — | peak normalised vector potential at focus |
| `laser.k0` | — | ω₀/ω_p; or `laser.lambda0_um` (wavelength in µm) together with `units.n0_cm3` |
| `laser.w0` | — | spot size at focus: â ∝ exp(−r²/w0²) |
| `laser.wy` | — | xyz (required): spot size in y, â ∝ exp(−y²/w_y²) at the focus; 0: uniform in y. `laser.w0` is the spot size in x |
| `laser.y0`, `laser.y_order` | 0, 2 | xyz: centre in y; order n of a super-Gaussian exp(−\|y/w_y\|ⁿ) (n ≠ 2 only with the focus at the start) |
| `laser.y_profile(y)` | — | xyz: optional real factor of the profile in y, e.g. a small ripple |
| `laser.L0` | — | length: â ∝ exp(−(ξ − ξ0)²/L0²) (intensity FWHM = 1.177 L0) |
| `laser.xi0` | — | centre of the pulse in ξ (keep ≳ 3 L0 behind the head of the box, `xi.max`) |
| `laser.focus` | 0 | distance from the initial position to the focal plane (> 0: the pulse is still converging) |
| `laser.polarization` | `linear` | `linear` (⟨a²⟩ = \|â\|²/2) or `circular` (⟨a²⟩ = \|â\|²) |
| `laser.pol_angle` | 0 | xyz with linear polarization: angle of the polarization to x (rad); it sets the direction of the ionization field and of the residual momentum of the new electrons. A LASY file brings its own |
| `laser.l` | 0 | azimuthal index ℓ of a Laguerre–Gaussian vortex LG₀ℓ: â = a0 N_ℓ (√2 r/w0)^ℓ (1 + is)^{−(ℓ+1)} exp(−r²/(w0²(1 + is))) e^{iℓθ} × the ξ profile, s = −focus/Z_R; N_ℓ = (e/ℓ)^{ℓ/2}, so `laser.a0` is the peak of \|â\| (on the ring r = w0 (ℓ/2)^{1/2}). 0 = Gaussian |
| `laser.p` | 0 | radial index of the LG mode; only 0 is implemented |
| `laser.m_max` | 0 | azimuthal modes of the envelope, m = −L … L (L ≤ `grid.m_max`); 0 = axisymmetric envelope (section 1, "Azimuthal modes of the laser") |
| `laser.x0`, `laser.y0` | 0 | transverse centre of the Gaussian / LG pulse or of the comb (needs `laser.m_max` ≥ 1) |
| `laser.angle_x`, `laser.angle_y` | 0 | propagation angles (rad) to the z axis: â × exp(ik₀(θ_x X + θ_y Y)) (comb: every line with its wavenumber k₀ + κ_q), the centroid moves by θ_x t, θ_y t (paraxial; needs `laser.m_max` ≥ 1) |
| `laser.picard` | 2 | Jacobi sweeps per slice for the coupling of the laser modes by χ_k, k ≠ 0 |
| `laser.xi_scheme` | `bdf2` | ξ discretization of the envelope march: `bdf2` (second order, weakly dissipative, as in QuickPIC; default since 2026-11-10), `trapezoid` (neutral, second order; the earlier default), `euler` (first order) |
| `laser.second_derivative` | off | keep the second derivative of the envelope along s = z (forward wave to the next order; section 1, "Laser driver"); not with `laser.m_max`, xyz, periodic boxes or the trapezoid |
| `laser.file` | — | LASY file (instead of `laser.a0`, `w0`, `L0`, `focus`, `polarization`); needs HDF5 ≥ 1.12 and `units.n0_cm3` |
| `laser.file_z` | 0 | distance from the pulse centre at t = 0 to the file's plane (1/k_p; > 0: the pulse still travels to it) |
| `laser.file_t_center_fs` | centroid | file time (fs) placed at `laser.xi0` |
| `laser.file_a0` | — | rescale the peak \|â\| at the file plane |
| `laser.ionization_losses` | 1 | laser-driven field ionization takes the ionization energy, the birth quiver energy ⟨a²⟩/2 and the drift energy from the laser (section 1, "Ionization losses of the laser"); 0 = none (results before 2026-11-25) |
| `laser.ionization_potential_loss` | 1 | 0: as above but without the ionization energy (the convention of FBPIC / WarpX, for comparisons) |
| `laser.file_iteration` | last | iteration in the file |
| `laser.comb_a` | — | comb of lines (instead of `laser.a0`, `L0`, `focus`, `file`): amplitude a_q of each line on the axis (list) |
| `laser.comb_dw` | — | frequency offsets ω_q − ω₀ in units of ω_p (list; or `laser.comb_lambda_um`) |
| `laser.comb_lambda_um` | — | wavelengths of the lines in µm (list; needs `units.n0_cm3`) |
| `laser.comb_p` | 0 … | radial index p of the LG_p mode of each line (list); planar geometry: n of HG_n(x) |
| `laser.comb_phase` | 0 … | phase φ_q of each line (rad, list) |
| `laser.comb_chi0` | 1 | χ on the axis for the line wavenumbers (K = χ₀ + 4(2p + 1)/w²) |
| `laser.fwhm` | — | comb: intensity FWHM of the envelope (1/k_p) |
| `laser.sg` | 2 | comb: order of the super-Gaussian field envelope exp(−\|(ξ − ξ₀)/L\|^sg) |
| `units.n0_cm3` | — | plasma density (needed with `laser.lambda0_um`; also gives SI units in openPMD output) |

**Adaptive time step** (`time.adaptive = 1`). Before step n, rank 0 sets
Δt_n = (2π/N) / ω_β with N = `time.nt_per_betatron`, ω_β² = n_max/(2γ_eff),
γ_eff = min over the particles of all non-rigid beams of max(γ, `adaptive_gamma_min`)·m/|q|
(ω_β² = (|q|/m) n/(2γ)), and n_max the largest plasma density at the box head during the step
(the quasi-static model takes the position z as the slow coordinate, so the plasma density of the whole box is the one at its head; electron species, or the
charge density of the positive species in a pure ion channel), clamped to [`dt_min`, `dt_max`].
With MPI, γ_eff is known globally only with a delay: every rank sends its minimum after the push
of step m to rank 0 (small messages against the pipeline), which uses step m = n − lag with
lag ≥ P (default P + 1, so that rank 0 does not wait for the tail). A decreasing γ_eff is
extrapolated linearly to t_{n+1}; an increasing one is not (the lagged value is then the
conservative one). During the first lag steps no rate is known yet. The step is sent down the
pipeline with the step-n message, so all ranks use the same Δt_n and the result does not
depend on timing: a serial run with the same `time.adaptive_lag` is bit-identical to an MPI run.
The beam leapfrog takes variable steps (kick (Δt_{n−1} + Δt_n)/2, drift Δt_n); with a constant
step it is the usual scheme, bit for bit. Output: `timestep.txt` (step, t, Δt, γ_eff, n_max) and
`gamma_records.txt` (true global γ_eff after every push, for checking). Checkpoints carry the
state (`adapt_rank_*.txt`). Not available with a laser (fixed step of the envelope solver).

The time step `time.dt` is shared with the beams. The laser accuracy is
controlled by Δt relative to the Rayleigh length k₀w0²/2 and to the
dephasing/depletion length. In the tests below, Δt ≤ Z_R/8 was sufficient.

**Ionization** (per ionizable plasma species; needs `units.n0_cm3`)

| key | default | meaning |
|---|---|---|
| `<species>.element` | — | H, He, Li, C, N, O, Ne, Ar (all levels), Kr (8), Rb (3), Xe (3), Cs (2): ionization energies and mass |
| `<species>.ionization_energies_eV` | from the element | list of ionization energies (overrides the table) |
| `<species>.z0`, `<species>.z_max` | 0, all levels | initial and highest charge state |
| `<species>.mass` | from the element | in electron masses |
| `<species>.mobile` | 1 | 0: ions stay at their positions (still macro-particles: their charge changes) |
| `<species>.ionization.product` | `electrons` | species that receives the new electrons (mobile, negative; `ppc = 0` for an initially empty one) |
| `<species>.trap` | 0 (1 if it receives delta electrons) | 1 = particles of this (mobile, non-ionizable) species that reach the quasi-static limit become beam particles (§1) |
| `<species>.trap_beam` | `<species>_trapped` | name of that beam (created automatically; set its options under this name) |
| `<species>.trap_nphi` | 1 | M = 0 (xyz: only 1): beam particles per converted ring (equidistant azimuths, random offset) |
| `<species>.ionization.field` | 1 | ADK by the plasma, beam and laser fields |
| `<species>.ionization.impact` | 1 if a cross-section is known | beam impact ionization 0 → 1 |
| `<species>.impact.M2`, `<species>.impact.C` | He, Ne, Ar, Kr, Xe, Rb: built in (§1) | Bethe parameters |
| `<species>.impact.sigma_cm2` | — | constant impact cross-section instead |
| `<species>.impact.secondary_energy` | 0 | 1 = delta electrons: impact-born electrons get energy and direction (§1) |
| `<species>.impact.J_eV` | He, Ne, Ar, Kr, Xe: built in (§1) | width J of the delta-electron spectrum 1/(J² + W²) |
| `<species>.impact.secondary_angle` | `kinematic` | `kinematic` (binary collision) or `isotropic` |
| `<species>.impact.inner_shells` | 1 | free-electron tail of the inner subshells (built in: Kr n = 1, 2; Xe n = 1–3) |
| `<species>.impact.inner_shells_eV`, `.inner_shells_n` | — | own subshells: binding energies (eV) and electron numbers (lists) |
| `<species>.ionization.born_dump` | 0 | 1 = write the electrons born in every sweep to `born_<species>_<step>.txt` (last column: 0 field, 1 beam impact, 2 electron impact) |
| `<species>.ionization.electron_impact` | 0 | 1 = ionization of all levels by the plasma electrons (§1) |
| `<species>.eimpact.table_<z>` | Lotz (§1) | file `E_eV sigma_cm2` for the transition z → z+1 |
| `<species>.eimpact.q` | from the configuration | custom gases: electrons in the outermost subshell, one number per level |
| `<electrons>.electron_impact_projectile` | 1 | 0 = this electron species does not ionize |
| `<species>.excitation` | 1 where data exist (Xe) | excitation loss of the projectiles on the neutral atoms |
| `<species>.excitation.table`, `.excitation.energy_eV` | — | own total excitation cross-section (`E_eV sigma_cm2`) and its energy loss |
| `ionization.electron_loss` | `discrete` | `discrete` collisions (straggling) or `continuous` slowing down of the projectile electrons |
| `<species>.ionization.quiet` | 0 | 1 = quiet ionization: accumulator emission with interleaved phases, low-discrepancy draws of the new electrons (see Ionization) |
| `<species>.ionization.nsplit` | 1 | > 1: split the first ionization into quanta of w₀/nsplit. Use it when the ionized fraction is small; choose nsplit ≳ 1/P_total. The particle count grows up to nsplit-fold where the gas is fully ionized. |

The `<species>.density` of an ionizable species is the atom density. Neutral gas does not
count as a positive species, so a pre-ionized background electron species still gets its
neutralizing background. A partly pre-ionized gas (`z0 > 0`) needs its electrons as a
separate species.

**Beams** (`beams = name1 name2 …`)

| key | default | meaning |
|---|---|---|
| `<beam>.species` | `electron` | named particle: `electron positron proton antiproton muon- muon+ pion- pion+` (short `e- e+ p pbar mu- mu+ pi- pi+`): charge, mass and, for muons and pions, the lifetime |
| `<beam>.particle.mass`, `<beam>.particle.charge` | —, 1 | instead of `species` (both together: error): mass of one particle, a number in m_e or with a unit (`m_e m_mu m_pi m_p u MeV/c^2 GeV/c^2 kg`), and charge of one particle in e, any value except 0 (C⁶⁺: `12 u`, 6). Key names of the VLPL family. The older `<beam>.mass`, `<beam>.charge` (numbers in m_e and e) still work; `<beam>.charge` with a unit (`100 pC`) is the total charge of the beam |
| `<beam>.lifetime` | — (muons, pions: PDG) | proper lifetime τ of the particles: a time with its unit (`2.2e-6 s`, needs `units.n0`) or a number in 1/ω_p. Set by `<beam>.species` for `muon±` (2.1969811·10⁻⁶ s) and `pion±` (2.6033·10⁻⁸ s) |
| `<beam>.decay` | `on` if a lifetime is known (accepted on 2026-12-06, see §1) | decay in flight with the survival probability exp(−Δt/(γτ)) per step: `on` (also `1`, `remove`) = macro-particles removed at random (pions and muons: converted into their daughters, see `decay_products`); `weight` = the weights fall (no random numbers, no daughters); `off` (`0`). Rigid beams do not decay |
| `<beam>.decay_products` | `on` for pions and muons with `decay = on` (accepted on 2026-12-06 for the VLPL family), else `off` | π± → μ± ν (two-body, p* = 29.792 MeV/c, isotropic) and μ∓ → e∓ ν ν̄ (Michel spectrum, isotropic), boosted with the parent: the decayed macro-particle becomes one daughter macro-particle of the same weight in the beam `<beam>.decay_beam`; no new macro-particles. `off`: the parent is only removed. Products born with v_z ≤ `time.vz_min` are removed and counted in `decays.txt`. Pions and muons only; error with `decay = weight` |
| `<beam>.decay_beam` | `<beam>_mu` (pions), `<beam>_e` (muons; `<beam>_mu_e` at the end of a chain) | name of the daughter beam (created automatically, initially empty; not listed in `beams`). Its keys (`<name>.decay`, `.lifetime`, `.scattering`, `.pusher`, `.spin`, …) apply as for any beam; it inherits `passive` and a switched-off `scattering` from the parent |
| `<beam>.product_lifetime` | muon lifetime | pion beams: lifetime of the muons of the daughter beam (short for `<beam>_mu.lifetime`; for tests) |
| `<beam>.decay_seed` | 1 | seed of the random removal and of the decay kinematics |
| `<beam>.profile` | `gaussian` | `gaussian` \| `flattop` \| `file` \| `openpmd` \| `parsed` |
| `<beam>.n0` | — | peak density / n₀ (of the uncut bunch) |
| `<beam>.sigma_r` | — | rms size per transverse coordinate (σ_x = σ_y) |
| `<beam>.sigma_xi` / `<beam>.length` | — | gaussian rms length / flat-top length |
| `<beam>.xi0` | — | centre position |
| `<beam>.xi_cut_head` | — | drop the particles ahead of it, ξ > value (seeded SMI) |
| `<beam>.gamma` | — | mean γ |
| `<beam>.espread` | 0 | rms relative energy spread |
| `<beam>.emit_n` | 0 | normalised rms emittance per plane (c/ω_p) |
| `<beam>.twiss_beta`, `<beam>.twiss_alpha` | —, 0 | Twiss parameters at the start: β (c/ω_p) instead of `sigma_r`, α > 0 converging (section 3, "Beams from Twiss parameters") |
| `<beam>.z_focus` | — | plane of the focus: `sigma_r`, `emit_n` and `n0` are those at z = z_focus, the particles start on straight lines towards it (instead of `twiss_alpha`) |
| `<beam>.cut` | 3 | truncation in σ (radial and longitudinal) |
| `<beam>.nparticles` | 100000 | macro-particles |
| `<beam>.seed` | 12345 | RNG seed |
| `<beam>.rigid` | 0 | 1 = frozen beam |
| `<beam>.passive` | 0 | 1 = test particles: pushed, but no charge or current deposited |
| `<beam>.substeps_per_betatron` | 0 | N ≥ 4: every particle divides the global step so that it makes N steps in its own betatron period (section 3, "Sub-steps for slow beam particles"); 20 is a good value; 0 = off |
| `<beam>.substeps_max` | 10000 | largest number of sub-steps in one global step |
| `<beam>.lost_particles` | 0 | 1 = list the particles that leave the beam in `lost_<beam>.txt` |
| `<beam>.optimal_loading` | 0 | 1 = the charge of every slice of this beam is chosen in the first step such that E_z stays constant behind its head (section 3, "Optimal beam loading") |
| `<beam>.optimal_loading_target(xi,xi0,Ez0)` | `Ez0` | wanted E_z at ξ; ξ0 = head of the beam, Ez0 = field found there |
| `<beam>.analytic` | 0 | 1 = noise-free rigid beam deposited analytically on the grid (gaussian/flattop, offsets and slopes allowed) |
| `<beam>.x0`, `<beam>.y0` | 0 | transverse centroid offset (M ≥ 1) |
| `<beam>.x_slope`, `<beam>.y_slope` | 0 | centroid tilt: x_c(ξ) = x0 + x_slope (ξ − ξ0) (M ≥ 1) |
| `<beam>.xp0`, `<beam>.yp0` | 0 | centroid angle, p_x = p_z·xp0 (M ≥ 1) |
| `<beam>.nsym` | 1 | quiet start: replicate every particle at nsym azimuths (nparticles must be a multiple) |
| `<beam>.mirror_y` | 0 | quiet start: also add the mirror image y → −y (keeps an x-only offset/tilt exactly y-symmetric) |
| `<beam>.file` | | for `profile = file`: a text file with columns x y p_x p_y p_z ξ w, or a native particle dump `beam_<name>_NNNNNN.bin` of a QUARZ run (binary, about 8× faster to read; spins are kept if the beam has `<beam>.spin`). Units in both: x, y, ξ in c/ω_p (ξ = z − t), p in m_s c of the beam's species, w in n₀(c/ω_p)³, i.e. exactly the columns of the native dumps (openPMD particles differ: momentum in m_e c per physical particle, weighting in physical particles). v1.0 files (ξ = t − z; dumps without the `QUARZDMP` header are refused): `tools/convert_deck.py --beam-file` |
| `<beam>.file_format` | `auto` | `text`, `native` (dump), or `auto`: native if the name ends in `.bin` |
| `<beam>.read_block` | 262144 | particles per read for native dumps and openPMD files. All beam files are read in blocks (text line by line): each rank keeps only its own particles, so no rank holds the whole file (results do not depend on the block size) |
| `<beam>.file` (`profile = openpmd`) | | a file of an openPMD series, e.g. `out/openpmd/data_000200.h5` (its iteration is taken from the name), or a pattern with `%T`. QUARZ output or another code's particles in the co-moving frame (needs openPMD-api in the build; ADIOS2 `.bp` untested). Files of QUARZ v1.0.0 (lab frame) are converted to ξ = z − t with the iteration time, with a note in the log |
| `<beam>.openpmd_iteration` | from the name, else the last | iteration to read |
| `<beam>.openpmd_species` | the beam's name | particle species in the file |
| `<beam>.openpmd_xi_shift` | 0 | ξ = z + `positionOffset`_z + shift (c/ω_p): for codes whose co-moving ξ = 0 lies elsewhere; QUARZ files need none |
| `<beam>.openpmd_units` | `auto` | `auto`: QUARZ files say themselves (`quarz_units`), others are SI (the openPMD rule: value × `unitSI` is SI); `si`; `normalised` (lengths c/ω_p, momenta m_e c per physical particle, weighting in n₀(c/ω_p)³, as QUARZ writes them without `units.n0_cm3`) |
| `<beam>.openpmd_n0_cm3` | the deck's | density a normalised file refers to, if not the deck's (lengths and weights are rescaled) |
| `<beam>.openpmd_scale_stride` | 0 | 1: multiply the weights by the `particle_stride` recorded in a QUARZ file (`quarz_particle_stride`); otherwise a stride > 1 gives a warning (the charge is 1/stride of the original beam) |

openPMD import: SI files need `units.n0_cm3`. Momenta stored per macro-particle (`macroWeighted = 1`) are divided
by weighting^`weightingPower`; `positionOffset` is added. The beam takes the `charge` and `mass` of the species
in the file (constant records or uniform per-particle ones) unless the deck sets `<beam>.charge` / `<beam>.mass`;
a deck value that differs from the file's is used with a warning. With a different mass the velocities are kept:
p/(m c) = γβ is computed with the file's mass, so the physical momenta scale with the mass. A `spin` record is read for a beam with `<beam>.spin`. Every rank reads the
species block by block and keeps its slices. As with native dumps, the momenta of a QUARZ file are half a step behind.

**Parsed beams** (`<beam>.profile = parsed`)

| key | default | meaning |
|---|---|---|
| `<beam>.density(x,y,xi)` | — | beam density / n₀; the third variable is the co-moving ξ = z − t |
| `<beam>.xi_range` | — | ξ interval that is sampled (`lo hi`, lo < hi) |
| `<beam>.r_max` | — | radius that is sampled |
| `<beam>.sigma_x`, `<beam>.sigma_y` | — | xyz: widths in x (the same quantity as `sigma_r`) and in y (default σ_x) |
| `<beam>.y_profile` | `gaussian` | xyz: `gaussian` \| `uniform` (no dependence on y) \| `flattop`: length `length_y` between the half-height points, error-function edges of width `edge_y` |
| `<beam>.emittance_x`, `<beam>.emittance_y` | — | xyz: normalized emittances in x (= `emit_n`) and y (default that of x); they may differ. The momentum spread is emittance / rms width; with `y_profile = uniform` there is none in y |
| `<beam>.ppc` | `1 1` | sub-rings per radial grid cell, sub-slices per ξ cell |
| `<beam>.ntheta` | 1 (M = 0), 4M + 4 (M ≥ 1) | particles per ring (≥ 2M + 2) |
| `<beam>.rods` | 0 | > 0 (even): *rods*: that many momentum samples per radial position (antithetic pairs ±g, scaled to exact second moments per shell), each kept at every ξ. The transverse mixing of the rods then stays smooth along ξ: no macro-particle noise along the beam, also after the bunch has evolved (the default loader, with independent momenta per particle, is quiet at t = 0 but 10⁴–10⁵ times above the real shot noise after 1 m of drift; section 25). |
| `<beam>.dr` | grid cells | radial shell width of the loader (default: the cells of the radial grid) |
| `<beam>.shot_noise` | 0 | amplitude factor of the shot noise of the real particles (1 = physical, needs `units.n0_cm3`): the weight of every macro-particle (N = w n₀ (c/ω_p)³ real particles) is redrawn from Poisson(N) (Gaussian above N = 100). Each phase-space cell then has the count noise of the real beam: the right noise power at every k up to 1/dξ and for every radial kernel (section 25). For the self-modulation instability without a seed. |
| `<beam>.ux_mean(x,y,xi)`, `uy_mean`, `uz_mean` | 0, 0, √(γ²−1) | mean momenta p/mc (a plain number is accepted too); `uz_mean` or `gamma` is required |
| `<beam>.ux_std(x,y,xi)`, `uy_std`, `uz_std` | 0 | Gaussian spread of p_x, p_y, p_z. Each may depend on position, e.g. `ux_std(x,y,xi) = "emit/sr * (1 + 0.5*xi)"`; a plain number is accepted. Negative values count as 0. |
| `<beam>.u_std` | `0 0 0` | shorthand: three constant spreads (overridden component-wise by `ux_std`, etc.) |
| `<beam>.analytic = 1` | | rigid and noise-free: the parsed density is deposited directly on the grid (32-point azimuthal quadrature for the m = 0, 1 parts); needs `gamma` |

The particles are placed deterministically (quiet start), so no sampling
noise is created:
- **radial:** on the radial cells of the simulation grid, which means a fine
  grid near the axis also gives fine sampling there;
- **ξ:** on sub-slices of the ξ grid;
- **azimuth:** at equidistant angles.

The weight of each particle is density × volume, and particles with zero
density are skipped.

**Output**

| key | default | meaning |
|---|---|---|
| `output.dir` | `out` | output directory |
| `output.every` | 1 | write fields every n steps (0 = never) |
| `output.field_files` | 1 | 0: do not write the 2D field files `fields_*.bin` at these steps, only the on-axis data `axis_*.txt` (long runs, fine Δξ) |
| `output.beam_every` | 0 | write beam particles every n steps |
| `output.fields` | `all` | field components of the main output: `all`, `none`, or a list of `psi ez er eth br bth bz ne ni rhob nz_<species> a` (`a` = laser envelope; with M ≥ 1 a name includes its mode parts `_c`, `_s`, `_c2`, `_s2`, …) |
| `output.beams` | `all` | beams whose particles are written: `all`, `none` or a list of names |
| `output.rmax` | R | write the fields only for r ≤ rmax (up to the first node ≥ rmax); also limits the uniform openPMD grid |
| `output.xi_stride` | 1 | write every n-th slice, counted from the head (ξ = ξ_max, ξ_max − nΔξ, …) |
| `output.particle_stride` | 1 | write every n-th beam particle (per rank) |
| `output.axis` | 1 | write `axis_*.txt` with the field output |
| `output.energy` | 0 | 1 = energy balance along the box (`energy_*.txt`) with the field output (section 3) |
| `output.extrema` | 0 | 1 = `extrema.txt`: smallest and largest E_z and ψ on the axis at every step |
| `output.beam_slices` | 0 | number of ξ-bins for per-slice beam diagnostics (centroid, size, γ, ε) written at field outputs |
| `output.beam_slices_range` | box | `lo hi` (lo < hi): ξ-range of these bins (default: the whole box); the bins are fixed, so files at different steps line up |
| `output.format` | `native` | `native` (QUARZ binary/text files), `openpmd`, or `both`. With `openpmd`, the native field files and particle dumps are not written; `axis_*`, `beams.txt` and `slices_*` always are. |
| `output.openpmd_backend` | `h5` | `h5` (HDF5), `bp` (ADIOS2) or `json` |
| `output.openpmd_file` | `openpmd/data_%06T` | file name pattern inside `output.dir` (`%T` = step: one file per output) |
| `output.openpmd_grid` | `uniform` | `uniform`: fields interpolated onto a uniform radial grid (openPMD requires uniform spacing; readable by openPMD-viewer, yt, …); `native`: the code's non-uniform nodes, exact, geometry `other`. In xyz the same choice for the x axis |
| `output.openpmd_dr`, `output.openpmd_rmax` | h_min, R | spacing and extent of the uniform radial grid (default h_min, at most 8192 points) |
| `output.openpmd_options` | `{}` | JSON/TOML options passed to openPMD-api (compression, ADIOS2 engine, …) |
| `units.n0_cm3` | — | plasma density for SI units in the openPMD files; without it the data are in normalised units (all `unitSI` = 1) |

**Diagnostic groups.** Additional outputs, each with its own period and selection, so that
frequent small dumps and rare full dumps can be combined (§6):

| key | default | meaning |
|---|---|---|
| `diag.names` | — | names of the groups, e.g. `diag.names = light` |
| `diag.<name>.every` | 0 | field output period of the group (steps; 0 = no fields) |
| `diag.<name>.beam_every` | `every` | particle output period of the group |
| `diag.<name>.fields` | `all` | as `output.fields` |
| `diag.<name>.beams` | `all` | as `output.beams` |
| `diag.<name>.rmax`, `.xi_stride`, `.particle_stride` | R, 1, 1 | as `output.rmax`, … |
| `diag.<name>.axis` | 0 | also write `axis_*.txt` into the group directory |
| `diag.<name>.format` | `output.format` | `native`, `openpmd` or `both` |
| `diag.<name>.field_files` | 1 | as `output.field_files` |
| `diag.<name>.openpmd_*` | `output.openpmd_*` | openPMD settings of the group (backend, file pattern, grid, dr, rmax, options) |

**Checkpoints and restart**

| key | default | meaning |
|---|---|---|
| `checkpoint.every` | 0 | write a checkpoint every n steps (0 = never) |
| `checkpoint.at_end` | 1 if `every` > 0 | write a checkpoint at the end of the run (to continue it with a larger `time.steps`) |
| `checkpoint.keep` | 2 | keep the newest n complete checkpoints, delete older ones (0 = keep all) |
| `checkpoint.dir` | `<output.dir>/checkpoints` | directory of the checkpoints |
| `restart.from` | — | restart from a checkpoint directory (`.../chk_NNNNNN`) or `latest` (newest complete checkpoint in `checkpoint.dir`) |
| `boundary.write` | — | stage 1 of a two-stage run: file for the plasma state leaving the box, every step (see "Two-stage runs") |
| `boundary.read` | — | stage 2: take the plasma entering the box from this file instead of fresh plasma |

**Physical units.** At plasma density n₀ [cm⁻³]:

- c/ω_p = 5.31·10⁵ / √n₀ cm
- E₀ = 0.96 √n₀ V/m
- a beam weight w corresponds to w·n₀(c/ω_p)³ particles.

## 6. Output

- **`fields_NNNNNN.bin`** (format version 3). Header: int32 version = 3,
  int32 M, int32 K, int32 m_max (0 or 1 in QUARZ ≤ 2.0), float64 t, r[M], ξ[K], int32 ncomp. Then
  ncomp blocks of {char name[16], float64 [K][M]}. ξ = z − t increases with the slice index:
  the head of the box is the last slice. Version 2 = QUARZ v1.0.0 (ξ = t − z, head first):
  `tools/quarz_read.py` and the GUI read both and convert version 2 (slices reversed, ξ negated).
  - m = 0 components: `psi ez er eth br bth bz ne ni rhob`.
  - modes m = 1 … M (when present): the same names with `_c` / `_s` (m = 1) and `_c<m>` / `_s<m>` (m ≥ 2,
    e.g. `ez_c2`, `psi_s3`), the cos / sin amplitudes in f = f₀ + Σ_m (f_cm cos mθ + f_sm sin mθ).
    The m = 0 and m = 1 blocks are in the order of QUARZ ≤ 2.0; the blocks of m ≥ 2 follow per mode.
  - geometry `xyz` (format version 4): int32 version = 4, M, K, N_y; float64 t, x[M], ξ[K], y[N_y]; int32 ncomp; then blocks
    {char name[16], float64 [K][N_y][M]} with the names `psi ez ex ey bx by bz ne ni rhob` (laser: `a_re a_im`; ionizable species: `nz_<species>`, Σ z n_z).
    `quarz_read.read_fields` returns arrays [ξ][y][x]. `axis_*.txt` is the line x = 0 of the plane y = 0; `laser.txt` has two more
    columns, the centroid in y and the rms spot size w_y.
- **`axis_NNNNNN.txt`**: ξ (increasing, head last), E_z(0), ψ(0), n_e(0), ρ_b(0), and the focusing
  slope (E_r − B_θ)/r at the first node. With m = 1 it adds W_x(0) and W_y(0),
  the transverse force on the axis. Fixed-width columns (11 significant digits).
- **`beams.txt`**, one line per beam per step, with columns:
  step, t, alive, N, charge, ⟨γ⟩, σ_γ, ⟨ξ⟩, σ_ξ, r_rms, ε_n,x, ⟨x⟩, ⟨y⟩, ε_n,y,
  σ_x, σ_y. The emittances are about the centroid. With `modes = 0` a macro-particle stands for a ring,
  and the x and y moments are those of the axisymmetric beam (azimuthal averages: ⟨x²⟩ = ⟨r²⟩/2,
  ⟨p_x²⟩ = ⟨p⊥²⟩/2, ⟨x p_x⟩ = ⟨r·p⊥⟩/2, means 0). Before 2026-10-30 they were the projections of the
  representative particles; for the parsed loader, which puts all of them at y = 0, σ_x was r_rms and
  ε_n,x about √2 too large and not conserved under radial forces.
- **`decays.txt`** (runs with decay products), one line per parent beam and step: beam, step, t (the
  time or plane reached by the push of that step), then number and charge (unit of `beams.txt`) of the
  decays of that step by outcome: `n_made q_made` (became a daughter), `n_slow q_slow` (daughter
  removed at birth, v_z ≤ `time.vz_min`), `n_box q_box` (born outside the box), `n_gone q_gone`
  (the daughter decayed again within its birth step). The four add up to the decays of the step.
  In a chain π → μ → e the muons that decay in the step of their birth are `n_gone` of the pion
  beam; these decays and their electrons are counted in the row of the muon beam (`made`, `slow`,
  `box`), so that the row of a muon beam holds all its decays and `n_made` is the number of
  electrons that joined the electron beam.
- **`loading_<beam>.txt`** (`<beam>.optimal_loading`): one line per slice of the witness built in the first step: ξ,
  factor on the weights of the deck, charge per length (e n₀ (c/ω_p)²), E_z one slice behind, wanted E_z.
- **`energy_NNNNNN.txt`** (`output.energy`): ξ, energy flux Ψ through the slice, its field and plasma parts
  (n₀ m c² (c/ω_p)²), the work done up to this slice, and the power given by the laser and by every beam (per unit ξ;
  negative: taken out of the wake). The header holds the sums, the efficiency and the largest error of the balance.
- **`extrema.txt`** (`output.extrema`): step, t, then value and ξ of the smallest and the largest E_z and ψ on the axis.
- **`traj_<species>_NNNNNN.txt`** (`<species>.trajectories = n`): index of the macro-particle, ξ, x, y, p_x, p_y, p_z (m_s c),
  weight; ordered by slice from the head to the tail. The files are large: choose n for some tens to hundreds of particles.
- **`lost_<beam>.txt`** (`<beam>.lost_particles`): step and time reached by the push, reason (1 radial wall, 2 behind the
  box, 3 ahead of it, 4 removed inside: decay or v_z < `time.vz_min`), x, y, p_x, p_y, p_z, ξ, weight before the loss.
- **`slices_<beam>_NNNNNN.txt`**: per-ξ-bin charge, ⟨x⟩, ⟨y⟩, σ_x, σ_y, ⟨γ⟩
  and ε_n,x, for hosing studies. Bins are `output.beam_slices` equal bins over
  `output.beam_slices_range` (empty bins are skipped).
- **Laser runs** add `laser.txt`, one line per step: step, t, max |â|,
  w_rms = (2⟨r²⟩)^{1/2}, ⟨ξ⟩, L_rms (all weighted with |â|²) and ∫|â|² dV; with `laser.m_max` ≥ 1 also the centroid
  ⟨x⟩, ⟨y⟩ (then w_rms² = w² + 2(⟨x⟩² + ⟨y⟩²), and max |â| is taken over 4L + 4 azimuths).
  ∫|â|² dV is not conserved in a plasma: during depletion the photon number is
  conserved and the frequency drops. The field files contain the envelope as
  `a_re`, `a_im`, with a = Re[(a_re + i a_im) e^{i k₀ ξ}] in the user ξ = z − t (openPMD: mesh
  `laserEnvelope`, components `re`, `im`). With `laser.m_max` ≥ 1, Re â and Im â are written as real fields with the
  cos / sin modes of the other scalars (`a_re_c`, `a_re_s`, …; m > L are zero): Re â has the amplitudes
  Re(â_m + â_−m), Im(â_−m − â_m), Im â has Im(â_m + â_−m), Re(â_m − â_−m).
- **Ionization runs** add `ionization.txt`, one line per step, with four columns per ionizable species:
  - the weight of the electrons born in the sweep, in units of n₀(c/ω_p)² per c/ω_p;
  - the same as electrons per metre of plasma;
  - their mean p⊥² at birth;
  - the mean charge state of the column at the end of the box.

  The field files contain the ion charge density `nz_<species>` = Σ z n (m = 0;
  openPMD: mesh `n_z_<species>`).
- **MPI runs** write the same files. Field and axis files are written by all
  ranks directly into one file (each rank at its own byte offset). `beams.txt`,
  the slice files and the particle dumps are first written per rank
  (`*.partN`) and merged into the usual files by rank 0 at the end of the run;
  if a run is killed, the `.partN` files hold the data.
- **`beam_<name>_NNNNNN.bin`**: a 24-byte header, char magic[8] = `QUARZDMP`, int32 version = 1, int32 columns
  (7, or 10 for a beam with `<beam>.spin`), int64 n; then n × (x, y, p_x, p_y, p_z, ξ, w), or
  n × (…, w, s_x, s_y, s_z). Code units: x, y, ξ in c/ω_p (ξ = z − t), p in m_s c of the species, w in
  n₀(c/ω_p)³. Dumps of QUARZ v1.0.0 have no header (int32 n, then the records; ξ = t − z): the beam import
  refuses them, `tools/convert_deck.py --beam-file OLD NEW` converts them, and `tools/quarz_read.py`
  reads them converted, with a warning. Particles removed from the beam (w = 0) are not written.
  A dump can be read back as a beam (`<beam>.profile = file`, `<beam>.file = beam_<name>_NNNNNN.bin`). The
  momenta of a dump are half a time step behind the positions (leapfrog), so a run started from a dump is not
  an exact continuation (use checkpoints for that); with `particle_stride` > 1 the dump holds a subset
  with unchanged weights.
- **openPMD** (`output.format = openpmd` or `both`): one file per output step,
  `openpmd/data_NNNNNN.h5` (or `.bp`, `.json`), following the
  [openPMD standard 1.1](https://github.com/openPMD/openPMD-standard).
  - Field meshes `E`, `B` (components `r`, `t`, `z`), `psi`, `n_e`, `n_i`,
    `rho_beam`, in geometry `thetaMode`, axes (r, z), shape [modes][r][z].
    The modes are (f₀, f_c1, f_s1, f_c2, f_s2, …) with f = f₀ + Σ_m (f_cm cos mθ + f_sm sin mθ)
    (geometryParameters `m=<M+1>;imag=+`), the convention of openPMD-viewer, FBPIC and WarpX.
  - **Longitudinal axis:** co-moving, as in other quasi-static codes: the mesh axis `z` is ξ = z_lab − ct (the
    same values and order as the native files; `gridGlobalOffset` = ξ_min). The lab position is z_lab = ξ + ct
    with the iteration time t (series attribute `quarz_coordinates`). QUARZ v1.0.0 files are in the lab frame
    (z = t − ξ_v1 = ξ + t, `quarz_coordinates` = "z = t - xi (lab frame); …"); the beam import
    (`<beam>.profile = openpmd`) recognises them and converts the positions exactly with the iteration time.
  - **Radial grid:** openPMD requires uniform spacing, so by default the fields are
    interpolated (piecewise linearly, consistent with the hat functions) onto a
    uniform radial grid. The default spacing is h_min, which can make the files much
    larger than the native ones; the code prints the size per output and a hint.
    `output.openpmd_grid = native` writes the exact data on the non-uniform nodes
    instead, as *rectilinear meshes* proposed for openPMD 2.0
    ([`docs/openpmd_rectilinear.md`](docs/openpmd_rectilinear.md)); the ξ axis stays regular.
    Built against an openPMD-api with coordinate data sets (our proposed extension of
    openPMD-api, see the same document; CMake detects it and says so), the radial nodes are the data set
    `<basePath>gridCoordinates/r`, referenced by the mesh attribute `gridCoordinates`,
    as GEM-PIC-RZ writes them. With a released openPMD-api QUARZ writes the interim
    form: `gridType = "rectilinear"` and the nodes in the mesh attribute
    `gridCoordinates_r`. Until the extension is part of the standard the meshes carry
    geometry `other` with geometryParameters `thetaMode;m=…;imag=+`, so readers of
    regular grids skip them. `tools/openpmd_rectilinear.py` (shared with GEM-PIC-RZ)
    reads both forms (`read_mesh`, `theta_slice`), and so does our proposed extension of
    openPMD-viewer. **ParaView:** load the plugin `tools/paraview/openPMDRectilinearReader.py`
    (Tools → Manage Plugins) and open a `.pmd` file with the reader "openPMD Reader (rectilinear
    meshes)": the fields appear on the true non-uniform nodes (see `tools/paraview/README.md`).
    **Grid size limit of the interim form:** HDF5 stores an attribute in 64 KB, so with a released
    openPMD-api (attribute `gridCoordinates_r`) and HDF5 files the native grid can have at most 8181 radial
    nodes; beyond that the run stops at the start with a message. The data-set form has no limit; otherwise use
    `output.openpmd_grid = uniform`, the native output, or `output.openpmd_backend = bp` if the openPMD-api has
    ADIOS2. The old per-mesh copy `quarz_r_nodes` (same limit, in every build) is no longer written.
  - **Particles:** every beam is a species with `position` (x, y, z = ξ, co-moving like the meshes),
    `positionOffset` (0, so openPMD-viewer also shows ξ), the species attribute `quarz_particle_stride`, `momentum` (per physical particle, in m_e c × `unitSI`, unlike the m_s c of the native files), `weighting`
    (physical particles per macro-particle), `charge` and `mass`.
  - **Units:** SI when `units.n0_cm3` is given, otherwise normalised units with
    `unitSI` = 1 (the series attribute `quarz_units` says which).
  - **MPI:** openPMD writes are collective. In the ξ pipeline the ranks reach a
    step at different times, so each openPMD output step drains the pipeline
    (about P − 1 block sweeps). Example, 2 ranks, output every 2nd of 10 steps:
    10.1 s (native) vs 14.0 s (openPMD). For frequent output with many ranks the
    native format, which needs no synchronisation, is cheaper.
  - Reading: `openpmd_viewer.OpenPMDTimeSeries('out/openpmd/')`, e.g.
    `ts.get_field('E', 'z', iteration=n, m='all', theta=0)`.
- **Diagnostic groups** (`diag.names`) write into `<output.dir>/<name>/`, with the same file
  names and formats as the main output (`fields_*.bin`, `beam_*_*.bin`, `axis_*.txt`,
  `openpmd/…`), restricted to their selection. A field file with `rmax` and `xi_stride` holds
  the written nodes and slices in its r and ξ header arrays, so `tools/quarz_read.py` reads it
  unchanged. The main output (`output.*`) is a group too; set `output.every = 0` to have only
  the named groups. Example: full data rarely, the accelerating field and the witness often:

  ```
  output.every       = 200            # everything every 200 steps
  output.beam_every  = 200
  diag.names         = light
  diag.light.every   = 5
  diag.light.fields  = ez psi ne
  diag.light.rmax    = 1.0
  diag.light.xi_stride = 2
  diag.light.beams   = witness
  checkpoint.every   = 1000
  ```

  In the pinched-witness case such a group (ez, ψ, n_e, r ≤ 1, every 3rd slice, every 7th
  witness particle) is 6 % of the size of the full output.
- **Checkpoints** (`checkpoint.every`): `checkpoints/chk_NNNNNN/` with `checkpoint.txt`
  (step, t, number of ranks, the full deck) and one `rank_<r>.bin` per rank. A checkpoint
  `chk_N` holds the state at the beginning of step N:
  - all beam particles in memory order (removed ones included), the particles in transit to
    the downstream rank, and the leapfrog start flag of each beam;
  - the laser envelope;
  - t and the step.

  The plasma needs no state, because it is loaded anew at the head of the box in every step.
  Every rank writes its own file as soon as it has finished step N − 1, so checkpoints do not
  stall the ξ pipeline. A checkpoint is complete when all rank files exist (each is written to
  a temporary file and renamed). `checkpoint.keep` deletes older checkpoints only after a newer
  one is complete.
- **Restart:** `quarz deck.in restart.from=out/checkpoints/chk_000500` (or `restart.from=latest`),
  with the same deck; `time.steps` is the last step of the whole run. The radial grid, the ξ
  box, the modes, the beams and the laser must be those of the checkpoint. The run continues
  at step N, and the restarted part is bit-identical to an uninterrupted run (same number of
  ranks, one OpenMP thread per rank; with several threads the atomic deposits are not
  bit-reproducible in any run). With a different number of ranks, the particles and envelope
  slices are redistributed. Restarting into the same `output.dir` truncates `beams.txt`,
  `laser.txt` and `ionization.txt` at step N and continues them; field and particle files of
  steps ≥ N are overwritten. Diagnostics with a single-file openPMD series (pattern without
  `%T`) are refused on restart, because the file would be overwritten.
- **Python helpers.** `tools/quarz_read.py` reads all of these;
  `xz_plane()` builds the field in the (ξ, x) plane from all modes; `at_angle(d, name, θ)` gives the
  field at any azimuth and `mode_amplitudes(d, name)` the (cos, sin) pairs of m = 0 … M.
  `tools/plot_fields.py` makes a quick-look PNG.
- **GUI** (optional, `tools/quarz_gui.py`): an input-deck editor with run control and live
  plots in the web browser, for runs on a desktop or notebook. Needs only Python 3 and numpy
  (no GUI toolkit; the page has no external dependencies and works offline):

  ```bash
  python3 tools/quarz_gui.py examples/blowout_basic.in     # opens http://127.0.0.1:8765/?token=...
  python3 tools/quarz_gui.py run.in --no-browser --port 9000  # remote: ssh -L 9000:127.0.0.1:9000 host
  ```

  - *Deck*: edit, open, save (Ctrl-S); examples from `examples/`, `paper/inputs/`, `validation/`;
    extra `key = value` overrides that are passed on the command line but not saved.
  - *Run*: OpenMP threads, MPI ranks (`mpirun`), Run/Stop, progress bar and the log. The deck is
    saved before every run and run in its own directory.
  - *Live frames*: the GUI adds a diagnostic group `gui` on the command line
    (`diag.names = … gui`, `diag.gui.every`, `.fields`, `.rmax`, `.xi_stride`; the deck file is not
    changed), so the live output stays small whatever the main output does. Its frames appear in
    `<output.dir>/gui/` while the run goes on (with MPI a frame is shown once the last rank has
    written it).
  - *Plots*: 2D map of a field in (ξ, r) (optionally mirrored to ±r, head on the right, colour
    scale clipped to 99.5 % of the values so that a closure spike does not hide the rest), a cut
    along ξ at any r and a radial cut at any ξ (click on the map to set both), a frame slider with
    playback, and the beam evolution from `beams.txt` (⟨γ⟩, σ_γ, r_rms, ε_n, …). With M ≥ 1
    the fields are shown in the plane θ = 0 (all modes summed). *Browse output* shows a finished run.
  - *Machines*: the run can also go to a cluster or another computer. The usual setup: the GUI
    runs on the head (login) node, the browser on the desktop via an ssh tunnel
    (`ssh -L 9000:127.0.0.1:9000 headnode`, then `python3 tools/quarz_gui.py run.in --no-browser
    --port 9000` there and open the printed URL). Machines are described in a JSON file
    (`--machines FILE`, else `$QUARZ_GUI_MACHINES`, else `~/.config/quarz/machines.json`; template
    `tools/quarz_machines.example.json`); `local` always exists. Two types:
    - `slurm`: the run is submitted with `sbatch` (keys `exe`, `partition`, `account`, `time`,
      `nodes`, `ranks`, `threads`, `gpus_per_node`, `ntasks_per_node`, `mem`, `setup` = shell lines
      such as `module load …`, `launcher` (default `srun --cpus-per-task={threads}`), `sbatch` =
      extra `#SBATCH` options, `env`). The GUI shows the queue state (pending/running), follows the
      job's output file and the live frames on the shared file system; Stop = `scancel`. Partition,
      account, time, nodes and GPUs can be changed in the GUI; *Job script* shows the script
      without submitting it (it is also saved next to the deck as `quarz_gui_job.sh`).
    - `ssh`: the run is started on another computer (e.g. a GPU workstation) with ssh (key login,
      no password prompt; `host`, `exe`, `setup`, `launcher`, `launcher_mpi` (default
      `mpirun -np {ranks}`), `env`, `ssh_options`). Default: the run directory is on a shared file
      system (`path_map: [local prefix, remote prefix]` if it is mounted elsewhere there). With
      `remote_dir` there is no shared file system: the deck is copied to `remote_dir/<deck dir name>`
      and the output is pulled back with rsync while the run goes on. The run survives a lost
      connection (it is started with `setsid nohup`); Stop kills its process group.
    The placeholders `{ranks}`, `{threads}`, `{nodes}` are filled in `setup`, `launcher`, `sbatch`
    and `env`. The GUI itself does not need to stay up for the run to finish, but it follows only
    runs it started (a restarted GUI can still *Browse output*).
  - The server listens on 127.0.0.1 only, and every request needs the random token of the URL.

## 7. Validation (OpenMP backend, 2 cores)

All results can be reproduced with `validation/run_validation.sh`:

```bash
cd validation
./run_validation.sh -j 4 -c          # full suite (sections 1-37), compared with reference_full.txt
./run_validation.sh -q -j 4 -c       # quick regression test after code changes (~2 min on 2 cores)
./run_validation.sh -c 9 10          # selected sections only
```

Each section runs in its own subshell; `-j N` runs N sections in parallel (the OpenMP threads
are divided among them) and the time of every section is printed. With `-c` the printed numbers
are compared with the stored reference (`reference_full.txt`, `reference_quick.txt`) by
`compare_results.py`: PASS/FAIL per section, exit code 1 on failure. A number passes if it agrees
to its last printed digit or to 10⁻³ relative (OpenMP atomics change round-off between runs);
numbers below 10⁻⁶ measure round-off themselves and only have to stay below 10⁻⁶, except that
an exact 0 (bit-identity of MPI and serial runs) must stay 0. Lines ending with `[verdict]`
are compared by their text and OK / FAIL verdict only: their numbers legitimately differ between
builds. In sections 18 and 26 these are the Coulomb-scattering and stochastic radiation-reaction
results (the random draws hash the particle state, so another compiler, CPU or a GPU draws other
numbers; each line checks itself against the expectation within 3 statistical errors; for the
variance of the Gaussian radiation-reaction model 3 statistical errors plus a stated 1 % systematic,
see section 26 below) and the restart check (bit-identical on CPU
backends; a GPU build deposits with atomics in a run-dependent order, so there the tolerance is
10⁻¹² relative). The quick mode uses smaller cases
(fewer particles and steps, a coarser reference grid in section 5, no blowout part in section 6
and no self-focusing in section 11); its numbers are for regression only, the physics results
quoted below are from the full mode. After a deliberate change of results, check them and store
the new reference with `-u` (all or selected sections).

Timing on 2 cores: full mode 9.5 min in sequence or 6 min with `-j 2`; quick mode about 4.5 min with `-j 2` (16 sections).
A planted bug (π changed by 0.3 %) is caught by the quick mode in 4 of 6 sections tested.

| test | result |
|---|---|
| Unit: pushers (`test_pushers`) | Identities: `imp` = HC to 5·10⁻¹⁴ and `imp_rr`(ν=0) = Vay exactly, over 10⁶ random states. Force-free γ = 2·10⁴ particle: Vay/HC/IMP exact, Boris drifts. Radiation-reaction energy loss equals ∫ν u·v dt to 0.05 %. |
| Unit: stochastic radiation reaction (`test_radiation`) | zero-inflated Gamma sampler: exact zero probability, mean and variance; shape vs the exact compound-Poisson synchrotron emission (see section 26 below) |
| Unit: tridiagonal (M = 16 … 9001) | Thomas, PCR and partition all at round-off level (≤ 7·10⁻¹⁶) |
| Unit: L₀, L₁ (flux and Dirichlet wall), L₂ with χ, manufactured solutions | second order: measured 1.9–2.0 on uniform and 1.98–2.0 on stretched grids (h₀ = 0.01 → 0.00125, ratio ≤ 1.05) |
| Unit: L_n − χ, n = 1 … 6 (the modes m ≤ M and B⊥ up to n = M + 1), f = rⁿ(e^{−r²} − e^{−R²}) | second order 2.00 for every n on uniform and stretched grids; max error 3.5·10⁻⁶ (n = 1) … 4.1·10⁻⁵ (n = 6) at h₀ = 0.00125 |
| Cartesian particle rewrite, `modes = 0`, vs the earlier ring version | linear wake and blowout fields agree to 10⁻¹⁰–10⁻¹³; beam energies identical |
| `modes = 1`, centred beam (quiet start) | m = 0 identical to `modes = 0` to 10⁻¹³; all m = 1 fields ≤ 5·10⁻¹⁵ |
| Unit: uniform plasma deposit, stretched grid | exact to 5·10⁻¹³, including the axis node |
| Linear wake, n_b = 10⁻³, vs Green's function in a conducting cylinder | E_z(0): 0.13 % (uniform 0.01), 0.12 % (stretched 0.002→0.05, 389 cells). The error scales ∝ n_b, i.e. it is the nonlinearity, not the numerics. |
| Blowout, n_b = 10, σ_r = 0.3 | (E_r − B_θ)/r = 0.5000 inside the bubble. E_z at ξ = −5, −7, −8 converged to 4 digits across Δr = 0.01→0.0025 and Δξ = 0.01→0.0025. Stretched grid agrees to 0.08 %. PCR = Thomas. |
| Betatron oscillation, ion channel, γ = 1000 | r_rms(t) = r₀\|cos(t/√(2γ))\| to 0.26 % over one period |
| Witness energy gain, rigid driver | d⟨γ⟩/dt = 0.4477, vs −E_z = 0.4471 from the wake |
| Matched witness (σ_r = 0.01, ε_n = 0.01, γ = 2·10⁴), immobile ions, 400/ω_p | ε_n preserved (0.0097 → 0.0097); identical for Δt = 20 and 10. Boris gave about 9 % spurious growth. |
| `modes = 1`: displaced driver vs translated axisymmetric solution, linear regime (n_b = 0.01, d = 0.01) | m = 1 amplitudes = −d ∂_r(m = 0 fields): L2 errors ψ 0.08 %, E_z 0.4 %, E_r 0.3 %, E_θ 0.16 %, B_θ 0.19 %, B_r 0.13 %. The sin parts, which must vanish, are ≤ 6·10⁻¹⁴. The m = 1 density is noisier (~14 %), because the check differentiates a particle-noisy n_e. |
| `modes = 1`: same test in the blowout (n_b = 10, d = 0.002), inside the bubble | ψ 0.06 %, E_r 1.1 %, E_θ 0.6 %, B_θ 1.0 %, B_r 0.5 %. The transverse force on the axis is W_x = −d/2, as expected for a shifted ion column. |
| Parser unit test (`test_parser`) | 15 expressions vs C++ at 200 points: exact. Device evaluation identical to host. Constant folding, `my_constants` in any order, circular definitions and syntax errors reported. |
| Parsed plasma vs built-in profiles | uniform "1": 10⁻¹⁴; parabolic channel: 5·10⁻¹⁰; finite column via `if()`: identical; z up-ramp via `if()` vs `plasma.z_table`: identical witness energies over 8 steps |
| Parsed analytic driver vs built-in analytic Gaussian | m = 0: 10⁻¹⁴. Offset driver with `modes = 1`: 10⁻⁸ (the built-in uses a 2·10⁻⁷ Bessel approximation, so the parsed one is the more accurate). |
| Parsed particle driver (quiet start, ppc 2 2, 4.8·10⁵ particles) vs analytic | ρ_beam 3·10⁻⁴, fields ≤ 1 %. The random Gaussian loader with 10⁶ particles: ρ_beam 200 % local noise, fields up to 7 %. |
| Beam shot noise (section 25): 400 GeV proton bunch, σ_r = 200 µm, ε_n = 2.2 µm, 1 m of drift in vacuum | noise power of Σ N_i K(r_i) e^{ikξ_i} relative to Poisson (real protons), averaged over λ = 1–10 mm, for K = 1, a Gaussian, the core r < σ_r/2 and a ring: default loader 10⁻⁸ at z = 0, 7·10³–1.8·10⁵ after 1 m; `rods = 8`, `shot_noise = 1`: 0.81–1.03 at z = 0, 0.88–1.00 after 1 m (statistical error ±0.14; three seeds 0.73–1.29). Free drift r_rms +0.827 % vs analytic +0.826 %, ε_n conserved. 2 ranks bit-identical. |
| Position-dependent spreads (`test_profiles`) | beam std(p_x) follows 0.01 + 0.5\|x\| within 1–3 %, std(p_z) follows 10(ξ − 4) within 0.5 % together with a chirp, constant `uy_std` within 3 %; plasma std(p_x)/uth(r, z) = 1.00 ± 0.03 (modes 0 and 1); constant spreads reproduce earlier runs bit for bit |
| Asymmetric plasma n = 1 + 0.2x with `modes = 1` | n_e0 = 1 to 2·10⁻¹¹; n_e,c = 0.2 r to 6·10⁻⁵; n_e,s ≤ 10⁻¹³ |
| `modes = 1`: offset beam (x₀ = 0.05) in an ion channel, γ = 1000 | centroid x_c(t) = x₀ cos(t/√(2γ)) to 0.26 %; ⟨y⟩ ≤ 2·10⁻⁷ |
| `grid.m_max` = 0 and 1 vs QUARZ 2.0 (main, 58a0dac), 1 OpenMP thread: 15 decks (linear wake uniform/stretched, blowout, hosing with Picard 1 and 3, betatron, laser channel, LWFA with ionization, ion motion, Trojan horse, slow particles, MPI slip deck serial and on 3 ranks, gain) | all 98 output files bit-identical |
| Modes m = 0 … 3: linear wake of an analytic driver displaced by d = σ_r = 0.5 at 37° (cos and sin parts in every mode) vs the Green's function I_m(r<)K_m(r>) of each mode (section 33) | L2 errors of ψ, E_z, W_r, W_θ: uniform dr = 0.01: m = 0 0.06–0.1 %, m = 1 0.08–0.1 %, m = 2 0.13–0.33 %, m = 3 0.19–0.28 %; stretched 0.002 → 0.05: ≤ 0.41 %. M = 5: m = 4 ≤ 0.40 %, m = 5 ≤ 0.62 %; M = 8 (one run, 2026-12-10, not in the suite): m = 6 ≤ 0.94 %, m = 7 ≤ 1.4 %, m = 8 ≤ 2.2 %, lower modes unchanged (amplitudes 10⁻⁷–10⁻⁸ of a ψ₀ of 3·10⁻⁴). 4·10⁶ macro-particles instead of the analytic beam: m = 0, 1 ≤ 0.5 %, m = 2, 3 1–7 % (sampling noise) |
| Modes, nonlinear: blowout (n_b = 10, σ_r = 0.3) of a driver displaced by d vs the centred (m = 0) run translated by d, first bucket, r < 1.5 (translation invariance) | d = 0.15: M = 1 / 2 / 3 / 4 / 6: ψ 0.50 / 0.16 / 0.069 / 0.042 / 0.020 %, W⊥ 3.0 / 1.4 / 1.0 / 0.8 / 0.5 %, B⊥ 3.1 / 0.7 / 0.4 / 0.3 / 0.2 %. d = σ_r = 0.3: ψ 1.7 / 0.65 / 0.23 / 0.14 / 0.076 %, W⊥ 8.3 / 3.6 / 2.1 / 1.7 / 1.2 %, B⊥ 10.5 / 2.7 / 0.9 / 0.6 / 0.4 %, E_z 4.4 / 2.0 / 1.4 / 1.1 / 0.8 %: converges with M |
| Modes, linear hosing (section 34): long weak beam (n_b = 0.02, σ_r = 0.5, σ_ξ = 4, γ = 1000, tilt 0.002, 8 rotated copies per particle) vs an independent Cartesian 3D model with a linear plasma fluid (`validation/hose_linear.py`, FFT, shares no code), dt = 10 | t = 400 / 800 / 1200 / 1600 / 2000 (growth 1.0 → 1.8): max\|x_c\| within 0.1 / 2.0 / 3.2 / 3.6 / 3.6 %, L2 of x_c(ξ) 1.9 / 4.0 / 5.5 / 8.0 / 17 %, σ_y(ξ) ≤ 1.7 % up to t = 1600; M = 1 and M = 2 equal to 0.2 %. The model is converged in dt, dx and Δξ; QUARZ moves by a few % with dt (t = 1600: 3.32 / 3.30 / 3.16·10⁻² at dt = 10 / 5 / 2.5, reference 3.44·10⁻²). Cause found with section 35: the sampling noise of the offset beam (see there), amplified differently for each dt. With a quasi-random beam (`hose_linear.py gen ... quiet = 1`) QUARZ converges in dt (dt = 5 vs 2.5: 1.8 % at t = 2000) but lies 23 % above the model (5.4 vs 4.39·10⁻²); both changed with the beam realisation, so this 4·10⁵-particle case is still noise-limited: open |
| Modes, nonlinear (blowout) hosing, convergence in M: `examples/hosing.in`, 3.2·10⁶ beam particles, `nsym` = 8, M = 1 … 7 (ntheta = 4M + 4) and a second seed (one run, 2026-12-10, not in the suite; `validation/check_mscan.py`) | L2 of x_c(ξ) vs M = 3 at steps 40 / 80 / 120 (max\|x_c\| grows 0.006 → 0.048): M = 1 1.7 / 4.8 / 5.8 %, M = 2 0.5 / 1.1 / 0.6 %, M = 4 1.0 / 0.3 / 0.26 %, M = 5 0.5 % (step 40), M = 6 10 / 11 / 5.9 %, M = 7 3.9 % (step 40); σ_x, σ_y within 0.2 % for all M. Another seed of the beam (same M) changes x_c(ξ) by 34 / 24 / 60 %: the hosing grows from the ξ-sampling noise of the beam, and M = 2 is converged far below that spread. The 10 % jump at M = 6 is not understood (Picard 3 → 8 and ntheta 28 → 40 change it by < 0.3 %; the linear wake is right up to M = 8): open |
| Modes, linear hosing against analytic theory (section 35, `validation/hose_theory.py`): thin matched top-hat (KV) beam, radius a = 0.03 (k_p a ≪ 1, so the force inside the disk is linear and the centroid equations γ x_b'' = −K(ξ) x_b + ½∫ sin(ξ′ − ξ) n_b x_b dξ′ close exactly; solved to 10⁻³ in the ξ grid), n_b = 0.02, σ_ξ = 4, γ = 1000, tilt 2·10⁻⁴, 8.4·10⁶ quasi-random (Sobol) particles in 8 rotated copies, dt = 5 | growth ×9.3 by t = 2000; max\|x_c\| within 0.1 / 3.2 / 3.5 / 2.4 / 1.0 % at t = 400 / 800 / 1200 / 1600 / 2000, L2 of x_c(ξ) 0.8 / 2.4 / 5.2 / 6.2 / 10 %; dt = 10: 0.4 – 7.8 %. 3.4·10⁷ particles: no better (8 – 16 %); the rest comes with some slices leaving the matched radius (σ_y up to 9 % off at t = 1200), outside the rigid-disk theory. With 1.6·10⁶ pseudo-random particles QUARZ deviated by 100 – 200 %: an offset beam with copies rotated about the slice centre puts the radial sampling noise into the mode m = 1 about the axis (tilt 0: x_c stays 10⁻¹⁴), and hosing amplifies it. Quasi-random sampling makes this noise ~ 1/N |
| Modes, M = 1 … 3, on 2 and 3 MPI ranks and restarts (hosing deck with plasma particles, `beams.xi_shape = ngp`, section 33) | fields and particle dumps bit-identical to the serial run; reduced slice/beam diagnostics differ by ≤ 6·10⁻¹⁰ (summation order); restart serial bit-identical, restart on 3 ranks 4·10⁻²⁴ |
| Modes on the GPU (RTX 5090, CUDA 13.0, Kokkos 5.2.2): linear wake M = 3 vs the Green's functions; hosing deck M = 1, 2, 3 vs the CPU build | Green's functions as on the CPU (worst 0.33 %); GPU vs CPU ≤ 1.3·10⁻⁸ in all fields, beams and diagnostics (atomic deposit order); compute-sanitizer 0 errors |
| openPMD output with modes (conda-forge openPMD-api 0.17.1): hosing deck, M = 1 and 3 | `thetaMode`, `geometryParameters = m=<M+1>;imag=+`, 2M + 1 components (E_z of M = 3: 7 × 368 × 601); equal to the native files: 0 on the native radial nodes, 4·10⁻¹⁶ on the uniform grid |

**openPMD output** (`validation/check_openpmd.py`, `validation/cmp_openpmd.py`):
written together with the native files (`output.format = both`) and compared with them.

| check | result |
|---|---|
| openPMD on native nodes vs native files (hosing, m = 1, SI units) | fields, positions, weights identical (0) |
| openPMD on native nodes with 10001 radial nodes (more than an HDF5 attribute holds: 8181 doubles, measured) | data-set form: written, fields identical to the native files (0); attribute form (released openPMD-api, also built here with the coordinate data sets switched off): refused at the start with a clear message (8181 nodes still written, 8182 refused) |
| uniform openPMD grid vs native data interpolated in Python | 4·10⁻¹⁶ |
| openPMD-viewer `get_field('E','r', m='all', theta)` vs f₀ + f_c cos θ + f_s sin θ from the native file | 2·10⁻¹⁶–5·10⁻¹⁶ (θ = 0, 1, π/2); viewer reads u_z = 497 for a γ = 500 beam (momentum and mass units consistent) |
| MPI 2 and 3 ranks vs serial (HDF5, all meshes and particles) | bit-identical |
| backends | HDF5 (serial, parallel), ADIOS2 BP (parallel), JSON (serial) written and read back |

**Laser envelope solver** (`validation/laser_*.in`, `laser_check.py`, section 11 of `run_validation.sh`):

| test | result |
|---|---|
| Dispersion of a weak pulse in a uniform plasma (section 40), light of 2, 3 and 5 ω_p, k⊥ = 0.24, vs k = (ω² − 1 − k⊥²)^{1/2} | phase rate: 7.1, 3.0 and 1.1 % off without the second derivative, 0.56, 0.11 and 0.06 % with `laser.second_derivative = on`; k⊥ = 1.18: 18, 7.3, 2.6 % and 3.8, 0.7, 0.2 % |
| Optimal beam loading (section 41): witness behind a blowout driver, built slice by slice | E_z along the witness in a new run with the particles found: rms variation 1.2·10⁻⁵ (`linear` shape 6·10⁻⁴; the same charge with constant current 4.7·10⁻²); charge per length vs an independent quasi-static program (Python): −0.3 % at the centre, +0.4 % slope, −0.8 % total charge, E_z at the head 10⁻⁴; a wanted growth of 10 % per unit length gives 9.98 %; 3 MPI ranks = serial |
| Sub-steps of slow beam particles (section 42) | cold beam in an ion channel, global step 0.8 betatron periods, 16 periods: the orbit follows \|cos ω_β t\| to 0.31 (20 per period) and 0.077 (40) of the initial radius, second order; without sub-steps it is unstable. Driver losing energy to its own wake (γ = 60 → 43 on average), against a run with 40 to 80 times shorter steps: rms distance of the energy spectra 0.78 at a step of 20 and 0.23 at 10, without sub-steps 1.79 and 0.45 |
| Energy balance along the box (section 43) | blowout with driver and witness: largest \|flux − work\| 0.15 % of the flux with fine cells and Δξ = 0.01, 0.7 % with coarser ones, 11 % at Δξ = 0.04 (only where the bubble closes); planar 7·10⁻⁴; laser a₀ = 1 6·10⁻⁵; 3 MPI ranks = serial |
| Beams with a focus or Twiss parameters (section 44) | σ(t) in vacuum over 1000 c/ω_p within 0.3 % of σ*(1 + (t − t_f)²/β*²)^{1/2} (100 000 particles), waist at the wanted plane |
| Plasma trajectories, lost beam particles (section 45) | γ − p_z = 1 + ψ at the particles to 2.7·10⁻³ (fields interpolated from the file), dx/dξ = −p_x/(γ − p_z) to 2.6·10⁻⁶; number and weight in `lost_*.txt` equal what `beams.txt` misses; restart with sub-steps bit-identical |
| Diffraction in vacuum through the focus (k₀ = 20, w0 = 2, t = −Z_R … +Z_R) | spot size and peak amplitude within 7·10⁻⁴ of the Gaussian-beam formulas; ∫\|â\|² conserved exactly; the centroid slips by 0.0501 vs the group-velocity value t/(k₀w0)² = 0.0500 (the ∂_t∂_ξ term) |
| LG₀ℓ vortex through the focus (`laser.l`; same case) | ℓ = 1: w_rms/(w(t)(ℓ+1)^{1/2}) within 5.7·10⁻⁴, peak 1.5·10⁻³ (ℓ = 2, 3: 1.2·10⁻³ / 2.1·10⁻³, 2.7·10⁻³ / 2.9·10⁻³); complex profile incl. the Gouy phase (ℓ+1) atan s within 0.4 % (ℓ = 1) to 1.1 % (ℓ = 3); ∫\|â\|² conserved exactly; slippage (ℓ+1)t/(k₀w0)² (0.1001 vs 0.1000) |
| LWFA benchmarks of Meng et al., PPCF (2026) (QuickPIC laser module; `benchmarks/quickpic_laser`) vs FBPIC 0.27 with the same parameters | a0 = 2.5, k₀/k_p = 34: on-axis E_z in front of the bubble closure to 0.7–1.4 % up to s = 500 k_p⁻¹ (1.5 % over the whole box at s = 500), laser energy loss 3.7 % vs 3.5 %; a0 = 4, k₀/k_p = 20: E_z to 1.0–1.6 % up to s = 200 k_p⁻¹ (ξ < 7), laser energy to 0.5 %; LG₀₁ vortex (`laser.l = 1`, a0 = 2.1, k_p w0 = 6): E_z at r = 4 vs FBPIC 2.6–3.4 % (averaged over a laser period), vs their OSIRIS curves 5–8 % (QuickPIC 4–5 %). Details in that directory's README |
| Comb of lines (`laser.comb_a`; the luminal ladder at 6·10¹⁸ cm⁻³: 5 lines in LG₀ … LG₄) | envelope vs an independent evaluation of its definition 1.6·10⁻¹⁴; line energies (LG_p projections) vs ε₀cE₀²/2 × area × fluence 9·10⁻⁷ (29.11 mJ); two weak lines (q = ±2) in the channel: phase rates and their beat slip vs the discrete dispersion relation of the scheme within 2·10⁻⁷ ω_p (trapezoid and BDF2) |
| Linear wake, a0 = 0.05, w0 = 3 | ψ and E_z vs (∂²_ξ + 1)ψ = ⟨a²⟩/2: 1.4·10⁻³; 2.2·10⁻⁴ for a0 = 0.02, i.e. the O(a0²) nonlinearity. The same on a stretched grid. |
| Matched parabolic channel n = 1 + 4r²/w0⁴, stretched grid, 6.7 Z_R | spot size constant to 2·10⁻⁴; slippage 2.1653 vs (1 + 4/w0²) t/(2k₀²) = 2.1667 (Δt = 2.5; 2.5 % low at Δt = 5) |
| Relativistic self-focusing of a long pulse, w0 = 20, over one Z_R | vacuum 1 → 0.707 (exact); P/P_c = 0.5: diffraction compensated (1.00); P/P_c = 2: focusing, a → 1.58 a0 |
| Ponderomotive kick on a γ = 5 beam inside an a0 = 1 pulse | dp_x/dt and dp_z/dt vs −∇⟨a²⟩/(2γ̄): 4·10⁻⁴, 1.2·10⁻³ |
| MPI 2, 3 ranks vs serial (LWFA example, laser + witness) | bit-identical, incl. `laser.txt` |
| Laser modes (`laser.m_max`, section 36, `laser_modes_check.py`): offset (0.5, −0.3) and tilted (0.01, 0.005 rad) Gaussian through the focus in vacuum, L = M = 8 | centroid vs x₀ + θ t: 3·10⁻⁴ w0 (x), 1.4·10⁻⁵ w0 (y); spot size about the centroid 7.7·10⁻⁴, peak 2.9·10⁻³ of the Gaussian beam; ∫\|â\|² 2·10⁻⁶; L = 5 the same (peak 4.4·10⁻³). A centred pulse with L = 2 equals the m = 0 envelope in every printed digit |
| Laser modes: pulse offset by x₀ = w0/3 in the matched channel n = 1 + 4r²/w0⁴ (k₀ = 10, w0 = 3, L = 4 and 2, one oscillation period) | centroid vs the exact result of the envelope model (Ehrenfest: x₀ cos Ω_κt for every ξ-Fourier component κ, mass k₀ + κ, averaged over the pulse spectrum, Crank–Nicolson in t): 1.3·10⁻², 3.5·10⁻³, 1.5·10⁻³ of x₀ at Δt = 5, 2.5, 1.25 (second order); y stays 10⁻¹⁴; spot about the centroid within 0.8 % of w0. (x₀ cos(2t/(k₀w0²)) alone is off by 5 %: the ξ-spectrum dephases) |
| Laser modes: comb of three lines (LG₀, LG₁, LG₂ at k₀ − 1, k₀, k₀ + 1, k₀ = 10, w = 3, a = 0.02, 0.015, 0.01), offset (0.5, −0.3) and tilted (0.004, 0.002 rad) in the matched channel, L = M = 3, one oscillation period (section 36, `comb_channel.in`) | centroid vs the evolution of every line in the Hermite–Gauss eigenmodes of the channel (Python, mass k₀ + κ_q + κ, averaged over the pulse spectrum and the lines): with the Crank–Nicolson phases of the run 1.8·10⁻³ / 1.6·10⁻³ of \|(x₀, y₀)\| at Δt = 4 / 2; exact in t 0.26 / 0.070 (second order: the high radial modes of LG₁, LG₂ make the time step matter); ∫\|â\|² 4·10⁻⁴. A centred comb (laser.x0 = 0, sampled into L = 2) equals the m = 0 comb in every printed digit |
| Laser modes: linear wake of the pulse at (1, 0.5), a0 = 0.05, w0 = 3, L = 4, M = 8 | ψ vs the local linear theory (∂²_ξ + 1)ψ = ⟨a²⟩/2 at every (x, y), on the half lines θ = 0, π/2, π, 3π/2: 0.9 – 1.7·10⁻³ of ψ_max (centred m = 0 run: 1.6·10⁻³); this needs the azimuthal ponderomotive force on the plasma |
| Laser modes: ponderomotive push of a beam (γ = 20, σ_r = 0.3, inside an a0 = 0.5 pulse, 20 steps): laser at x₀ = −0.5 (L = 4) with the beam on the axis vs a centred laser (m = 0 code) with the beam at +0.5 | beam displacement 2.2683·10⁻² vs 2.2682·10⁻² (10⁻⁵), γ 5·10⁻¹⁰, σ_x, σ_y 7·10⁻⁵ |
| Laser modes: MPI and restart (reduced LWFA deck with the witness, a0 = 1.5, laser at x₀ = 0.5, L = M = 2, one OpenMP thread) | 3 ranks and a restart at step 2 bit-identical to the serial run (fields, particle dumps, `beams.txt`, `laser.txt`), as the same deck with the axisymmetric laser; GPU (RTX 5090) = CPU: `laser.txt` in every printed digit, fields 7·10⁻⁹, beam push 10⁻¹¹ |
| Single solve vs Wake-T 0.9.1 (`validation/laser_vs_waket.py`; same laser, plasma, resolution) | a0 = 0.3, 1: E_z on axis agrees to 10⁻³ and 3·10⁻⁴. a0 = 2: up to 11 % near the bubble closure. a0 = 4: up to 27 % from the laser peak on (both codes converged in Δξ, Δr and ppc). QUARZ's fields satisfy Gauss's law in the laser region to the accuracy of the finite-difference check (e.g. div E = 0.371 vs ρ = 0.369 at the peak, r = 0.5). Wake-T's do not there (−0.014 vs 0.128), which points to the Wake-T side but has not been settled; a full PIC comparison is needed for a0 ≳ 2. |

**LWFA example** (`examples/lwfa_laser.in`, a0 = 4, 100 steps = 10.6 mm, 77 s on 2 cores):
- **laser:** self-guided, with the peak amplitude between 3 and 6.5;
- **witness:** accelerated from 100 MeV to 0.94 GeV (γ = 200 → 1832) with 2.4 % rms energy spread;
- **witness emittance:** ε_n 0.0098 → 0.0113.

**Ionization** (`validation/ion_*.in`, `ion_check.py`, section 12 of `run_validation.sh`). The reference
calculations are independent Python implementations: ADK in SI units, the exact laser field,
and analytic beam densities.

| test | result |
|---|---|
| Field ionization of dilute H and He by the field of a rigid electron beam (E up to 0.27 a.u.), 16 rings/cell, ions immobile | total ionized charge vs the expected charge of every ring (Markov chain of the per-slice probabilities, also = continuous rate equations): He 2.0434·10⁻³ vs 2.0361·10⁻³ ± 1.7·10⁻⁵ (+0.45 σ), H −1.0 σ. Radial bands agree within the Monte Carlo error. |
| The same with `nsplit = 64` | He +0.06 σ, H +0.15 σ (unbiased, less noise; 46× the run time, since every atom emits up to 64 pairs) |
| Laser ionization of N up to N⁵⁺ (0.8 µm, a0 = 0.1, wide spot) | ⟨z⟩(ξ) on the axis vs the ADK rate integrated over the true oscillating field: within 0.033 everywhere (Monte Carlo noise of the 4800 rings near the axis; converged in Δξ). Mean p⊥² of the born electrons vs test particles (p = −a(t_birth)): ratio 0.98. With the usual Laplace closed form the rates were 5–40 % high and p⊥² 13 % high, so it was replaced. |
| Impact ionization of Ar by a rigid 400 GeV proton beam (σ = 1.59·10⁻¹⁸ cm²), `nsplit = 2000` | ionized fraction vs 1 − exp(−σ n₀ k_p⁻¹ β ∫n_b dξ) in radial bands along the beam: within 1–3 %. Total at the end of the box: +0.9 %. |
| Built-in Bethe data (Rieke & Prepejchal 1972) of He, Ne, Ar, Kr, Xe: impact ionization of the dilute gases by a rigid beam at γ = 3.39 (the minimum), `nsplit = 2000` | cross-section recovered from the ionized charge vs the measured minimum primary cross-sections (Blum, Riegler & Rolandi, Table 1.2, ±4 %): He +0.7 %, Ne +0.06 %, Ar −0.003 %, Xe +0.07 % (Kr: no independent value; 1.26·10⁻¹⁸ cm²). Primary ion pairs per cm at NTP: He 4.7, Ne 10.8, Ar 22.6, Kr 31.5, Xe 43.1 (measured ≈ 5.0, 12.4, 25–28, —, 41–44). Rb vapour (Kim et al. 1998 limit, M² = 5.89, C = 65.8) by a 400 GeV proton beam: ionized charge vs the analytic σ = 2.46·10⁻¹⁸ cm²: +0.6 % (Monte Carlo noise ≈ 0.7 %). |
| Delta electrons (section 22): dilute Xe, rigid beam, `ionization.born_dump` | energy spectrum of the impact-born electrons vs the model (independent Python: OPB part atan(W/J)/atan(W_max/J) plus the free-electron tails of the Xe n = 1–3 subshells): Kolmogorov-Smirnov p = 0.57 (protons, γ = 3.39, 66 000 electrons; fraction with W > 1 keV 0.00737 vs 0.00735 ± 0.00033, without the inner shells it would be 0.0055); artificial subshells with 9 % of the rate: p = 0.13; electrons at γ = 20 with J = 2 MeV (the cut-off W_max = (γ − 1)mc²/2 is reached): p = 0.75. Binary-collision angle cos θ = κ√(W/(W+2)) to 3·10⁻¹³; isotropic option: p = 0.13, ⟨cos θ⟩ = 0.003. 400 GeV protons with J = 5.11 MeV: of 121 554 electrons 22 138 are born beyond γ/Δ = 35 and 22 137 become beam particles (the conversion tests the state after the first push; 54 are born within 0.1 % of the threshold). The ion charge density is bit-identical with and without delta electrons; with the fast deltas ionizing as beam electrons, restart and 2 ranks are bit-identical. The same kernel on an RTX 5090 (CUDA 13) gives the same samples. |
| Electron-impact ionization (section 23): dilute Xe in mono-energetic electrons (two counter-streaming species, no fields) | ionized fraction along ξ vs 1 − exp(−n_e σ v ξ) with Lotz's formula implemented independently in Python: 30 eV, 100 eV, 1 keV and Xe⁺ → Xe²⁺ within 0.5 % (Monte Carlo noise; three seeds at 100 eV: −0.5, −0.5, −0.02 %); a σ(E) table: 0.5 %. Dense Xe (10¹⁶ cm⁻³), dilute 100 eV electrons: energy loss 11.52 and 11.09 eV for u_z = ±0.0198 vs RK4 of dE/dξ = −nσ(Ip + ⟨W⟩)|u|/Δ to 3·10⁻⁵; energy lost by all electrons / Σ(Ip + W) over 66 728 births = 0.9956 (Monte Carlo error 0.004). Restart, 2 and 3 ranks bit-identical, also with `ionization.quiet = 1`. |
| Quiet ionization (section 12) | Bethe impact of Ar (ppc 32, nsplit 2000): total ionized charge −8.9·10⁻⁴ vs analytic (random draws +8.7·10⁻³); ADK of H and He (whole particles, several levels): He +0.20 σ (three seeds +0.20, −0.23, 0.00 σ), H +0.01 σ. |
| 0D electron cascade in Xe (section 24): dense Xe (10¹⁹ cm⁻³), dilute primaries, ionization + excitation, discrete collisions | mean energy per ion pair W = E₀ N_primaries/N_ions vs an independent event-by-event Monte Carlo with the same cross-sections (`cascade_mc.py`): 1 keV: 22.53 ± 0.09 vs 22.48 ± 0.04 eV (measured 22.0 eV); 100 eV: 25.0 vs 24.4 eV, without excitation 17.2, 17.0, 16.8, 16.9 eV (four seeds / steps) vs 16.8 eV (seed-to-seed scatter ~1 %). Continuous slowing down instead: 24.4 eV at 1 keV (+8 %). |
| MPI 2, 3 ranks vs serial, with laser ionization of N (LWFA example + 1 % N, `nsplit = 4`) and with impact ionization (proton bunch in Ar) | all outputs incl. `ionization.txt` bit-identical |
| Ionization losses of the laser (`validation/ion_loss.in`, `ion_loss_check.py`, ctest `ionization_losses`): hydrogen, a₀ = 0.012, k₀ = 20, 20 steps; laser energy from the field files vs the sum over the born electrons | on: 1.8·10⁻⁴; off: the quiver gain +dt Σ w⟨a²⟩/2 to 10⁻³ (photon number 9·10⁻⁸); without Ip: 4·10⁻⁴ of the full loss; pre-ionized plasma: W conserved to 1.4·10⁻⁷ |
| MPI 2, 3 ranks vs serial, `modes = 1`, field ionization of H/He (8 particles per ring) by an offset driver | bit-identical |
| All earlier validation sections | unchanged |

**Adaptive sub-slicing** (section 13; `test_ab`):

| test | result |
|---|---|
| Unit: variable-step Adams–Bashforth coefficients, orders 1–5 | polynomials of degree order − 1 integrated exactly (10⁻¹⁴) on non-uniform points; uniform points reproduce the classical coefficients (2·10⁻¹³); coefficients sum to 1 |
| Pinched witness + ion motion, h₀ = 5·10⁻⁴, box to ξ = −12, Δξ = 0.01, `max_cells_per_step = 1` (1642 extra sub-slices), vs Δξ = 6.25·10⁻⁴ | behind the bubble: E_z 2.3 % → 0.17 %, ψ 2.0 % → 0.05 % (r.m.s.); witness region unchanged (4·10⁻⁵); closure spike not converged at any Δξ (see §1) |
| Off (default) | results bit-identical to the code without sub-slicing |
| 2, 3 MPI ranks vs serial with sub-slicing (`beams.xi_shape = ngp`) | bit-identical |
| Hosing (`modes = 1`), LWFA with laser | run; LWFA: ψ on the axis vs Δξ/4 0.23 % → 0.19 % |

**Regularization of the bubble back** (`plasma.smooth_length`; section 14; `test_filter`):

| test | result |
|---|---|
| Unit: filter on a stretched grid, manufactured solutions r^n e^{−r²/w²}, n = 0, 1, 2 | second order (1.89, 1.98, 1.98) |
| Unit: n = 0 total charge, constants | conserved to 10⁻¹⁵, preserved to 10⁻¹⁴ |
| Unit: point charge on the axis vs K₀(r/a)/(2πa²), a ≤ r ≤ 8a | 0.5 % |
| a = 10⁻⁸ vs off | identical to 4·10⁻⁷ |
| Pinched witness, box to ξ = −12: wake behind the spike (−11.9 < ξ < −9.2) vs Δξ = 6.25·10⁻⁴ at Δξ = 0.005 / 0.0025 / 0.00125 | cold: E_z 0.42 / 0.36 / 0.19 %; a = 0.005: 0.18 / 0.08 / 0.05 % (ψ 0.10 / 0.012 / 0.008 %) |
| Same, a = 0.005, axis cell 10⁻³ and 2.5·10⁻⁴ vs 5·10⁻⁴ (Δξ = 0.0025) | E_z 0.09 %, 0.37 %; ψ 0.04 %, 0.48 %; spike finite (peak E_z −8.2 … −8.8) |
| Model difference a = 0.005 vs cold | behind the bubble E_z 0.43 %, ψ 0.64 %; witness E_z 2·10⁻⁴ |
| 2 MPI ranks vs serial with smoothing | bit-identical |
| Hosing (`modes = 1`), LWFA with laser, a = 0.005 | run; hosing centroid changed far less than by halving the cells |

**Checkpoints, restart and diagnostic groups** (section 15; `restart_check.py` compares every
output file of the restarted part with the uninterrupted run, `group_check.py` the group
files with the main output):

| test | result |
|---|---|
| Default output (no groups, no checkpoints) vs the code before | all files bit-identical |
| Restart from step 2, particle witness + mobile ions, serial | all fields, axis, particle files and `beams.txt` lines bit-identical |
| Restart, laser envelope + witness (LWFA), serial | bit-identical |
| Restart, laser + field ionization (`lwfa_ionization.in`), serial and 2 ranks → 2 ranks | bit-identical, incl. `laser.txt`, `ionization.txt` |
| Restart, m = 1 hosing | bit-identical |
| 2 ranks → restart with 2 / 3 ranks / serial (particles and envelope slices redistributed) | bit-identical (2 → 2); 0 difference also for 2 → 3 and 2 → 1 in these runs |
| Restart into the same directory | `beams.txt` identical to the uninterrupted run |
| `checkpoint.keep = 2`, a checkpoint every step | the two newest kept |
| Group: ez ψ n_e, r ≤ 1, every 3rd slice, witness every 7th particle (serial); ez B_θ, r ≤ 0.5, every 4th slice (3 ranks) | exact subsets of the main output; 5.9 % and 1.8 % of its size |
| openPMD group (JSON; in section 10, which needs an openPMD build): E_z, ψ, witness every 5th particle, every 2nd slice | only mesh E (component z), ψ and species witness; 901 slices, 40 000 particles |

**Adaptive time step** (section 16, `adaptive_check.py`):

| test | result |
|---|---|
| Ion channel, n = 1 → 4 (z = 500…1500), γ = 1000, 128 steps per period, `t_end` = 3000 | every Δt equals (2π/N)/ω_β(n_max) to 6·10⁻¹⁰ (independent recomputation; Δt 2.20 → 0.71); r_rms/r₀ follows the ODE f'' = −n f/(2γ) to 1.0 % (a fixed Δt = 0.25 gives 0.5 %); 2304 steps instead of 4220 with the smallest Δt; ends at t = 3000 exactly |
| Decelerating witness inside a rigid driver, γ 50 → 6, 32 steps per period, lag 1 and 6 | after the first lag steps, Δt ≤ 1.0003 × the step from the true γ at t_{n+1} (extrapolation works); during the first 6 steps up to 1.053 × (no rate known yet) |
| Restart (serial; 2 ranks → 2 ranks) | bit-identical, incl. `timestep.txt` |
| 2 ranks (lag 3) vs serial with lag 3 | fields and particles bit-identical, same Δt sequence |

**Coulomb scattering** (section 18, `scatter_check.py`; rate multiplied by 10⁶ or 10⁵ to be
measurable, fixed Coulomb logarithms):

| test | result |
|---|---|
| Zero-emittance witness (n_b = 10⁻⁸) in a uniform plasma, t = 100, 10⁵ particles; Z = 1 and Z = 3, ζ = 1 | ⟨p_x²⟩/(D t) = 0.9972 / 0.9970, ⟨p_y²⟩/(D t) = 0.9996 / 0.9904 (statistical error √(2/N) = 0.0045); γ kept to 10⁻¹². Other machines draw other samples (JUPITER: 0.9906 / 1.0012, 1.0009 / 1.0038): checked within 3 statistical errors |
| Matched witness in a pure ion channel, γ = 1000, t = 2000 | dε_n/dt = 1.0084 × D/√(2γ) (statistical error 0.0044, from the spread over the particles of the growth of the betatron action; other samples 1.0040–1.0105): checked within 3 statistical errors |
| Restart; 2 ranks vs serial | bit-identical; particles bit-identical (fields at round-off 4·10⁻¹⁶ as without scattering) |

**Spin** (section 20, `spin.in`, `spin_wake.in`, `spin_check.py`; 1 thread):

| test | result |
|---|---|
| Cold beams (spin along z, p_⊥ = 0) in a pure ion channel, t = 1000: electrons γ = 200, μ⁻ γ = 20, antiprotons γ = 50 (κ = 1.23, 0.97, 90.6) | s_r = sin(κ θ) with θ = atan(p_r/p_z) to 1.0·10⁻⁶, 2.7·10⁻⁷, 1.2·10⁻⁷ (relative to max s_r); s stays in the r–z plane (10⁻¹⁵); \|s\| − 1 ≤ 2·10⁻¹⁵ |
| γ = 3 → 6 witness in a wake (E_r, E_z, B_θ), a = 2 (B term large), rms spin turn 0.49 rad, vs a Python RK4 of Lorentz + T-BMT in the stored fields | rms \|s − s_ref\| 1.3·10⁻³ at Δt = 0.5, 3.1·10⁻⁴ at Δt = 0.25 (second order, as the momenta: 1.6·10⁻³ → 4·10⁻⁴) |
| Scattering only (section 18 deck, rate × 10⁶), spin along z | s_⊥ / (κ θ_⊥) = 0.999999 / 0.999998 (first-order small-angle result) |
| Restart; 2 ranks vs serial | bit-identical; particles and spins bit-identical (fields 5·10⁻¹⁶, beam moments in `beams.txt` 10⁻⁹ at print precision) |

**Stochastic radiation reaction** (section 26, `radiation.in`, `radiation_check.py`; unit test
`test_radiation`). Matched 100 GeV electron beam (γ = 2·10⁵, ε_n = 1.55 c/ω_p, σ_r = 0.07 c/ω_p) in a
pure ion channel at 10¹⁹ cm⁻³, t = 10⁴ ω_p⁻¹ (2.5 betatron periods, 40 steps per period, 10⁵
particles): χ ≈ 2·10⁻³ (max 8·10⁻³), 4.6 photons per particle (Λ ≈ 0.05 per step), so the recoil is
far from Gaussian. Independent reference: a Python RK4 of every particle's orbit with the
Landau–Lifshitz drag, and the Sokolov–Ternov variance integrated along it *with radiative damping*:
a particle that lost more than the mean radiates less afterwards (P ∝ γ²r²), so the reference
integrates the covariance of the linearized deviations from each orbit, dC/dt = AC + CAᵀ + D nnᵀ
(A the Jacobian of the Landau–Lifshitz equations, D the Sokolov–Ternov rate, n = ∂u/∂γ: recoil along
u), and takes Var γ = gᵀCg. Here the damping lowers the variance to 0.979 × the plain integral; an
independent Fokker–Planck Monte Carlo along the same orbits gives 0.981 ± 0.004.

| test | result |
|---|---|
| sampler, 2·10⁶ draws at Λ = 0.02, 0.3, 3, 30 | P(S = 0) = e^{−Λ}, mean Λm₁ and variance Λm₂ within the statistical error; S ≥ 0 (Gaussian model: 47 %…0.4 % of the steps gain energy) |
| sampler vs the exact compound-Poisson sum of synchrotron photons (spectrum ∫K₅/₃, 4·10⁵ draws) | Wasserstein distance / σ: 0.002, 0.008, 0.025, 0.021, 0.009 at Λ = 0.3, 1, 3, 10, 100 (Gaussian 0.71, 0.55, 0.35, 0.19, 0.06) |
| photon statistics | Λm₁ = Landau–Lifshitz loss of `imp_rr` (3·10⁻¹¹), Λm₂ = Sokolov–Ternov excitation |
| mean energy loss, ion channel: `imp_rr` / stochastic / Gaussian | 1.0035 / 1.0031 / 1.0018 × the RK4 orbits (statistical error 0.0033; `imp_rr` 1.0005 at Δt/4) |
| Var(γ_stochastic − γ_imp_rr), particle by particle | 0.9995 ± 0.010 × the damped Sokolov–Ternov variance (Gaussian model 1.013 ± 0.007); 8 independent seeds (`pusher.rr_seed`): 1.007 ± 0.004 (Gaussian 1.005 ± 0.002); at Δt/4, 4 seeds: 0.998 ± 0.005 (Gaussian 1.004 ± 0.004). Without the damping the ratio would be 0.98. The Gaussian model has a small real excess of about 0.5 % that does not go away with the time step (cause under investigation); its check therefore allows 3 statistical errors plus a stated 1 % systematic |
| H = γ + r²/4 (conserved without radiation) increased | stochastic: no particle; Gaussian: 16.7 % of the particles |
| restart; 2 ranks vs serial | bit-identical (random numbers from the particle state) |

**Trapping → beam particles** (section 21, `trap.in`, `trap_check.py`): Trojan-horse injection,
rigid driver (n_b = 5, σ_r = 0.3) in hydrogen with 0.1 % neutral helium, laser a0 = 0.06, w0 = 0.5
in the bubble ionizes it; the helium electrons are trapped at the rear of the bubble (748
conversions per step, γ ≈ 4 at the conversion, γ ≈ 9.3 at t = 6). The trapped beam is passive, so
the wake is stationary and H = γ − p_z − ψ(r, ξ) = 1 − ψ_birth is an exact invariant.

| test | result |
|---|---|
| H at the conversion: minimum = 1 − max ψ (born at rest at the top of the potential) | 0.157824 vs 0.157833 (9·10⁻⁶) |
| H of the electrons converted at step 0, after 30 steps (γ 4 → 9.3) | conserved to 3.9·10⁻⁴ rms (8.5·10⁻⁴ max); 1.5·10⁻⁴ with Δt/2 |
| trapped charge per unit time, Δt = 0.2 vs 0.1 (weight = w Δt) | 1.4·10⁻³ (injection noise) |
| `max_qsa_factor` 20 / 35 / 70 | the same trapped charge (identical) |
| with beam loading (1 % He, not passive): restart; 2 and 3 ranks vs serial | bit-identical |

**Longitudinal convention ξ = z − t** (section 27, `convention_check.py`, `v1_parsed_profiles.in`):

| test | result |
|---|---|
| v1.0.0 deck (parsed beams with functions of ξ, `xi_range`, chirp, slices) converted by `tools/convert_deck.py` vs `examples/parsed_profiles.in` | bit-identical (fields, axis, beam log, particles, slices). All 34 validation and example decks, run with QUARZ v1.0.0 and converted with this version: bit-identical (checked once, single thread, not part of the suite) |
| the v1.0.0 deck unconverted; `xi.convention = t-z` | refused at startup (`xi.convention is missing`; `only z-t is supported`) |
| v1.0.0 output files, written by `v1_files_check.py` from this run's files: field file version 2; beam dump without header | version 2 read by `quarz_read.py` and the GUI identical to version 3 (with a warning); the dump is refused by the beam import, `convert_deck.py --beam-file` turns it into the v2 dump byte for byte, `quarz_read.py` reads it identically (with a warning). Checked once with real files of QUARZ v1.0.0 (GPU build): field file 5·10⁻¹³ (GPU vs CPU round-off), dump bit-identical |
| γ = 3 beam drifting in vacuum, deck ξ0 = −2 | field file from `xi.min` to `xi.max` in increasing ξ; beam charge and particles centred at ξ = −1.9962 (sampling); every particle slips backwards by ∫(v_z − 1) dt to 7·10⁻⁷ |

**Beam import from native dumps** (section 28):

| test | result |
|---|---|
| dump read back (`<beam>.file = beam_*.bin`) and written again at step 0 | byte-identical to the file; also with spins (10 doubles per particle); without `<beam>.spin` the spins are dropped, the rest identical |
| 2 steps from the dump vs from the same particles as a text file | bit-identical |
| 2 ranks vs serial, from the dump | particles bit-identical; fields round-off at the rank boundary (with 20 000 particles: 5·10⁻¹⁷ of max), beam log: summation order over the ranks |
| 2·10⁶ particles | whole run (load only) 0.27 s vs 2.1 s from the equivalent text file; file 112 vs 216 MB |
| read in blocks of 777 particles vs the default | identical (also for openPMD, section 29) |
| peak memory, 2·10⁶ particles (beam 112 MB) | serial: openPMD 275 → 239 MB, text 453 → 234 MB, dump 249 MB (the transfer to the device now dominates); 4 MPI ranks, openPMD: 257 MB per rank → 65–134 MB |

**Beam import from openPMD** (section 29, `openpmd_import_check.py`):

| test | result |
|---|---|
| QUARZ openPMD output imported and written again vs the native dump of the same step | SI: 2·10⁻¹⁶; normalised: bit-identical |
| synthetic SI file of "another code": metres with `unitSI = 1`, origin in `positionOffset`, momenta per macro-particle, constant charge/mass records, a float32 component, `openpmd_xi_shift` | beam vs an independent Python conversion: 2·10⁻¹⁵ (ξ: the 1 mm offset), others ≤ 3·10⁻¹⁶ |
| synthetic normalised file referring to 4·10¹⁷ cm⁻³ (deck 10¹⁷), antiprotons | ≤ 2·10⁻¹⁶ |
| charge and mass not in the deck | taken from the file (antiprotons: −1 e, 1836.15 m_e) |
| deck mass 1 for the antiproton file | used, with a warning; γβ identical to the file's (velocity kept) |
| `particle_stride = 4` | charge 0.25 of the beam with a warning; 1.0000 with `openpmd_scale_stride = 1` |
| muons with spin | spins, positions, weights identical; momenta 2·10⁻¹⁶ (mass factor) |
| QUARZ v1.0.0 openPMD file (lab frame z = t − ξ_v1, SI, t = 12.5), written by `v1_files_check.py` from a dump, imported | 1.2·10⁻¹⁵ (round-off of adding and removing t), with a note in the log. Checked once with real v1.0.0 files (t = 10): SI 8.5·10⁻¹⁶, normalised 3·10⁻¹⁶ |
| 2 ranks vs serial | particles bit-identical; fields round-off at the rank boundary (2·10⁻¹⁸ of max) |

**Two-stage runs** (section 19, `boundary.in`, `bnd_check.py`; driver in −5…0, witness at ξ = −7,
stage 2 from ξ = −5.01):

| test | result |
|---|---|
| Rigid driver, same Δt, serial and 2 ranks per stage | fields of the stage-2 box identical to the single run (bit-identical) |
| Rigid driver, stage 2 with Δt/4 (soft witness, γ = 30) | bit-identical to a single run with Δt/4 |
| Evolving driver (γ = 300, ⟨γ⟩ 300 → 278, r_rms −17 %): stage 1 Δt = 10, stage 2 Δt = 2.5, vs a single run with Δt = 2.5 | witness ⟨γ⟩ to 2·10⁻⁵, r_rms 10⁻⁵, ε_n 6·10⁻⁷; a single run with Δt = 10 is off by 3 %, 17 %, 0.3 % |

**GUI server** (section 17, `gui_check.py`, no browser): a run started through the API finishes and
writes its `gui` frames every 2nd step with the requested fields, r ≤ 1 and every 2nd slice; the
on-axis cut served equals the field file exactly; the 2D map has the requested size and is finite;
the beam log has every step; a request without the token is refused (HTTP 403). With
`QUARZ_TEST_REMOTE=1` (needs Slurm and ssh key login to localhost; not in the references) the same
deck also runs as a Slurm batch job, by ssh on the shared file system and by ssh with a separate
remote directory + rsync: all three give the local frames bit for bit (checked with a single-node
Slurm 23.11 installation and OpenSSH in the container), and Stop ends the job (`scancel`, process group).

**Beam particles of any charge and mass, named particles, decay in flight** (section 30,
`particles.in`, `particles_strong.in`, `decay.in`, `particles_check.py`; the reference is the
Hamiltonian orbit on the axis, γ − u_z + (q/M)ψ = const, integrated in the ψ of the axis file, and
exp(−t/(γτ))):

| case | result |
|---|---|
| 500 MeV muon (`species = muon-`, γ₀ = 5.732) crossing a linear wake (n_b = 0.01) | γ(ξ) to 1.2·10⁻⁴ of its change, t(ξ) to 8·10⁻⁹; largest energy gain 1.2500·10⁻³ mc² vs 1.2398·10⁻³ of linear theory (Green's function; +0.8 %: nonlinearity at n_b = 0.01); dephasing time (energy maximum → minimum) 204.89 vs 204.88 (π/(1 − β₀) = 204.87) |
| antiproton (γ = 1.5) and C⁶⁺ (`charge = 6`, `mass = 21874.66`, γ = 1.2) crossing a nonlinear wake and leaving the box through its rear end | γ(ξ) to 8.6·10⁻⁴ and 1.3·10⁻³; exit time within the output step that contains the predicted one (31.420, 17.887); the run goes on without them |
| muons at the two sides of the trapping threshold γ₀ − u_z0 = (q/M)(ψ − ψ₀)_max = 7.66·10⁻³ | γ₀ = 90: trapped, γ grows monotonically to 332 at the rate (q/M)E_z (to 2.5·10⁻⁴), γ(ξ) to 4.7·10⁻⁵; γ₀ = 40: γ rises to 103.17 (predicted 103.28), falls again, the muon slips out |
| decay: π⁻ at γ = 5 (default of the named particle: macro-particles removed), t = 3 γτ | 4972 of 100 000 survive, expected 4907 (lifetime from the run / τ = 1.0044 ± 0.0046; largest deviation on the way 1.4 σ) |
| decay with weights (`decay = weight`): μ⁺ at γ = 20, and a particle with its own `lifetime` | charge fraction 0.991110 and 0.925170 = exp(−t/(γτ)) to 1.2·10⁻¹⁰ (print precision) |
| restart; 2 and 3 MPI ranks vs serial (a slow beam crosses the ranks while it decays) | restart bit-identical; MPI: particles and axis files bit-identical (the same macro-particles decay), fields round-off (10⁻¹²) |
| the same decks on an RTX 5090 (CUDA 13) | the same numbers, the same 4972 pions survive |

A tapered-density case built on this (500 MeV muons kept in phase behind a driver at c, with the
question where the plasma density is taken) is in `benchmarks/muon_taper`.

**Steps along z** (section 31, `time.variable = z`; the references of section 30 with
dz/dξ = −v_z/(1 − v_z), and the design orbit of `benchmarks/muon_taper`):

| case | result |
|---|---|
| 500 MeV muon in a linear wake | γ(ξ) to 1.2·10⁻⁴, z(ξ) to 8·10⁻⁹ of the Hamiltonian orbit; dephasing length 201.74 vs 201.74 of linear theory (π β₀/(1 − β₀) = 201.73; in time 204.88) |
| antiproton (γ = 1.5), C⁶⁺ (γ = 1.2) through a nonlinear wake | γ(ξ) to 1.0·10⁻³ and 3.0·10⁻³; they leave the box at the predicted plane (z = 23.420, 9.887) |
| decay: π⁻ at γ = 5, μ⁺ with weights | 4601 of 100 000 survive, exp(−z/(v_z γτ)) N = 4611 (largest deviation 1.5 σ); weights to 1.2·10⁻¹⁰ |
| γ = 1000 witness in a blowout (deck of section 4), steps in z vs steps in t | ⟨γ⟩ to 7.8·10⁻⁸ (gain 87.9), r_rms to 6.5·10⁻⁵, ⟨ξ⟩ to 10⁻⁹ |
| 500 MeV muon 58.9 rad behind a weak driver, designed taper n(z) given as it is (not shifted to the head) | wake phase at the muon − designed phase: −0.021 rad at the start and after 240 k_p⁻¹ (the nonlinear lag of the wake, also in uniform plasma); the same table in a run that steps in time: −0.99 rad. Over the full 2000 k_p⁻¹ of the benchmark: −0.021 → −0.020 rad, γ to 9·10⁻⁴ of the design |
| restart; 2 and 3 MPI ranks vs serial | restart bit-identical; particles and axis files bit-identical, fields round-off |
| the decks of the first three rows on an RTX 5090 (CUDA 13) | the same orbit and exit numbers; 4603 pions survive (CPU 4601: the division by v_z rounds differently, so a few other macro-particles are drawn; with steps in time CPU and GPU remove the same ones) |

**Decay products, π → μ ν and μ → e ν ν̄** (section 32; `pion_decay.in` with
`decay_products_check.py`, `muon_decay.in` with `muon_decay_check.py`). Point-like mono-energetic
beams at γ = 5 in a field-free plasma, so every daughter flies straight from its birth; the
references are coded independently in Python: two-body kinematics, the Michel distribution boosted
by quadrature over (x, cos θ*), the exponential and Bateman laws. 100 000 pions per beam (τ_π from
the PDG, γτ_π = 232.2 ω_p⁻¹; muon lifetime shortened to 400 ω_p⁻¹ in the chain), 200 000 muons with
τ = 4 ω_p⁻¹. "σ on the way" is the largest deviation of a count from its expectation over all steps.

| case | result |
|---|---|
| π → μ: lab energy of the muons (flat between γ(E* ∓ βp*)) | 402.942 … 694.831 MeV in the run, 402.940 … 694.842 MeV expected; Kolmogorov–Smirnov distance from the flat spectrum D√N = 0.92 (72 473 muons); mean 548.63 vs γE* = 548.89 (0.8 σ) |
| transverse momentum, largest lab angle | largest p_⊥ = 29.7921 MeV/c = p*; largest angle 57.5880 mrad = asin(p*/(m_μ βγ)); ⟨p_⊥²⟩/p*² = 0.6656 (2/3) |
| birth points, reconstructed from r = v_⊥(t − t_b) of each muon | exponential law with γτ_π = 232.21 ω_p⁻¹: D√N = 0.56; ξ of each muon = pion up to t_b, muon from there, to 3.4·10⁻³ (bunch size 10⁻³; without the decay point inside the step it would be 3·10⁻²) |
| number of muons against t; macro-particles; charge | 72 473 at t = 300, N(1 − exp(−t/(γτ_π))) = 72 525.7 (1.0 σ on the way); pions + muons = 100 000 at every step; total charge constant to the print precision of the log (4·10⁻¹⁰) |
| chain π → μ → e, populations at t = 300 against the Bateman solution | pions 27 519 (27 474.3; survival curve 2.7 σ on the way), muons 66 249 (66 383.1), muon decays 6232 (6142.7) |
| every decayed muon gives its electron (decayed muons counted from `beams.txt` as pions gone − muons left; electrons from `decays.txt`) | 6232 decayed muons = 6170 electrons made + 62 removed below `vz_min` = 10⁻³ (fraction 0.0099; expected 0.0106 ± 0.0013), the equality holds at every step; 38 of these muons decayed in the step of their birth (before 2026-12-07 they left no electron: 6132 made); charge of pions + muons + electrons made + removed constant to 4·10⁻¹⁰ |
| the chain with 5 times larger steps (Δt = 10) | pions 27 595 (27 474.3; 1.6 σ on the way), muons 66 433, muon decays 5972 (6142.7, −2.2 σ) = 5917 electrons + 55 removed, at every step; 169 muons decayed in their birth step. With 400 000 pions, two seeds, Δt = 10 and Δt = 30: 24 438, 24 485, 24 404, 24 572 muon decays against 24 570.6 (−0.8, −0.5, −1.1, 0.0 σ), each equal to electrons made + removed + born outside the box; 673 … 2185 decays in the birth step |
| the same with steps along z | muons: energies 402.941 … 694.840 MeV, D√N = 1.36; largest angle 57.5880 mrad; birth points D√N = 0.99 with βγτ_π = 227.52, ξ to 3.7·10⁻³; 73 570 muons at z = 300, expected 73 248.0 (3.1 σ on the way; with 400 000 pions and two other seeds −0.02 σ and −1.8 σ: a fluctuation, not a bias). Chain: pions 26 770 (26 752.0), muons 66 860 (66 890.4), muon decays 6370 (6357.6) = 6300 electrons made + 60 removed (0.0094; 0.0106 ± 0.0013) + 10 born outside the box, at every step; 55 in the birth step |
| μ → e, all electrons kept (`time.vz_min = -1`): rest frame | 126 733 electrons; Michel spectrum x³(2 − x): D√N = 1.19; mean momentum 37.004 MeV/c, (7/20) m_μ = 36.980 ± 0.031; largest x = 1.00000; isotropy D√N = 0.65 |
| the same: laboratory spectrum against the boosted Michel distribution | D√N = 0.60; mean 185.12 MeV (reference 184.92), largest 522.16 MeV (limit γ(E*_max + βp*_max) = 522.97) |
| number of electrons against t; charge | 126 733 decays of 200 000 muons at t = 20, N(1 − exp(−t/(γτ))) = 126 424.1 (2.5 σ on the way); muons + decays = 200 000 at every step; charge of muons + electrons + removed products constant to 4·10⁻¹⁰ |
| default `time.vz_min = 10⁻³`: removed products | 1251 of 126 733 decays removed and logged with their charge: 0.00987, expected 0.00998 ± 0.00028; spectrum of the remaining 125 482 electrons against the cut reference: D√N = 0.59 |
| survival curve with 8 times larger steps (Δt = 2 = 0.1 γτ, 10 steps; the linearised probability Δt/(γτ) would give 5 % too many decays at the first step, 3 % at the end) | 126 563 decays at t = 20 against 126 424.1, 0.7 σ on the way (Δt = 0.25: 126 733, 2.5 σ); electrons in the beam = electrons made (125 246), 1317 removed = 0.01041 (0.00998 ± 0.00028) |
| steps along z, `time.vz_min = 0.8` | 128 000 decays at z = 20 (expected 127 925.8; 1.8 σ on the way); 10 698 removed = 0.08358, expected 0.08398 ± 0.00078; spectrum of the 117 302 electrons: D√N = 0.88, mean 200.47 MeV (200.14) |
| `decay_products = off` (pion and muon decks) | the same parents decay at the same steps (pions left 27 519, muons left 73 267 as with products); no daughter beams, no `decays.txt` |
| restart; 2 and 3 MPI ranks vs serial (pions, muons and electrons cross the rank boundary); 2 ranks with steps along z | restart bit-identical; particles and axis files bit-identical (the same parents decay into the same daughters), fields round-off |
| the decks on an RTX 5090 (CUDA 13) | muon deck: the same numbers as on the CPU in all three variants (126 733 decays; 1251 and 10 698 removed). Pion deck: the same muons (72 473 and 73 570, the same energy limits and angles); the later decays of these muons hit other macro-particles than on the CPU (6213 and 6379 instead of 6232 and 6370; expected 6142.7 and 6357.6; on the GPU too every decayed muon gives its electron: 6213 = 6157 + 56, 6379 = 6310 + 54 + 15), since the hash uses the bits of the muon state, which the boost rounds differently on the GPU; populations and charge balance pass the same checks |

**Planar geometry** (section 37; `planar_check.py`, references coded independently in Python: Green's functions
of ∂²/∂x² − 1 for walls (sinh; cosh for B_y, whose wall condition is ∂_xB_y = J_z) and for a periodic box (cosh), the local
linear laser wake, a scipy ODE for the 1D wake, finite-difference eigenvalues of the lattice):

| test | result |
|---|---|
| Linear wake of a Gaussian sheet beam (σ_x = 0.5, σ_ξ = 1, n_b = 10⁻⁴, analytic driver), Δx = Δξ = 0.01: symmetric box [0, 8], walls at ±8, periodic with period 16 | E_z 2.5·10⁻⁴, ψ 2.6·10⁻⁴, E_x − B_y 6.5·10⁻⁴, B_y 7.7·10⁻⁵ (all three boxes; the k_x = 0 part of the periodic wake comes from ⟨E_z⟩); B_y against (∂²_x − 1)B_y = ∂_xρ_b of linear theory; at n_b = 10⁻³ the errors are 10× larger (nonlinearity) |
| Same, stretched grid 0.004 → 0.05 | E_z 3.2·10⁻⁴, ψ 4.0·10⁻⁴, E_x − B_y 1.8·10⁻⁴, B_y 8.9·10⁻⁵ |
| Odd driver: electron sheet at x = 1, positron sheet at x = −1 (walls) | E_z 3.3·10⁻⁴, ψ 3.3·10⁻⁴, B_y 5.5·10⁻⁵; E_z on the mid-plane 1.1·10⁻⁴ of its maximum (the nonlinear asymmetry of electron and positron drivers) |
| Laser sheet: comb HG₀ (ω₀) + HG₁ (ω₀ − ω_p), a = 0.01, w = 2: the odd beat drives antiphase lobes; (∂²_ξ + 1)ψ = ⟨a²⟩/2 at every x | E_z at x = 0, ±1, 2 within 1.1·10⁻⁴ … 4.9·10⁻⁴ (Δx = 0.01; 1.5·10⁻³ at Δx = 0.02: transverse discretization, O(Δx²)) |
| Periodic box, uniform laser a₀ = 1.5 (1D limit) vs ψ'' = [(1 + ⟨a²⟩)/(1 + ψ)² − 1]/2 | mean E_z 6.9·10⁻⁵ (max E_z 0.571); E_z uniform in x to 3·10⁻¹² |
| Comb lines in HG₀, HG₁, HG₂ (matched slab) | envelope vs the analytic sum 1.5·10⁻¹⁴; power of each line = that of an HG₀ line of amplitude a_q to 10⁻⁶ |
| Two weak lines HG₀ (ω₀ − ω_p), HG₂ (ω₀ + ω_p) in the slab n = 1 + x²/64 (w = 4, Δx = 0.1): phase rates and beat slip vs the discrete dispersion relation with K = 1 + 2(2n + 1)/w² | slip −1.054·10⁻² vs −1.055·10⁻² ω_p, difference 4·10⁻⁶ (trapezoid and BDF2; 1·10⁻⁶ at Δx = 0.05: the transverse eigenvalue error) |
| The same two lines in a periodic box of one lattice period, n = 1 + sin²(πx/40), mode projections on the lattice eigenmodes (lines separated by their ξ wavenumbers) | slip −3.968·10⁻³ vs −3.970·10⁻³ ω_p (trapezoid), −3.927·10⁻³ vs −3.929·10⁻³ (BDF2): difference 1.6·10⁻⁶ |
| Periodic box with a laser (a₀ = 1), 3 MPI ranks vs serial; restart (laser + particle witness) | bit-identical |
| RZ path: quick suite with the planar code vs main | identical output (sections 12 and 26 differ from their stored references on main already) |

**Geometry xyz** (section 38; `xyz_check.py`; the linear reference is coded independently in Python: Fourier series in y and, for
every harmonic, the Green's function of ∂²/∂x² − (1 + k²) between walls):

| test | result |
|---|---|
| Runs uniform in y vs `planar`: blowout by a sheet beam (n_b = 2) and a laser sheet (a₀ = 1, 2 steps), every field at every y | ≤ 3·10⁻¹⁴ of the field scale (round-off) |
| Linear wake of an elliptic Gaussian bunch (σ_x = 0.5, σ_y = 1.5, σ_ξ = 1, n_b = 10⁻⁴), largest error over the box, Δx = 0.1 → 0.05 (Δξ = 0.04 → 0.02) | E_z 1.4·10⁻² → 3.5·10⁻³, ψ 1.6·10⁻² → 4.0·10⁻³, E_x − B_y 4.9·10⁻² → 1.3·10⁻², E_y + B_x 1.7·10⁻² → 4.3·10⁻³, B_x 9.0·10⁻⁴ → 2.5·10⁻⁴, B_y 4.2·10⁻³ → 1.0·10⁻³: second order, the error of the x grid; the same for a bunch centred at x = 1, y = −3 |
| Flat bunch (σ_x = 0.5, σ_y = 20) on a stretched x grid 0.015 → 0.15 | E_z 1.5·10⁻³, ψ 1.7·10⁻³, E_x − B_y 2.7·10⁻³, B_y 2.1·10⁻⁴ |
| The same, plane y = 0 vs `planar` for σ_y = 20 and 40 | ψ 1.6·10⁻³ and 4.1·10⁻⁴: falls as 1/σ_y², the physical effect of the finite length |
| `x_boundary = symmetric` vs `wall` (n_b = 1) | < 10⁻¹¹ |
| Round laser pulse, a₀ = 1.5, w₀ = 2, 20 steps (t = 40), vs RZ (Δx = 0.1, 96 planes in y; RZ twice finer), rms over r < 4 and 7.5 behind the head | E_z 7·10⁻³ (along x) and 2·10⁻³ (along y), ψ 8·10⁻⁴, transverse force 7·10⁻³ and 3·10⁻³, envelope 8·10⁻⁴ (max); 60 passive test particles, difference / change of position and momentum ≤ 4·10⁻³ |
| Strong blowout by a narrow round bunch, n_b = 10, σ_r = 0.3, vs RZ (Δr = 0.02), up to 5 behind the head | ψ 1.5·10⁻³, E_z 1.3·10⁻², transverse force 3·10⁻² (sheath with Δx = 0.1); every solve reaches the tolerance 10⁻⁶ in at most 5 iterations |
| Vacuum diffraction of an elliptic pulse, w_x = 2, w_y = 3, k₀ = 20, t = 40 (Rayleigh lengths 40 and 90), vs the exact solution | envelope 6.5·10⁻⁴ of the peak (max), w_y 3.2837 vs 3.2839 |
| Self-focusing of a 1 % ripple in y on a guided laser sheet, a₀ = 1, t = 200, with K = 5, 10, 21 harmonics | growth of the ripple ln(q/q₀) = 0.15887, 0.15890, 0.15890: independent of K |
| Free drift of a macro-particle bunch, Gaussian or flat top in y (10⁶ particles, ε_x = 1, ε_y = 5) vs σ² = σ₀² + (εt/γσ₀)² | σ_x 2.3·10⁻⁴, σ_y 6.3·10⁻⁴ (sampling); emittances constant to 10⁻⁹ |
| 3 MPI ranks vs serial (laser); restart with laser and particle bunch | bit-identical |
| RTX 5090 (CUDA 13) vs CPU: blowout by a bunch (n_b = 1) and laser a₀ = 1, 2 steps | all fields ≤ 2·10⁻¹³ |
| Speed, 201 × 64 nodes, K = 21, 2 particles per cell, one core of a Xeon E5-2697 v2 | 21 ms per slice (25 ms with a laser), 8 threads 5.4 times faster |

**Ionization, scattering, trapping and LASY files in geometry xyz** (section 39; `xyz_ion_check.py`; openPMD: section 10; `ctest -R laser_file`):

| test | result |
|---|---|
| No plasma, off-centre bunch between two walls (`planar` and `xyz`): y-averaged E_x vs the exact field between two plates | 5.4·10⁻⁴ of the peak (Δx = 0.05); E_x/n_b equal in all slices to 10⁻¹⁴ (before the correction the peak field was wrong by up to a factor of 2.7) |
| Field ionization of He by an elliptic bunch vs an independent ADK integration in the stored fields | ionized charge 4.8828·10⁻³ vs 4.8887·10⁻³ (−0.7 σ of the finite number of particles) |
| Laser ionization of N to N⁵⁺, polarization at 0.5 rad to x, vs a cycle-resolved ADK calculation and test particles | ⟨z⟩(ξ) within 0.030, final 5.0000; ⟨p⊥²⟩ of the new electrons 0.993 of the test particles; direction 0.5000 rad |
| Impact ionization of Ar by an elliptic 400 GeV proton bunch vs 1 − exp(−σ∫n_b) | total charge −6·10⁻⁴ (Gaussian), −4·10⁻⁴ (flat top in y); macro-particles −7.8·10⁻³, of which −8·10⁻³ is the bunch cut at 3σ |
| Electron-impact ionization of Xe (100 eV) vs Lotz's formula | ionized fraction at the end −2.7·10⁻³ (statistics) |
| Ionization losses of an elliptic pulse in H: laser energy vs the sum over the born electrons | −1.9638·10⁻³ vs −1.9670·10⁻³ (−1.6·10⁻³); without the losses the quiver energy is gained, +5·10⁻³ |
| Coulomb scattering in a slab \|y\| < 4, empty at the ends of the period, vs a uniform plasma in `planar` | growth of ⟨p_x²⟩, ⟨p_y²⟩: ratios within 1 % of 1 (statistics ~1 %) |
| Trapping in a wake uniform in y vs `planar` | same particles in every row; x, ξ, p to 10⁻¹² |
| Ionization injection (He, round driver and laser), 10 steps, vs RZ, Δξ = 0.04 → 0.02 (Δx = 0.03 → 0.02) | trapped charge 0.989 → 0.993 of RZ, ⟨γ⟩ 4.46 → 4.73 (RZ 4.75), σ_x 0.140 → 0.131 (RZ 0.13); H = γ − p_z − ψ of the first electrons conserved to 1.2·10⁻³ |
| LASY file of a round pulse one Rayleigh length before its focus, `thetaMode` and cartesian, vs RZ | envelope 3·10⁻⁷ (`thetaMode`) and 2.4·10⁻⁵ (cartesian file) of the peak at the start, 2·10⁻³ at the focus in a plasma of density 0.01 |
| The same in `ctest`: LG₀₁, elliptic pulse off centre from a cartesian E-field file, energy beyond the modes and odd in x | 2.2·10⁻³, 1.5·10⁻³ (vs the paraxial beams); both energies equal to the exact ones in all printed digits |
| openPMD files (uniform and native x) vs the native files: fields, charge state, laser, beam; serial and 2 MPI ranks (openPMD-api 0.17.1 with MPI, parallel HDF5 1.14.6) | round-off (5·10⁻¹⁵, 2·10⁻¹⁶); 2 and 3 ranks identical to serial |
| Restart; 3 MPI ranks vs serial (ionization, laser losses, trapped beam with beam loading) | bit-identical |
| RTX 5090 vs CPU: field and impact ionization of He | ionized charge identical (10⁻¹⁵) |

**MPI vs serial** (`validation/cmp_runs.py` compares every output file; serial runs with
`beams.xi_shape = ngp`, one OpenMP thread per rank, 2 cores; P = 3, 4 oversubscribed):

| case | ranks | result | time, serial → 2 ranks |
|---|---|---|---|
| witness gain (`gain.in`, 20 steps, 2000 slices) | 2 | all outputs **bit-identical** | 36.2 s → 20.5 s (1.77×) |
| ion motion (`pwfa_ion_motion.in`, mobile ions, 10 steps) | 2 | bit-identical | 14.2 s → 9.0 s |
| parsed profiles (z-dependent plasma, parsed beams) | 2 | bit-identical | |
| analytic offset driver, `modes = 1` | 2, 3, 4 | bit-identical | |
| hosing (`modes = 1`, Picard 3, quiet-start driver, 12 steps) | 2, 3 | identical to step 8; then fields 10⁻¹⁰, beam moments 5·10⁻⁹ | 87.5 s → 48.9 s (1.79×) |
| γ = 5 beam slipping 2 slices per step through all ranks + γ = 200 driver, mobile ions, `modes = 1`, 24 steps | 2, 3, 4 | fields 5·10⁻⁸, particles 4·10⁻⁹, beam moments 10⁻¹¹ | 41.8 s → 22.9 s (1.83×) |

Bit-identity is lost only when beam particles move between ranks: they are
appended to the receiving rank's arrays, so the summation order in the deposit
changes (round-off). The ideal pipeline speed-up for these runs is 1.83–1.92×.
A serial run with `ngp` instead of `linear` changes the witness energy gain by
6·10⁻⁹ (relative) and the local beam sources by particle-sampling noise.
The serial `linear` results are bit-identical to the version before MPI.

**Pinched witness with mobile hydrogen ions** (`examples/pwfa_ion_motion.in`).
The reference is a uniform grid with Δr = 0.00025 (N = 32000, 53 s per
sweep). In the witness the ion density on axis rises to 2.3 n₀, and the
focusing gradient at r = 0.01 is 0.88 instead of 0.5.

| grid | cells | sweep time | error n_i(0) | error W_r(r=0.01) | error W_r(r=0.03) | error E_z(0) |
|---|---|---|---|---|---|---|
| uniform 0.01 | 800 | 1.5 s | 26 % | 7.1 % | 1.6 % | 1.7 % |
| uniform 0.005 | 1600 | 3.1 s | 12 % | 2.5 % | 0.58 % | 0.47 % |
| **stretched 0.0005 → 0.01 → 0.05** | **512** | **1.1 s** | 5.3 % | **0.33 %** | **0.06 %** | **0.10 %** |

## 8. Examples

- `examples/blowout_basic.in`: single quasi-static solve of a blowout.
- `examples/flat_bunch.in`: geometry `xyz`. A flat electron bunch (σ_x = 0.3, 40 long in y with soft ends) on a
  stretched x grid, 20 steps (20 s on 12 cores).
- `examples/pwfa_ion_motion.in`: driver plus a strongly pinched,
  low-emittance witness with mobile ions (100 steps, a few minutes on
  2 cores).
- `examples/parsed_profiles.in`: all profiles from formulas.
  - plasma: a half-sine up-ramp, a parabolic channel and a finite column;
  - driver: trapezoidal current;
  - witness: energy chirp.

  It takes about 10 s for 20 steps on 2 cores.
- `examples/hosing.in`: `modes = 1`. A long flat-top electron driver,
  slightly tilted in x, drives a blowout; the tail centroid oscillation grows
  (electron hosing). Output includes per-slice centroids
  (`slices_driver_*.txt`). In the test run (120 steps, ~8 min on 2 cores)
  the tail centroid grows from 0.006 to 0.12 c/ω_p in about three betatron
  periods, while ⟨y⟩ stays at 10⁻¹⁴ thanks to `mirror_y`. See
  `validation/quarz_hosing.png`. It is a qualitative demonstration and has not
  been compared quantitatively with hosing theory.
- `benchmarks/muon_taper`: 500 MeV muons (`species = muon-`) behind a driver at c in a plasma
  with falling density that keeps them in the accelerating phase; the design tool, the decks for a
  linear wake and for a 5 nC, 8.5 kA electron driver at 10¹⁵ cm⁻³, and the comparison with the orbit
  equations (runs of 6 minutes on 8 cores each). Its README also shows what the head-density
  rule of the quasi-static box means for a slow witness, and the two ways around it: steps along z
  (`time.variable = z`) or a shifted table.
- **Cost of m = 1:** about 10× an axisymmetric run: 8 particles per ring,
  plus the extra field solves and Picard iterations (blowout test: 11 s vs
  1 s per sweep).
- `examples/awake_seeded_smi.in`: AWAKE-like seeded self-modulation of a
  long proton bunch (n₀ = 7·10¹⁴ cm⁻³, 6000 slices, Δt = 4 cm). It is set to
  3 steps; 250 steps give 10 m, in about 12 min on 2 cores. In a 16 m test
  run the on-axis wakefield 6 cm behind the seed grows from 5 MV/m to a peak
  of 240 MV/m at z ≈ 4 m and then decays. That is the expected SMI
  growth-and-saturation behaviour, but it has **not** been benchmarked
  quantitatively against LCODE.

- `examples/lwfa_laser.in`: laser wakefield acceleration with the envelope
  solver (0.8 µm, a0 = 4, k_p w0 = 4 matched, n0 = 10¹⁸ cm⁻³) and an external
  witness in the first bucket, 100 steps over 10.6 mm (about 1 min on
  2 cores; see the laser validation for results).

- `examples/awake_impact_ionization.in`: a 400 GeV proton bunch (3·10¹¹,
  σ_r = 0.2 mm, σ_z = 6 cm) in neutral argon (7·10¹⁴ cm⁻³), with impact ionization only
  (the bunch field is about 13 MV/m, far below tunnelling).
  - The ionized fraction grows along the bunch to 2.0·10⁻⁴ near the axis (mean over
    r < 0.3 c/ω_p at the tail). The analytic value σN/(2πσ_r²) is 1.9·10⁻⁴.
  - The total, 3.4·10¹⁰ electrons per metre, agrees with σ n_gas N (1.19·10⁻³ in code
    units) to 1 %.
  - The new electrons fall into the proton potential: the on-axis electron density
    reaches 100× the ionization density.

  It takes 4 s per step on 2 cores (7200 slices).
- `examples/lwfa_ionization.in`: the laser of `lwfa_laser.in` (a0 = 4) in neutral helium
  (5·10¹⁷ cm⁻³) with 1 % nitrogen.
  - He and N up to N⁵⁺ are ionized in the leading edge; N⁶⁺ and N⁷⁺ only about one
    c/ω_p before the peak.
  - About 1000 plasma electrons per step are trapped and removed (ionization
    injection), or followed as beam particles with `electrons.trap = 1`.
  - It takes 3.4 s per step on 2 cores. The plasma particle count is about three times
    that of the pre-ionized run.

- `examples/trojan_horse.in`: Trojan-horse injection. A rigid driver (n_b = 5, σ_r = 0.3)
  in hydrogen at 10¹⁷ cm⁻³ with 1 % neutral helium; a laser with a0 = 0.06, w0 = 8.4 µm
  inside the bubble ionizes the helium (`hel.trap = 1`).
  - About 750 electrons per step are converted at the rear of the bubble, γ ≈ 4.
  - The injection fades as the laser diffracts (z_R = 16.5 c/ω_p).
  - At t = 40 (0.67 mm) the trapped beam has 19 pC (0.246 e n₀ k_p⁻³), ⟨γ⟩ = 25 (rms 9),
    and ε_n = 0.05 c/ω_p.
  - It takes 0.5 s per step on 2 cores.

`validation/quarz_validation_summary.png` shows the pinched-witness grid
comparison, the blowout on the stretched grid, and the SMI run.

## 9. Relation to LCODE, limitations and road map

**Same approach as LCODE-2D:**

- quasi-static model, axisymmetric with `modes = 0`;
- plasma rings advanced in ξ;
- a beam that evolves with a large time step;
- mobile ions;
- radial and longitudinal plasma profiles;
- seeded long beams.

**Different from LCODE:**

- the field solver: explicit B⊥ (no iterations for m = 0), finite-element Laplacian on
  arbitrary radial nodes, all six field components, and the optional modes m = 1 … M (QPAD-like);
- the particle integrator (Adams–Bashforth);
- the beam pushers (Vay by default; HC/IMP and IMP with radiation reaction available).

**Not (yet) included:**

- Ionization:
  - trapped electrons (e.g. ionization injection) are removed, not followed. Converting
    them into beam particles would be the natural next step;
  - the ionization losses of the laser (`laser.ionization_losses`) are taken from the cycle-averaged energy
    density; the spectral shape of the absorption follows from the envelope only;
  - only tunnelling (ADK) is modelled: no barrier-suppression correction, no
    multiphoton regime (Keldysh γ > 1);
  - no collisional ionization by plasma electrons (no cascades) and no recombination;
  - impact ionization only for the first level. With M ≥ 1 the impact sources and
    `nz_<species>` are m = 0 only.
- Laser: the m ≥ 1 parts of the envelope (offset, tilted or elliptic lasers; laser hosing), the
  ∂²_t term, and Benedetti's phase correction for strongly red-shifted pulses. The laser drives the
  plasma m = 0 mode only, also with M ≥ 1.
- Noise-reduction options (LCODE's "noise reducer"); adaptive sub-slicing and radial
  smoothing of the plasma sources exist (§1).
- Adaptive Δξ.
- Beam macro-particle splitting.
- Transverse (r) decomposition: MPI splits only the ξ box. For a single
  time step (no pipelining possible) MPI therefore gives no speed-up.
- Dynamic load balancing between MPI ranks (the slice blocks are equal and fixed).

**Physics caveats:**

- A quasi-static code cannot follow trapped plasma electrons; they are
  removed (Δ < `delta_min` or γ/Δ > `max_qsa_factor`) and counted in the log, or, with
  `<species>.trap = 1`, converted into beam particles (ionization injection, §1).
- With M = 1, keep beam offsets small compared with the beam and
  bubble sizes; the m ≥ 2 content is dropped. For offsets comparable with the beam size (nonlinear
  hosing) raise M until the quantity of interest converges (e.g. the centroid amplitude of the tail).
  Use `nsym` > M or `analytic = 1` beams so that sampling noise does not seed spurious modes.
  In blowout hosing the beam's ξ-sampling noise seeds the instability: two seeds of the same beam differ by
  tens of % in the tail centroid, far more than M = 2 and M = 4 differ (≤ 1 %); compare M at a fixed seed and
  average over seeds for physics results.
- The wall conditions of the modes m ≥ 1 are Dirichlet, so R should be large compared
  with the bubble.
- The E_z spike at the closure of a strongly nonlinear bubble is
  resolution-dependent, as in every quasi-static code. Converge it with
  Δξ and h₀ if it matters.

## 10. Code map

| file | contents |
|---|---|
| `src/RadialGrid.*` | grid generators, hat-function volumes, device grid (binary-search `locate`) |
| `src/FieldSolver.*` | radial operators L₀, L₁, L₂ with χ, gradients |
| `src/SliceData.hpp`, `src/FieldStore.hpp` | mode layout of sources and fields |
| `src/Slab.*` | geometry xyz: transforms in y, tridiagonal solves per harmonic, conjugate gradients for B_x, B_y |
| `src/LaserXYZ.cpp` | geometry xyz: laser envelope (initial pulse, conjugate gradients per slice, diagnostics) |
| `src/Tridiag.*` | Thomas and PCR (one team) solvers |
| `src/PlasmaSpecies.*` | loading, mode deposits (sources, S₊), Adams–Bashforth push in ξ (with the ponderomotive force) |
| `src/Laser.*` | laser envelope solver (complex tridiagonal per slice), ponderomotive arrays, laser diagnostics |
| `src/Ionization.*` | element tables, ADK and cycle-averaged laser rates, Bethe impact cross-section; the ionization kernel is in `PlasmaSpecies.cpp` |
| `src/Beam.*` | beam loading, 2D deposit, push, decay in flight (with the muon of the pion decay), diagnostics |
| `src/Particles.hpp` | named beam particles: charge, mass, proper lifetime (PDG) |
| `src/Pushers.hpp` | Boris, Vay, Higuera–Cary and the two schemes of the IMP note (+ radiation reaction) |
| `src/Radiation.hpp` | stochastic radiation reaction: photon statistics, zero-inflated Gamma sampler of the step energy loss |
| `src/Simulation.*` | slice sweep, pipelined time loop, MPI messages, output |
| `src/Diagnostics.cpp` | energy balance along the box, plasma trajectories, lost beam particles, extrema on the axis |
| `src/Parallel.*` | thin MPI layer (point-to-point messages, offset file writes; serial stub without MPI) |
| `src/OpenPMDReader.*` | beam import from openPMD particle data (units, conventions; stub without openPMD-api) |
| `src/OpenPMDWriter.*`, `src/FieldTable.hpp` | openPMD output through openPMD-api (fields in thetaMode, beam particles; stub without openPMD-api) |
| `src/Parser.*` | function parser (compiler to a device-evaluable stack program), `my_constants` |
| `src/Profiles.*`, `src/Config.*` | density profiles, input parser |
| `tests/test_solvers.cpp`, `tests/test_pushers.cpp`, `tests/test_radiation.cpp`, `tests/test_parser.cpp`, `tests/test_profiles.cpp` | unit tests (run by `ctest`) |
| `validation/` | physics validation inputs and scripts |
| `tools/` | Python readers and plotting (optional; `quarz_read.head_first()` reorders fields from the head with s = −ξ); `convert_deck.py`: v1.0.0 decks and beam files → ξ = z − t; `quarz_gui.py` + `quarz_gui.html`: browser GUI (`quarz_machines.example.json`: clusters / remote hosts) |
| `skills/`, `tools/sync_skills.sh`, `tests/agent_skill.sh` | agent skills `quarz-setup`, `quarz-simulation` (section "Agent skill"), their generated copies and the test that keeps them in step with the code |

## Agent skill

QUARZ ships two skills in the open [Agent Skills](https://agentskills.io) format (`SKILL.md`), so that AI coding
agents (Claude Code, Codex, OpenCode, Cursor, Gemini CLI and others) can build the code and set up a run from a
physics problem stated in plain words:

```
npx skills add AlexMPukhov/QUARZ
```

or copy the folders `skills/quarz-setup` and `skills/quarz-simulation` into the skills directory of the agent
(Claude Code: `~/.claude/skills/`).

| skill | for |
|---|---|
| `quarz-setup` | clone, build (Kokkos, MPI, GPU), tests, how to run, where the output goes |
| `quarz-simulation` | is QUARZ the right code; dialogue with the user; the input in one page; rules for the grid, the box and the time step; checking an input (`scripts/check_input.sh`: a zero-step solve that fails on errors and on keys that were not read); reading the output; debugging |

The skills help the user run the code; they tell the agent not to modify the source. They cannot drift from the
code: `ctest -R agent_skill` checks their format, that the copied README sections and examples are current
(`sh tools/sync_skills.sh` regenerates them), that every input key they name exists in the code and in section 5,
and runs every example they ship. Details and the trial with a fresh agent: `docs/agent_skill.md`.

## Citing QUARZ

```bibtex
@article{Pukhov2026QUARZ,
  author        = {Pukhov, Alexander and Wilson, Thomas C.},
  title         = {{QUARZ}: a quasi-static particle-in-cell code with non-uniform radial grids for plasma wakefields},
  year          = {2026},
  eprint        = {2610.16910},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.16910}
}

@software{QUARZ_software,
  author    = {Pukhov, Alexander and Wilson, Thomas C.},
  title     = {{QUARZ}: Quasistatic Arbitrary-resolution {RZ} code},
  year      = {2026},
  version   = {2.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24531845},
  url       = {https://doi.org/10.5281/zenodo.24531845}
}
```

The concept DOI [10.5281/zenodo.23472094](https://doi.org/10.5281/zenodo.23472094) always resolves to the
latest version; cite the version DOI of the release you used.

QUARZ is a zero-touch code: all of its source code, tests and documentation were written by the AI
agent Claude (Anthropic), directed by A. Pukhov, who did not write a line of the code (see the paper).
