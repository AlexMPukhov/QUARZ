<!-- Generated from README.md (section 5) by tools/sync_skills.sh. Do not edit this copy. -->
# QUARZ input reference

Section numbers (§) refer to the README.md of https://github.com/AlexMPukhov/QUARZ.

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

