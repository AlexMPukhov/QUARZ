# Tapered plasma density for a slow, heavy witness (muons behind a driver at c)

A driver that moves at c leaves a wake with the phase velocity c. A 500 MeV muon (γ₀ = 5.73, 1 − β = 0.0153)
slips back in it by one plasma skin depth every 65 k_p⁻¹ and is out of the accelerating phase after a few
centimetres. If the plasma density falls along the path, the plasma wavelength grows and the accelerating phase
moves back with the muon: for a linear wake the phase is kept when n(z) ∝ 1/ζ(z)², ζ = distance of the muon
behind the driver.

This directory holds the tool that designs such a taper for QUARZ, the decks, and the comparison of the runs with
an independent model (ordinary differential equations for one muon on the axis). Units: n₀ = 10¹⁵ cm⁻³,
k_p⁻¹ = 168.05 µm, E₀ = mcω_p/e = 3.04 GV/m.

| file | content |
|---|---|
| `taper.py` | design of the taper, decks, model predictions, figures (numpy, scipy, matplotlib) |
| `lin_zstep.in`, `lin_shifted.in`, `lin_naive.in`, `lin_uniform.in` | linear wake, muon nine plasma periods behind the driver (written by `taper.py linear`) |
| `bubble_static.in` | static wake of the 2023 driver in a uniform plasma (run for 14 densities) |
| `mu_taper.in`, `mu_naive.in`, `mu_uniform.in` | 2023 parameters, muon in the first bucket (written by `taper.py design`) |
| `run.sbatch` | everything in one job (24 cores, about 15 minutes) |
| `fig_linear.png`, `fig_bubble.png` | results below |

The muons are test particles (`passive = 1`: no beam loading); they are the named particle `muon-`
(charge −1, mass 206.768 m_e, lifetime 2.197 µs, decay on). The drivers are rigid and move at c.

## 1. Where the plasma density is taken: head of the box or position of the witness

In the real plasma every layer oscillates with its own ω_p(z) after the driver has passed, so the wake phase at a
witness at z_w is that of a uniform plasma with the density **at the witness**, n(z_w). QUARZ is quasi-static: the
whole box is one plasma state with the density at the **head** of the box, n(z_h), z_h = z_w + L. The witness then
sees the wake phase k_p(z_h) ζ instead of k_p(z_w) ζ. For the taper that holds the phase Φ₀ = k_p ζ,

    δΦ = ζ (dk_p/dz) L = −Φ₀ (L/ζ) (1 − β)/β  ≈  −Φ₀ / (2γ²)      (L ≈ ζ).

The error does not depend on the length of the taper: it is there from the first step. It is small for a fast
witness or one close behind the driver, and large for a slow witness many periods behind.

Two remedies:

1. **Steps along z** (`time.variable = z`, `lin_zstep.in`): the slow variable of the run is z instead of t. A step is
   then the plane z = s; all slices of the box are the plasma layer at this plane at successive times, and the
   witness enters with the state it has when it arrives there. One density for the box is then exact, and the
   designed n(z) goes into the deck as it is. This is the consistent form (variables s = z, ξ = z − ct).
2. **Shifted table**, for runs that step in time: the table of the deck is the designed taper as a function of the
   **head position**, `plasma.z_table`: z_h → n_design(z_w(z_h)), z_w(z_h) from the design orbit (`*_shifted.in`,
   `mu_taper.in`). It is right at the witness only; the other slices (the driver) get a density that is off by the
   same small amount, which changes nothing for a rigid driver.

`*_naive.in` uses the designed n(z) as it is in a run that steps in time.

## 2. Linear wake, Φ₀ = 58.9 rad (ζ₀ = 9.90 mm): the test of the formula

Weak driver (n_b = 0.01 n₀, σ_r = σ_z = k_p⁻¹), muon at the phase Φ₀ = 18π + 3π/4 (accelerating and focusing for
μ⁻), E_z = −15.1 MV/m there. Taper over 2000 k_p⁻¹ = 33.6 cm: ζ 58.90 → 89.32 k_p⁻¹, n/n₀ = (ζ₀/ζ)²: 1 → 0.435.
Head → witness L = 63.9 k_p⁻¹: estimate δΦ = 58.9 · (63.9/58.9) · 0.01557 = 0.995 rad.

![linear case](fig_linear.png)

| deck | wake phase at the muon − Φ₀, start → end (rad): QUARZ | model | energy gain (MeV): QUARZ | model |
|---|---|---|---|---|
| designed n(z) as it is, steps along z (`time.variable = z`) | −0.021 → −0.020 | 0 → 0 | +4.81 | +4.91 |
| taper at the head position, shifted to the witness | −0.021 → −0.020 | 0 → 0 | +4.74 | +4.84 |
| designed n(z) as it is, steps in time | −0.991 → −0.756 | −0.978 → −0.743 | −0.76 | −0.68 |
| uniform density | −0.021 → +30.63 | 0 → +30.65 | −0.06 | −0.06 |

The phase is measured in the QUARZ fields (zero crossings of E_z on the axis); the model is the pair of equations
dζ/dt = 1 − β, dγ/dt = κβE_z with the linear wake (Green's function) of the density that the box has. The common
offset −0.02 rad is the nonlinear phase lag of the wake at n_b = 0.01 (it is −0.10 rad at n_b = 0.05) and is also
there in the uniform plasma. (The run along z covers 2000 k_p⁻¹ in z, slightly more than the 2000 k_p⁻¹ of time of
the others, hence the larger gain.) With steps along z, or with the shifted table, the muon gains energy steadily;
with the unshifted table in a run that steps in time it sits
1 rad off, outside the accelerating quarter, and loses energy. The slip follows the closed formula for a constant
gradient a = dγ/dz: (1/(2a))(1/γ₀ − 1/γ) = 30.19 k_p⁻¹; the design orbit, without the expansion in 1/γ², gives
30.42, QUARZ 30.42 (difference to the model below 5·10⁻³).

## 3. 2023 parameters: 5 nC, 8.5 kA electron driver at 10¹⁵ cm⁻³, 500 MeV μ⁻

Driver: electrons, 1 GeV, 5 nC, σ_z = 70 µm (peak current 8.55 kA), σ_r = 50 µm (**assumed here**; the 2023 slides
give charge, current and energy), rigid. It drives a blowout; in the first bucket E_z crosses zero 2.45 k_p⁻¹
behind the driver centre and the bubble closes at 5.42 k_p⁻¹. Position in the bucket: u = 0 at the zero of E_z,
u = 1 at the closure; a μ⁻ is accelerated and focused for 0 < u < 1. The muon starts at u = 0.5 (ζ₀ = 3.94 k_p⁻¹ =
0.66 mm, E_z = −0.42 E₀ = −1.29 GV/m; 500 MeV is taken as the kinetic energy).

The blowout wake is not a function of k_p ζ alone (the driver gets relatively stronger as the density falls), so the
taper comes from static QUARZ solves of the same driver at 14 densities (n/n₀ = 1 … 0.02): at every position the
density is chosen that keeps the muon at u = 0.5.

![2023 case](fig_bubble.png)

Over 1250 k_p⁻¹ = 21.0 cm (500 steps; the range of the density scan ends there):

| deck | u, start → end | energy gain, QUARZ | model | muons left | r.m.s. radius |
|---|---|---|---|---|---|
| taper (shifted to the witness) | 0.495 → 0.504 | +64.0 MeV | +63.9 MeV | 5000 of 5000 | 23 → 63 µm |
| designed n(z) used as it is | 0.467 → 0.496 | +59.6 MeV | +59.4 MeV | 5000 of 5000 | 23 → 64 µm |
| uniform density | 0.495 → out after 1.7 cm | +48 MeV at 2 cm, then lost | +45.7 MeV at 1.7 cm | defocused, r.m.s. 3.8 mm | |

- The taper is steep: the density falls to n₀/2 after 1.6 cm and to 0.024 n₀ after 21 cm (the muon slips by
  16.6 k_p₀⁻¹ = 2.8 mm, four times its initial distance from the driver). The gradient falls with it, from 1.29 GV/m
  to 0.08 GV/m; the mean is 0.30 GV/m. The constant-gradient formula with this mean gradient gives a slip of 17.2
  k_p⁻¹ (17.3 without the expansion in 1/γ²); QUARZ gives 16.6, because most of the energy is gained early.
- In uniform density the muon is at the closure after 1.7 cm, having gained 46 MeV; behind the bubble it is
  defocused and lost.
- Head-density rule here: the muon is close behind the driver (L = 5.9 … 22.5 k_p⁻¹), so the unshifted table gives
  the box a density 5 % … 3 % below the one at the muon: u starts at 0.47 instead of 0.50 and the energy gain is
  7 % lower. Small, but not zero. (This case was run with steps in time and the shifted table; a deck with
  `time.variable = z` is not included for it.)
- Decay: γτ = 12.6 µs for the muon, so 5.6·10⁻⁵ of the muons decay over 21 cm (0.3 macro-particles expected, none
  drawn). A pion of the same kinetic energy (γτ = 0.12 µs) would lose 0.6 %.
- The transverse size grows as n^(−1/4) (adiabatic change of the focusing): (1/0.024)^(1/4) = 2.5, as in the run.

The model curves are the same two equations with E_z interpolated in the static wakes; they are not independent of
QUARZ's field solver (section 2 is the independent test).

## 4. Cost, and what was not run

- Runs here: 500 steps each; 328 s (linear, 2240 slices) and 349 s (2023 case, 1940 slices) on 8 threads.
- Not included: the evolution of the driver (it is rigid here; a 1 GeV, 5 nC driver loses up to a third of its
  energy over 21 cm and its focusing changes as the density falls by a factor 40), beam loading by the muons, and
  the choice of the starting point in the bucket (u = 0.5 was taken; a start nearer the closure gives a higher
  field and a faster slip). With a particle driver the cost is the driver's betatron period: time step ≈ 10 ω_p⁻¹
  and 10⁶ macro-particles.
- AWAKE case (SPS proton driver, 10 m of plasma, unbunched 10 GeV muon or pion test beam): not run. Estimate: box
  of about 1000 k_p⁻¹ (5·10⁴ slices), 500–1000 steps: several hours on one node, less with MPI along ξ. For
  10 GeV muons 1/(2γ²) = 5.5·10⁻⁵: the slip over 10 m is 0.55 mm (2.8 k_p⁻¹ at 7·10¹⁴ cm⁻³), and the head-density
  phase error stays below 0.06 rad even 1000 rad behind the head.
