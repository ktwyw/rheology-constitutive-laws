# Changelog

## 1.1.0 (2026-12-19)

Flagship continuum, viscoplastic, and viscoelastic upgrade bringing `rheoconst` and the 32-notebook MyST book to full parity with the *Computational Rheology Trilogy*, `rheometry-by-computing`, and `rheology-complex-fluids`.

- **Continuum & hyperelastic numerics (`rheoconst.stress`, `deformation`, `elastic`, `equilibrium`, `kinematics`):** eliminated hydrostatic $p^3$ cancellation in `principal_stresses` via deviatoric shifting; scaled `jacobi_eigh` tolerance by the deviatoric norm with overflow-proof `hypot` rotations; added cancellation-free near-identity $\mathbf{B} - \mathbf{I}$ and large-stretch SVD branches in `principal_stretches` and `hencky_strain`; added Higham determinantal scaling in `polar_decomposition`; fixed negative-shear ordering and principal angle in `shear_principal_stretches`; hardened `bisect` against float64 product underflow and `NaN` residuals; and added strict domain and shape validation across all hyperelastic and kinematic solvers.
- **Viscous, plastic & thermal numerics (`rheoconst.gnf`, `plastic`, `thermal`):** prevented `0 * inf` `NaN` at rest in `gnf.stress_tensor` and zero-wall-stress divisions in `tube_flow_rate`, `slit_flow_rate`, and `tube_power_law`; added dynamic log-bracket expansion in `rate_from_stress` and negative-velocity / shear-thickening support in `cross_flow_slit`; factored the Buckingham–Reiner double root near yield in `plastic.buckingham_reiner` and vectorized `plug_radius`; and added Kelvin, WLF Vogel-singularity, and Nahme–Griffith domain guards in `thermal`.
- **Linear & nonlinear viscoelastic numerics (`rheoconst.lve`, `matfunc`, `spectra`, `phenomena`, `convected`, `lodge`, `kbkz`, `differential`, `reference`):** introduced overflow-safe rational Maxwell kernels (`_maxwell_kernels`) and cancellation-free exponential moments; filtered zero-weight modes and switched `retardation_spectrum` to logit pole-offset bisection; fixed descending-frequency scaling, rank-deficient active-set `nnls`, and signed convex `l_curve_corner` in `spectra`; eliminated slow-rotation and rotated-extension structural branching, ill-conditioned `inv(B)` calls, and low-rate normal-stress cancellation in `kbkz`; added positive-definite conformation checks in `ucm_steady_stress` and boundary-inclusive `giesekus(1.0)` admissibility; rationalized `giesekus_shear_exact` and `giesekus_uniaxial_exact` across $0 \le \alpha \le 1$; and added automatic RK4 stability substepping for stiff multi-mode integration.
- **130-DPI pure-white animations & 180-DPI figures (`scripts/make_animations.py`, `docs/images/`):** regenerated `stress_ellipsoid.gif`, `startup_overshoot.gif`, and `lodge_memory.gif` at 130 DPI (`1092 x 474` px) with post-quantization pure-white `#ffffff` background pinning, `(a)` / `(b)` panel labels, and live readout pills; showcased all three animations on `docs/intro.md`; and resolved legend/curve overlaps, en-dashes, and `-0` stdout formatting across the executed notebooks and exported gallery PNGs.
- **MyST display-equation wrapping, TOC & bibliography polish:** wrapped 120 wide display equations into multi-line `\begin{aligned}` blocks fitting the 507 px MyST article column without horizontal scrollbars or clipped tags; percent-encoded parentheses in all 18 Elsevier `10.1016` DOI links; organized the 16 worked-solution notebooks into a dedicated `Worked Solutions` sidebar group and renamed `Reference` to `Appendices` in `myst.yml`; and expanded `tests/test_regressions.py` and `tests/test_notebooks.py`.

## 1.0.0 (2026-12-19)

First complete release: a companion book in 16 chapters to Chapters 1 to 4 of Macosko (1994), with worked solutions, the package `rheoconst`, three README animations and a table of independent checks of statements of the book.

- **Chapter 1** (The stress tensor: tractions, pressure and principal stresses): notebook, worked solutions (four exercises), module `rheoconst.stress`, tests.
- **Chapter 2** (Finite deformation: the deformation gradient and the Finger tensor): notebook, worked solutions (four exercises), module `rheoconst.deformation`, tests.
- **Chapter 3** (The neo-Hookean solid and the general elastic solid): notebook, worked solutions (four exercises), module `rheoconst.elastic`, tests.
- **Chapter 4** (Equations of motion and boundary conditions: torsion and inflation): notebook, worked solutions (four exercises), module `rheoconst.equilibrium`, tests.
- **Chapter 5** (The velocity gradient and the Newtonian liquid): notebook, worked solutions (four exercises), module `rheoconst.kinematics`, tests.
- **Chapter 6** (Generalised Newtonian liquids: shear thinning in tubes and slits): notebook, worked solutions (four exercises), module `rheoconst.gnf`, tests.
- **Chapter 7** (Plastic behaviour: liquids with a yield stress): notebook, worked solutions (four exercises), module `rheoconst.plastic`, tests.
- **Chapter 8** (The energy balance: viscous heating and the temperature dependence of viscosity): notebook, worked solutions (four exercises), module `rheoconst.thermal`, tests.
- **Chapter 9** (The general linear viscoelastic model): notebook, worked solutions (four exercises), module `rheoconst.lve`, tests.
- **Chapter 10** (Small-strain material functions: oscillation, creep and their interconversion): notebook, worked solutions (four exercises), module `rheoconst.matfunc`, tests.
- **Chapter 11** (Fitting a relaxation spectrum to data): notebook, worked solutions (four exercises), module `rheoconst.spectra`, tests.
- **Chapter 12** (Nonlinear phenomena: normal stresses, shear thinning and extensional thickening): notebook, worked solutions (four exercises), module `rheoconst.phenomena`, tests.
- **Chapter 13** (The second-order fluid and the upper-convected Maxwell model): notebook, worked solutions (four exercises), module `rheoconst.convected`, tests.
- **Chapter 14** (The Lodge rubber-like liquid): notebook, worked solutions (four exercises), module `rheoconst.lodge`, tests.
- **Chapter 15** (K-BKZ and damping functions: integral models for melts): notebook, worked solutions (four exercises), module `rheoconst.kbkz`, tests.
- **Chapter 16** (Differential models: Giesekus, Phan-Thien–Tanner and their relatives): notebook, worked solutions (four exercises), module `rheoconst.differential`, tests.
