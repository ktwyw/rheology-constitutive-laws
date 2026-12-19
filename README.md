<div align="center">

# Rheology Constitutive Laws by Computing

**Stress, deformation and the classical constitutive equations of rheology — the elastic solid, the viscous liquid, linear and nonlinear viscoelasticity — learned by computing in executed Jupyter notebooks.**

[![tests](https://github.com/ktwyw/rheology-constitutive-laws/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/rheology-constitutive-laws/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/rheology-constitutive-laws/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/rheology-constitutive-laws/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![executed notebooks](https://img.shields.io/badge/executed%20notebooks-32-orange)](#whats-inside)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<img src="docs/images/stress_ellipsoid.gif" width="720" alt="Animation: the traction vector on a plane that turns about a principal axis traces an ellipse, and the normal and shear stress on the plane trace Mohr's circle">

<p><em>Chapter 1: as a plane turns about a principal axis of the stress (principal stresses 4 and 1 kPa in the plane of the figure), the traction on it traces an ellipse and its normal and shear components trace Mohr's circle. Drawn by <code>scripts/make_animations.py</code> from the package.</em></p>

</div>

Every constitutive law in rheology connects a stress to a deformation. This book builds those laws from the beginning — the stress tensor, finite deformation, the neo-Hookean solid, the Newtonian and generalised Newtonian liquids, linear viscoelasticity, and the nonlinear integral and differential models of polymer rheology — and computes each with **`rheoconst`** (a compact NumPy package) in executed notebooks, so that every formula meets an independent check: a force balance, a finite-difference solution, an eigenvalue solver or a convergence study.

> **Based on.** This project is based primarily on Professor Christopher W. Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)), here Chapters 1 to 4 (the stress tensor, elastic solid, viscous liquid, linear and nonlinear viscoelasticity). It is an independent computational companion, not affiliated with or endorsed by the author or the publisher. No text, figure or table of the textbook is reproduced.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/rheology-constitutive-laws.git
cd rheology-constitutive-laws
pip install -e ".[notebooks]"
jupyter lab notebooks/part1_elastic_solid/01_stress_tensor.ipynb
```

Or browse the executed notebooks on the [book site](https://ktwyw.github.io/rheology-constitutive-laws/), or launch any chapter in Google Colab through the badge at its top.

## Status

Complete (release `1.1.0`). All 16 chapter notebooks and their 16 solution notebooks are executed in fresh kernels at 180 DPI, and every model is compared with an independent calculation. The book covers Chapters 1 to 4 of the textbook in 16 chapters; their contents are summarised under [Roadmap](#roadmap).

## What the checks show

[<img src="docs/images/ch01_fig3.png" width="720" alt="Chapter 1 checks: Jacobi convergence, nearly equal roots, invariants under rotation and cube torque">](docs/images/ch01_fig3.png)

*Chapter 1 checks: quadratic convergence of Jacobi rotations, accuracy of the closed-form roots for nearly equal principal stresses, invariance of the stress invariants under rotation, and the torque on a cube against the antisymmetric part of the stress.*

| Check | Model | Independent reference | Agreement |
|---|---|---|---|
| Cauchy formula (Ch. 1) | traction $\mathbf t=\mathbf n\cdot\mathbf T$, Eq. (1.5) | force balance on a tetrahedron by quadrature | $2\times10^{-14}$ |
| Symmetry of the stress (Ch. 1) | $T_{jk}=T_{kj}$, Eq. (1.8) | moment balance on a cube by Gauss quadrature | $3\times10^{-15}$ |
| Principal stresses (Ch. 1) | closed form, Eq. (1.16), and Jacobi rotations | LAPACK `eigh`, 200 random tensors | $1\times10^{-14}$ (both); Jacobi needs 2 to 4 sweeps |
| Invariants (Ch. 1) | $I$, $II$, $III$, Eq. (1.14) | 1000 random rotations of the axes | $3\times10^{-15}$ |
| Nearly equal roots (Ch. 1) | closed form against Jacobi | gap from $10^{-1}$ to $10^{-11}$ | closed form reaches $3\times10^{-8}$; Jacobi stays at $5\times10^{-15}$ |
| Deformation gradient of a twisted rod (Ch. 2) | closed form in Cartesian components | central differences of the motion, 200 points | second order, $3\times10^{-11}$ |
| Polar decomposition (Ch. 2) | Newton iteration, Eq. (2.5) | singular value decomposition (SciPy), 1000 gradients | $1\times10^{-14}$; 5 to 10 iterations |
| Meaning of the invariants (Ch. 2) | mean squares $I_B/3$ and $II_B/3$, Eq. (2.15) | Gauss quadrature over the sphere; random directions | $2\times10^{-16}$; statistical error with slope $-0.50$ |
| Frame indifference (Ch. 2) | $\mathbf C$ unchanged and $\mathbf B$ rotated by a later rotation | 1000 random gradients and rotations | $7\times10^{-15}$ |
| Small strain (Ch. 2) | $\mathbf B-\mathbf I=2\boldsymbol\epsilon$, Eq. (2.17) | random displacement gradients of decreasing size | order 2.000 |
| Stress from the strain energy (Ch. 3) | $\mathbf T=-p\mathbf I+2W_1\mathbf B-2W_2\mathbf B^{-1}$, Eq. (3.11) | numerical derivative of $W$ with respect to $\mathbf F$, 300 random deformations, four models | $8\times10^{-9}$ MPa; second order |
| Work of extension (Ch. 3) | strain energy $W$ of four models | Gauss quadrature of the engineering stress | $4\times10^{-15}$ |
| Cayley–Hamilton reduction (Ch. 3) | Eqs. (3.6) and (3.7) | 300 random Finger tensors | $4\times10^{-15}$ |
| Tensile modulus (Ch. 3) | $E=3G$, Eq. (3.4) | limit of four models at small strain | first order (Mooney–Rivlin, Ogden) or second order (neo-Hookean, Gent) |
| Mooney-plot fit (Ch. 3) | Eq. (3.17) | 500 synthetic data sets with 2 per cent error | $C_1=0.1499\pm0.0019$ (true 0.15), $C_2=0.0616\pm0.0042$ (true 0.06125) |
| Stress balance in torsion (Ch. 4) | pressure field from Eq. (4.9) | divergence of the Cartesian stress by finite differences, 500 points | $7\times10^{-13}$ MPa/mm against $8\times10^{-3}$ without it |
| Torque and axial force (Ch. 4) | closed forms, Eq. (4.11) | radial grid with the trapezoidal rule | second order, $1\times10^{-5}$ on 320 intervals |
| Thick-walled tube (Ch. 4) | closed form, Eq. (4.17) | Gauss quadrature of Eq. (4.16); grid of material shells | $9\times10^{-16}$; second order |
| Thin-wall formula (Ch. 4) | Eq. (4.12) at the mid-wall radius | thick-wall solution | second order in the thickness; 0.08 per cent at 10 per cent thickness |
| Pressure maximum of a balloon (Ch. 4) | $\lambda=7^{1/6}$, Eq. (4.14) | numerical maximum of the general formula | all printed digits |
| Accumulated deformation (Ch. 5) | $\mathbf F=\exp(\mathbf Lt)$ by a scaled series | SciPy matrix exponential; integration of $\dot{\mathbf F}=\mathbf L\cdot\mathbf F$ | $5\times10^{-13}$; $6\times10^{-12}$ |
| Rate of the Finger tensor (Ch. 5) | $\dot{\mathbf B}\to2\mathbf D$, Eq. (5.7) | difference quotient of $\mathbf B(t)$ | first order in $t$ |
| Superposed rotation (Ch. 5) | Newtonian stress from $\mathbf D$ alone | 200 random flows with added rotation and rotated axes | $2\times10^{-15}$ |
| Dissipation (Ch. 5) | $2\eta\mathbf D:\mathbf D$, Eq. (5.17) | power of the tractions on a cube by quadrature | $1\times10^{-15}$ |
| Extensional viscosities (Ch. 5) | $3\eta$, $6\eta$, $4\eta$ | tensor law with a free surface | exact |
| Tube flow of a Cross liquid (Ch. 6) | integral over the stress, Eq. (6.10) | finite-volume momentum balance with iterated viscosity | second order, $1\times10^{-5}$ on 400 cells |
| Tube flow of a power-law liquid (Ch. 6) | closed form, Eq. (6.11) | Gauss quadrature; finite volumes | all printed digits; $1\times10^{-5}$ |
| Wall shear rate from data (Ch. 6) | Eq. (6.12) with a numerical derivative | true rate of the model melt at the wall stress | second order, $9\times10^{-6}$ at 64 points per decade |
| Pressure flow with sideways shearing (Ch. 6) | quadrature with bisection for the drag stress | finite volumes for both velocity components | second order, $2\times10^{-5}$ |
| Tensor law (Ch. 6) | $\boldsymbol\tau=2\eta(\dot\gamma)\mathbf D$ | rotated axes, 200 random flows | $7\times10^{-16}$ |
| Bingham and Herschel–Bulkley tube flow (Ch. 7) | Eqs. (7.8) and (7.9) | Gauss quadrature of the general integral, 200 wall stresses | $3\times10^{-11}$ and $3\times10^{-13}$ |
| Regularised model (Ch. 7) | Papanastasiou law with increasing $a$ | Buckingham–Reiner equation | difference falls as $1/a$, $1\times10^{-5}$ at 100 s |
| Plug without a yield surface (Ch. 7) | plug radius $R\tau_y/\tau_w$, Eq. (7.6) | finite-volume solution with the regularised law | 3.43 against 3.40 mm at 1 per cent rate threshold (ideal Eq. 7.6: 3.33 mm) |
| Yield criterion (Ch. 7) | von Mises measure of the stress | rotated axes and added pressure, 200 flows | $9\times10^{-16}$ |
| Fits (Ch. 7) | Bingham and Casson fits | 300 synthetic data sets with 2 per cent error | $\tau_y=20.01\pm0.27$ and $20.01\pm0.32$ Pa (true 20) |
| Couette flow with viscous heating (Ch. 8) | exact solution, Eqs. (8.10) and (8.11) | finite differences for momentum and energy, Na from 0.1 to 1000 | second order; $6\times10^{-7}$ on 400 intervals |
| Overall energy balance (Ch. 8) | work of the moving plate | heat conducted into the plates (finite differences) | $1\times10^{-5}$ |
| Start-up (Ch. 8) | steady and adiabatic limits, Eqs. (8.10) and (8.13) | unsteady finite-difference solution | steady value to five digits; early rise within 0.3 per cent |
| Thermal runaway (Ch. 8) | $\lambda_c=3.5138$, Eq. (8.12) | numerical maximum over Na | four digits |
| Pressure-dependent viscosity (Ch. 8) | inlet pressure, Eq. (8.14) | numerical integration along the tube | $1\times10^{-11}$ |
| Stress for an arbitrary strain history (Ch. 9) | superposition sum; exact mode update, Eq. (9.8) | adaptive quadrature of Eq. (9.1) | second order; $1\times10^{-4}$ and $6\times10^{-6}$ on 3200 intervals |
| Differential and integral forms (Ch. 9) | superposition integral | implicit ODE solver for the mode equations | $2\times10^{-10}$ |
| Stress growth (Ch. 9) | $G=\mathrm d\eta^+/\mathrm dt$, Eq. (9.6) | numerical differentiation | $1\times10^{-3}$ at 100 points per decade |
| Double step strain (Ch. 9) | $\gamma_0[G(t)-G(t-t_1)]$ | superposition sum | $2\times10^{-5}$ of $\gamma_0G(0)$ |
| Discrete spectrum (Ch. 9) | modes equally spaced in the logarithm of the relaxation time | box spectrum with the exponential integral | 3 per cent with one mode per decade inside the window, 0.02 per cent with eight |
| Dynamic moduli (Ch. 10) | Eq. (10.2) | sinusoid fitted to a time-domain simulation; Fourier quadrature of the modulus | $10^{-3}$ with 400 steps per cycle; $10^{-13}$ |
| Energy per cycle (Ch. 10) | $\pi G''\gamma_0^2$, Eq. (10.4) | area of the simulated stress–strain loop | $6\times10^{-5}$ |
| Creep compliance (Ch. 10) | retardation spectrum, Eq. (10.8) | convolution identity by adaptive quadrature | $4\times10^{-16}$ |
| Creep by stepping (Ch. 10) | stress-controlled mode update | retardation spectrum | $3\times10^{-5}$ at 400 points per decade; order 1.5 |
| Kramers–Kronig (Ch. 10) | storage modulus, Eq. (10.2) | principal-value integral of the loss modulus, Eq. (10.10) | $3\times10^{-7}$ |
| Linear fit (Ch. 11) | least squares on relative deviations | noise-free moduli of a known five-mode spectrum | $2\times10^{-15}$ |
| Levenberg–Marquardt (Ch. 11) | own solver in logarithmic variables | known spectrum from a start wrong by factors of two; library trust-region solver on noisy data | $2\times10^{-15}$; relaxation times within $10^{-7}$ |
| Non-negative least squares (Ch. 11) | own active-set solver | library routine; optimality conditions | $3\times10^{-15}$; gradient $10^{-16}$ on the active set |
| Jacobian (Ch. 11) | analytic | central differences | second order in the step |
| Noise statistics (Ch. 11) | noise times $\sqrt{1-N/2M}$ | 300 synthetic data sets, 13 modes | 2.50 against 2.49 per cent |
| Start-up of shear (Ch. 12) | closed forms for shear stress and first normal stress difference | adaptive quadrature of Eq. (12.7) | $4\times10^{-16}$ |
| Low-rate limits (Ch. 12) | $\eta_0$ and $\Psi_{1,0}=2\eta_0^2J_e^0$, Eq. (12.6) | steady functions at a rate of 0.0000001 per second; dynamic moduli at low frequency | $3\times10^{-5}$ |
| Rate of stress growth (Ch. 12) | Eq. (12.8) | numerical time derivative of the stress | $2\times10^{-10}$ |
| Overshoot (Ch. 12) | maximum of the strain times the damping function, at 6.185 | scan of the start-up curve at five rates | 6.187 on the grid |
| Lodge–Meissner relation (Ch. 12) | ratio of first normal stress difference to shear stress equals the strain | ramp at ten million per second | $4\times10^{-5}$ at a strain of 0.5; 0.2 per cent at 10 |
| Uniaxial extension (Ch. 12) | Gauss–Legendre panels | adaptive quadrature; small-rate limit | $10^{-14}$ with six points; $10^{-5}$ |
| Upper-convected derivative (Ch. 13) | zero for the Finger tensor, Eq. (13.2) | finite differences along a mixed flow | $4\times10^{-9}$ |
| UCM integration (Ch. 13) | classical Runge–Kutta | closed solution in shear, Eq. (13.9); library solver in an unsteady mixed flow | at least fourth order; $4\times10^{-12}$ |
| Second-order limit (Ch. 13) | second-order fluid, Eq. (13.7) | steady UCM stress in an arbitrary flow scaled down in rate | difference of third order (2.97); from Newtonian of second order (2.01) |
| Rotating observer (Ch. 13) | rotated laboratory stress | UCM integrated with the velocity gradient of the rotating frame | $1\times10^{-9}$ (0.95 with the ordinary time derivative) |
| Fast deformation (Ch. 13) | neo-Hookean stress | shear of 2 imposed in 0.0002 relaxation times | $1\times10^{-4}$ |
| Integral and differential forms (Ch. 14) | trapezoidal memory integral, Eq. (14.3) | Runge–Kutta solution of the UCM modes in an unsteady flow | second order; $1\times10^{-5}$ on 800 intervals |
| Shear and extension (Ch. 14) | closed forms, Eqs. (14.6) and (14.8) | numerical memory integral | $2\times10^{-6}$ |
| Sudden deformation (Ch. 14) | neo-Hookean stress, Eq. (14.4) | fast ramp through the memory integral | $4\times10^{-5}$ |
| Elastic recoil (Ch. 14) | symmetrised eigenvector solution | retardation spectrum of Chapter 10; direct simulation at zero shear stress | $3\times10^{-8}$; $1\times10^{-3}$ |
| Energy balance (Ch. 14) | work done on the liquid | stored plus dissipated energy | $3\times10^{-9}$ |
| Start-up with a kernel (Ch. 15) | Gauss–Legendre panels, Eq. (15.6) | adaptive quadrature with a library matrix exponential, three flows and three kernels | $4\times10^{-14}$ |
| Known cases (Ch. 15) | Lodge kernel; two-exponential kernel | closed forms of Chapters 14 and 12 | $5\times10^{-15}$; $1\times10^{-7}$ |
| Lodge–Meissner relation (Ch. 15) | first normal stress difference over shear stress equals the strain | tensor evaluation after a step of 3, five kernels | six digits |
| Potential (Ch. 15) | Doi–Edwards kernel | finite differences of Currie's potential; integrability condition | $8\times10^{-11}$; the three empirical kernels have no potential |
| Orientation average (Ch. 15) | Currie's closed form | quadrature over the unit sphere | within 2.5 per cent in shear to a strain of 10 and in uniaxial extension |
| Steady state (Ch. 16) | Newton's method with continuation from rest | closed forms for the Giesekus, Johnson–Segalman and White–Metzner models; library root finder for the others | $4\times10^{-14}$ or better over six decades of rate; $2\times10^{-16}$ |
| Time integration (Ch. 16) | classical Runge–Kutta, 400 steps | adaptive library solver, start-up of shear for four models | $1\times10^{-8}$ or better; fourth order |
| Low rates (Ch. 16) | all models at a dimensionless rate of 0.001 | second-order fluid limits | first normal stress coefficient to five digits for five smooth models (0.9994 for White–Metzner); normal stress ratio equal to minus half the constant; Trouton ratio 3.002 to 3.003 |
| Step strain (Ch. 16) | integration through a fast ramp | closed-form damping functions of the Larson and Johnson–Segalman models, Eq. (16.8) | four digits |
| Spectrum (Ch. 16) | eight-mode Giesekus and Larson models | integral model of Chapter 12 in steady shear | viscosity within 14 and 8 per cent over five decades; extensional stress growth differs by up to a factor of ten |

Independent derivations and numerical checks of statements of Chapters 1 to 4 of Macosko (1994) are catalogued in [docs/errata_check.md](docs/errata_check.md).

## Gallery

All gallery panels are extracted from the executed 180-DPI chapter notebooks (`scripts/make_gallery.py`; the exported PNGs live in [`docs/images/`](docs/images)). The three animations are drawn from the package by `scripts/make_animations.py`.

<p align="center">
<img src="docs/images/startup_overshoot.gif" width="720" alt="Animation: start-up of shear of one Giesekus mode at four rates, shear stress and first normal stress difference"><br>
<em>Chapter 16: start-up of shear of one Giesekus mode (α = 0.3, assumed) at four dimensionless rates. The overshoot of the shear stress grows with the rate, and the first normal stress difference overshoots later.</em>
</p>

<p align="center">
<img src="docs/images/lodge_memory.gif" width="720" alt="Animation: a material element of a Lodge liquid is stretched at a constant rate while its extensional stress growth coefficient rises above the linear viscoelastic curve">
<br><em>Chapter 14: a five-mode Lodge liquid stretched at 0.5 s⁻¹. The stress growth coefficient leaves the linear viscoelastic curve within the first unit of Hencky strain: strain hardening without any nonlinear constant.</em>
</p>


<table align="center">
<tbody>
<tr>
  <td align="center"><a href="docs/images/ch01_fig1.png"><img src="docs/images/ch01_fig1.png" width="400" alt="Chapter 1, Figure 1.1"></a><br><sub>Ch. 1: rod: normal and shear stress against plane angle; extinction angle in shear</sub></td>
  <td align="center"><a href="docs/images/ch01_fig2.png"><img src="docs/images/ch01_fig2.png" width="400" alt="Chapter 1, Figure 1.2"></a><br><sub>Ch. 1: Mohr circles and the stress ellipsoid</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch01_fig3.png"><img src="docs/images/ch01_fig3.png" width="400" alt="Chapter 1, Figure 1.3"></a><br><sub>Ch. 1: checks: Jacobi convergence, nearly equal roots, invariants, cube torque</sub></td>
  <td align="center"><a href="docs/images/ch02_fig1.png"><img src="docs/images/ch02_fig1.png" width="400" alt="Chapter 2, Figure 2.1"></a><br><sub>Ch. 2: a sheared square and circle; principal stretches in simple shear</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch02_fig2.png"><img src="docs/images/ch02_fig2.png" width="400" alt="Chapter 2, Figure 2.2"></a><br><sub>Ch. 2: invariant map of the Finger tensor; stretch of material lines</sub></td>
  <td align="center"><a href="docs/images/ch03_fig1.png"><img src="docs/images/ch03_fig1.png" width="400" alt="Chapter 3, Figure 3.1"></a><br><sub>Ch. 3: tensile curves of four elastic models; shear and normal stresses</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch03_fig2.png"><img src="docs/images/ch03_fig2.png" width="400" alt="Chapter 3, Figure 3.2"></a><br><sub>Ch. 3: Mooney plot of synthetic rubber; prediction of equibiaxial extension</sub></td>
  <td align="center"><a href="docs/images/ch04_fig1.png"><img src="docs/images/ch04_fig1.png" width="400" alt="Chapter 4, Figure 4.1"></a><br><sub>Ch. 4: torsion of a rod: stress profiles, torque and axial force</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch04_fig2.png"><img src="docs/images/ch04_fig2.png" width="400" alt="Chapter 4, Figure 4.2"></a><br><sub>Ch. 4: inflation of tubes and spheres; thick-walled tube</sub></td>
  <td align="center"><a href="docs/images/ch05_fig1.png"><img src="docs/images/ch05_fig1.png" width="400" alt="Chapter 5, Figure 5.1"></a><br><sub>Ch. 5: stretch in shear and extension; stretching rate against direction</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch05_fig2.png"><img src="docs/images/ch05_fig2.png" width="400" alt="Chapter 5, Figure 5.2"></a><br><sub>Ch. 5: invariant map of the rate of deformation; a thread under constant force</sub></td>
  <td align="center"><a href="docs/images/ch06_fig1.png"><img src="docs/images/ch06_fig1.png" width="400" alt="Chapter 6, Figure 6.1"></a><br><sub>Ch. 6: viscosity models; velocity profiles in a tube</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch06_fig2.png"><img src="docs/images/ch06_fig2.png" width="400" alt="Chapter 6, Figure 6.2"></a><br><sub>Ch. 6: capillary flow curve of the model melt; flow enhancement by sideways shearing</sub></td>
  <td align="center"><a href="docs/images/ch07_fig1.png"><img src="docs/images/ch07_fig1.png" width="400" alt="Chapter 7, Figure 7.1"></a><br><sub>Ch. 7: flow curves of viscoplastic models; viscosity against stress</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch07_fig2.png"><img src="docs/images/ch07_fig2.png" width="400" alt="Chapter 7, Figure 7.2"></a><br><sub>Ch. 7: plug flow profiles; flow rate of the model paste in a pipe</sub></td>
  <td align="center"><a href="docs/images/ch08_fig1.png"><img src="docs/images/ch08_fig1.png" width="400" alt="Chapter 8, Figure 8.1"></a><br><sub>Ch. 8: temperature and velocity profiles in Couette flow with viscous heating</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch08_fig2.png"><img src="docs/images/ch08_fig2.png" width="400" alt="Chapter 8, Figure 8.2"></a><br><sub>Ch. 8: temperature rise and stress against the Nahme–Griffith number; stress maximum</sub></td>
  <td align="center"><a href="docs/images/ch09_fig1.png"><img src="docs/images/ch09_fig1.png" width="400" alt="Chapter 9, Figure 9.1"></a><br><sub>Ch. 9: relaxation modulus of a five-mode melt; stress growth and decay</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch09_fig2.png"><img src="docs/images/ch09_fig2.png" width="400" alt="Chapter 9, Figure 9.2"></a><br><sub>Ch. 9: stress for an arbitrary strain history; discretised box spectrum</sub></td>
  <td align="center"><a href="docs/images/ch10_fig1.png"><img src="docs/images/ch10_fig1.png" width="400" alt="Chapter 10, Figure 10.1"></a><br><sub>Ch. 10: storage and loss moduli and complex viscosity of a polyethylene melt</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch10_fig2.png"><img src="docs/images/ch10_fig2.png" width="400" alt="Chapter 10, Figure 10.2"></a><br><sub>Ch. 10: creep compliance; creep and recovery</sub></td>
  <td align="center"><a href="docs/images/ch11_fig1.png"><img src="docs/images/ch11_fig1.png" width="400" alt="Chapter 11, Figure 11.1"></a><br><sub>Ch. 11: synthetic moduli and fits on two grids; fitted spectra against the true spectrum</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch11_fig2.png"><img src="docs/images/ch11_fig2.png" width="400" alt="Chapter 11, Figure 11.2"></a><br><sub>Ch. 11: regularisation parameter; deviation against the number of modes</sub></td>
  <td align="center"><a href="docs/images/ch12_fig1.png"><img src="docs/images/ch12_fig1.png" width="400" alt="Chapter 12, Figure 12.1"></a><br><sub>Ch. 12: steady viscosity and first normal stress coefficient with the Cox–Merz and mirror rules</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch12_fig2.png"><img src="docs/images/ch12_fig2.png" width="400" alt="Chapter 12, Figure 12.2"></a><br><sub>Ch. 12: start-up of shear (overshoot) and of uniaxial extension (strain hardening)</sub></td>
  <td align="center"><a href="docs/images/ch13_fig1.png"><img src="docs/images/ch13_fig1.png" width="400" alt="Chapter 13, Figure 13.1"></a><br><sub>Ch. 13: start-up of shear and of uniaxial extension of the upper-convected Maxwell model</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch13_fig2.png"><img src="docs/images/ch13_fig2.png" width="400" alt="Chapter 13, Figure 13.2"></a><br><sub>Ch. 13: steady extensional viscosity; a stressed material turned rigidly</sub></td>
  <td align="center"><a href="docs/images/ch14_fig1.png"><img src="docs/images/ch14_fig1.png" width="400" alt="Chapter 14, Figure 14.1"></a><br><sub>Ch. 14: interrupted shear and elastic recoil of a Lodge liquid</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch14_fig2.png"><img src="docs/images/ch14_fig2.png" width="400" alt="Chapter 14, Figure 14.2"></a><br><sub>Ch. 14: start-up of uniaxial, biaxial and planar extension; normal stress of a Boger fluid</sub></td>
  <td align="center"><a href="docs/images/ch15_fig1.png"><img src="docs/images/ch15_fig1.png" width="400" alt="Chapter 15, Figure 15.1"></a><br><sub>Ch. 15: step-strain data and damping functions</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch15_fig2.png"><img src="docs/images/ch15_fig2.png" width="400" alt="Chapter 15, Figure 15.2"></a><br><sub>Ch. 15: steady shear and start-up of three extensional flows for several kernels</sub></td>
  <td align="center"><a href="docs/images/ch16_fig1.png"><img src="docs/images/ch16_fig1.png" width="400" alt="Chapter 16, Figure 16.1"></a><br><sub>Ch. 16: steady shear and extensional viscosity of one mode for seven models</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch16_fig2.png"><img src="docs/images/ch16_fig2.png" width="400" alt="Chapter 16, Figure 16.2"></a><br><sub>Ch. 16: start-up of shear and damping after a step strain</sub></td>
</tr>
</tbody>
</table>

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .               # pure-NumPy core package only
pip install -e ".[notebooks]"  # plus SciPy, Matplotlib, Pillow and JupyterLab execution tools
pip install -e ".[dev]"        # plus pytest, ruff and notebook validation tools
pip install -e ".[book]"       # plus Jupyter Book 2 (MyST)
pytest -q
```

## Quick start

```python
import numpy as np
from rheoconst import stress as st

# A stress state in kPa (the worked example of Chapter 1)
T = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, -1.0], [0.0, -1.0, 3.0]])
n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
t = st.traction(T, n)                        # force per area on the plane with normal n
sigma = st.principal_stresses(T)             # roots of the characteristic equation
print(t, sigma, st.invariants(T))
```

## What's inside

**Part I — The elastic solid**

| Chapter | Topics | Independent checks |
|---|---|---|
| [01. The stress tensor: tractions, pressure and principal stresses](notebooks/part1_elastic_solid/01_stress_tensor.ipynb) | traction on a plane, Cauchy formula, symmetry of the stress, pressure and extra stress, normal stress differences, invariants and principal stresses, Mohr circles, stress in shear flow and the extinction angle | force balance on a tetrahedron and moment balance on a cube (quadrature); closed-form roots against Jacobi rotations and LAPACK; invariants under random rotations |
| [02. Finite deformation: the deformation gradient and the Finger tensor](notebooks/part1_elastic_solid/02_finite_deformation.ipynb) | deformation gradient, incompressibility, polar decomposition, Finger and Cauchy–Green tensors, change of length and area, principal stretches in simple shear, invariants and their meaning, small-strain limit | finite-difference gradient of a twisted rod; Newton polar decomposition against the SVD; sphere averages by quadrature and random sampling; frame indifference for random rotations; second-order approach to small strain |
| [03. The neo-Hookean solid and the general elastic solid](notebooks/part1_elastic_solid/03_neo_hookean.ipynb) | neo-Hookean law, uniaxial extension and simple shear, normal stresses, Cayley–Hamilton reduction, strain-energy function, Mooney–Rivlin, Gent and Ogden models, Mooney plot, fitting and prediction | stress from numerical differentiation of the strain energy; work of extension by quadrature; Cayley–Hamilton identity for random tensors; small-strain limit; recovery of constants from synthetic data |
| [04. Equations of motion and boundary conditions: torsion and inflation](notebooks/part1_elastic_solid/04_equations_of_motion.ipynb) | continuity and momentum balance, stress balance, boundary conditions of motion and traction, membrane balance, torsion of a rod (torque and axial force), inflation of thin-walled tubes and spheres, pressure maximum, thick-walled tube | divergence of the stress field of a twisted rod by finite differences; torque and force on a radial grid; thick tube by Gauss quadrature and a shell grid; thin-wall limit; membrane balance on a hemisphere |

**Part II — The viscous liquid**

| Chapter | Topics | Independent checks |
|---|---|---|
| [05. The velocity gradient and the Newtonian liquid](notebooks/part2_viscous_liquid/05_newtonian.ipynb) | velocity gradient, accumulated deformation in steady flows, rate of deformation and vorticity, invariants and the general shear rate, weak and strong flows, Newton's law in tensor form, extensional viscosities, dissipation, a thread under constant force | matrix exponential against SciPy and an ODE solver; rate of the Finger tensor; indifference to superposed rotation; dissipation against the work of surface tractions on a cube; Runge–Kutta solution of a thinning thread |
| [06. Generalised Newtonian liquids: shear thinning in tubes and slits](notebooks/part2_viscous_liquid/06_generalized_newtonian.ipynb) | Reiner–Rivlin liquid and its vanishing first normal stress difference, generalised Newtonian liquid, power-law, Cross, Carreau–Yasuda and Ellis models, tube and slit flow for any viscosity function, wall shear rate from flow data, pressure flow with sideways shearing | finite-volume momentum balance with iterated viscosity against integrals over the stress; wall shear rate recovered from computed capillary data; two-component shear flow by quadrature and by finite volumes; Newtonian and power-law limits |
| [07. Plastic behaviour: liquids with a yield stress](notebooks/part2_viscous_liquid/07_plastic.ipynb) | Bingham model and the von Mises criterion, Herschel–Bulkley and Casson models, two-viscosity and Papanastasiou regularisation, plug flow in a tube, Buckingham–Reiner equation, whether a paste flows, dependence of the fitted yield stress on the range of data, viscosity depending on the third invariant | closed-form flow rates against quadrature; finite volumes with a regularised law approaching the Bingham limit; plug read from that solution; frame indifference of the yield criterion; recovery of constants from synthetic data |
| [08. The energy balance: viscous heating and the temperature dependence of viscosity](notebooks/part2_viscous_liquid/08_energy_balance.ipynb) | energy equation with dissipation, Brinkman and Nahme–Griffith numbers, exponential, Arrhenius and WLF temperature laws, pressure dependence, Couette flow with viscous heating (exact solution), thermal runaway at controlled stress, adiabatic heating, tube flow with pressure-dependent viscosity | finite-difference solution of the coupled momentum and energy equations against the exact solution; overall energy balance; unsteady start-up to the steady state; small-Na expansion; numerical integration of the pressure in a tube |

**Part III — Linear viscoelasticity**

| Chapter | Topics | Independent checks |
|---|---|---|
| [09. The general linear viscoelastic model](notebooks/part3_linear_viscoelasticity/09_linear_viscoelastic.ipynb) | Boltzmann superposition, relaxation modulus and memory function, Maxwell model, discrete and continuous relaxation spectra, stress growth and decay in steady shear, stress for an arbitrary strain history, three-dimensional form, time–temperature superposition | superposition sum and mode equations against adaptive quadrature and an implicit ODE solver; numerical derivative of the stress growth; double step strain; discretised box spectrum against the exponential integral |
| [10. Small-strain material functions: oscillation, creep and their interconversion](notebooks/part3_linear_viscoelasticity/10_material_functions.ipynb) | storage and loss moduli, loss tangent, complex viscosity, energy dissipated per cycle, terminal zone, creep compliance and retardation spectrum, steady-state compliance, creep recovery, convolution identity, Kramers–Kronig relation, approximate interconversion | time-domain simulation of oscillation and Fourier quadrature against the closed formulas; convolution identity between modulus and compliance; stress-controlled stepping against the retardation spectrum; Kramers–Kronig relation |
| [11. Fitting a relaxation spectrum to data](notebooks/part3_linear_viscoelasticity/11_spectrum_fitting.ipynb) | approximating form and error measure, linear least squares with fixed relaxation times, non-uniqueness and ill-conditioning, non-negative least squares, Tikhonov regularisation, discrepancy principle and L-curve, Levenberg–Marquardt fit of relaxation times, what a fitted spectrum predicts outside the window | exact recovery of a known spectrum from noise-free data; own non-negative least-squares and Levenberg–Marquardt solvers against library routines; analytic Jacobian against central differences; expected deviation over 300 noise realisations |

**Part IV — Nonlinear viscoelasticity**

| Chapter | Topics | Independent checks |
|---|---|---|
| [12. Nonlinear phenomena: normal stresses, shear thinning and extensional thickening](notebooks/part4_nonlinear_viscoelasticity/12_nonlinear_phenomena.ipynb) | Deborah and Weissenberg numbers, normal stress differences and their coefficients, shear thinning from strain softening, stress overshoot in start-up, exact low-rate limits, Cox–Merz rule, mirror rule, Lodge–Meissner relation, extensional thickening | closed forms for shear against adaptive quadrature; low-rate and long-time limits; an exact relation for the rate of stress growth; Lodge–Meissner relation recovered from a fast ramp; Gauss–Legendre quadrature for extension |
| [13. The second-order fluid and the upper-convected Maxwell model](notebooks/part4_nonlinear_viscoelasticity/13_second_order_ucm.ipynb) | why the stress needs a convected time derivative, upper- and lower-convected derivatives, second-order fluid in shear and extension, Criminale–Ericksen–Filbey equation, upper-convected Maxwell model and its three limits, start-up of shear and of uniaxial extension, unbounded extensional stress | Runge–Kutta integration against closed solutions and a library solver; steady stress from a linear system; order of the departure from the Newtonian and second-order fluids in an arbitrary flow; stress seen by a rotating observer; neo-Hookean limit of a fast deformation |
| [14. The Lodge rubber-like liquid](notebooks/part4_nonlinear_viscoelasticity/14_lodge.ipynb) | integral form of the upper-convected Maxwell model, temporary network picture, relative Finger tensor, accumulated strain for step and start-up histories, shear and three extensional flows, numerical memory integral for arbitrary flows, elastic recoil, stored energy, Oldroyd-B liquid and Boger fluids | numerical memory integral against the differential form in an unsteady three-dimensional flow and against closed forms in shear and extension; neo-Hookean response to a sudden deformation; recoil by eigenvectors, by direct simulation and from the retardation spectrum; energy balance of the network |
| [15. K-BKZ and damping functions: integral models for melts](notebooks/part4_nonlinear_viscoelasticity/15_kbkz.ipynb) | strain softening, K-BKZ equation, shear functions and the Lodge–Meissner relation, time–strain factorability, damping function from step strain, exponential and sigmoidal forms, kernels in two strain invariants, second normal stress difference, shear and uniaxial, biaxial and planar extension, Doi–Edwards kernel | Gauss–Legendre evaluation against adaptive quadrature in three flows; Lodge kernel and two-exponential kernel against the closed forms of Chapters 14 and 12; Lodge–Meissner relation for every kernel; existence of a potential; Currie's closed form against the orientation average |
| [16. Differential models: Giesekus, Phan-Thien–Tanner and their relatives](notebooks/part4_nonlinear_viscoelasticity/16_differential_models.ipynb) | Maxwell-type models with build-up and decay terms, Johnson–Segalman, White–Metzner, Larson, Giesekus and Phan-Thien–Tanner models, steady shear and extension, singular extension, start-up of shear, damping after a step strain, spectrum of modes, choice of a constitutive equation | Newton steady states against closed forms (Giesekus in shear and extension, Johnson–Segalman, White–Metzner) and a library root finder; Runge–Kutta integration against an adaptive library solver; second-order fluid limits at low rates; damping functions against closed forms; eight-mode sums against an integral model |

Executed worked solutions (64 exercises): [01](solutions/part1_elastic_solid/01_solutions.ipynb) · [02](solutions/part1_elastic_solid/02_solutions.ipynb) · [03](solutions/part1_elastic_solid/03_solutions.ipynb) · [04](solutions/part1_elastic_solid/04_solutions.ipynb) · [05](solutions/part2_viscous_liquid/05_solutions.ipynb) · [06](solutions/part2_viscous_liquid/06_solutions.ipynb) · [07](solutions/part2_viscous_liquid/07_solutions.ipynb) · [08](solutions/part2_viscous_liquid/08_solutions.ipynb) · [09](solutions/part3_linear_viscoelasticity/09_solutions.ipynb) · [10](solutions/part3_linear_viscoelasticity/10_solutions.ipynb) · [11](solutions/part3_linear_viscoelasticity/11_solutions.ipynb) · [12](solutions/part4_nonlinear_viscoelasticity/12_solutions.ipynb) · [13](solutions/part4_nonlinear_viscoelasticity/13_solutions.ipynb) · [14](solutions/part4_nonlinear_viscoelasticity/14_solutions.ipynb) · [15](solutions/part4_nonlinear_viscoelasticity/15_solutions.ipynb) · [16](solutions/part4_nonlinear_viscoelasticity/16_solutions.ipynb)

## The package (`rheoconst`)

The physics modules depend on **NumPy alone** (verified in CI by an isolated pure-NumPy wheel job); SciPy is imported lazily only in `rheoconst.reference`, and Matplotlib only by `rheoconst.plotting`.

| Module | Chapter | Purpose |
|---|---|---|
| `rheoconst.stress` | 1 | traction and Cauchy formula, symmetric and antisymmetric parts, pressure split, normal stress differences, invariants, closed-form and Jacobi principal stresses, rotations, Mohr extremes, principal axes in shear |
| `rheoconst.deformation` | 2 | standard deformation gradients, torsion of a rod, Finger and Cauchy–Green tensors, invariants, stretch and area ratio, Newton polar decomposition, principal stretches, small and Hencky strain, isochoric split |
| `rheoconst.elastic` | 3 | neo-Hookean, Mooney–Rivlin and Gent strain energies, stress from a strain energy, uniaxial, equibiaxial, planar and shear stresses, Ogden model in principal stretches, Mooney-plot fit, Cayley–Hamilton reduction |
| `rheoconst.equilibrium` | 4 | torque, axial force and radial stress of a twisted rod, closed forms for neo-Hookean and Mooney–Rivlin rods, inflation pressure of thin-walled tubes and spheres and of a thick-walled tube, Gauss nodes, bisection |
| `rheoconst.kinematics` | 5 | velocity gradients of standard flows, rate of deformation and vorticity, invariants of 2D, general shear rate, stretching rate, Newtonian stress, dissipation, flow-type parameter, matrix exponential, thread under constant force |
| `rheoconst.gnf` | 6 | power-law, Cross, Carreau–Yasuda and Ellis viscosities, generalised Newtonian and Reiner–Rivlin stress tensors, shear rate from stress by bisection, flow rate and velocity in tubes and slits, wall shear rate from data, slit flow with a sideways-moving wall |
| `rheoconst.plastic` | 7 | Bingham, Herschel–Bulkley and Casson flow curves and their inverses, Papanastasiou and two-viscosity forms, viscoplastic stress tensor, von Mises measure, plug radius, Buckingham–Reiner and Herschel–Bulkley tube flow, bottle and sagging criteria, Bingham and Casson fits, normalised third invariant |
| `rheoconst.thermal` | 8 | exponential, Arrhenius and WLF viscosity laws and conversion of their constants, Brinkman and Nahme–Griffith numbers, exact Couette flow with viscous heating, stress ratio, critical stress parameter, adiabatic temperature rise, inlet pressure with pressure-dependent viscosity |
| `rheoconst.lve` | 9 | discrete relaxation spectra: relaxation modulus, memory function, viscosity and mean relaxation times, stress growth and decay, stress for a sampled strain history by the superposition sum and by the exact mode update, discretisation of a continuous spectrum, time–temperature shift |
| `rheoconst.matfunc` | 10 | dynamic moduli, loss tangent and complex viscosity of a discrete spectrum, energy per cycle, fit of a sinusoid, retardation spectrum by bisection between the poles, creep and recoverable compliance, stress-controlled stepping, crossover frequencies, approximate interconversion, critical gel |
| `rheoconst.spectra` | 11 | kernel matrix and relative least-squares system for dynamic moduli, condition number, plain, non-negative (active-set) and Tikhonov-regularised fits, L-curve, Levenberg–Marquardt fit in logarithmic variables with analytic Jacobian, synthetic data with noise |
| `rheoconst.phenomena` | 12 | damping function, Weissenberg number, steady, start-up, cessation and step-strain shear functions of a factorable integral model in closed form, overshoot location, zero-shear normal stress coefficient, Cox–Merz, mirror and Laun rules, uniaxial start-up by quadrature |
| `rheoconst.convected` | 13 | upper- and lower-convected derivatives, second-order and Criminale–Ericksen–Filbey stresses, rate functions of the upper- and lower-convected Maxwell models, Runge–Kutta integration of one or several modes through a homogeneous flow, closed solutions in shear and uniaxial extension, steady stress from a linear system |
| `rheoconst.lodge` | 14 | deformation history from a velocity gradient, relative Finger tensor, numerical memory integral of the Lodge liquid, closed forms for step shear, start-up of shear and of extensional flows, constrained recoil from a symmetrised eigenproblem, Oldroyd-B functions, stored elastic energy |
| `rheoconst.kbkz` | 15 | kernels of factorable integral models (Lodge, two exponentials, sigmoidal, Wagner–Demarmels, Doi–Edwards with Currie's potential), strain measure, damping function and normal stress ratio in shear, start-up stress in any steady homogeneous flow by Gauss–Legendre quadrature, history integral, matrix exponential, damping function from step-strain data and one-parameter fits |
| `rheoconst.differential` | 16 | Maxwell-type differential models as rate functions (Maxwell, Giesekus, Phan-Thien–Tanner in exponential and linear form, Larson, White–Metzner, Johnson–Segalman), steady stress in any homogeneous flow by Newton's method with continuation from rest, steady shear and extensional material functions for a spectrum of modes, damping function after a step, closed forms for the Giesekus, Johnson–Segalman and White–Metzner models |
| `rheoconst.reference` | all | independent verification solvers used in the checks (SciPy eigenvalues, quadrature, ODE and boundary-value solvers, root finding, least squares, finite differences, Monte Carlo) |
| `rheoconst.plotting` | all | 180-DPI publication figure style, boxed axes with inward ticks, `panel_label`, `slope_triangle`, `figure`, `palette` and the colour set adapted from Josey et al., *Nature* 636, 635–639, 2024 |

## Repository layout

```text
rheoconst/            pure-NumPy physics modules + reference.py + plotting.py (Matplotlib)
notebooks/part1..4/   executed chapter notebooks (180 DPI, Colab-ready)
solutions/part1..4/   executed worked-solution notebooks (four exercises per chapter)
tests/                pytest chapter, regression and notebook hygiene suites
scripts/              180-DPI gallery extractor (make_gallery.py) and README animations (make_animations.py)
docs/                 MyST intro, notation dictionary, independent checks of Macosko (1994), verified references, images
.github/workflows/    3-OS x Python 3.10-3.14 CI, pure-NumPy wheel/sdist gates, lint, notebooks and Pages
myst.yml              Jupyter Book 2 configuration
```

## Companion books

**Rheology and polymer fluid mechanics series**

| Repository | Focus |
|---|---|
| [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) | *Computational Rheology Trilogy, Vol. I* — constitutive laws, channel flows, linear viscoelastic memory, Prony identifiability and inverse checks |
| [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied) | *Computational Rheology Trilogy, Vol. II* — frame-indifferent tensor models, Brownian dynamics, shear banding, yield-stress ADMM |
| [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced) | *Computational Rheology Trilogy, Vol. III* — viscoelastic PDEs, mixed and spectral elements, mesoscopic melts |
| **rheology-constitutive-laws** *(this repo)* | Stress, deformation and classical constitutive laws (following Macosko, 1994, Ch. 1–4) |
| [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing) | Rheological measurement, working equations, corrections and instrument dynamics (following Macosko, 1994, Ch. 5–8) |
| [rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids) | Suspensions, emulsions, colloids and polymeric liquids (following Macosko, 1994, Ch. 10–11) |

**Polymer processing and scientific computing companions**

- [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing): learning polymer extrusion and filament printing by computing.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods in soft matter.
- [engbayesopt](https://github.com/ktwyw/engbayesopt): Bayesian optimisation for engineering design and scientific discovery.

## Scope and limitations

- Ch. 1: small cuts of a continuum with no body couples; stress is symmetric; sign convention tension positive, T = −pI + τ; the closed-form roots lose accuracy to about 1e-8 when two roots nearly coincide (Jacobi rotations do not).
- Ch. 2: local description of one material point between two states; incompressible formulas need det F = 1; the small-strain tensor is second-order accurate and fails for finite rotations.
- Ch. 3: perfectly elastic, isotropic, incompressible solids; neo-Hookean adequate to stretches of about 1.5; Mooney–Rivlin constants fitted in tension do not predict biaxial extension.
- Ch. 4: static equilibrium without weight or inertia, far from the ends; equilibria are not tested for stability; thin-wall formulas are second-order accurate when the mid-wall radius is used.
- Ch. 5: incompressible Newtonian liquids; accumulated deformation by a matrix exponential needs a steady homogeneous flow; the flow-type parameter is not objective in general flows.
- Ch. 6: steady, fully developed, isothermal shear-dominated flows without wall slip; no normal stresses, memory or extensional thickening; the power law holds only in its fitted range.
- Ch. 7: ideal yield stress without creep, elasticity or thixotropy below yield; no wall slip; fitted constants hold only in the fitted range of shear rates.
- Ch. 8: Newtonian liquid with exponential temperature dependence, constant conductivity and heat capacity, isothermal walls and developed profiles; large computed temperature rises exceed the range of the viscosity law.
- Ch. 9: small strains only; no rate-dependent viscosity, normal stresses or strain hardening; a discrete spectrum is not unique and is reliable only inside the time window of the data.
- Ch. 10: linear range only; the zero-shear viscosity and the steady-state compliance are terminal quantities that need frequencies below the reciprocal of the longest relaxation time, or creep for several retardation times; conversions are unreliable near the ends of the data window.
- Ch. 11: a fitted discrete spectrum represents the data inside their window; its moduli and relaxation times are not material constants, and the viscosity and steady-state compliance extrapolated from it are unreliable unless the data reach the terminal zone.
- Ch. 12: numbers for one model melt (integral model with a two-exponential damping function); the second normal stress difference is zero in this model; the Cox–Merz and mirror rules are empirical; extension depends on an assumed invariant parameter.
- Ch. 13: the second-order fluid holds for slow, slowly varying flows only and has no memory in time; the upper-convected Maxwell model has constant viscosity and first normal stress coefficient, no second normal stress difference, and an extensional stress that is unbounded above half the reciprocal relaxation time.
- Ch. 14: the Lodge liquid is the multi-mode upper-convected Maxwell model and shares its limits (no shear thinning, no strain softening, no second normal stress difference, unbounded extensional stress); the ultimate recoil equal to half the normal stress ratio is a property of this model.
- Ch. 15: factorable kernels assume time–strain separability, which fails at short times for narrow-distribution entangled liquids; reversible damping overpredicts stresses after strain reversal; kernels fitted in shear and uniaxial extension are extrapolations in other flows.
- Ch. 16: nonlinear constants are assumed and must be fitted to nonlinear data; single modes give unrealistic high-rate slopes; models with a slip term oscillate in start-up and give negative stress after large steps; several models have no steady extension above a critical rate; molecular models are not covered.

## Roadmap

All 16 chapters are published. The book follows the textbook in 16 chapters. **Part I, the elastic solid (Ch. 1–4):** stress tensor; finite deformation; neo-Hookean and general elastic solids; equations of motion with tube inflation and torsion. **Part II, the viscous liquid (Ch. 5–8):** velocity gradient and the Newtonian liquid; generalised Newtonian models with pipe and slit flow; plastic behaviour and extensional thickening; balance equations with viscous heating. **Part III, linear viscoelasticity (Ch. 9–11):** the general linear model; small-strain material functions, interconversion and Kramers–Kronig relations; fitting the relaxation modulus. **Part IV, nonlinear viscoelasticity (Ch. 12–16):** nonlinear phenomena; the second-order fluid and the upper-convected Maxwell model; the Lodge integral equation; K-BKZ models with damping functions; Giesekus, PTT, White–Metzner and Johnson–Segalman models, with one synthetic liquid compared in all flows.

Corrections, additional textbook checks and suggestions are welcome through the [issue tracker](https://github.com/ktwyw/rheology-constitutive-laws/issues).

## Author

Yanwei Wang · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or `rheoconst` in teaching or research, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{wang2026rheoconst,
  author  = {Wang, Yanwei},
  title   = {Rheology Constitutive Laws by Computing},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/rheology-constitutive-laws}
}
```

## License

- **Code (`rheoconst/`, `tests/`, `scripts/`, notebook code cells):** [MIT License](LICENSE).
- **Text, figures and notebook outputs:** [CC BY 4.0](DATA_LICENSE.md). See [DATA_LICENSE.md](DATA_LICENSE.md) for third-party attribution (including the colour set adapted from Josey et al., *Nature* 636, 635–639, 2024).
