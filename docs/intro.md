# Rheology Constitutive Laws by Computing

**Stress, deformation and the classical constitutive equations of rheology, learned by computing in 32 executed Jupyter notebooks (16 chapters and 16 worked-solution notebooks).**

```{figure} images/stress_ellipsoid.gif
:name: fig-intro-hero
:width: 96%
:alt: Animation of the traction vector on a turning cut plane tracing the Lamé stress ellipse alongside Mohr's circle

**Chapter 1 in motion:** as a cut plane turns about a principal axis (principal stresses 4 and 1 kPa in the plane of the figure), the traction vector $\mathbf{t} = \mathbf{n}\cdot\mathbf{T}$ traces the Lamé stress ellipse while its normal and shear components trace Mohr's circle at angle $2\theta$.
```

Every constitutive law in rheology connects a stress to a deformation. This book builds the laws from the beginning and computes each of them with `rheoconst`, a compact NumPy package, so that every formula meets an independent check.

```{note}
**Relationship to Macosko (1994).** This project is based primarily on Professor Christopher W. Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)), here its Chapters 1 to 4 (see [Independent checks](errata_check.md)). It is an independent computational companion, not affiliated with or endorsed by the author or the publisher, and no text, figure or table of the textbook is reproduced.
```

## Where to start

- **Part I — Elastic solid & continuum foundations:** start with [Chapter 1 (the stress tensor)](../notebooks/part1_elastic_solid/01_stress_tensor.ipynb) through [Chapter 4 (torsion & inflation)](../notebooks/part1_elastic_solid/04_equations_of_motion.ipynb).
- **Part II — Viscous, shear-thinning, viscoplastic & non-isothermal liquids:** jump to [Chapter 5 (Newtonian kinematics)](../notebooks/part2_viscous_liquid/05_newtonian.ipynb), [Chapter 6 (generalised Newtonian channels)](../notebooks/part2_viscous_liquid/06_generalized_newtonian.ipynb), [Chapter 7 (yield stress)](../notebooks/part2_viscous_liquid/07_plastic.ipynb) or [Chapter 8 (viscous heating)](../notebooks/part2_viscous_liquid/08_energy_balance.ipynb).
- **Part III — Linear viscoelasticity & inverse spectra:** start at [Chapter 9 (Boltzmann superposition)](../notebooks/part3_linear_viscoelasticity/09_linear_viscoelastic.ipynb), [Chapter 10 (oscillation, creep & Kramers–Kronig)](../notebooks/part3_linear_viscoelasticity/10_material_functions.ipynb) and [Chapter 11 (Prony spectrum fitting)](../notebooks/part3_linear_viscoelasticity/11_spectrum_fitting.ipynb).
- **Part IV — Nonlinear viscoelasticity (integral & differential):** explore [Chapter 12 (overshoot & damping)](../notebooks/part4_nonlinear_viscoelasticity/12_nonlinear_phenomena.ipynb) through [Chapter 16 (Giesekus, PTT, Larson, White–Metzner & Johnson–Segalman)](../notebooks/part4_nonlinear_viscoelasticity/16_differential_models.ipynb).
- **Worked solutions & appendices:** [Worked Solutions 01–16](../solutions/part1_elastic_solid/01_solutions.ipynb) · [Notation](notation.md) · [Independent checks](errata_check.md) · [References](references.md).
- **Run interactively:** launch any chapter or worked-solution notebook in Google Colab through its top-of-page badge, or browse the source repository on [GitHub](https://github.com/ktwyw/rheology-constitutive-laws).

## Physics in motion

```{figure} images/startup_overshoot.gif
:name: fig-intro-overshoot
:width: 96%
:alt: Animation of start-up of shear of a single Giesekus mode across four Weissenberg numbers

**Chapter 16:** start-up of steady shear for a single Giesekus mode with $\alpha = 0.3$ across four Weissenberg numbers. Shear-stress overshoot grows and shifts to shorter times as $\mathrm{Wi}$ increases, while first normal-stress overshoot peaks at roughly twice the shear strain.
```

```{figure} images/lodge_memory.gif
:name: fig-intro-lodge
:width: 96%
:alt: Animation of uniaxial extensional strain hardening of a five-mode Lodge liquid synchronized with the deforming material element

**Chapter 14:** a five-mode Lodge rubber-like liquid stretched uniaxially at $\dot{\varepsilon} = 0.5\ \mathrm{s}^{-1}$. The transient extensional viscosity $\eta_E^+(t)$ departs upward from the linear Trouton envelope $3\eta^+(t)$ within the first unit of Hencky strain.
```

## Chapters and worked solutions

### Part I — The elastic solid

| Chapter | Worked solutions |
|---|---|
| [01. The stress tensor: tractions, pressure and principal stresses](../notebooks/part1_elastic_solid/01_stress_tensor.ipynb) | [Solutions 01](../solutions/part1_elastic_solid/01_solutions.ipynb) |
| [02. Finite deformation: the deformation gradient and the Finger tensor](../notebooks/part1_elastic_solid/02_finite_deformation.ipynb) | [Solutions 02](../solutions/part1_elastic_solid/02_solutions.ipynb) |
| [03. The neo-Hookean solid and the general elastic solid](../notebooks/part1_elastic_solid/03_neo_hookean.ipynb) | [Solutions 03](../solutions/part1_elastic_solid/03_solutions.ipynb) |
| [04. Equations of motion and boundary conditions: torsion and inflation](../notebooks/part1_elastic_solid/04_equations_of_motion.ipynb) | [Solutions 04](../solutions/part1_elastic_solid/04_solutions.ipynb) |

### Part II — The viscous liquid

| Chapter | Worked solutions |
|---|---|
| [05. The velocity gradient and the Newtonian liquid](../notebooks/part2_viscous_liquid/05_newtonian.ipynb) | [Solutions 05](../solutions/part2_viscous_liquid/05_solutions.ipynb) |
| [06. Generalised Newtonian liquids: shear thinning in tubes and slits](../notebooks/part2_viscous_liquid/06_generalized_newtonian.ipynb) | [Solutions 06](../solutions/part2_viscous_liquid/06_solutions.ipynb) |
| [07. Plastic behaviour: liquids with a yield stress](../notebooks/part2_viscous_liquid/07_plastic.ipynb) | [Solutions 07](../solutions/part2_viscous_liquid/07_solutions.ipynb) |
| [08. The energy balance: viscous heating and the temperature dependence of viscosity](../notebooks/part2_viscous_liquid/08_energy_balance.ipynb) | [Solutions 08](../solutions/part2_viscous_liquid/08_solutions.ipynb) |

### Part III — Linear viscoelasticity

| Chapter | Worked solutions |
|---|---|
| [09. The general linear viscoelastic model](../notebooks/part3_linear_viscoelasticity/09_linear_viscoelastic.ipynb) | [Solutions 09](../solutions/part3_linear_viscoelasticity/09_solutions.ipynb) |
| [10. Small-strain material functions: oscillation, creep and their interconversion](../notebooks/part3_linear_viscoelasticity/10_material_functions.ipynb) | [Solutions 10](../solutions/part3_linear_viscoelasticity/10_solutions.ipynb) |
| [11. Fitting a relaxation spectrum to data](../notebooks/part3_linear_viscoelasticity/11_spectrum_fitting.ipynb) | [Solutions 11](../solutions/part3_linear_viscoelasticity/11_solutions.ipynb) |

### Part IV — Nonlinear viscoelasticity

| Chapter | Worked solutions |
|---|---|
| [12. Nonlinear phenomena: normal stresses, shear thinning and extensional thickening](../notebooks/part4_nonlinear_viscoelasticity/12_nonlinear_phenomena.ipynb) | [Solutions 12](../solutions/part4_nonlinear_viscoelasticity/12_solutions.ipynb) |
| [13. The second-order fluid and the upper-convected Maxwell model](../notebooks/part4_nonlinear_viscoelasticity/13_second_order_ucm.ipynb) | [Solutions 13](../solutions/part4_nonlinear_viscoelasticity/13_solutions.ipynb) |
| [14. The Lodge rubber-like liquid](../notebooks/part4_nonlinear_viscoelasticity/14_lodge.ipynb) | [Solutions 14](../solutions/part4_nonlinear_viscoelasticity/14_solutions.ipynb) |
| [15. K-BKZ and damping functions: integral models for melts](../notebooks/part4_nonlinear_viscoelasticity/15_kbkz.ipynb) | [Solutions 15](../solutions/part4_nonlinear_viscoelasticity/15_solutions.ipynb) |
| [16. Differential models: Giesekus, Phan-Thien–Tanner and their relatives](../notebooks/part4_nonlinear_viscoelasticity/16_differential_models.ipynb) | [Solutions 16](../solutions/part4_nonlinear_viscoelasticity/16_solutions.ipynb) |

## Companion books

- **The Computational Rheology Trilogy:** [Volume I](https://github.com/ktwyw/computational-rheology-fundamentals) · [Volume II](https://github.com/ktwyw/computational-rheology-applied) · [Volume III](https://github.com/ktwyw/computational-rheology-advanced)
- **Measurement and microstructure companions:** [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing) (Macosko Ch. 5–8) · [rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids) (Macosko Ch. 10–11)
- **Polymer processing, soft matter and optimisation:** [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing) · [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods) · [engbayesopt](https://github.com/ktwyw/engbayesopt)

## Author and license

**Yanwei Wang** · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

Source repository: [github.com/ktwyw/rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws). Code is licensed under the [MIT License](https://github.com/ktwyw/rheology-constitutive-laws/blob/main/LICENSE); text, figures, animations and notebook outputs under [CC BY 4.0](https://github.com/ktwyw/rheology-constitutive-laws/blob/main/DATA_LICENSE.md).
