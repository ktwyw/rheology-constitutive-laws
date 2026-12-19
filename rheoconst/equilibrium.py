"""Stress balance and boundary conditions for elastic solids: torsion of a rod and inflation of tubes and spheres (Chapter 4).

A *model* is a strain-energy function ``model(i1, i2) -> (W, W1, W2)`` as in :mod:`rheoconst.elastic`.
In torsion the local deformation is a simple shear ``gamma = kappa r`` with the directions
(flow, gradient, neutral) = (theta, z, r).  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .elastic import equibiaxial, planar, shear

__all__ = [
    "gauss_nodes",
    "torsion_torque",
    "torsion_force",
    "torsion_neo_hookean",
    "torsion_mooney_rivlin",
    "torsion_radial_stress",
    "tube_pressure_thin",
    "sphere_pressure_thin",
    "tube_pressure_thick",
    "tube_pressure_thick_neo_hookean",
    "tube_outer_radius",
    "bisect",
]


def gauss_nodes(a: float, b: float, order: int = 40):
    """Gauss-Legendre nodes and weights on the interval ``[a, b]``."""
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def torsion_torque(kappa: float, R: float, model, order: int = 40) -> float:
    """Torque ``2 pi int_0^R r^2 T_theta_z dr`` on a rod of radius ``R`` twisted by ``kappa`` per length."""
    r, w = gauss_nodes(0.0, R, order)
    return float(2.0 * np.pi * np.sum(w * r**2 * shear(kappa * r, model)[0]))


def torsion_force(kappa: float, R: float, model, order: int = 40) -> float:
    """Axial force on the ends of a twisted rod held at constant length, ``-pi int_0^R r (N1 - N2) dr``.

    A negative value means that the ends must be pushed together.  The lateral surface is free.
    """
    r, w = gauss_nodes(0.0, R, order)
    _, n1, n2 = shear(kappa * r, model)
    return float(-np.pi * np.sum(w * r * (n1 - n2)))


def torsion_neo_hookean(kappa: float, R: float, G: float) -> tuple[float, float]:
    """Closed-form torque ``pi G kappa R^4/2`` and axial force ``-pi G kappa^2 R^4/4`` of a neo-Hookean rod."""
    return 0.5 * np.pi * G * kappa * R**4, -0.25 * np.pi * G * kappa**2 * R**4


def torsion_mooney_rivlin(kappa: float, R: float, C1: float, C2: float) -> tuple[float, float]:
    """Closed-form torque ``pi (C1 + C2) kappa R^4`` and axial force ``-pi (C1 + 2 C2) kappa^2 R^4/2``."""
    return np.pi * (C1 + C2) * kappa * R**4, -0.5 * np.pi * (C1 + 2.0 * C2) * kappa**2 * R**4


def torsion_radial_stress(r, kappa: float, R: float, model, order: int = 40) -> np.ndarray:
    """Radial stress ``T_rr(r) = -int_r^R (N1 + N2)/r' dr'`` in a twisted rod with a free lateral surface."""
    r = np.atleast_1d(np.asarray(r, float))
    out = np.empty_like(r)
    for k, rk in enumerate(r):
        x, w = gauss_nodes(rk, R, order)
        _, n1, n2 = shear(kappa * x, model)
        out[k] = -np.sum(w * (n1 + n2) / x)
    return out


def tube_pressure_thin(lam, model, H0: float, R0: float):
    """Inflation pressure of a thin-walled tube of fixed length at the hoop stretch ``lam`` (planar extension)."""
    lam = np.asarray(lam, float)
    return planar(lam, model)[0] * H0 / (R0 * lam**2)


def sphere_pressure_thin(lam, model, H0: float, R0: float):
    """Inflation pressure of a thin-walled sphere at the stretch ``lam`` (equibiaxial extension)."""
    lam = np.asarray(lam, float)
    return 2.0 * equibiaxial(lam, model)[0] * H0 / (R0 * lam**3)


def tube_outer_radius(a: float, A: float, B: float) -> float:
    """Present outer radius of an incompressible tube of fixed length with reference radii ``A < B`` and inner radius ``a``."""
    return float(np.sqrt(B**2 - A**2 + a**2))


def tube_pressure_thick(a: float, A: float, B: float, model, order: int = 40) -> float:
    """Inflation pressure of a thick-walled tube of fixed length, ``int_a^b (T_theta_theta - T_rr)/r dr``.

    ``A`` and ``B`` are the reference inner and outer radii and ``a`` the present inner radius.  A material ring
    of reference radius ``R'`` is at ``r = sqrt(R'^2 + a^2 - A^2)`` and has the hoop stretch ``r/R'``.
    """
    b = tube_outer_radius(a, A, B)
    r, w = gauss_nodes(a, b, order)
    lam = r / np.sqrt(r**2 - a**2 + A**2)
    return float(np.sum(w * planar(lam, model)[0] / r))


def tube_pressure_thick_neo_hookean(a: float, A: float, B: float, G: float) -> float:
    """Closed form for the neo-Hookean thick-walled tube: ``(G/2)[ln(la^2/lb^2) + lb^-2 - la^-2]``."""
    b = tube_outer_radius(a, A, B)
    la2, lb2 = (a / A) ** 2, (b / B) ** 2
    return 0.5 * G * (np.log(la2 / lb2) + 1.0 / lb2 - 1.0 / la2)


def bisect(func, lo: float, hi: float, tol: float = 1e-13, max_iter: int = 200) -> float:
    """Root of ``func`` between ``lo`` and ``hi`` (opposite signs) by bisection."""
    flo, fhi = func(lo), func(hi)
    if flo * fhi > 0:
        raise ValueError("the function must change sign between lo and hi")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = func(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
        if hi - lo <= tol * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)
