"""Stress balance and boundary conditions for elastic solids: rod torsion and tube/sphere inflation (Chapter 4).

A *model* is a strain-energy function ``model(i1, i2) -> (W, W1, W2)`` as in :mod:`rheoconst.elastic`.
In torsion the local deformation is a simple shear ``gamma = kappa r`` with the directions
(flow, gradient, neutral) = (theta, z, r).  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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
    a = as_real_float(a, "a")
    b = as_real_float(b, "b")
    order = as_int_param(order, "order", min_value=1)
    x, w = np.polynomial.legendre.leggauss(order)
    return (0.5 * (b - a) * x + 0.5 * (a + b)) + 0.0, (0.5 * (b - a) * w) + 0.0


def torsion_torque(kappa: float, R: float, model, order: int = 40) -> float:
    """Torque ``2 pi int_0^R r^2 T_theta_z dr`` on a rod of radius ``R`` twisted by ``kappa`` per length."""
    kappa = as_real_float(kappa, "kappa")
    R = as_real_float(R, "R", positive=True)
    order = as_int_param(order, "order", min_value=1)
    r, w = gauss_nodes(0.0, R, order)
    return float(2.0 * np.pi * np.sum(w * r**2 * shear(kappa * r, model)[0])) + 0.0


def torsion_force(kappa: float, R: float, model, order: int = 40) -> float:
    """Axial force on the ends of a twisted rod held at constant length, ``-pi int_0^R r (N1 - N2) dr``.

    A negative value means that the ends must be pushed together.  The lateral surface is free.
    """
    kappa = as_real_float(kappa, "kappa")
    R = as_real_float(R, "R", positive=True)
    order = as_int_param(order, "order", min_value=1)
    r, w = gauss_nodes(0.0, R, order)
    _, n1, n2 = shear(kappa * r, model)
    return float(-np.pi * np.sum(w * r * (n1 - n2))) + 0.0


def torsion_neo_hookean(kappa: float, R: float, G: float) -> tuple[float, float]:
    """Closed-form torque ``pi G kappa R^4/2`` and axial force ``-pi G kappa^2 R^4/4`` of a neo-Hookean rod."""
    kappa = as_real_float(kappa, "kappa")
    R = as_real_float(R, "R", positive=True)
    G = as_real_float(G, "G", positive=True)
    return float(0.5 * np.pi * G * kappa * R**4) + 0.0, float(-0.25 * np.pi * G * kappa**2 * R**4) + 0.0


def torsion_mooney_rivlin(kappa: float, R: float, C1: float, C2: float) -> tuple[float, float]:
    """Closed-form torque ``pi (C1 + C2) kappa R^4`` and axial force ``-pi (C1 + 2 C2) kappa^2 R^4/2``."""
    kappa = as_real_float(kappa, "kappa")
    R = as_real_float(R, "R", positive=True)
    C1 = as_real_float(C1, "C1")
    C2 = as_real_float(C2, "C2")
    return (
        float(np.pi * (C1 + C2) * kappa * R**4) + 0.0,
        float(-0.5 * np.pi * (C1 + 2.0 * C2) * kappa**2 * R**4) + 0.0,
    )


def torsion_radial_stress(r, kappa: float, R: float, model, order: int = 40):
    """Radial stress ``T_rr(r) = -int_r^R (N1 + N2)/r' dr'`` in a twisted rod with a free lateral surface."""
    kappa = as_real_float(kappa, "kappa")
    R = as_real_float(R, "R", positive=True)
    order = as_int_param(order, "order", min_value=1)
    scalar = np.ndim(r) == 0
    r_raw = as_real_array(r, "r")
    if np.any(np.abs(r_raw) > R * (1.0 + 1e-12)):
        raise ValueError("|r| must not exceed R")
    r_arr = np.atleast_1d(r_raw).ravel()
    out = np.empty_like(r_arr)
    for k, rk in enumerate(r_arr):
        rk_abs = min(abs(float(rk)), R)
        if rk_abs == R:
            out[k] = 0.0
            continue
        x, w = gauss_nodes(rk_abs, R, order)
        _, n1, n2 = shear(kappa * x, model)
        out[k] = -np.sum(w * (n1 + n2) / x)
    out = out.reshape(r_raw.shape) + 0.0
    return float(out) + 0.0 if scalar else out


def tube_pressure_thin(lam, model, H0: float, R0: float):
    """Inflation pressure of a thin-walled tube of fixed length at the hoop stretch ``lam`` (planar extension)."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    H0 = as_real_float(H0, "H0", positive=True)
    R0 = as_real_float(R0, "R0", positive=True)
    out = (planar(lam_arr, model)[0] * H0 / (R0 * lam_arr**2)) + 0.0
    return float(out) + 0.0 if np.ndim(lam) == 0 else out


def sphere_pressure_thin(lam, model, H0: float, R0: float):
    """Inflation pressure of a thin-walled sphere at the stretch ``lam`` (equibiaxial extension)."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    H0 = as_real_float(H0, "H0", positive=True)
    R0 = as_real_float(R0, "R0", positive=True)
    out = (2.0 * equibiaxial(lam_arr, model)[0] * H0 / (R0 * lam_arr**3)) + 0.0
    return float(out) + 0.0 if np.ndim(lam) == 0 else out


def tube_outer_radius(a: float, A: float, B: float) -> float:
    """Present outer radius of an incompressible fixed-length tube (reference radii ``A < B``, inner radius ``a``)."""
    a = as_real_float(a, "a", positive=True)
    A = as_real_float(A, "A", positive=True)
    B = as_real_float(B, "B", positive=True)
    if not (A < B):
        raise ValueError("require positive radii with 0 < A < B and a > 0")
    return float(np.hypot(np.sqrt(B - A) * np.sqrt(B + A), a)) + 0.0


def tube_pressure_thick(a: float, A: float, B: float, model, order: int = 40) -> float:
    """Inflation pressure of a thick-walled tube of fixed length, ``int_a^b (T_theta_theta - T_rr)/r dr``.

    ``A`` and ``B`` are the reference inner and outer radii and ``a`` the present inner radius.  A material ring
    of reference radius ``R'`` is at ``r = sqrt(R'^2 + a^2 - A^2)`` and has the hoop stretch ``r/R'``.
    """
    a = as_real_float(a, "a", positive=True)
    A = as_real_float(A, "A", positive=True)
    B = as_real_float(B, "B", positive=True)
    if not (A < B):
        raise ValueError("require positive radii with 0 < A < B and a > 0")
    order = as_int_param(order, "order", min_value=2)
    Rp, w = gauss_nodes(A, B, order)
    r2 = (Rp - A) * (Rp + A) + a * a
    lam = np.sqrt(r2) / Rp
    return float(np.sum(w * planar(lam, model)[0] * Rp / r2)) + 0.0


def tube_pressure_thick_neo_hookean(a: float, A: float, B: float, G: float) -> float:
    """Closed form for the neo-Hookean thick-walled tube: ``(G/2)[ln(la^2/lb^2) + lb^-2 - la^-2]``."""
    a = as_real_float(a, "a", positive=True)
    A = as_real_float(A, "A", positive=True)
    B = as_real_float(B, "B", positive=True)
    G = as_real_float(G, "G", positive=True)
    if not (A < B):
        raise ValueError("require positive radii with 0 < A < B and a > 0")
    c = (a - A) * (a + A)
    ua = c / (A * A)
    ub = c / (B * B)
    delta = ua * ((B - A) / B) * ((B + A) / B)
    return float(0.5 * G * (np.log1p(delta / (1.0 + ub)) + delta / ((1.0 + ua) * (1.0 + ub)))) + 0.0


def bisect(func, lo: float, hi: float, tol: float = 1e-13, max_iter: int = 200) -> float:
    """Root of ``func`` between ``lo`` and ``hi`` (opposite signs) by bisection."""
    lo = as_real_float(lo, "lo")
    hi = as_real_float(hi, "hi")
    tol = as_real_float(tol, "tol", non_negative=True)
    max_iter = as_int_param(max_iter, "max_iter", min_value=1)
    if lo > hi:
        lo, hi = hi, lo
    flo = as_real_float(func(lo), "func(lo)")
    fhi = as_real_float(func(hi), "func(hi)")
    if flo == 0.0:
        return float(lo) + 0.0
    if fhi == 0.0:
        return float(hi) + 0.0
    if np.sign(flo) * np.sign(fhi) > 0:
        raise ValueError("the function must change sign between lo and hi")
    span0 = hi - lo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = as_real_float(func(mid), "func(mid)")
        if fm == 0.0:
            return float(mid) + 0.0
        if np.sign(flo) * np.sign(fm) <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
        if hi - lo <= tol * max(abs(mid), 1e-15 * span0):
            break
    return float(0.5 * (lo + hi)) + 0.0
