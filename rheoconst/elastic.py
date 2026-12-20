"""Isotropic, incompressible elastic solids at large deformation (Chapter 3).

The total stress is ``T = -p I + 2 W1 B - 2 W2 B^-1`` where ``W1`` and ``W2`` are the derivatives of the
strain-energy function ``W(I_B, II_B)`` with respect to the two invariants of the Finger tensor ``B``.  A *model*
is a function ``model(i1, i2) -> (W, W1, W2)``; the neo-Hookean, Mooney-Rivlin and Gent models are provided, and
the Ogden model is written with the principal stretches.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_real_array, as_real_float
from .deformation import finger, invariants, simple_shear

__all__ = [
    "neo_hookean",
    "mooney_rivlin",
    "gent",
    "extra_stress",
    "cauchy_stress",
    "uniaxial",
    "equibiaxial",
    "planar",
    "shear",
    "ogden_energy",
    "ogden_principal",
    "ogden_uniaxial",
    "ogden_equibiaxial",
    "ogden_shear_modulus",
    "fit_mooney_rivlin",
    "cayley_hamilton_residual",
    "rivlin_cube",
]


def neo_hookean(i1, i2, G: float):
    """Neo-Hookean model ``W = G (I_B - 3)/2``: returns ``(W, W1, W2)``."""
    G = as_real_float(G, "G", positive=True)
    scalar = np.ndim(i1) == 0 and np.ndim(i2) == 0
    i1_b, _ = np.broadcast_arrays(as_real_array(i1, "i1"), as_real_array(i2, "i2"))
    w = (0.5 * G * (i1_b - 3.0)) + 0.0
    w1 = (0.5 * G * np.ones_like(i1_b)) + 0.0
    w2 = np.zeros_like(i1_b) + 0.0
    if scalar:
        return float(w) + 0.0, float(w1) + 0.0, float(w2) + 0.0
    return w, w1, w2


def mooney_rivlin(i1, i2, C1: float, C2: float):
    """Mooney-Rivlin model ``W = C1 (I_B - 3) + C2 (II_B - 3)``: returns ``(W, W1, W2)``."""
    C1 = as_real_float(C1, "C1")
    C2 = as_real_float(C2, "C2")
    scalar = np.ndim(i1) == 0 and np.ndim(i2) == 0
    i1_b, i2_b = np.broadcast_arrays(as_real_array(i1, "i1"), as_real_array(i2, "i2"))
    w = (C1 * (i1_b - 3.0) + C2 * (i2_b - 3.0)) + 0.0
    w1 = (C1 * np.ones_like(i1_b)) + 0.0
    w2 = (C2 * np.ones_like(i2_b)) + 0.0
    if scalar:
        return float(w) + 0.0, float(w1) + 0.0, float(w2) + 0.0
    return w, w1, w2


def gent(i1, i2, G: float, Jm: float):
    """Gent model ``W = -(G Jm/2) ln(1 - (I_B - 3)/Jm)`` with the limit ``I_B - 3 < Jm``: returns ``(W, W1, W2)``."""
    G = as_real_float(G, "G", positive=True)
    Jm = as_real_float(Jm, "Jm", positive=True)
    scalar = np.ndim(i1) == 0 and np.ndim(i2) == 0
    i1_b, _ = np.broadcast_arrays(as_real_array(i1, "i1"), as_real_array(i2, "i2"))
    x = (i1_b - 3.0) / Jm
    if np.any(x >= 1.0):
        raise ValueError("I_B - 3 must stay below the limiting value Jm")
    w = (-0.5 * G * Jm * np.log1p(-x)) + 0.0
    w1 = (0.5 * G / (1.0 - x)) + 0.0
    w2 = np.zeros_like(i1_b) + 0.0
    if scalar:
        return float(w) + 0.0, float(w1) + 0.0, float(w2) + 0.0
    return w, w1, w2


def extra_stress(F, model) -> np.ndarray:
    """Stress without the pressure term, ``2 W1 B - 2 W2 B^-1``, for a volume-preserving ``F``."""
    F_arr = as_real_array(F, "F", shape=(3, 3))
    sign, logdet = np.linalg.slogdet(F_arr)
    if sign <= 0.0:
        raise ValueError("extra_stress requires a volume-preserving (3, 3) deformation gradient (det F = 1)")
    atol = min(1e-2, max(1e-9, 1e-13 * float(np.linalg.cond(F_arr))))
    if not np.isclose(logdet, 0.0, atol=atol):
        raise ValueError("extra_stress requires a volume-preserving (3, 3) deformation gradient (det F = 1)")
    B = finger(F_arr)
    Finv = np.linalg.inv(F_arr)
    Binv = Finv.T @ Finv
    i1 = float(np.trace(B))
    i2 = float(np.trace(Binv))
    _, w1, w2 = model(i1, i2)
    return (2.0 * float(w1) * B - 2.0 * float(w2) * Binv) + 0.0


def cauchy_stress(F, model, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 W1 B - 2 W2 B^-1``."""
    p_val = as_real_float(p, "p")
    return (-p_val * np.eye(3) + extra_stress(F, model)) + 0.0


def uniaxial(lam, model):
    """Uniaxial extension: true stress ``T11 - T22`` and engineering stress (force per reference area)."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    dm1 = lam_arr - 1.0
    i1, i2 = lam_arr**2 + 2.0 / lam_arr, 2.0 * lam_arr + lam_arr**-2.0
    _, w1, w2 = model(i1, i2)
    stretch_diff = (dm1 * (lam_arr * (lam_arr + 1.0) + 1.0)) / lam_arr
    true = (2.0 * (w1 + w2 / lam_arr) * stretch_diff) + 0.0
    eng = (true / lam_arr) + 0.0
    if np.ndim(lam) == 0:
        return float(true) + 0.0, float(eng) + 0.0
    return true, eng


def equibiaxial(lam, model):
    """Equibiaxial extension: true stress ``T11 - T33`` and engineering stress in each stretched direction."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    dm1 = lam_arr - 1.0
    i1, i2 = 2.0 * lam_arr**2 + lam_arr**-4.0, lam_arr**4 + 2.0 / lam_arr**2
    _, w1, w2 = model(i1, i2)
    stretch_diff = (dm1 * (lam_arr + 1.0) * (lam_arr**4 + lam_arr**2 + 1.0)) / lam_arr**4
    true = (2.0 * (w1 + w2 * lam_arr**2) * stretch_diff) + 0.0
    eng = (true / lam_arr) + 0.0
    if np.ndim(lam) == 0:
        return float(true) + 0.0, float(eng) + 0.0
    return true, eng


def planar(lam, model):
    """Planar extension (direction 3 held): ``T11 - T22`` and ``T33 - T22`` (the stress that holds the width)."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    dm1 = lam_arr - 1.0
    i1 = lam_arr**2 + lam_arr**-2.0 + 1.0
    _, w1, w2 = model(i1, i1)
    s1 = (2.0 * (w1 + w2) * (dm1 * (lam_arr + 1.0) * (lam_arr**2 + 1.0) / lam_arr**2)) + 0.0
    s2 = (2.0 * (w1 + w2 * lam_arr**2) * (dm1 * (lam_arr + 1.0) / lam_arr**2)) + 0.0
    if np.ndim(lam) == 0:
        return float(s1) + 0.0, float(s2) + 0.0
    return s1, s2


def shear(gamma, model):
    """Simple shear: shear stress and first and second normal stress differences ``(T12, N1, N2)``."""
    g = as_real_array(gamma, "gamma")
    i1 = 3.0 + g**2
    _, w1, w2 = model(i1, i1)
    t12 = (2.0 * (w1 + w2) * g) + 0.0
    n1 = (2.0 * (w1 + w2) * g**2) + 0.0
    n2 = (-2.0 * w2 * g**2) + 0.0
    if np.ndim(gamma) == 0:
        return float(t12) + 0.0, float(n1) + 0.0, float(n2) + 0.0
    return t12, n1, n2


def _check_ogden_params(mu, alpha) -> tuple[np.ndarray, np.ndarray]:
    mu_arr = as_real_array(mu, "mu", ndim=1, min_size=1)
    al_arr = as_real_array(alpha, "alpha", ndim=1, min_size=1)
    if mu_arr.size != al_arr.size:
        raise ValueError("mu and alpha must be non-empty 1D sequences of equal length")
    if np.any(al_arr == 0.0):
        raise ValueError("mu and alpha must be finite and alpha must be non-zero")
    return mu_arr, al_arr


def ogden_energy(lams, mu, alpha) -> float | np.ndarray:
    """Ogden strain energy ``sum_p (mu_p/alpha_p)(l1^a + l2^a + l3^a - 3)`` for principal stretches ``lams``."""
    lams_arr = as_real_array(lams, "lams", positive=True)
    if lams_arr.ndim == 0 or lams_arr.shape[-1] != 3:
        raise ValueError("lams must have 3 principal stretches along the last axis")
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    log_lams = np.where(np.abs(lams_arr - 1.0) < 0.5, np.log1p(lams_arr - 1.0), np.log(lams_arr))
    val = sum((m / a) * np.sum(np.expm1(a * log_lams), axis=-1) for m, a in zip(mu_arr, al_arr, strict=True))
    if lams_arr.ndim == 1:
        return float(val) + 0.0
    return np.asarray(val, dtype=float) + 0.0


def ogden_principal(lams, mu, alpha) -> np.ndarray:
    """Principal stresses of the Ogden model without the pressure, ``sum_p mu_p lam_i^alpha_p``."""
    lams_arr = as_real_array(lams, "lams", positive=True)
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    return sum(m * lams_arr**a for m, a in zip(mu_arr, al_arr, strict=True)) + 0.0


def ogden_uniaxial(lam, mu, alpha):
    """Ogden model in uniaxial extension: true stress ``T11 - T22`` and engineering stress."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    log_lam = np.where(np.abs(lam_arr - 1.0) < 0.5, np.log1p(lam_arr - 1.0), np.log(lam_arr))
    true = (
        sum(m * (np.expm1(a * log_lam) - np.expm1(-0.5 * a * log_lam)) for m, a in zip(mu_arr, al_arr, strict=True))
        + 0.0
    )
    eng = (true / lam_arr) + 0.0
    if np.ndim(lam) == 0:
        return float(true) + 0.0, float(eng) + 0.0
    return true, eng


def ogden_equibiaxial(lam, mu, alpha):
    """Ogden model in equibiaxial extension: true stress ``T11 - T33`` and engineering stress."""
    lam_arr = as_real_array(lam, "lam", positive=True)
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    log_lam = np.where(np.abs(lam_arr - 1.0) < 0.5, np.log1p(lam_arr - 1.0), np.log(lam_arr))
    true = (
        sum(m * (np.expm1(a * log_lam) - np.expm1(-2.0 * a * log_lam)) for m, a in zip(mu_arr, al_arr, strict=True))
        + 0.0
    )
    eng = (true / lam_arr) + 0.0
    if np.ndim(lam) == 0:
        return float(true) + 0.0, float(eng) + 0.0
    return true, eng


def ogden_shear_modulus(mu, alpha) -> float:
    """Small-strain shear modulus of the Ogden model, ``sum_p mu_p alpha_p / 2``."""
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    return 0.5 * float(np.sum(mu_arr * al_arr)) + 0.0


def fit_mooney_rivlin(lam, engineering_stress):
    """Least-squares Mooney-Rivlin constants from uniaxial data, linear in the Mooney coordinates.

    ``f/(2 (lam - lam^-2)) = C1 + C2/lam``.  Returns ``(C1, C2)``.
    """
    lam_arr = as_real_array(lam, "lam", positive=True, ndim=1, min_size=2)
    stress_arr = as_real_array(engineering_stress, "engineering_stress", ndim=1, min_size=2)
    if lam_arr.shape != stress_arr.shape:
        raise ValueError("lam and engineering_stress must have matching 1D shapes")
    if np.any(np.isclose(lam_arr, 1.0)):
        raise ValueError("lam must be positive and not equal to 1 for Mooney coordinates")
    if np.ptp(lam_arr) == 0.0:
        raise ValueError("lam must contain at least two distinct values")
    y = stress_arr / (2.0 * (lam_arr - lam_arr**-2.0))
    A = np.c_[np.ones_like(lam_arr), 1.0 / lam_arr]
    (c1, c2), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c1) + 0.0, float(c2) + 0.0


def cayley_hamilton_residual(B) -> np.ndarray:
    """``B^3 - I_B B^2 + II_B B - III_B I``, which vanishes for any tensor."""
    B_arr = as_real_array(B, "B", shape=(3, 3))
    i1, i2, i3 = invariants(B_arr)
    return (B_arr @ B_arr @ B_arr - i1 * B_arr @ B_arr + i2 * B_arr - i3 * np.eye(3)) + 0.0


def rivlin_cube(B) -> np.ndarray:
    """``B^3`` written with ``B``, ``I`` and ``B^-1`` only: ``(I^2 - II) B + (III - I II) I + I III B^-1``."""
    B_arr = as_real_array(B, "B", shape=(3, 3))
    if np.linalg.slogdet(B_arr)[0] == 0.0:
        raise ValueError("B must be invertible")
    i1, i2, i3 = invariants(B_arr)
    return ((i1**2 - i2) * B_arr + (i3 - i1 * i2) * np.eye(3) + i1 * i3 * np.linalg.inv(B_arr)) + 0.0


def _shear_check(gamma: float, model) -> np.ndarray:
    """Stress tensor in simple shear from the general formula (used in tests)."""
    return extra_stress(simple_shear(gamma), model)
