"""Isotropic, incompressible elastic solids at large deformation (Chapter 3).

The total stress is ``T = -p I + 2 W1 B - 2 W2 B^-1`` where ``W1`` and ``W2`` are the derivatives of the
strain-energy function ``W(I_B, II_B)`` with respect to the two invariants of the Finger tensor ``B``.  A *model*
is a function ``model(i1, i2) -> (W, W1, W2)``; the neo-Hookean, Mooney-Rivlin and Gent models are provided, and
the Ogden model is written with the principal stretches.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .deformation import finger, simple_shear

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
    i1 = np.asarray(i1, float)
    return 0.5 * G * (i1 - 3.0), 0.5 * G * np.ones_like(i1), np.zeros_like(i1)


def mooney_rivlin(i1, i2, C1: float, C2: float):
    """Mooney-Rivlin model ``W = C1 (I_B - 3) + C2 (II_B - 3)``: returns ``(W, W1, W2)``."""
    i1, i2 = np.broadcast_arrays(np.asarray(i1, float), np.asarray(i2, float))
    return C1 * (i1 - 3.0) + C2 * (i2 - 3.0), C1 * np.ones_like(i1), C2 * np.ones_like(i2)


def gent(i1, i2, G: float, Jm: float):
    """Gent model ``W = -(G Jm/2) ln(1 - (I_B - 3)/Jm)`` with the limit ``I_B - 3 < Jm``: returns ``(W, W1, W2)``."""
    if not (np.isfinite(Jm) and Jm > 0.0):
        raise ValueError("Jm must be positive")
    i1 = np.asarray(i1, float)
    x = (i1 - 3.0) / Jm
    if np.any(x >= 1.0):
        raise ValueError("I_B - 3 must stay below the limiting value Jm")
    return -0.5 * G * Jm * np.log1p(-x), 0.5 * G / (1.0 - x), np.zeros_like(i1)


def extra_stress(F, model) -> np.ndarray:
    """Stress without the pressure term, ``2 W1 B - 2 W2 B^-1``, for a volume-preserving ``F``."""
    F_arr = np.asarray(F, dtype=float)
    if F_arr.shape != (3, 3) or not np.isclose(np.linalg.det(F_arr), 1.0, atol=1e-9):
        raise ValueError("extra_stress requires a volume-preserving (3, 3) deformation gradient (det F = 1)")
    B = finger(F_arr)
    Binv = np.linalg.inv(B)
    i1 = np.trace(B)
    i2 = np.trace(Binv)
    _, w1, w2 = model(i1, i2)
    return 2.0 * float(w1) * B - 2.0 * float(w2) * Binv


def cauchy_stress(F, model, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 W1 B - 2 W2 B^-1``."""
    return -p * np.eye(3) + extra_stress(F, model)


def uniaxial(lam, model):
    """Uniaxial extension: true stress ``T11 - T22`` and engineering stress (force per reference area)."""
    lam = np.asarray(lam, float)
    i1, i2 = lam**2 + 2.0 / lam, 2.0 * lam + lam**-2.0
    _, w1, w2 = model(i1, i2)
    true = 2.0 * (w1 + w2 / lam) * (lam**2 - 1.0 / lam)
    return true, true / lam


def equibiaxial(lam, model):
    """Equibiaxial extension: true stress ``T11 - T33`` and engineering stress in each stretched direction."""
    lam = np.asarray(lam, float)
    i1, i2 = 2.0 * lam**2 + lam**-4.0, lam**4 + 2.0 / lam**2
    _, w1, w2 = model(i1, i2)
    true = 2.0 * (w1 + w2 * lam**2) * (lam**2 - lam**-4.0)
    return true, true / lam


def planar(lam, model):
    """Planar extension (direction 3 held): ``T11 - T22`` and ``T33 - T22`` (the stress that holds the width)."""
    lam = np.asarray(lam, float)
    i1 = lam**2 + lam**-2.0 + 1.0
    _, w1, w2 = model(i1, i1)
    return 2.0 * (w1 + w2) * (lam**2 - lam**-2.0), 2.0 * (w1 + w2 * lam**2) * (1.0 - lam**-2.0)


def shear(gamma, model):
    """Simple shear: shear stress and first and second normal stress differences ``(T12, N1, N2)``."""
    gamma = np.asarray(gamma, float)
    i1 = 3.0 + gamma**2
    _, w1, w2 = model(i1, i1)
    return 2.0 * (w1 + w2) * gamma, 2.0 * (w1 + w2) * gamma**2, -2.0 * w2 * gamma**2


def _check_ogden_params(mu, alpha) -> tuple[np.ndarray, np.ndarray]:
    mu_arr = np.asarray(mu, dtype=float)
    al_arr = np.asarray(alpha, dtype=float)
    if mu_arr.ndim != 1 or al_arr.ndim != 1 or mu_arr.size == 0 or mu_arr.size != al_arr.size:
        raise ValueError("mu and alpha must be non-empty 1D sequences of equal length")
    if not (np.all(np.isfinite(mu_arr)) and np.all(np.isfinite(al_arr))) or np.any(al_arr == 0.0):
        raise ValueError("mu and alpha must be finite and alpha must be non-zero")
    return mu_arr, al_arr


def ogden_energy(lams, mu, alpha) -> float:
    """Ogden strain energy ``sum_p (mu_p/alpha_p)(l1^a + l2^a + l3^a - 3)`` for principal stretches ``lams``."""
    lams = np.asarray(lams, float)
    if np.any(~np.isfinite(lams)) or np.any(lams <= 0.0):
        raise ValueError("principal stretches must be positive")
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    return float(sum(m / a * (np.sum(lams**a) - 3.0) for m, a in zip(mu_arr, al_arr)))


def ogden_principal(lams, mu, alpha) -> np.ndarray:
    """Principal stresses of the Ogden model without the pressure, ``sum_p mu_p lam_i^alpha_p``."""
    lams = np.asarray(lams, float)
    if np.any(~np.isfinite(lams)) or np.any(lams <= 0.0):
        raise ValueError("principal stretches must be positive")
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    return sum(m * lams**a for m, a in zip(mu_arr, al_arr))


def ogden_uniaxial(lam, mu, alpha):
    """Ogden model in uniaxial extension: true stress ``T11 - T22`` and engineering stress."""
    lam = np.asarray(lam, float)
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("lam must be positive")
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    true = sum(m * (lam**a - lam ** (-0.5 * a)) for m, a in zip(mu_arr, al_arr))
    return true, true / lam


def ogden_equibiaxial(lam, mu, alpha):
    """Ogden model in equibiaxial extension: true stress ``T11 - T33`` and engineering stress."""
    lam = np.asarray(lam, float)
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("lam must be positive")
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    true = sum(m * (lam**a - lam ** (-2.0 * a)) for m, a in zip(mu_arr, al_arr))
    return true, true / lam


def ogden_shear_modulus(mu, alpha) -> float:
    """Small-strain shear modulus of the Ogden model, ``sum_p mu_p alpha_p / 2``."""
    mu_arr, al_arr = _check_ogden_params(mu, alpha)
    return 0.5 * float(np.sum(mu_arr * al_arr))


def fit_mooney_rivlin(lam, engineering_stress):
    """Least-squares Mooney-Rivlin constants from uniaxial data, linear in the Mooney coordinates.

    ``f/(2 (lam - lam^-2)) = C1 + C2/lam``.  Returns ``(C1, C2)``.
    """
    lam = np.asarray(lam, float)
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0) or np.any(np.isclose(lam, 1.0)):
        raise ValueError("lam must be positive and not equal to 1 for Mooney coordinates")
    y = np.asarray(engineering_stress, float) / (2.0 * (lam - lam**-2.0))
    A = np.c_[np.ones_like(lam), 1.0 / lam]
    (c1, c2), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c1), float(c2)


def cayley_hamilton_residual(B) -> np.ndarray:
    """``B^3 - I_B B^2 + II_B B - III_B I``, which vanishes for any tensor."""
    B = np.asarray(B, float)
    i1 = np.trace(B)
    i2 = 0.5 * (i1**2 - np.trace(B @ B))
    i3 = np.linalg.det(B)
    return B @ B @ B - i1 * B @ B + i2 * B - i3 * np.eye(3)


def rivlin_cube(B) -> np.ndarray:
    """``B^3`` written with ``B``, ``I`` and ``B^-1`` only: ``(I^2 - II) B + (III - I II) I + I III B^-1``."""
    B = np.asarray(B, float)
    i1 = np.trace(B)
    i2 = 0.5 * (i1**2 - np.trace(B @ B))
    i3 = np.linalg.det(B)
    return (i1**2 - i2) * B + (i3 - i1 * i2) * np.eye(3) + i1 * i3 * np.linalg.inv(B)


def _shear_check(gamma: float, model) -> np.ndarray:
    """Stress tensor in simple shear from the general formula (used in tests)."""
    return extra_stress(simple_shear(gamma), model)
