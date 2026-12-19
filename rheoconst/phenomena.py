"""Nonlinear phenomena of a model melt: normal stresses, shear thinning, overshoot and extensional thickening (Chapter 12).

The curves are generated with an integral model whose memory function is a discrete relaxation spectrum and whose
strain dependence is a damping function ``h(gamma) = sum_j f_j exp(-n_j gamma)`` (derived in Chapters 14 and 15 and
used here as given).  For shear flows all integrals are elementary; uniaxial extension is integrated numerically.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .lve import modes, relaxation_modulus, startup_viscosity
from .matfunc import dynamic_moduli

__all__ = [
    "damping",
    "weissenberg_number",
    "steady_shear",
    "startup_shear",
    "cessation_shear",
    "step_strain",
    "overshoot",
    "psi1_zero",
    "cox_merz",
    "gleissle_mirror",
    "laun_rule",
    "uniaxial_startup",
]

DAMPING_LDPE = ((0.57, 0.31), (0.43, 0.106))   # (f_j, n_j) of a low-density polyethylene melt (Laun 1978)


def _terms(terms):
    terms = np.atleast_2d(np.asarray(terms, float))
    if terms.shape[1] != 2 or np.any(terms < 0) or abs(terms[:, 0].sum() - 1.0) > 1e-9:
        raise ValueError("terms must be pairs (f_j, n_j) with non-negative entries and weights summing to one")
    return terms[:, 0], terms[:, 1]


def damping(gamma, terms=DAMPING_LDPE):
    """Damping function ``h(gamma) = sum_j f_j exp(-n_j |gamma|)``; ``h(0) = 1``."""
    f, n = _terms(terms)
    return np.sum(f * np.exp(-n * np.abs(np.asarray(gamma, float))[..., None]), axis=-1)


def weissenberg_number(rate, G, lam):
    """Weissenberg number ``rate * lam0`` with the mean relaxation time ``lam0 = sum(G lam^2)/sum(G lam)``."""
    G, lam = modes(G, lam)
    return np.asarray(rate, float) * np.sum(G * lam**2) / np.sum(G * lam)


def _phi1(x):
    """``(1 - e^(-x)(1 + x))/x^2``, with the series for small ``x``."""
    x = np.asarray(x, float)
    small = x < 1e-3
    xs = np.where(small, 1.0, x)
    return np.where(small, 0.5 - x / 3.0 + x**2 / 8.0, (1.0 - np.exp(-xs) * (1.0 + xs)) / xs**2)


def _phi2(x):
    """``(2 - e^(-x)(2 + 2x + x^2))/x^3``, with the series for small ``x``."""
    x = np.asarray(x, float)
    small = x < 1e-2
    xs = np.where(small, 1.0, x)
    return np.where(small, 1.0 / 3.0 - x / 4.0 + x**2 / 10.0 - x**3 / 36.0, (2.0 - np.exp(-xs) * (2.0 + 2.0 * xs + xs**2)) / xs**3)


def steady_shear(rate, G, lam, terms=DAMPING_LDPE):
    """Steady shear viscosity and first normal stress coefficient.

    ``eta = sum_jk f_j G_k lam_k/(1 + n_j rate lam_k)^2`` and ``psi1 = 2 sum_jk f_j G_k lam_k^2/(1 + n_j rate lam_k)^3``.
    """
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    x = 1.0 + np.abs(np.asarray(rate, float))[..., None, None] * n[:, None] * lam[None, :]
    w = f[:, None] * G[None, :]
    return np.sum(w * lam / x**2, axis=(-2, -1)), 2.0 * np.sum(w * lam**2 / x**3, axis=(-2, -1))


def startup_shear(t, rate: float, G, lam, terms=DAMPING_LDPE):
    """Stress growth coefficients ``eta+(t)`` and ``psi1+(t)`` after start-up of steady shear at ``rate`` from rest."""
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    t = np.asarray(t, float)[..., None, None]
    a = 1.0 / lam[None, :] + n[:, None] * abs(rate)
    w = f[:, None] * G[None, :]
    e = np.exp(-a * t)
    eta = np.sum(w * (t**2 * _phi1(a * t) / lam + t * e), axis=(-2, -1))
    psi = np.sum(w * (t**3 * _phi2(a * t) / lam + t**2 * e), axis=(-2, -1))
    return eta, psi


def cessation_shear(t, rate: float, G, lam, terms=DAMPING_LDPE):
    """Stress decay coefficients ``eta-(t)`` and ``psi1-(t)`` after cessation of steady shear at ``rate``."""
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    t = np.asarray(t, float)[..., None, None]
    x = 1.0 + n[:, None] * abs(rate) * lam[None, :]
    w = f[:, None] * G[None, :] * np.exp(-t / lam)
    return np.sum(w * lam / x**2, axis=(-2, -1)), 2.0 * np.sum(w * lam**2 / x**3, axis=(-2, -1))


def step_strain(t, gamma: float, G, lam, terms=DAMPING_LDPE):
    """Shear stress and first normal stress difference after a step shear strain: ``G(t) h gamma`` and ``G(t) h gamma^2``."""
    Gt = relaxation_modulus(t, G, lam) * damping(gamma, terms)
    return Gt * gamma, Gt * gamma**2


def overshoot(rate: float, G, lam, terms=DAMPING_LDPE, n: int = 4001):
    """Maxima of ``eta+`` and ``psi1+`` in start-up: returns ``(strain, eta_max/eta_steady)`` for each.

    The time grid is logarithmic between ``1e-4/rate`` and ``1e3/rate`` (strains from 0.0001 to 1000).
    """
    t = np.logspace(-4, 3, n) / abs(rate)
    eta, psi = startup_shear(t, rate, G, lam, terms)
    eta_s, psi_s = steady_shear(rate, G, lam, terms)
    i, j = int(np.argmax(eta)), int(np.argmax(psi))
    return (abs(rate) * t[i], float(eta[i] / eta_s)), (abs(rate) * t[j], float(psi[j] / psi_s))


def psi1_zero(G, lam) -> float:
    """Zero-shear first normal stress coefficient ``2 sum G_k lam_k^2 = 2 eta0^2 Je0``."""
    G, lam = modes(G, lam)
    return float(2.0 * np.sum(G * lam**2))


def cox_merz(rate, G, lam):
    """Cox-Merz estimate of the steady viscosity: ``|eta*(omega)|`` at ``omega = rate``."""
    rate = np.asarray(rate, float)
    g1, g2 = dynamic_moduli(rate, G, lam)
    return np.hypot(g1, g2) / rate


def gleissle_mirror(rate, G, lam):
    """Gleissle mirror estimate of the steady viscosity: the linear ``eta+(t)`` at ``t = 1/rate``."""
    return startup_viscosity(1.0 / np.asarray(rate, float), G, lam)


def laun_rule(rate, G, lam):
    """Laun's estimate of the first normal stress coefficient, ``2 G'/w^2 [1 + (G'/G'')^2]^0.7`` at ``w = rate``."""
    rate = np.asarray(rate, float)
    g1, g2 = dynamic_moduli(rate, G, lam)
    return 2.0 * g1 / rate**2 * (1.0 + (g1 / g2) ** 2) ** 0.7


def uniaxial_startup(t, rate: float, G, lam, terms=DAMPING_LDPE, alpha: float = 0.032, order: int = 8, panels: int = 60):
    """Uniaxial stress growth coefficient ``eta_E+(t) = (T11 - T22)/rate`` after start-up of steady extension.

    The damping function is evaluated at ``sqrt(I - 3)`` with ``I = alpha I1 + (1 - alpha) I2`` of the Finger tensor,
    which equals the shear strain in simple shear.  The integral over the past is evaluated by Gauss-Legendre
    quadrature on panels spaced logarithmically in the elapsed time.
    """
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    x, w = np.polynomial.legendre.leggauss(order)

    def kernel(s):
        stretch = np.exp(rate * s)
        i1, i2 = stretch**2 + 2.0 / stretch, stretch**-2 + 2.0 * stretch
        strain = np.sqrt(np.maximum(alpha * i1 + (1.0 - alpha) * i2 - 3.0, 0.0))
        return np.sum(f * np.exp(-n * strain[..., None]), axis=-1) * (stretch**2 - 1.0 / stretch)

    out = []
    for ti in np.atleast_1d(np.asarray(t, float)):
        edges = np.concatenate([[0.0], ti * np.logspace(-8, 0, panels + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        memory = np.sum(G / lam * np.exp(-s[:, None] / lam), axis=-1)
        out.append((np.sum(ws * memory * kernel(s)) + float(relaxation_modulus(ti, G, lam)) * float(kernel(np.array(ti)))) / rate)
    out = np.array(out)
    return out if np.ndim(t) else float(out[0])
