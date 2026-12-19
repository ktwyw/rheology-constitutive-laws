"""Nonlinear phenomena of a model melt: normal stresses, shear thinning, overshoot and extensional thickening (Chapter 12).

The curves are generated with an integral model whose memory function is a discrete relaxation spectrum and whose
strain dependence is a damping function ``h(gamma) = sum_j f_j exp(-n_j gamma)`` (derived in Chapters 14 and 15 and
used here as given).  For shear flows all integrals are elementary; uniaxial extension is integrated numerically.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .lve import _maxwell_kernels, modes, relaxation_modulus, startup_viscosity, zero_shear_viscosity
from .matfunc import complex_viscosity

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
    t_arr = np.asarray(t, float)[..., None, None]
    a = 1.0 / lam[None, :] + n[:, None] * abs(rate)
    at = a * t_arr
    w = f[:, None] * G[None, :]
    at_c = np.minimum(at, 750.0)
    e = np.exp(-at_c)
    te = np.where(at > 750.0, 0.0, t_arr * e)
    t2e = np.where(at > 750.0, 0.0, t_arr * te)
    # Overflow-free evaluation of t^2 phi_1(a t) and t^3 phi_2(a t) even at large t (np.where evaluates both branches)
    t_small = np.where(at < 1.0, t_arr, 0.0)
    i1 = np.where(at < 1e-3, t_small**2 * _phi1(at_c), (1.0 - np.where(at > 750.0, 0.0, e * (1.0 + at_c))) / a**2)
    i2 = np.where(at < 1e-2, t_small**3 * _phi2(at_c), (2.0 - np.where(at > 750.0, 0.0, e * (2.0 + 2.0 * at_c + at_c**2))) / a**3)
    eta = np.sum(w * (i1 / lam + te), axis=(-2, -1))
    psi = np.sum(w * (i2 / lam + t2e), axis=(-2, -1))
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
    """Cox-Merz estimate of the steady viscosity: ``|eta*(omega)|`` at ``omega = |rate|``."""
    r = np.abs(np.asarray(rate, float))
    out = complex_viscosity(r, G, lam)[2]
    return float(out) if np.ndim(rate) == 0 else out


def gleissle_mirror(rate, G, lam):
    """Gleissle mirror estimate of the steady viscosity: the linear ``eta+(t)`` at ``t = 1/|rate|``."""
    r = np.abs(np.asarray(rate, float))
    eta0 = zero_shear_viscosity(G, lam)
    safe_r = np.where(r > 0.0, r, 1.0)
    out = np.where(r == 0.0, eta0, startup_viscosity(1.0 / safe_r, G, lam))
    return float(out) if np.ndim(rate) == 0 else out


def laun_rule(rate, G, lam):
    """Laun's estimate of the first normal stress coefficient, ``2 G'/w^2 [1 + (G'/G'')^2]^0.7`` at ``w = |rate|``."""
    G, lam = modes(G, lam)
    r = np.abs(np.asarray(rate, float))
    k1, k2 = _maxwell_kernels(r[..., None] * lam)
    # 2 G' / w^2 = 2 sum G_k lam_k^2 / (1 + (w lam_k)^2) = 2 sum G_k lam_k^2 (1 - k1), avoiding 0/0 as w -> 0
    g1_over_w2 = np.sum(G * lam**2 * (1.0 - k1), axis=-1)
    g1_over_w = np.sum(G * lam * k2, axis=-1)
    g2_over_w = np.sum(G * lam * (1.0 - k1), axis=-1)
    ratio = np.where(g2_over_w > 0.0, g1_over_w / np.where(g2_over_w > 0.0, g2_over_w, 1.0), 0.0)
    out = 2.0 * g1_over_w2 * (1.0 + ratio**2) ** 0.7
    return float(out) if np.ndim(rate) == 0 else out


def uniaxial_startup(t, rate: float, G, lam, terms=DAMPING_LDPE, alpha: float = 0.032, order: int = 8, panels: int = 60):
    """Uniaxial stress growth coefficient ``eta_E+(t) = (T11 - T22)/rate`` after start-up of steady extension.

    The damping function is evaluated at ``sqrt(I - 3)`` with ``I = alpha I1 + (1 - alpha) I2`` of the Finger tensor,
    which equals the shear strain in simple shear.  The integral over the past is evaluated by Gauss-Legendre
    quadrature on panels spaced logarithmically in the elapsed time.
    """
    if rate == 0.0:
        return 3.0 * startup_viscosity(t, G, lam)
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    x, w = np.polynomial.legendre.leggauss(order)

    def kernel(s):
        rs = np.asarray(rate * s, float)
        # Overflow-safe damping * (exp(2 rs) - exp(-rs)): when |rs| > 150, exponential Wagner damping vanishes
        huge = np.abs(rs) > 150.0
        rs_safe = np.where(huge, 0.0, rs)
        stretch = np.exp(rs_safe)
        i1, i2 = stretch**2 + 2.0 / stretch, stretch**-2 + 2.0 * stretch
        strain = np.sqrt(np.maximum(alpha * i1 + (1.0 - alpha) * i2 - 3.0, 0.0))
        val = np.sum(f * np.exp(-n * strain[..., None]), axis=-1) * (stretch**2 - 1.0 / stretch)
        if np.any(huge):
            # Log-space evaluation where direct stretch**2 would overflow float64
            rs_h = np.where(huge, rs, 0.0)
            # Dominant invariant I ~ alpha exp(2 rs) for rs > 0, (1 - alpha) exp(-2 rs) for rs < 0
            c_dom = np.where(rs_h >= 0.0, np.sqrt(max(alpha, 1e-300)), np.sqrt(max(1.0 - alpha, 1e-300)))
            strain_h = c_dom * np.exp(np.minimum(np.abs(rs_h), 350.0))
            sign_diff = np.where(rs_h >= 0.0, 1.0, -1.0)
            lead_exp = np.where(rs_h >= 0.0, 2.0 * rs_h, -rs_h)
            log_terms = lead_exp[..., None] - n * strain_h[..., None]
            val_h = sign_diff * np.sum(f * np.exp(np.clip(log_terms, -750.0, 700.0)), axis=-1)
            val = np.where(huge, np.where(np.abs(rs_h) > 350.0, 0.0, val_h), val)
        return val

    out = []
    lam_min = float(lam.min())
    for ti in np.atleast_1d(np.asarray(t, float)):
        if ti <= 0.0:
            out.append(0.0)
            continue
        s_lo = min(1e-8 * ti, 1e-6 * lam_min)
        edges = np.concatenate([[0.0], np.geomspace(s_lo, ti, panels + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        memory = np.sum(G / lam * np.exp(-s[:, None] / lam), axis=-1)
        gt = float(relaxation_modulus(ti, G, lam))
        tail = gt * float(kernel(np.array(ti))) if gt > 0.0 else 0.0
        out.append((float(np.sum(ws * memory * kernel(s))) + tail) / rate)
    out = np.array(out)
    return out if np.ndim(t) else float(out[0])
