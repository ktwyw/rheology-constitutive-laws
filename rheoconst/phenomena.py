"""Nonlinear phenomena of a model melt: normal stresses, shear thinning, overshoot and extensional thickening (Ch. 12).

The curves are generated with an integral model whose memory function is a discrete relaxation spectrum and whose
strain dependence is a damping function ``h(gamma) = sum_j f_j exp(-n_j gamma)`` (derived in Chapters 14 and 15 and
used here as given).  For shear flows all integrals are elementary; uniaxial extension is integrated numerically.
Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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

DAMPING_LDPE = ((0.57, 0.31), (0.43, 0.106))  # (f_j, n_j) of a low-density polyethylene melt (Laun 1978)


def _terms(terms):
    arr = np.atleast_2d(as_real_array(terms, "terms"))
    if arr.ndim != 2 or arr.shape[1] != 2 or np.any(arr < 0) or abs(arr[:, 0].sum() - 1.0) > 1e-9:
        raise ValueError("terms must be pairs (f_j, n_j) with non-negative entries and weights summing to one")
    return arr[:, 0], arr[:, 1]


def damping(gamma, terms=DAMPING_LDPE):
    """Damping function ``h(gamma) = sum_j f_j exp(-n_j |gamma|)``; ``h(0) = 1``."""
    f, n = _terms(terms)
    g = np.abs(as_real_array(gamma, "gamma"))
    return np.sum(f * np.exp(-n * g[..., None]), axis=-1) + 0.0


def weissenberg_number(rate, G, lam):
    """Weissenberg number ``rate * lam0`` with the mean relaxation time ``lam0 = sum(G lam^2)/sum(G lam)``."""
    G, lam = modes(G, lam)
    if float(np.sum(G)) <= 0.0:
        raise ValueError("at least one mode must have a positive modulus")
    r = as_real_array(rate, "rate")
    return r * np.sum(G * lam**2) / np.sum(G * lam) + 0.0


def _phi1(x):
    """``(1 - e^(-x)(1 + x))/x^2``, with the series for small ``x``."""
    x = np.asarray(x, float)
    small = x < 1e-3
    xs = np.where(small, 1.0, x)
    return np.where(small, 0.5 - x / 3.0 + x**2 / 8.0 - x**3 / 30.0, (1.0 - np.exp(-xs) * (1.0 + xs)) / xs**2)


def _phi2(x):
    """``(2 - e^(-x)(2 + 2x + x^2))/x^3``, with the series for small ``x``."""
    x = np.asarray(x, float)
    small = x < 1e-2
    xs = np.where(small, 1.0, x)
    series = 1.0 / 3.0 - x / 4.0 + x**2 / 10.0 - x**3 / 36.0
    return np.where(small, series, (2.0 - np.exp(-xs) * (2.0 + 2.0 * xs + xs**2)) / xs**3)


def steady_shear(rate, G, lam, terms=DAMPING_LDPE):
    """Steady shear viscosity and first normal stress coefficient.

    ``eta = sum_jk f_j G_k lam_k/(1 + n_j rate lam_k)^2``, ``psi1 = 2 sum_jk f_j G_k lam_k^2/(1 + n_j rate lam_k)^3``.
    """
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    r = np.abs(as_real_array(rate, "rate"))
    x = 1.0 + r[..., None, None] * n[:, None] * lam[None, :]
    w = f[:, None] * G[None, :]
    return np.sum(w * lam / x**2, axis=(-2, -1)) + 0.0, 2.0 * np.sum(w * lam**2 / x**3, axis=(-2, -1)) + 0.0


def startup_shear(t, rate: float, G, lam, terms=DAMPING_LDPE):
    """Stress growth coefficients ``eta+(t)`` and ``psi1+(t)`` after start-up of steady shear at ``rate`` from rest."""
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    rate = as_real_float(rate, "rate")
    t_arr = as_real_array(t, "t", non_negative=True)[..., None, None]
    a = 1.0 / lam[None, :] + n[:, None] * abs(rate)
    al = 1.0 + n[:, None] * abs(rate) * lam[None, :]
    at = a * t_arr
    w = f[:, None] * G[None, :]
    at_c = np.minimum(at, 750.0)
    e = np.exp(-at_c)
    te = np.where(at > 750.0, 0.0, t_arr * e)
    t2e = np.where(at > 750.0, 0.0, t_arr * te)
    # Safe denominators avoid a**3 underflow when rate == 0 and lam > 1e160 (np.where evaluates both branches)
    t_small = np.where(at < 1.0, t_arr, 0.0)
    a1_safe = np.where(at < 1e-3, 1.0, a)
    a2_safe = np.where(at < 1e-2, 1.0, a)
    num1 = 1.0 - np.where(at > 750.0, 0.0, e * (1.0 + at_c))
    num2 = 2.0 - np.where(at > 750.0, 0.0, e * (2.0 + 2.0 * at_c + at_c**2))
    i1_over_lam = np.where(at < 1e-3, (t_small / lam) * t_small * _phi1(at_c), num1 / (a1_safe * al))
    i2_over_lam = np.where(at < 1e-2, (t_small / lam) * t_small**2 * _phi2(at_c), (num2 / (a2_safe * al)) / a2_safe)
    eta = np.sum(w * (i1_over_lam + te), axis=(-2, -1)) + 0.0
    psi = np.sum(w * (i2_over_lam + t2e), axis=(-2, -1)) + 0.0
    return eta, psi


def cessation_shear(t, rate: float, G, lam, terms=DAMPING_LDPE):
    """Stress decay coefficients ``eta-(t)`` and ``psi1-(t)`` after cessation of steady shear at ``rate``."""
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    rate = as_real_float(rate, "rate")
    t_arr = as_real_array(t, "t", non_negative=True)[..., None, None]
    x = 1.0 + n[:, None] * abs(rate) * lam[None, :]
    w = f[:, None] * G[None, :] * np.exp(-t_arr / lam)
    return np.sum(w * lam / x**2, axis=(-2, -1)) + 0.0, 2.0 * np.sum(w * lam**2 / x**3, axis=(-2, -1)) + 0.0


def step_strain(t, gamma: float, G, lam, terms=DAMPING_LDPE):
    """Shear stress and N1 after a step shear strain: ``G(t) h gamma`` and ``G(t) h gamma^2``."""
    gamma = as_real_float(gamma, "gamma")
    Gt = relaxation_modulus(as_real_array(t, "t", non_negative=True), G, lam) * damping(gamma, terms)
    return Gt * gamma + 0.0, Gt * gamma**2 + 0.0


def overshoot(rate: float, G, lam, terms=DAMPING_LDPE, n: int = 4001):
    """Maxima of ``eta+`` and ``psi1+`` in start-up: returns ``(strain, max/steady)`` for each."""
    rate = as_real_float(rate, "rate")
    if rate == 0.0:
        raise ValueError("rate must be non-zero")
    n = as_int_param(n, "n", min_value=3)
    G, lam = modes(G, lam)
    if float(np.sum(G)) <= 0.0:
        raise ValueError("at least one mode must have a positive modulus")
    _terms(terms)
    r_abs = abs(rate)
    t_lo = 1e-4 / r_abs
    t_hi = max(1e3 / r_abs, 50.0 * float(lam.max()))
    log_t = np.linspace(math.log(t_lo), math.log(t_hi), n)
    dlt = float(log_t[1] - log_t[0])
    t = np.exp(log_t)
    eta, psi = startup_shear(t, rate, G, lam, terms)
    eta_s, psi_s = steady_shear(rate, G, lam, terms)

    def _refine(arr, comp_idx: int) -> tuple[float, float]:
        idx = int(np.argmax(arr))
        t_pk, v_pk = float(t[idx]), float(arr[idx])
        if 0 < idx < n - 1:
            ym, y0, yp = float(arr[idx - 1]), v_pk, float(arr[idx + 1])
            denom = ym - 2.0 * y0 + yp
            if denom < 0.0:
                delta = 0.5 * (ym - yp) / denom
                t_try = math.exp(float(log_t[idx]) + delta * dlt)
                v_try = float(startup_shear(t_try, rate, G, lam, terms)[comp_idx])
                if v_try >= v_pk:
                    t_pk, v_pk = t_try, v_try
        return t_pk, v_pk

    t1, v1 = _refine(eta, 0)
    t2, v2 = _refine(psi, 1)
    return (r_abs * t1, float(v1 / eta_s)), (r_abs * t2, float(v2 / psi_s))


def psi1_zero(G, lam) -> float:
    """Zero-shear first normal stress coefficient ``2 sum G_k lam_k^2 = 2 eta0^2 Je0``."""
    G, lam = modes(G, lam)
    return float(2.0 * np.sum(G * lam**2))


def cox_merz(rate, G, lam):
    """Cox-Merz estimate of the steady viscosity: ``|eta*(omega)|`` at ``omega = |rate|``."""
    r = np.abs(as_real_array(rate, "rate"))
    out = complex_viscosity(r, G, lam)[2]
    return float(out) if np.ndim(rate) == 0 else out


def gleissle_mirror(rate, G, lam):
    """Gleissle mirror estimate of the steady viscosity: the linear ``eta+(t)`` at ``t = 1/|rate|``."""
    r = np.abs(as_real_array(rate, "rate"))
    eta0 = zero_shear_viscosity(G, lam)
    safe_r = np.where(r > 0.0, r, 1.0)
    out = np.where(r == 0.0, eta0, startup_viscosity(1.0 / safe_r, G, lam))
    return float(out) if np.ndim(rate) == 0 else out


def laun_rule(rate, G, lam):
    """Laun's estimate of the first normal stress coefficient, ``2 G'/w^2 [1 + (G'/G'')^2]^0.7`` at ``w = |rate|``."""
    G, lam = modes(G, lam)
    r = np.abs(as_real_array(rate, "rate"))
    k1, k2 = _maxwell_kernels(r[..., None] * lam)
    # 2 G' / w^2 = 2 sum G_k lam_k^2 (1 - k1), avoiding 0/0 as w -> 0
    g1_over_w2 = np.sum(G * lam**2 * (1.0 - k1), axis=-1)
    g1_over_w = np.sum(G * lam * k2, axis=-1)
    g2_over_w = np.sum(G * lam * (1.0 - k1), axis=-1)
    ratio = np.where(g2_over_w > 0.0, g1_over_w / np.where(g2_over_w > 0.0, g2_over_w, 1.0), 0.0)
    out = 2.0 * g1_over_w2 * (1.0 + ratio**2) ** 0.7 + 0.0
    return float(out) if np.ndim(rate) == 0 else out


def uniaxial_startup(
    t,
    rate: float,
    G,
    lam,
    terms=DAMPING_LDPE,
    alpha: float = 0.032,
    order: int = 8,
    panels: int = 60,
):
    """Uniaxial stress growth coefficient ``eta_E+(t) = (T11 - T22)/rate`` after start-up of steady extension.

    The damping function is evaluated at ``sqrt(I - 3)`` with ``I = alpha I1 + (1 - alpha) I2`` of the Finger tensor,
    which equals the shear strain in simple shear.  The integral over the past is evaluated by Gauss-Legendre
    quadrature on panels spaced logarithmically in the elapsed time.
    """
    G, lam = modes(G, lam)
    f, n = _terms(terms)
    rate = as_real_float(rate, "rate")
    alpha = as_real_float(alpha, "alpha")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")
    order = as_int_param(order, "order", min_value=1)
    panels = as_int_param(panels, "panels", min_value=1)
    t_arr = as_real_array(t, "t")
    if rate == 0.0:
        t_pos = np.maximum(t_arr, 0.0)
        res = np.where(t_arr <= 0.0, 0.0, 3.0 * startup_viscosity(t_pos, G, lam)) + 0.0
        return res if np.ndim(t) else float(res)

    x, w = np.polynomial.legendre.leggauss(order)

    def kernel(s):
        rs = np.asarray(rate * s, float)
        huge = np.abs(rs) > 150.0
        rs_safe = np.where(huge, 0.0, rs)
        # Cancellation-free factorizations for |rs| <= 150 down to rate = 1e-300
        em1 = np.expm1(rs_safe)
        inv_s = np.exp(-rs_safe)
        s1 = 1.0 + em1
        i1_m3 = (inv_s * em1**2) * (s1 + 2.0)
        i2_m3 = (inv_s * em1) ** 2 * (2.0 * s1 + 1.0)
        strain = np.sqrt(np.maximum(alpha * i1_m3 + (1.0 - alpha) * i2_m3, 0.0))
        diff_stretch = inv_s * np.expm1(3.0 * rs_safe)
        val = np.sum(f * np.exp(-n * strain[..., None]), axis=-1) * diff_stretch
        if np.any(huge):
            rs_h = np.where(huge, rs, 0.0)
            abs_rs = np.abs(rs_h)
            t1_pos = (math.log(alpha) + 2.0 * abs_rs) if alpha > 0.0 else np.full_like(abs_rs, -np.inf)
            t2_pos = (math.log(2.0 * (1.0 - alpha)) + abs_rs) if alpha < 1.0 else np.full_like(abs_rs, -np.inf)
            log_i_pos = np.logaddexp(t1_pos, t2_pos)

            t1_neg = (math.log(1.0 - alpha) + 2.0 * abs_rs) if alpha < 1.0 else np.full_like(abs_rs, -np.inf)
            t2_neg = (math.log(2.0 * alpha) + abs_rs) if alpha > 0.0 else np.full_like(abs_rs, -np.inf)
            log_i_neg = np.logaddexp(t1_neg, t2_neg)

            log_strain = 0.5 * np.where(rs_h >= 0.0, log_i_pos, log_i_neg)
            lead_exp = np.where(rs_h >= 0.0, 2.0 * abs_rs, abs_rs)
            sign_diff = np.where(rs_h >= 0.0, 1.0, -1.0)
            with np.errstate(divide="ignore"):
                log_n_strain = np.log(n) + log_strain[..., None]
            thresh = np.maximum(np.log(np.maximum(lead_exp[..., None], 1.0)) + 7.0, 7.0)
            overwhelmed = log_n_strain > thresh
            safe_lns = np.where(overwhelmed, 0.0, np.minimum(log_n_strain, 700.0))
            damping_arg = np.where(n > 0.0, np.exp(safe_lns), 0.0)
            log_terms = np.where(overwhelmed, -np.inf, lead_exp[..., None] - damping_arg)
            val_h = sign_diff * np.sum(f * np.exp(np.clip(log_terms, -750.0, 700.0)), axis=-1)
            val = np.where(huge, val_h, val)
        return val

    out = []
    lam_min = float(lam.min())
    lam_max = float(lam.max())
    r_abs = abs(rate)
    for ti_val in np.atleast_1d(t_arr).ravel():
        ti = float(ti_val)
        if ti <= 0.0:
            out.append(0.0)
            continue
        s_hi = min(ti, 800.0 * lam_max)
        s_lo = max(min(1e-8 * s_hi, 1e-6 * lam_min, 1e-6 / r_abs), np.finfo(float).tiny)
        n_pan = max(panels, int(8 * math.ceil(math.log10(max(s_hi / s_lo, 10.0)))))
        edges = np.concatenate([[0.0], np.geomspace(s_lo, s_hi, n_pan + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        memory = np.sum(G / lam * np.exp(-s[:, None] / lam), axis=-1)
        nz = memory > 0.0
        quad_sum = float(np.sum(ws[nz] * memory[nz] * kernel(s[nz]))) if np.any(nz) else 0.0
        gt = float(relaxation_modulus(ti, G, lam))
        tail = gt * float(kernel(np.array(ti))) if gt > 0.0 else 0.0
        out.append((quad_sum + tail) / rate + 0.0)
    res_arr = np.array(out, dtype=float).reshape(t_arr.shape) + 0.0
    return res_arr if np.ndim(t) else float(res_arr)
