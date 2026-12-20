"""Small-strain material functions of a linear viscoelastic material and their interconversion (Chapter 10).

Everything is computed from a discrete relaxation spectrum ``(G[k], lam[k])`` with an optional equilibrium modulus
``Ge``: the dynamic moduli, the complex viscosity, the retardation spectrum and with it the creep and recovery
compliances.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .lve import _maxwell_kernels, _phi0, modes

__all__ = [
    "dynamic_moduli",
    "loss_tangent",
    "complex_viscosity",
    "dissipation_per_cycle",
    "oscillation_fit",
    "retardation_spectrum",
    "creep_compliance",
    "recoverable_compliance",
    "creep_by_stepping",
    "crossover_frequencies",
    "ninomiya_ferry",
    "critical_gel_moduli",
]


def dynamic_moduli(omega, G, lam, Ge: float = 0.0):
    """Storage and loss moduli ``G' = Ge + sum G_k x^2/(1 + x^2)``, ``G'' = sum G_k x/(1 + x^2)`` (``x = w lam_k``)."""
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    w = as_real_array(omega, "omega") + 0.0
    k1, k2 = _maxwell_kernels(w[..., None] * lam)
    return Ge + np.sum(G * k1, axis=-1) + 0.0, np.sum(G * k2, axis=-1) + 0.0


def loss_tangent(omega, G, lam, Ge: float = 0.0):
    """Loss tangent ``tan(delta) = G''/G'``."""
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    w = as_real_array(omega, "omega") + 0.0
    if Ge == 0.0:
        k1, k2 = _maxwell_kernels(w[..., None] * lam)
        gpp_over_w = np.sum(G * lam * (1.0 - k1), axis=-1)
        gp_over_w = np.sum(G * lam * k2, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return gpp_over_w / gp_over_w + 0.0
    g1, g2 = dynamic_moduli(w, G, lam, Ge)
    with np.errstate(divide="ignore", invalid="ignore"):
        return g2 / g1 + 0.0


def complex_viscosity(omega, G, lam, Ge: float = 0.0):
    """Dynamic viscosity ``eta' = G''/w``, its elastic counterpart ``eta'' = G'/w`` and the magnitude ``|eta*|``."""
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    w = as_real_array(omega, "omega") + 0.0
    k1, k2 = _maxwell_kernels(w[..., None] * lam)
    eta1 = np.sum(G * lam * (1.0 - k1), axis=-1) + 0.0
    eta2 = np.sum(G * lam * k2, axis=-1) + 0.0
    if Ge != 0.0:
        with np.errstate(divide="ignore"):
            eta2 = eta2 + Ge / w
    return eta1, eta2 + 0.0, np.hypot(eta1, eta2) + 0.0


def dissipation_per_cycle(gamma0: float, loss_modulus):
    """Energy dissipated per volume in one cycle of strain amplitude ``gamma0``: ``pi G'' gamma0^2``."""
    gamma0 = as_real_float(gamma0, "gamma0")
    g2 = as_real_array(loss_modulus, "loss_modulus", non_negative=True)
    return math.pi * g2 * gamma0**2 + 0.0


def oscillation_fit(t, stress, omega: float, gamma0: float) -> tuple[float, float]:
    """Least-squares fit of ``stress = gamma0 (G' sin wt + G'' cos wt)`` to sampled data; returns ``(G', G'')``."""
    t_arr = as_real_array(t, "t", ndim=1, min_size=2)
    stress_arr = as_real_array(stress, "stress", shape=t_arr.shape)
    omega = as_real_float(omega, "omega", positive=True)
    gamma0 = as_real_float(gamma0, "gamma0")
    if gamma0 == 0.0:
        raise ValueError("gamma0 must be non-zero")
    A = np.column_stack([np.sin(omega * t_arr), np.cos(omega * t_arr)])
    coef, *_ = np.linalg.lstsq(A, stress_arr, rcond=None)
    return float(coef[0] / gamma0) + 0.0, float(coef[1] / gamma0) + 0.0


def retardation_spectrum(G, lam, Ge: float = 0.0):
    """Retardation spectrum equivalent to a relaxation spectrum.

    Returns ``(Jg, J, tau, fluidity)`` such that the creep compliance is
    ``J(t) = Jg + sum_j J[j] (1 - exp(-t/tau[j])) + fluidity t``, with ``Jg = 1/(Ge + sum G)`` and
    ``fluidity = 1/eta0`` for a liquid (zero for a solid).  The retardation times are ``tau_j = -1/r_j`` where the
    ``r_j`` are the roots of ``P(s) = Ge + sum_k G_k lam_k s/(1 + s lam_k)`` (the Laplace transform of the modulus
    times ``s``); one root lies between each pair of neighbouring poles ``-1/lam_k`` and is found by bisection.
    A liquid with ``N`` active modes has ``N - 1`` retardation times, a solid ``N``.
    """
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    active = G > 0.0
    G, lam = G[active], lam[active]
    if G.size == 0:
        if Ge == 0.0:
            raise ValueError("at least one mode modulus or Ge must be positive")
        return 1.0 / Ge, np.array([]), np.array([]), 0.0
    order = np.argsort(lam)
    G, lam = G[order], lam[order]
    poles = -1.0 / lam  # increasing towards zero
    if np.any(np.diff(lam) == 0) or np.any(np.diff(poles) <= 0):
        raise ValueError("relaxation times of active modes must be distinct")
    n_modes = lam.size
    brackets = [(i, poles[i], poles[i + 1]) for i in range(n_modes - 1)]
    if Ge > 0.0:
        brackets.append((n_modes - 1, poles[-1], 0.0))

    sqrt_lam = np.sqrt(lam)
    roots = []
    slopes = []
    for idx_left, a, b in brackets:
        width = b - a
        # Logit bisection preserves full relative precision arbitrarily close to either pole
        t_lo, t_hi = -700.0, 700.0
        for _ in range(120):
            t_mid = 0.5 * (t_lo + t_hi)
            u = 1.0 / (1.0 + math.exp(-t_mid)) if t_mid >= 0.0 else math.exp(t_mid) / (1.0 + math.exp(t_mid))
            v = 1.0 / (1.0 + math.exp(t_mid)) if t_mid <= 0.0 else math.exp(-t_mid) / (1.0 + math.exp(-t_mid))
            s = a + u * width if u <= 0.5 else b - v * width
            dp = s - poles
            dp[idx_left] = u * width
            if idx_left + 1 < n_modes:
                dp[idx_left + 1] = -v * width
            with np.errstate(divide="ignore", over="ignore"):
                p_val = Ge + float(np.sum(G * (s / dp)))
            if p_val < 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        t_fin = 0.5 * (t_lo + t_hi)
        u = 1.0 / (1.0 + math.exp(-t_fin)) if t_fin >= 0.0 else math.exp(t_fin) / (1.0 + math.exp(t_fin))
        v = 1.0 / (1.0 + math.exp(t_fin)) if t_fin <= 0.0 else math.exp(-t_fin) / (1.0 + math.exp(-t_fin))
        r = a + u * width if u <= 0.5 else b - v * width
        dp = r - poles
        dp[idx_left] = u * width
        if idx_left + 1 < n_modes:
            dp[idx_left + 1] = -v * width
        sdp = sqrt_lam * dp
        roots.append(r)
        with np.errstate(divide="ignore", over="ignore"):
            slopes.append(float(np.sum(G / (sdp * sdp))))

    roots_arr = np.array(roots, dtype=float)
    slopes_arr = np.array(slopes, dtype=float)
    tau = -1.0 / roots_arr if roots_arr.size else np.array([])
    J = tau / slopes_arr if roots_arr.size else np.array([])
    Jg = 1.0 / (Ge + float(G.sum()))
    fluidity = 0.0 if Ge > 0.0 else 1.0 / float(np.sum(G * lam))
    return Jg, J, tau, fluidity


def creep_compliance(t, G, lam, Ge: float = 0.0):
    """Creep compliance ``J(t)`` from the retardation spectrum (see :func:`retardation_spectrum`)."""
    Jg, J, tau, fluidity = retardation_spectrum(G, lam, Ge)
    t_arr = as_real_array(t, "t", non_negative=True)
    return Jg + np.sum(J * (-np.expm1(-t_arr[..., None] / tau)), axis=-1) + fluidity * t_arr + 0.0


def recoverable_compliance(t, G, lam, Ge: float = 0.0):
    """Recoverable compliance after steady-state creep, ``J(t) - t/eta0``; long-time limit is ``Je0`` for a liquid."""
    Jg, J, tau, _ = retardation_spectrum(G, lam, Ge)
    t_arr = as_real_array(t, "t", non_negative=True)
    return Jg + np.sum(J * (-np.expm1(-t_arr[..., None] / tau)), axis=-1) + 0.0


def creep_by_stepping(t, stress, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Strain for a prescribed stress history, from the mode equations.

    In each interval the strain is linear and the increment is chosen such that the sum of the mode stresses after
    the exact update equals ``stress[i]``.  The material is stress-free at ``t[0]``; a non-zero ``stress[0]`` is
    reached by an instantaneous elastic strain ``stress[0]/(Ge + sum G)``.
    """
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    g_inst = Ge + float(G.sum())
    if g_inst <= 0.0:
        raise ValueError("at least one mode modulus or Ge must be positive")
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    stress_arr = as_real_array(stress, "stress", shape=t_arr.shape)
    gamma = np.zeros_like(t_arr)
    gamma[0] = stress_arr[0] / g_inst + 0.0
    tau_k = G * gamma[0]
    for i in range(1, t_arr.size):
        h = t_arr[i] - t_arr[i - 1]
        z = h / lam
        decay = np.exp(-z)
        z_safe = np.where(z <= 1.0, 1.0, z)
        phi = np.where(z <= 1.0, _phi0(z), (-np.expm1(-z_safe)) / z_safe)
        stiff = float(np.sum(G * phi)) + Ge
        dgam = (stress_arr[i] - float(np.sum(tau_k * decay)) - Ge * gamma[i - 1]) / stiff
        tau_k = tau_k * decay + G * phi * dgam
        gamma[i] = gamma[i - 1] + dgam + 0.0
    return gamma


def crossover_frequencies(
    G,
    lam,
    Ge: float = 0.0,
    w_min: float = 1e-6,
    w_max: float = 1e6,
    n: int = 4001,
) -> np.ndarray:
    """Frequencies at which ``G' = G''``, located on a logarithmic grid and refined by bisection."""
    G, lam = modes(G, lam)
    Ge = as_real_float(Ge, "Ge", non_negative=True)
    w_min = as_real_float(w_min, "w_min", positive=True)
    w_max = as_real_float(w_max, "w_max", positive=True)
    if not (w_min < w_max):
        raise ValueError("require 0 < w_min < w_max")
    n = as_int_param(n, "n", min_value=2)
    w = np.geomspace(w_min, w_max, n)
    g1, g2 = dynamic_moduli(w, G, lam, Ge)
    d = g1 - g2
    out = []
    for i in range(n):
        if d[i] == 0.0:
            out.append(float(w[i]))
        elif i + 1 < n and np.sign(d[i]) * np.sign(d[i + 1]) < 0.0:
            lo, hi = float(w[i]), float(w[i + 1])
            s_lo = float(np.sign(d[i]))
            for _ in range(100):
                mid = math.exp(0.5 * (math.log(lo) + math.log(hi)))
                a, b = dynamic_moduli(mid, G, lam, Ge)
                diff = float(a - b)
                if diff == 0.0:
                    lo = hi = mid
                    break
                if float(np.sign(diff)) == s_lo:
                    lo = mid
                else:
                    hi = mid
            out.append(math.exp(0.5 * (math.log(lo) + math.log(hi))))
    return np.array(out, dtype=float)


def ninomiya_ferry(t, G, lam, Ge: float = 0.0):
    """Approximate relaxation modulus ``G(t) ~ G'(w) - 0.40 G''(0.40 w) + 0.014 G''(10 w)`` at ``w = 1/t``."""
    w = 1.0 / as_real_array(t, "t", positive=True)
    return (
        dynamic_moduli(w, G, lam, Ge)[0]
        - 0.40 * dynamic_moduli(0.40 * w, G, lam, Ge)[1]
        + 0.014 * dynamic_moduli(10.0 * w, G, lam, Ge)[1]
    )


def critical_gel_moduli(omega, S: float, n: float):
    """Dynamic moduli of the critical gel ``G(t) = S t^(-n)``, ``0 < n < 1``."""
    S = as_real_float(S, "S", positive=True)
    n = as_real_float(n, "n")
    if not 0.0 < n < 1.0:
        raise ValueError("the relaxation exponent must lie between 0 and 1")
    w = as_real_array(omega, "omega", non_negative=True)
    g1 = S * math.gamma(1.0 - n) * math.cos(0.5 * n * math.pi) * w**n + 0.0
    return g1, g1 * math.tan(0.5 * n * math.pi) + 0.0
