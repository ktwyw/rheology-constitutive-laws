"""Small-strain material functions of a linear viscoelastic material and their interconversion (Chapter 10).

Everything is computed from a discrete relaxation spectrum ``(G[k], lam[k])`` with an optional equilibrium modulus
``Ge``: the dynamic moduli, the complex viscosity, the retardation spectrum and with it the creep and recovery
compliances.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from .lve import _maxwell_kernels, modes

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
    """Storage and loss moduli ``G' = Ge + sum G_k (w lam_k)^2/(1 + (w lam_k)^2)``, ``G'' = sum G_k w lam_k/(1 + (w lam_k)^2)``."""
    G, lam = modes(G, lam)
    k1, k2 = _maxwell_kernels(np.asarray(omega, float)[..., None] * lam)
    return Ge + np.sum(G * k1, axis=-1), np.sum(G * k2, axis=-1)


def loss_tangent(omega, G, lam, Ge: float = 0.0):
    """Loss tangent ``tan(delta) = G''/G'``."""
    g1, g2 = dynamic_moduli(omega, G, lam, Ge)
    return g2 / g1


def complex_viscosity(omega, G, lam, Ge: float = 0.0):
    """Dynamic viscosity ``eta' = G''/w``, its elastic counterpart ``eta'' = G'/w`` and the magnitude ``|eta*|``."""
    G, lam = modes(G, lam)
    w = np.asarray(omega, float)
    k1, k2 = _maxwell_kernels(w[..., None] * lam)
    eta1 = np.sum(G * lam * (1.0 - k1), axis=-1)
    eta2 = np.sum(G * lam * k2, axis=-1)
    if Ge != 0.0:
        with np.errstate(divide="ignore"):
            eta2 = eta2 + Ge / w
    return eta1, eta2, np.hypot(eta1, eta2)


def dissipation_per_cycle(gamma0: float, loss_modulus):
    """Energy dissipated per volume in one cycle of strain amplitude ``gamma0``: ``pi G'' gamma0^2``."""
    return math.pi * np.asarray(loss_modulus, float) * gamma0**2


def oscillation_fit(t, stress, omega: float, gamma0: float) -> tuple[float, float]:
    """Least-squares fit of ``stress = gamma0 (G' sin wt + G'' cos wt)`` to sampled data; returns ``(G', G'')``."""
    t = np.asarray(t, float)
    A = np.column_stack([np.sin(omega * t), np.cos(omega * t)])
    coef, *_ = np.linalg.lstsq(A, np.asarray(stress, float), rcond=None)
    return float(coef[0] / gamma0), float(coef[1] / gamma0)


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
    if not np.isfinite(Ge) or Ge < 0.0:
        raise ValueError("Ge must be finite and non-negative")
    active = G > 0.0
    G, lam = G[active], lam[active]
    if G.size == 0:
        if Ge == 0.0:
            raise ValueError("at least one mode modulus or Ge must be positive")
        return 1.0 / Ge, np.array([]), np.array([]), 0.0
    order = np.argsort(lam)
    G, lam = G[order], lam[order]
    if np.any(np.diff(lam) == 0):
        raise ValueError("relaxation times of active modes must be distinct")
    poles = -1.0 / lam                       # increasing towards zero
    n_modes = lam.size
    brackets = [(i, poles[i], poles[i + 1]) for i in range(n_modes - 1)]
    if Ge > 0.0:
        brackets.append((n_modes - 1, poles[-1], 0.0))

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
            p_val = Ge + float(np.sum(G * s / dp))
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
        roots.append(r)
        slopes.append(float(np.sum(G / (lam * dp**2))))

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
    t = np.asarray(t, float)
    return Jg + np.sum(J * (-np.expm1(-t[..., None] / tau)), axis=-1) + fluidity * t


def recoverable_compliance(t, G, lam, Ge: float = 0.0):
    """Recoverable compliance after steady-state creep, ``J(t) - t/eta0``; its long-time limit is ``Je0`` for a liquid."""
    Jg, J, tau, _ = retardation_spectrum(G, lam, Ge)
    t = np.asarray(t, float)
    return Jg + np.sum(J * (-np.expm1(-t[..., None] / tau)), axis=-1)


def creep_by_stepping(t, stress, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Strain for a prescribed stress history, from the mode equations.

    In each interval the strain is linear and the increment is chosen such that the sum of the mode stresses after
    the exact update equals ``stress[i]``.  The material is stress-free at ``t[0]``; a non-zero ``stress[0]`` is
    reached by an instantaneous elastic strain ``stress[0]/(Ge + sum G)``.
    """
    G, lam = modes(G, lam)
    t = np.asarray(t, float)
    stress = np.asarray(stress, float)
    if t.ndim != 1 or t.shape != stress.shape or np.any(np.diff(t) <= 0):
        raise ValueError("t must be increasing and stress must have the same length")
    gamma = np.zeros_like(t)
    gamma[0] = stress[0] / (Ge + G.sum())
    tau_k = G * gamma[0]
    for i in range(1, t.size):
        h = t[i] - t[i - 1]
        decay = np.exp(-h / lam)
        stiff = np.sum(G * lam / h * (1.0 - decay)) + Ge
        dgam = (stress[i] - np.sum(tau_k * decay) - Ge * gamma[i - 1]) / stiff
        tau_k = tau_k * decay + G * lam * dgam / h * (1.0 - decay)
        gamma[i] = gamma[i - 1] + dgam
    return gamma


def crossover_frequencies(G, lam, Ge: float = 0.0, w_min: float = 1e-6, w_max: float = 1e6, n: int = 4001) -> np.ndarray:
    """Frequencies at which ``G' = G''``, located on a logarithmic grid and refined by bisection."""
    w = np.logspace(np.log10(w_min), np.log10(w_max), n)
    g1, g2 = dynamic_moduli(w, G, lam, Ge)
    d = g1 - g2
    out = []
    for i in range(n):
        if d[i] == 0.0:
            out.append(float(w[i]))
        elif i + 1 < n and d[i] * d[i + 1] < 0.0:
            lo, hi = float(w[i]), float(w[i + 1])
            s_lo = np.sign(d[i])
            for _ in range(100):
                mid = math.sqrt(lo * hi)
                a, b = dynamic_moduli(mid, G, lam, Ge)
                diff = float(a - b)
                if diff == 0.0:
                    lo = hi = mid
                    break
                if np.sign(diff) == s_lo:
                    lo = mid
                else:
                    hi = mid
            out.append(math.sqrt(lo * hi))
    return np.array(out, dtype=float)


def ninomiya_ferry(t, G, lam, Ge: float = 0.0):
    """Approximate relaxation modulus from the dynamic moduli, ``G(t) ~ G'(w) - 0.40 G''(0.40 w) + 0.014 G''(10 w)`` at ``w = 1/t``."""
    w = 1.0 / np.asarray(t, float)
    return dynamic_moduli(w, G, lam, Ge)[0] - 0.40 * dynamic_moduli(0.40 * w, G, lam, Ge)[1] + 0.014 * dynamic_moduli(10.0 * w, G, lam, Ge)[1]


def critical_gel_moduli(omega, S: float, n: float):
    """Dynamic moduli of the critical gel ``G(t) = S t^(-n)``, ``0 < n < 1``: ``G' = S Gamma(1-n) cos(n pi/2) w^n``, ``G'' = G' tan(n pi/2)``."""
    if not 0.0 < n < 1.0:
        raise ValueError("the relaxation exponent must lie between 0 and 1")
    omega = np.asarray(omega, float)
    g1 = S * math.gamma(1.0 - n) * math.cos(0.5 * n * math.pi) * omega**n
    return g1, g1 * math.tan(0.5 * n * math.pi)
