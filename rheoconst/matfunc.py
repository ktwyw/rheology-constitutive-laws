"""Small-strain material functions of a linear viscoelastic material and their interconversion (Chapter 10).

Everything is computed from a discrete relaxation spectrum ``(G[k], lam[k])`` with an optional equilibrium modulus
``Ge``: the dynamic moduli, the complex viscosity, the retardation spectrum and with it the creep and recovery
compliances.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from .lve import modes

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
    x = np.asarray(omega, float)[..., None] * lam
    return Ge + np.sum(G * x**2 / (1.0 + x**2), axis=-1), np.sum(G * x / (1.0 + x**2), axis=-1)


def loss_tangent(omega, G, lam, Ge: float = 0.0):
    """Loss tangent ``tan(delta) = G''/G'``."""
    g1, g2 = dynamic_moduli(omega, G, lam, Ge)
    return g2 / g1


def complex_viscosity(omega, G, lam, Ge: float = 0.0):
    """Dynamic viscosity ``eta' = G''/w``, its elastic counterpart ``eta'' = G'/w`` and the magnitude ``|eta*|``."""
    omega = np.asarray(omega, float)
    g1, g2 = dynamic_moduli(omega, G, lam, Ge)
    return g2 / omega, g1 / omega, np.hypot(g1, g2) / omega


def dissipation_per_cycle(gamma0: float, loss_modulus):
    """Energy dissipated per volume in one cycle of strain amplitude ``gamma0``: ``pi G'' gamma0^2``."""
    return math.pi * np.asarray(loss_modulus, float) * gamma0**2


def oscillation_fit(t, stress, omega: float, gamma0: float) -> tuple[float, float]:
    """Least-squares fit of ``stress = gamma0 (G' sin wt + G'' cos wt)`` to sampled data; returns ``(G', G'')``."""
    t = np.asarray(t, float)
    A = np.column_stack([np.sin(omega * t), np.cos(omega * t)])
    coef, *_ = np.linalg.lstsq(A, np.asarray(stress, float), rcond=None)
    return float(coef[0] / gamma0), float(coef[1] / gamma0)


def _p(s, G, lam, Ge):
    return Ge + np.sum(G * lam * s / (1.0 + s * lam))


def retardation_spectrum(G, lam, Ge: float = 0.0):
    """Retardation spectrum equivalent to a relaxation spectrum.

    Returns ``(Jg, J, tau, fluidity)`` such that the creep compliance is
    ``J(t) = Jg + sum_j J[j] (1 - exp(-t/tau[j])) + fluidity t``, with ``Jg = 1/(Ge + sum G)`` and
    ``fluidity = 1/eta0`` for a liquid (zero for a solid).  The retardation times are ``tau_j = -1/r_j`` where the
    ``r_j`` are the roots of ``P(s) = Ge + sum_k G_k lam_k s/(1 + s lam_k)`` (the Laplace transform of the modulus
    times ``s``); one root lies between each pair of neighbouring poles ``-1/lam_k`` and is found by bisection.
    A liquid with ``N`` modes has ``N - 1`` retardation times, a solid ``N``.
    """
    G, lam = modes(G, lam)
    order = np.argsort(lam)
    G, lam = G[order], lam[order]
    if np.any(np.diff(lam) == 0):
        raise ValueError("relaxation times must be distinct")
    poles = -1.0 / lam                       # increasing towards zero
    brackets = [(poles[i], poles[i + 1]) for i in range(lam.size - 1)]
    if Ge > 0:
        brackets.append((poles[-1], 0.0))
    roots = []
    for a, b in brackets:
        width = b - a
        lo, hi = a + 1e-14 * width, b - 1e-14 * width if b < 0 else 0.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if _p(mid, G, lam, Ge) < 0:      # P rises from -infinity to +infinity (or to Ge) across the bracket
                lo = mid
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))
    roots = np.array(roots)
    tau = -1.0 / roots if roots.size else np.array([])
    slope = np.array([np.sum(G * lam / (1.0 + r * lam) ** 2) for r in roots])   # P'(r_j)
    J = tau / slope if roots.size else np.array([])
    Jg = 1.0 / (Ge + G.sum())
    fluidity = 0.0 if Ge > 0 else 1.0 / np.sum(G * lam)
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
    for i in np.nonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0]:
        lo, hi = w[i], w[i + 1]
        for _ in range(100):
            mid = math.sqrt(lo * hi)
            a, b = dynamic_moduli(mid, G, lam, Ge)
            if np.sign(a - b) == np.sign(d[i]):
                lo = mid
            else:
                hi = mid
        out.append(math.sqrt(lo * hi))
    return np.array(out)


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
