"""General linear viscoelastic model: discrete relaxation spectra and the Boltzmann superposition integral (Chapter 9).

A material is described by ``N`` Maxwell modes with moduli ``G[k]`` (Pa) and relaxation times ``lam[k]`` (s), and
optionally an equilibrium modulus ``Ge`` for a solid.  The shear stress for a given strain history follows either
from the superposition integral or from one first-order differential equation per mode.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "modes",
    "relaxation_modulus",
    "memory_function",
    "zero_shear_viscosity",
    "mean_relaxation_times",
    "steady_state_compliance",
    "startup_viscosity",
    "cessation_viscosity",
    "stress_boltzmann",
    "stress_maxwell_modes",
    "spectrum_to_modes",
    "rouse_modes",
    "shift_modes",
]


def _maxwell_kernels(x) -> tuple[np.ndarray, np.ndarray]:
    """Overflow-safe rational Maxwell kernels ``x^2/(1 + x^2)`` and ``x/(1 + x^2)``."""
    x = np.asarray(x, dtype=float)
    big = np.abs(x) > 1.0
    xs = np.where(big, 0.0, x)
    inv = np.where(big, 1.0 / np.where(big, x, 1.0), 0.0)
    k1 = np.where(big, 1.0 / (1.0 + inv * inv), (xs * xs) / (1.0 + xs * xs))
    k2 = np.where(big, inv / (1.0 + inv * inv), xs / (1.0 + xs * xs))
    return k1, k2


def _phi0(z) -> np.ndarray:
    """Cancellation-free ``(1 - exp(-z))/z`` for arbitrary scalar or array ``z``."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) <= 1e-7
    zs = np.where(small, 1.0, z)
    return np.where(small, 1.0 - z * (0.5 - z * (1.0 / 6.0 - z / 24.0)), -np.expm1(-zs) / zs)


def modes(G, lam) -> tuple[np.ndarray, np.ndarray]:
    """Return validated mode arrays ``(G, lam)``: equal length, relaxation times positive, moduli not negative."""
    G = np.atleast_1d(np.asarray(G, float))
    lam = np.atleast_1d(np.asarray(lam, float))
    if G.shape != lam.shape or G.ndim != 1 or G.size == 0:
        raise ValueError("G and lam must be non-empty one-dimensional arrays of equal length")
    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(lam))) or np.any(lam <= 0) or np.any(G < 0):
        raise ValueError("relaxation times must be finite positive and moduli must be finite non-negative")
    return G, lam


def relaxation_modulus(t, G, lam, Ge: float = 0.0):
    """Relaxation modulus ``G(t) = Ge + sum_k G_k exp(-t/lam_k)`` for ``t >= 0``."""
    G, lam = modes(G, lam)
    t = np.asarray(t, float)
    return Ge + np.sum(G * np.exp(-t[..., None] / lam), axis=-1)


def memory_function(s, G, lam):
    """Memory function ``M(s) = -dG/ds = sum_k (G_k/lam_k) exp(-s/lam_k)``."""
    G, lam = modes(G, lam)
    s = np.asarray(s, float)
    return np.sum(G / lam * np.exp(-s[..., None] / lam), axis=-1)


def zero_shear_viscosity(G, lam) -> float:
    """Zero-shear viscosity ``eta0 = sum_k G_k lam_k``, the area under the relaxation modulus of a liquid."""
    G, lam = modes(G, lam)
    return float(np.sum(G * lam))


def mean_relaxation_times(G, lam) -> tuple[float, float]:
    """Number- and weight-average relaxation times ``eta0/sum(G)`` and ``sum(G lam^2)/eta0``."""
    G, lam = modes(G, lam)
    eta0 = np.sum(G * lam)
    return float(eta0 / np.sum(G)), float(np.sum(G * lam**2) / eta0)


def steady_state_compliance(G, lam) -> float:
    """Steady-state compliance ``Je0 = sum(G lam^2)/eta0^2`` of a viscoelastic liquid."""
    G, lam = modes(G, lam)
    return float(np.sum(G * lam**2) / np.sum(G * lam) ** 2)


def startup_viscosity(t, G, lam):
    """Stress growth coefficient ``eta+(t) = sum_k G_k lam_k (1 - exp(-t/lam_k))`` after start-up of steady shear."""
    G, lam = modes(G, lam)
    t = np.asarray(t, float)
    return np.sum(G * lam * (-np.expm1(-t[..., None] / lam)), axis=-1)


def cessation_viscosity(t, G, lam):
    """Stress decay coefficient ``eta-(t) = sum_k G_k lam_k exp(-t/lam_k)`` after cessation of steady shear."""
    G, lam = modes(G, lam)
    t = np.asarray(t, float)
    return np.sum(G * lam * np.exp(-t[..., None] / lam), axis=-1)


def stress_boltzmann(t, gamma, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Shear stress from the superposition integral for a sampled strain history.

    ``t`` are increasing times and ``gamma`` the strains at these times; the material is at rest with the strain
    ``gamma[0]`` before ``t[0]``.  Each interval contributes its strain increment times the relaxation modulus
    evaluated at the middle of the interval (midpoint rule, second order for smooth histories).
    """
    t = np.asarray(t, float)
    gamma = np.asarray(gamma, float)
    if t.ndim != 1 or t.shape != gamma.shape or np.any(np.diff(t) <= 0):
        raise ValueError("t must be increasing and gamma must have the same length")
    dgam = np.diff(gamma)
    tmid = 0.5 * (t[1:] + t[:-1])
    stress = np.zeros_like(t)
    for i in range(1, t.size):
        stress[i] = np.sum(relaxation_modulus(t[i] - tmid[:i], G, lam, Ge) * dgam[:i])
    return stress


def stress_maxwell_modes(t, gamma, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Shear stress from one Maxwell equation per mode, ``tau_k + lam_k dtau_k/dt = G_k lam_k dgamma/dt``.

    The strain is taken as linear in each interval, for which the update
    ``tau_k <- tau_k e^(-h/lam_k) + G_k lam_k (dgamma/h)(1 - e^(-h/lam_k))`` is exact.
    """
    G, lam = modes(G, lam)
    t = np.asarray(t, float)
    gamma = np.asarray(gamma, float)
    if t.ndim != 1 or t.shape != gamma.shape or np.any(np.diff(t) <= 0):
        raise ValueError("t must be increasing and gamma must have the same length")
    tau_k = np.zeros_like(G)
    stress = np.zeros_like(t)
    for i in range(1, t.size):
        h = t[i] - t[i - 1]
        decay = np.exp(-h / lam)
        tau_k = tau_k * decay + G * lam * (gamma[i] - gamma[i - 1]) / h * (1.0 - decay)
        stress[i] = tau_k.sum() + Ge * (gamma[i] - gamma[0])
    return stress


def spectrum_to_modes(spectrum, lam_min: float, lam_max: float, per_decade: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretise a continuous spectrum ``H(lam)`` into modes equally spaced in ``ln(lam)``: ``G_k = H(lam_k) dln(lam)``.

    The interval ``[lam_min, lam_max]`` is divided into cells of equal logarithmic width, about ``per_decade`` per
    decade, with one mode at the centre of each cell.
    """
    if not (0 < lam_min < lam_max) or per_decade <= 0:
        raise ValueError("need 0 < lam_min < lam_max and per_decade > 0")
    n = max(1, int(round(per_decade * np.log10(lam_max / lam_min))))
    edges = np.linspace(np.log(lam_min), np.log(lam_max), n + 1)
    lam = np.exp(0.5 * (edges[1:] + edges[:-1]))
    return np.asarray(spectrum(lam), float) * np.diff(edges), lam


def rouse_modes(G0: float, lam1: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rouse-type spectrum: ``n`` modes of equal modulus ``G0`` with ``lam_k = lam1/k^2``."""
    k = np.arange(1, n + 1)
    return np.full(n, float(G0)), lam1 / k**2


def shift_modes(G, lam, a_T: float, b_T: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Time-temperature superposition: relaxation times multiplied by ``a_T`` and moduli by ``b_T``."""
    G, lam = modes(G, lam)
    if a_T <= 0 or b_T <= 0:
        raise ValueError("shift factors must be positive")
    return G * b_T, lam * a_T
