"""General linear viscoelastic model: discrete relaxation spectra and the Boltzmann superposition integral (Chapter 9).

A material is described by ``N`` Maxwell modes with moduli ``G[k]`` (Pa) and relaxation times ``lam[k]`` (s), and
optionally an equilibrium modulus ``Ge`` for a solid.  The shear stress for a given strain history follows either
from the superposition integral or from one first-order differential equation per mode.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float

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
    return k1 + 0.0, k2 + 0.0


def _phi0(z) -> np.ndarray:
    """Cancellation-free ``(1 - exp(-z))/z`` for arbitrary scalar or array ``z``."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) <= 1e-7
    zs = np.where(small, 1.0, z)
    return np.where(small, 1.0 - z * (0.5 - z * (1.0 / 6.0 - z / 24.0)), -np.expm1(-zs) / zs) + 0.0


def _phi1(z) -> np.ndarray:
    """Cancellation-free ``(1 - exp(-z)*(1 + z))/z^2`` for non-negative ``z``."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) < 1e-3
    zs = np.where(small, 1.0, np.minimum(z, 750.0))
    series = 0.5 - z * (1.0 / 3.0 - z * (1.0 / 8.0 - z / 30.0))
    tail = np.where(z > 750.0, 0.0, np.exp(-zs) * (1.0 + zs))
    return np.where(small, series, (1.0 - tail) / np.where(small, 1.0, z * z)) + 0.0


def modes(G, lam) -> tuple[np.ndarray, np.ndarray]:
    """Return validated mode arrays ``(G, lam)``: equal length, relaxation times positive, moduli not negative."""
    G_raw = as_real_array(G, "G", non_negative=True)
    lam_raw = as_real_array(lam, "lam", positive=True)
    if G_raw.ndim > 1 or lam_raw.ndim > 1:
        raise ValueError("G and lam must be non-empty one-dimensional arrays of equal length")
    G_arr = np.atleast_1d(G_raw) + 0.0
    lam_arr = np.atleast_1d(lam_raw) + 0.0
    if G_arr.shape != lam_arr.shape or G_arr.size == 0:
        raise ValueError("G and lam must be non-empty one-dimensional arrays of equal length")
    return G_arr, lam_arr


def relaxation_modulus(t, G, lam, Ge: float = 0.0):
    """Relaxation modulus ``G(t) = Ge + sum_k G_k exp(-t/lam_k)`` for ``t >= 0``."""
    G, lam = modes(G, lam)
    Ge_val = as_real_float(Ge, "Ge", non_negative=True)
    t_arr = as_real_array(t, "t", non_negative=True)
    out = (Ge_val + np.sum(G * np.exp(-t_arr[..., None] / lam), axis=-1)) + 0.0
    return float(out) + 0.0 if np.ndim(t) == 0 else out


def memory_function(s, G, lam):
    """Memory function ``M(s) = -dG/ds = sum_k (G_k/lam_k) exp(-s/lam_k)``."""
    G, lam = modes(G, lam)
    s_arr = as_real_array(s, "s", non_negative=True)
    out = np.sum(G / lam * np.exp(-s_arr[..., None] / lam), axis=-1) + 0.0
    return float(out) + 0.0 if np.ndim(s) == 0 else out


def zero_shear_viscosity(G, lam) -> float:
    """Zero-shear viscosity ``eta0 = sum_k G_k lam_k``, the area under the relaxation modulus of a liquid."""
    G, lam = modes(G, lam)
    return float(np.sum(G * lam)) + 0.0


def mean_relaxation_times(G, lam) -> tuple[float, float]:
    """Number- and weight-average relaxation times ``eta0/sum(G)`` and ``sum(G lam^2)/eta0``."""
    G, lam = modes(G, lam)
    g_sum = float(np.sum(G))
    if g_sum <= 0.0:
        raise ValueError("at least one mode must have a positive modulus")
    eta0 = float(np.sum(G * lam))
    return float(eta0 / g_sum) + 0.0, float(np.sum(G * lam**2) / eta0) + 0.0


def steady_state_compliance(G, lam) -> float:
    """Steady-state compliance ``Je0 = sum(G lam^2)/eta0^2`` of a viscoelastic liquid."""
    G, lam = modes(G, lam)
    if float(np.sum(G)) <= 0.0:
        raise ValueError("at least one mode must have a positive modulus")
    eta0 = float(np.sum(G * lam))
    return float(np.sum(G * lam**2) / eta0**2) + 0.0


def startup_viscosity(t, G, lam):
    """Stress growth coefficient ``eta+(t) = sum_k G_k lam_k (1 - exp(-t/lam_k))`` after start-up of steady shear."""
    G, lam = modes(G, lam)
    t_arr = as_real_array(t, "t", non_negative=True)
    out = np.sum(G * lam * (-np.expm1(-t_arr[..., None] / lam)), axis=-1) + 0.0
    return float(out) + 0.0 if np.ndim(t) == 0 else out


def cessation_viscosity(t, G, lam):
    """Stress decay coefficient ``eta-(t) = sum_k G_k lam_k exp(-t/lam_k)`` after cessation of steady shear."""
    G, lam = modes(G, lam)
    t_arr = as_real_array(t, "t", non_negative=True)
    out = np.sum(G * lam * np.exp(-t_arr[..., None] / lam), axis=-1) + 0.0
    return float(out) + 0.0 if np.ndim(t) == 0 else out


def stress_boltzmann(t, gamma, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Shear stress from the superposition integral for a sampled strain history.

    ``t`` are increasing times and ``gamma`` the strains at these times; the material is at rest with the strain
    ``gamma[0]`` before ``t[0]``.  Each interval contributes its strain increment times the relaxation modulus
    evaluated at the middle of the interval (midpoint rule, second order for smooth histories).
    """
    G, lam = modes(G, lam)
    Ge_val = as_real_float(Ge, "Ge", non_negative=True)
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    gamma_arr = as_real_array(gamma, "gamma", ndim=1, min_size=1)
    if t_arr.shape != gamma_arr.shape:
        raise ValueError("t must be increasing and gamma must have the same length")
    stress = np.zeros_like(t_arr)
    if t_arr.size == 1:
        return stress
    dgam = np.diff(gamma_arr)
    tmid = 0.5 * (t_arr[1:] + t_arr[:-1])
    for i in range(1, t_arr.size):
        dt = t_arr[i] - tmid[:i]
        g_mod = Ge_val + np.sum(G * np.exp(-dt[:, None] / lam), axis=-1)
        stress[i] = np.sum(g_mod * dgam[:i])
    return stress + 0.0


def stress_maxwell_modes(t, gamma, G, lam, Ge: float = 0.0) -> np.ndarray:
    """Shear stress from one Maxwell equation per mode, ``tau_k + lam_k dtau_k/dt = G_k lam_k dgamma/dt``.

    The strain is taken as linear in each interval, for which the update
    ``tau_k <- tau_k e^(-h/lam_k) + G_k lam_k (dgamma/h)(1 - e^(-h/lam_k))`` is exact.
    """
    G, lam = modes(G, lam)
    Ge_val = as_real_float(Ge, "Ge", non_negative=True)
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    gamma_arr = as_real_array(gamma, "gamma", ndim=1, min_size=1)
    if t_arr.shape != gamma_arr.shape:
        raise ValueError("t must be increasing and gamma must have the same length")
    tau_k = np.zeros_like(G)
    stress = np.zeros_like(t_arr)
    for i in range(1, t_arr.size):
        h = t_arr[i] - t_arr[i - 1]
        dgam = gamma_arr[i] - gamma_arr[i - 1]
        with np.errstate(over="ignore"):
            z = h / lam
        decay = np.exp(-z)
        small_z = z <= 1.0
        safe_z = np.where(small_z, 1.0, z)
        inc = np.where(
            small_z,
            G * dgam * _phi0(np.where(small_z, z, 1.0)),
            G * (1.0 / safe_z) * dgam * (-np.expm1(-safe_z)),
        )
        tau_k = tau_k * decay + inc
        stress[i] = tau_k.sum() + Ge_val * (gamma_arr[i] - gamma_arr[0])
    return stress + 0.0


def spectrum_to_modes(spectrum, lam_min: float, lam_max: float, per_decade: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretise a continuous spectrum ``H(lam)`` equally spaced in ``ln(lam)``: ``G_k = H(lam_k) dln(lam)``.

    The interval ``[lam_min, lam_max]`` is divided into cells of equal logarithmic width, about ``per_decade`` per
    decade, with one mode at the centre of each cell.
    """
    lam_min_val = as_real_float(lam_min, "lam_min", positive=True)
    lam_max_val = as_real_float(lam_max, "lam_max", positive=True)
    per_dec_val = as_real_float(per_decade, "per_decade", positive=True)
    if not (lam_min_val < lam_max_val):
        raise ValueError("need 0 < lam_min < lam_max and per_decade > 0")
    n = max(1, int(round(per_dec_val * np.log10(lam_max_val / lam_min_val))))
    edges = np.linspace(np.log(lam_min_val), np.log(lam_max_val), n + 1)
    lam = np.exp(0.5 * (edges[1:] + edges[:-1]))
    spec = as_real_array(spectrum(lam), "spectrum(lam)", non_negative=True)
    return (spec * np.diff(edges)) + 0.0, lam + 0.0


def rouse_modes(G0: float, lam1: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rouse-type spectrum: ``n`` modes of equal modulus ``G0`` with ``lam_k = lam1/k^2``."""
    G0_val = as_real_float(G0, "G0", positive=True)
    lam1_val = as_real_float(lam1, "lam1", positive=True)
    n_val = as_int_param(n, "n", min_value=1)
    k = np.arange(1, n_val + 1, dtype=float)
    return np.full(n_val, G0_val) + 0.0, (lam1_val / (k * k)) + 0.0


def shift_modes(G, lam, a_T: float, b_T: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Time-temperature superposition: relaxation times multiplied by ``a_T`` and moduli by ``b_T``."""
    G, lam = modes(G, lam)
    a_T_val = as_real_float(a_T, "a_T", positive=True)
    b_T_val = as_real_float(b_T, "b_T", positive=True)
    return (G * b_T_val) + 0.0, (lam * a_T_val) + 0.0
