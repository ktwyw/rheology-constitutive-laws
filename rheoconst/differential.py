"""Maxwell-type differential models: Giesekus, Phan-Thien-Tanner, Larson, White-Metzner, Johnson-Segalman (Ch. 16).

All have the form ``tau_uc + f_c(tau, D) + tau/lam + f_d(tau) = 2 G D`` with the upper-convected derivative
``tau_uc``.  Each factory returns a rate function ``rate(tau, L, eta0, lam)`` with the signature used by
:func:`rheoconst.convected.integrate_stress`, where ``eta0 = G lam`` is the viscosity of the mode.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .kinematics import rate_of_deformation
from .kinematics import shear_rate as _kin_shear_rate

__all__ = [
    "ucm",
    "giesekus",
    "phan_thien_tanner",
    "larson",
    "white_metzner",
    "johnson_segalman",
    "steady_stress",
    "steady_shear",
    "steady_extension",
    "step_shear_damping",
    "giesekus_shear_exact",
    "giesekus_uniaxial_exact",
    "johnson_segalman_shear_exact",
    "white_metzner_shear_exact",
]


def _base(tau, L, eta0, lam):
    """Upper-convected Maxwell rate: ``L tau + tau L^T - tau/lam + 2 G D``; returns it with ``D`` and ``G``."""
    D = rate_of_deformation(L)
    G = eta0 / lam
    return L @ tau + tau @ L.T - tau / lam + 2.0 * G * D, D, G


def ucm():
    """Upper-convected Maxwell model (``f_c = f_d = 0``)."""

    def rate(tau, L, eta0, lam):
        return _base(tau, L, eta0, lam)[0]

    return rate


def giesekus(alpha: float):
    """Giesekus model: ``f_d = (alpha/(lam G)) tau.tau``, ``0 <= alpha <= 1``."""
    alpha = as_real_float(alpha, "alpha")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Giesekus mobility factor alpha must lie in [0, 1]")

    def rate(tau, L, eta0, lam):
        base, _, G = _base(tau, L, eta0, lam)
        if G == 0.0:
            return base
        return base - (alpha / (lam * G)) * (tau @ tau)

    return rate


def phan_thien_tanner(epsilon: float, xi: float = 0.0, exponential: bool = True):
    """Phan-Thien-Tanner model: ``f_c = xi (D.tau + tau.D)`` and ``f_d = [Y(tr tau) - 1] tau/lam``.

    ``Y = exp(epsilon tr(tau)/G)`` for the exponential form and ``1 + epsilon tr(tau)/G`` for the linear form.
    """
    epsilon = as_real_float(epsilon, "epsilon", non_negative=True)
    xi = as_real_float(xi, "xi")
    if not (0.0 <= xi <= 2.0):
        raise ValueError("PTT slip parameter xi must lie in [0, 2]")
    if not isinstance(exponential, (bool, np.bool_)):
        raise ValueError("exponential must be a boolean")
    exp_flag = bool(exponential)

    def rate(tau, L, eta0, lam):
        base, D, G = _base(tau, L, eta0, lam)
        if G == 0.0:
            return base - xi * (D @ tau + tau @ D)
        x = epsilon * np.trace(tau) / G
        ym1 = np.expm1(np.clip(x, -700.0, 700.0)) if exp_flag else x
        return base - xi * (D @ tau + tau @ D) - (ym1 / lam) * tau

    rate.slip = xi
    rate._ptt_eps = None if exp_flag else epsilon
    return rate


def larson(alpha: float):
    """Larson's partially extending model: ``f_c = (2 alpha/(3 G)) (D:tau) (tau + G I)``."""
    alpha = as_real_float(alpha, "alpha", non_negative=True)

    def rate(tau, L, eta0, lam):
        base, D, G = _base(tau, L, eta0, lam)
        if G == 0.0:
            return base
        return base - 2.0 * alpha / (3.0 * G) * np.sum(D * tau) * (tau + G * np.eye(3))

    return rate


def white_metzner(a: float):
    """White-Metzner model: ``f_c = a sqrt(2 D:D) tau``, a relaxation time ``lam/(1 + a lam rate)``."""
    a = as_real_float(a, "a", non_negative=True)

    def rate(tau, L, eta0, lam):
        base, _, _ = _base(tau, L, eta0, lam)
        return base - a * _kin_shear_rate(L) * tau

    return rate


def johnson_segalman(xi: float):
    """Johnson-Segalman model: ``f_c = xi (D.tau + tau.D)`` (Gordon-Schowalter derivative with slip ``xi``)."""
    xi = as_real_float(xi, "xi")
    if not (0.0 <= xi <= 2.0):
        raise ValueError("Johnson-Segalman slip parameter xi must lie in [0, 2]")

    def rate(tau, L, eta0, lam):
        base, D, _ = _base(tau, L, eta0, lam)
        return base - xi * (D @ tau + tau @ D)

    rate.slip = xi
    return rate


def _newton(rate, L, eta0, lam, tau, iterations: int = 40, tol: float = 1e-13):
    """Newton iteration for ``rate(tau) = 0`` in the six independent stress components, with a numerical Jacobian."""
    idx = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    G = eta0 / lam

    def pack(t):
        return np.array([t[i, j] for i, j in idx])

    def unpack(v):
        t = np.zeros((3, 3))
        for k, (i, j) in enumerate(idx):
            t[i, j] = t[j, i] = v[k]
        return t

    def scale(v):  # size of the individual terms of the rate, for a relative tolerance
        return (G + np.abs(v).max()) * (1.0 / lam + np.abs(L).max())

    v = pack(tau)
    for k in range(iterations):
        r = pack(rate(unpack(v), L, eta0, lam))
        if not np.all(np.isfinite(r)):
            return unpack(v), False
        converged = k >= 2 and np.abs(r).max() < tol * scale(v)  # two steps at least: small normal stresses need them
        J = np.zeros((6, 6))
        for j in range(6):
            dv = np.zeros(6)
            dv[j] = 1e-6 * G + 1e-7 * abs(v[j])
            J[:, j] = (pack(rate(unpack(v + dv), L, eta0, lam)) - pack(rate(unpack(v - dv), L, eta0, lam))) / (
                2.0 * dv[j]
            )
        if not np.all(np.isfinite(J)):
            return unpack(v), False
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return unpack(v), False
        if not np.all(np.isfinite(step)):
            return unpack(v), False
        v = v + step
        if converged:  # one more step after convergence polishes the small components
            return unpack(v), True
    r_fin = pack(rate(unpack(v), L, eta0, lam))
    return unpack(v), bool(np.all(np.isfinite(r_fin)) and np.abs(r_fin).max() < 1e-8 * scale(v))


def _admissible(tau, G, slip, ptt_eps=None) -> bool:
    """True if structure tensor ``I + (1 - slip) tau/G`` is PSD and linear PTT ``1 + eps tr(tau)/G > 0``."""
    if ptt_eps is not None and 1.0 + ptt_eps * float(np.trace(tau)) / G <= 0.0:
        return False
    return bool(np.linalg.eigvalsh(np.eye(3) + (1.0 - slip) * tau / G).min() > -1e-9)


def steady_stress(rate, L, eta0: float, lam: float, growth: float = 1.25) -> np.ndarray:
    """Steady stress of one mode in the homogeneous flow ``L``, by continuation from slow flow.

    The velocity gradient is scaled up from a Weissenberg number of 0.01 in steps of the factor ``growth``; each
    steady state is found by Newton's method starting from the previous one, and the step is reduced when the
    iteration fails or leaves the physical branch (positive-definite structure tensor ``I + (1 - xi) tau/G``).
    Returns an array of ``nan`` where the branch of solutions that starts at rest ends.
    """
    L_arr = as_real_array(L, "L", shape=(3, 3))
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    growth = as_real_float(growth, "growth")
    if growth <= 1.0:
        raise ValueError("growth must be > 1")
    if eta0 == 0.0:
        return np.zeros((3, 3))
    D = rate_of_deformation(L_arr)
    size = _kin_shear_rate(L_arr) * lam
    if size == 0.0:
        return np.zeros((3, 3))
    G = eta0 / lam
    slip = getattr(rate, "slip", 0.0)
    ptt_eps = getattr(rate, "_ptt_eps", None)
    s = min(1.0, 0.01 / size)
    with np.errstate(over="ignore", invalid="ignore"):
        tau, ok = _newton(rate, L_arr * s, eta0, lam, 2.0 * eta0 * D * s)
        if not (ok and np.all(np.isfinite(tau)) and _admissible(tau, G, slip, ptt_eps)):
            return np.full((3, 3), np.nan)
        factor = growth
        while s < 1.0:
            s_new = min(1.0, s * factor)
            trial, ok = _newton(rate, L_arr * s_new, eta0, lam, tau)
            if ok and np.all(np.isfinite(trial)) and _admissible(trial, G, slip, ptt_eps):
                s, tau = s_new, trial
                factor = min(growth, factor**1.5)
            else:  # a smaller step in the rate; give up when the branch ends
                factor = math.sqrt(factor)
                if factor < 1.0 + 1e-4:
                    return np.full((3, 3), np.nan)
    return tau + 0.0


def _modes_eta_lam(eta0, lam) -> tuple[np.ndarray, np.ndarray]:
    e = np.atleast_1d(as_real_array(eta0, "eta0", non_negative=True))
    la = np.atleast_1d(as_real_array(lam, "lam", positive=True))
    if e.ndim != 1 or e.shape != la.shape or e.size == 0:
        raise ValueError("eta0 and lam must be non-empty 1D arrays of equal length")
    return e, la


def steady_shear(rate, shear_rate, eta0, lam):
    """Steady ``(eta, psi1, psi2)`` in shear, summed over the modes ``eta0[k]``, ``lam[k]`` (scalars or arrays)."""
    eta0_arr, lam_arr = _modes_eta_lam(eta0, lam)
    sr_arr = as_real_array(shear_rate, "shear_rate")
    rates = np.atleast_1d(sr_arr).ravel()
    out = np.zeros((rates.size, 3))
    lam_max = float(lam_arr.max())
    for i, r_val in enumerate(rates):
        r = float(r_val)
        if r == 0.0:
            # 2-point linear Richardson extrapolation recovers both O(|r|) White-Metzner and O(r^2) smooth limits
            r1 = 1e-7 / lam_max
            r2 = 2.0 * r1
            L1, L2 = np.zeros((3, 3)), np.zeros((3, 3))
            L1[0, 1], L2[0, 1] = r1, r2
            tau1 = sum(steady_stress(rate, L1, float(e), float(la)) for e, la in zip(eta0_arr, lam_arr, strict=True))
            tau2 = sum(steady_stress(rate, L2, float(e), float(la)) for e, la in zip(eta0_arr, lam_arr, strict=True))
            psi1_1, psi2_1 = (tau1[0, 0] - tau1[1, 1]) / r1**2, (tau1[1, 1] - tau1[2, 2]) / r1**2
            psi1_2, psi2_2 = (tau2[0, 0] - tau2[1, 1]) / r2**2, (tau2[1, 1] - tau2[2, 2]) / r2**2
            out[i] = float(np.sum(eta0_arr)), 2.0 * psi1_1 - psi1_2 + 0.0, 2.0 * psi2_1 - psi2_2 + 0.0
            continue
        L = np.zeros((3, 3))
        L[0, 1] = r
        tau = sum(steady_stress(rate, L, float(e), float(la)) for e, la in zip(eta0_arr, lam_arr, strict=True))
        out[i] = tau[0, 1] / r + 0.0, (tau[0, 0] - tau[1, 1]) / r**2 + 0.0, (tau[1, 1] - tau[2, 2]) / r**2 + 0.0
    out_shaped = out.reshape(sr_arr.shape + (3,)) + 0.0
    return out_shaped if np.ndim(shear_rate) else out[0]


def steady_extension(rate, extension_rate, eta0, lam, m: float = -0.5):
    """Steady extensional viscosity ``(tau11 - tau33)/rate`` summed over modes; ``nan`` if unphysical/nonexistent.

    The extension rates along 1, 2, 3 are ``rate``, ``m rate``, ``-(1 + m) rate``.
    """
    eta0_arr, lam_arr = _modes_eta_lam(eta0, lam)
    m = as_real_float(m, "m")
    er_arr = as_real_array(extension_rate, "extension_rate")
    rates = np.atleast_1d(er_arr).ravel()
    out = np.zeros(rates.size)
    eta_sum = float(np.sum(eta0_arr))
    for i, r_val in enumerate(rates):
        r = float(r_val)
        if r == 0.0:
            out[i] = 2.0 * (2.0 + m) * eta_sum + 0.0
            continue
        L = np.diag([r, m * r, -(1.0 + m) * r])
        tau = sum(steady_stress(rate, L, float(e), float(la)) for e, la in zip(eta0_arr, lam_arr, strict=True))
        out[i] = (tau[0, 0] - tau[2, 2]) / r + 0.0
    if eta_sum > 0.0 and abs(2.0 + m) > 1e-12:
        out[(2.0 + m) * out <= 0.0] = np.nan  # opposite sign to Trouton limit is unphysical branch beyond singularity
    out_shaped = out.reshape(er_arr.shape) + 0.0
    return out_shaped if np.ndim(extension_rate) else float(out_shaped) + 0.0


def step_shear_damping(rate, gamma, steps: int = 400):
    """Damping function right after a step shear, ``tau12/(G gamma)``, integrated directly in strain ``s in [0, |g|]``.

    Setting ``eta0 = lam = 1e200`` fixes ``G = 1`` while driving ``1/lam = 1e-200`` to zero so relaxation terms
    vanish identically even for exponential PTT at large strains.
    """
    steps = as_int_param(steps, "steps", min_value=1)
    g_arr = as_real_array(gamma, "gamma")
    gammas = np.atleast_1d(g_arr).ravel()
    out = np.zeros(gammas.size)
    eta0_inf, lam_inf = 1e200, 1e200
    for i, g_val in enumerate(gammas):
        g = float(g_val)
        if g == 0.0:
            out[i] = 1.0
            continue
        L = np.zeros((3, 3))
        L[0, 1] = 1.0 if g > 0.0 else -1.0
        n_steps = max(steps, int(40 * math.ceil(abs(g))))
        tau, h = np.zeros((3, 3)), abs(g) / n_steps
        for _ in range(n_steps):
            k1 = rate(tau, L, eta0_inf, lam_inf)
            k2 = rate(tau + 0.5 * h * k1, L, eta0_inf, lam_inf)
            k3 = rate(tau + 0.5 * h * k2, L, eta0_inf, lam_inf)
            k4 = rate(tau + h * k3, L, eta0_inf, lam_inf)
            tau = tau + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[i] = tau[0, 1] / g + 0.0
    out_shaped = out.reshape(g_arr.shape) + 0.0
    return out_shaped if np.ndim(gamma) else float(out_shaped) + 0.0


def giesekus_shear_exact(shear_rate, eta0: float, lam: float, alpha: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of the Giesekus model in shear (``0 <= alpha <= 1``)."""
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    alpha = as_real_float(alpha, "alpha")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Giesekus mobility factor alpha must lie in [0, 1]")
    scalar = np.ndim(shear_rate) == 0
    w = lam * as_real_array(shear_rate, "shear_rate")
    big = np.abs(w) > 1e150
    w_mod = np.where(big, 0.0, w)
    s_mod = np.sqrt(1.0 + 16.0 * alpha * (1.0 - alpha) * w_mod**2)
    chi_mod = np.sqrt(2.0 / (s_mod + 1.0))
    q_w2_mod = 8.0 / ((s_mod + 1.0) ** 2 * (1.0 + chi_mod))
    q_mod = alpha * q_w2_mod * w_mod**2
    den_mod = q_mod + chi_mod
    f_mod = q_mod / den_mod
    omf_mod = chi_mod / den_mod
    foaw2_mod = q_w2_mod / den_mod
    eta_mod = eta0 * omf_mod**2 / (1.0 + (1.0 - 2.0 * alpha) * f_mod)
    psi1_mod = 2.0 * eta0 * lam * q_w2_mod * (1.0 - alpha * f_mod) / chi_mod
    psi2_mod = -eta0 * lam * alpha * foaw2_mod
    if np.any(big):
        wa = np.where(big, np.abs(w), 1.0)
        if alpha == 0.0:
            eta = np.where(big, eta0, eta_mod) + 0.0
            psi1 = np.where(big, 2.0 * eta0 * lam, psi1_mod) + 0.0
            psi2 = np.where(big, 0.0, psi2_mod) + 0.0
        elif alpha == 1.0:
            eta = np.where(big, 0.0, eta_mod) + 0.0
            psi1 = np.where(big, 0.0, psi1_mod) + 0.0
            psi2 = np.where(big, 0.0, psi2_mod) + 0.0
        else:
            c_inf = math.sqrt(1.0 - alpha) / (2.0 * alpha * (1.0 - alpha))
            eta = np.where(big, eta0 * c_inf / wa, eta_mod) + 0.0
            psi1 = np.where(big, (eta0 * lam * math.sqrt(2.0 / (alpha * (1.0 - alpha))) / wa) / np.sqrt(wa), psi1_mod) + 0.0
            psi2 = np.where(big, 0.0, psi2_mod) + 0.0
    else:
        eta, psi1, psi2 = eta_mod + 0.0, psi1_mod + 0.0, psi2_mod + 0.0
    if scalar:
        return float(eta) + 0.0, float(psi1) + 0.0, float(psi2) + 0.0
    return eta, psi1, psi2


def giesekus_uniaxial_exact(extension_rate, eta0: float, lam: float, alpha: float):
    """Closed-form steady uniaxial extensional viscosity of the Giesekus model (``0 <= alpha <= 1``)."""
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    alpha = as_real_float(alpha, "alpha")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Giesekus mobility factor alpha must lie in [0, 1]")
    scalar = np.ndim(extension_rate) == 0
    x = lam * as_real_array(extension_rate, "extension_rate")
    if alpha == 0.0:
        ok = (x > -1.0) & (x < 0.5)
        xs = np.where(ok, x, 0.0)
        out = np.where(ok, 2.0 * eta0 / (1.0 - 2.0 * xs) + eta0 / (1.0 + xs), np.nan)
        return float(out) if scalar else out
    b = 1.0 - 2.0 * alpha
    big = np.abs(x) > 1e150
    xm = np.where(big, 0.0, x)
    root_a = np.sqrt(1.0 - 4.0 * b * xm + 4.0 * xm**2)
    root_b = np.sqrt(1.0 + 2.0 * b * xm + xm**2)
    # Citardauq rationalization avoids 0/0 as alpha -> 0 and cancellation at x -> 0
    x_nz = np.where(xm == 0.0, 1.0, xm)
    c_a = 1.0 - 2.0 * xm
    term_a = np.where(c_a >= 0.0, 4.0 / (c_a + root_a), (root_a - c_a) / (2.0 * alpha * x_nz))
    c_b = 1.0 + xm
    term_b = np.where(c_b >= 0.0, 2.0 / (c_b + root_b), (c_b - root_b) / (2.0 * alpha * x_nz))
    out_mod = eta0 * (term_a + term_b)
    out = np.where(big, np.where(x > 0.0, 2.0 * eta0 / alpha, eta0 / alpha), out_mod) + 0.0
    return float(out) + 0.0 if scalar else out


def johnson_segalman_shear_exact(shear_rate, eta0: float, lam: float, xi: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of Johnson-Segalman: thin as ``1/(1 + xi(2 - xi) Wi^2)``."""
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    xi = as_real_float(xi, "xi")
    if not (0.0 <= xi <= 2.0):
        raise ValueError("Johnson-Segalman slip parameter xi must lie in [0, 2]")
    scalar = np.ndim(shear_rate) == 0
    w = lam * as_real_array(shear_rate, "shear_rate")
    c_js = xi * (2.0 - xi)
    big = (c_js > 0.0) & (np.abs(w) > 1e150)
    wm = np.where(big, 0.0, w)
    inv_den = np.where(big, 0.0, 1.0 / (1.0 + c_js * wm**2))
    eta = eta0 * inv_den + 0.0
    psi1 = 2.0 * eta0 * lam * inv_den + 0.0
    psi2 = -xi * eta0 * lam * inv_den + 0.0
    if scalar:
        return float(eta) + 0.0, float(psi1) + 0.0, float(psi2) + 0.0
    return eta, psi1, psi2


def white_metzner_shear_exact(shear_rate, eta0: float, lam: float, a: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of the White-Metzner model."""
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    a = as_real_float(a, "a", non_negative=True)
    scalar = np.ndim(shear_rate) == 0
    den = 1.0 + a * lam * np.abs(as_real_array(shear_rate, "shear_rate"))
    eta = eta0 / den + 0.0
    psi1 = 2.0 * eta0 * lam / den**2 + 0.0
    psi2 = np.zeros_like(den)
    if scalar:
        return float(eta) + 0.0, float(psi1) + 0.0, 0.0
    return eta, psi1, psi2
