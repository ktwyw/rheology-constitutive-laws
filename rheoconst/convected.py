"""Convected derivatives, the second-order fluid and the upper-convected Maxwell model (Chapter 13).

The velocity gradient is ``L[i, j] = dv_i/dx_j`` as in Chapter 5, so that a material line element obeys
``dx/dt = L x`` and the deformation gradient ``dF/dt = L F``.  Stresses are extra stresses; flows are homogeneous.
Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_real_array, as_real_float
from .kinematics import rate_of_deformation, shear_rate
from .lve import _phi0, _phi1

__all__ = [
    "upper_convected",
    "lower_convected",
    "second_order_stress",
    "cef_stress",
    "second_order_extension",
    "ucm_rate",
    "lcm_rate",
    "integrate_stress",
    "ucm_startup_shear",
    "ucm_cessation_shear",
    "ucm_steady_uniaxial",
    "ucm_startup_uniaxial",
    "ucm_steady_stress",
    "material_functions_shear",
]


def _sym(A, name: str = "tensor") -> np.ndarray:
    return as_real_array(A, name, shape=(3, 3))


def upper_convected(A, L, dA_dt=None) -> np.ndarray:
    """Upper-convected derivative ``dA/dt - L A - A L^T`` of a tensor in a homogeneous flow."""
    A, L = _sym(A), _sym(L)
    rate = np.zeros((3, 3)) if dA_dt is None else _sym(dA_dt)
    return rate - L @ A - A @ L.T


def lower_convected(A, L, dA_dt=None) -> np.ndarray:
    """Lower-convected derivative ``dA/dt + L^T A + A L``."""
    A, L = _sym(A), _sym(L)
    rate = np.zeros((3, 3)) if dA_dt is None else _sym(dA_dt)
    return rate + L.T @ A + A @ L


def second_order_stress(L, eta0: float, psi1: float, psi2: float) -> np.ndarray:
    """Extra stress of the second-order fluid in a steady homogeneous flow.

    ``tau = 2 eta0 D - psi1 D_uc + 4 psi2 D.D`` with ``D_uc`` the upper-convected derivative of ``D``.
    """
    L_arr = as_real_array(L, "L", shape=(3, 3))
    eta0 = as_real_float(eta0, "eta0")
    psi1 = as_real_float(psi1, "psi1")
    psi2 = as_real_float(psi2, "psi2")
    D = rate_of_deformation(L_arr)
    return 2.0 * eta0 * D - psi1 * upper_convected(D, L_arr) + 4.0 * psi2 * D @ D + 0.0


def cef_stress(L, viscosity, psi1, psi2) -> np.ndarray:
    """Criminale-Ericksen-Filbey stress: the second-order form with coefficients that depend on the shear rate.

    ``viscosity``, ``psi1`` and ``psi2`` are functions of the shear rate ``sqrt(2 D:D)``.
    """
    L_arr = as_real_array(L, "L", shape=(3, 3))
    rate = shear_rate(L_arr)
    if rate == 0.0:
        return np.zeros((3, 3))
    return second_order_stress(L_arr, viscosity(rate), psi1(rate), psi2(rate))


def second_order_extension(rate, eta0: float, psi1: float, psi2: float, m: float = -0.5):
    """Stress differences ``(tau11 - tau33, tau22 - tau33)`` of the second-order fluid in a steady extensional flow.

    The rates of extension along 1, 2, 3 are ``rate``, ``m rate`` and ``-(1 + m) rate``: ``m = -1/2`` is uniaxial,
    ``m = 1`` equibiaxial and ``m = 0`` planar extension.
    """
    r = as_real_array(rate, "rate")
    eta0 = as_real_float(eta0, "eta0")
    psi1 = as_real_float(psi1, "psi1")
    psi2 = as_real_float(psi2, "psi2")
    m = as_real_float(m, "m")
    d = np.array([1.0, m, -(1.0 + m)])
    tau = [2.0 * eta0 * di * r + (2.0 * psi1 + 4.0 * psi2) * di**2 * r**2 for di in d]
    return tau[0] - tau[2] + 0.0, tau[1] - tau[2] + 0.0


def ucm_rate(tau, L, eta0: float, lam: float) -> np.ndarray:
    """Time derivative of the stress of an upper-convected Maxwell mode: ``L tau + tau L^T - (tau - 2 eta0 D)/lam``."""
    tau, L = _sym(tau, "tau"), _sym(L, "L")
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    return L @ tau + tau @ L.T - (tau - 2.0 * eta0 * rate_of_deformation(L)) / lam


def lcm_rate(tau, L, eta0: float, lam: float) -> np.ndarray:
    """Time derivative of the stress of a lower-convected Maxwell mode: ``-L^T tau - tau L - (tau - 2 eta0 D)/lam``."""
    tau, L = _sym(tau, "tau"), _sym(L, "L")
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    return -L.T @ tau - tau @ L - (tau - 2.0 * eta0 * rate_of_deformation(L)) / lam


def integrate_stress(rate_function, velocity_gradient, t, eta0, lam, tau0=None) -> np.ndarray:
    """Integrate one or several Maxwell-type modes through a homogeneous flow with stiffness-adaptive RK4.

    ``rate_function(tau, L, eta0, lam)`` is :func:`ucm_rate` or another model of the same signature;
    ``velocity_gradient`` is a 3 x 3 array or a function of time; ``t`` an increasing array of times;
    ``eta0`` and ``lam`` scalars or arrays with one entry per mode.  Returns the total stress, shape ``(len(t), 3, 3)``.
    """
    t_arr = as_real_array(t, "t", ndim=1, min_size=2, strictly_increasing=True)
    eta0_arr = np.atleast_1d(as_real_array(eta0, "eta0", non_negative=True))
    lam_arr = np.atleast_1d(as_real_array(lam, "lam", positive=True))
    if eta0_arr.ndim != 1 or eta0_arr.shape != lam_arr.shape or eta0_arr.size == 0:
        raise ValueError("eta0 and lam must be non-empty 1D arrays of equal length with lam > 0 and eta0 >= 0")

    const_grad = not callable(velocity_gradient)
    if callable(velocity_gradient):
        grad = velocity_gradient
        const_rest = False
    else:
        L_const = as_real_array(velocity_gradient, "velocity_gradient", shape=(3, 3))
        const_rest = float(np.linalg.norm(L_const)) == 0.0

        def grad(_t):
            return L_const

    if tau0 is None:
        tau = np.zeros((eta0_arr.size, 3, 3))
    else:
        tau_in = as_real_array(tau0, "tau0")
        try:
            tau = tau_in.reshape(eta0_arr.size, 3, 3).copy()
        except ValueError as exc:
            raise ValueError(f"tau0 must reshape to ({eta0_arr.size}, 3, 3)") from exc

    def _fro_norm(mat: np.ndarray) -> float:
        arr = np.asarray(mat, dtype=float)
        if not np.all(np.isfinite(arr)):
            return math.inf
        m = float(np.max(np.abs(arr)))
        return 0.0 if m == 0.0 else m * float(np.linalg.norm(arr / m))

    out = np.zeros((t_arr.size, 3, 3))
    out[0] = tau.sum(axis=0)

    for i in range(1, t_arr.size):
        t0 = float(t_arr[i - 1])
        t_end = float(t_arr[i])
        h_step = t_end - t0
        for k in range(eta0_arr.size):
            ek, lk = float(eta0_arr[k]), float(lam_arr[k])
            if ek == 0.0 and not np.any(tau[k]):
                continue
            g_k = ek / lk
            yk = tau[k]
            ts = t0
            while ts < t_end:
                rem = t_end - ts
                if rem <= 1e-15 * max(abs(t_end), h_step, 1e-300):
                    break
                Ls = as_real_array(grad(ts), "velocity_gradient(t)", shape=(3, 3))
                with np.errstate(over="ignore", invalid="ignore"):
                    k1 = rate_function(yk, Ls, ek, lk)
                norm_y = _fro_norm(yk)
                norm_L = _fro_norm(Ls)
                norm_k1 = _fro_norm(k1)
                snap_scale = max(g_k, 1e-285)
                if (
                    norm_y <= 1e-15 * snap_scale
                    and norm_L == 0.0
                    and norm_k1 <= 1e-15 * snap_scale / lk
                    and (
                        const_rest
                        or (
                            _fro_norm(grad(ts + 0.5 * rem)) == 0.0
                            and _fro_norm(grad(t_end)) == 0.0
                        )
                    )
                ):
                    yk = np.zeros((3, 3))
                    break

                scale_y = max(g_k, norm_y, 1e-300)
                omega_loc = max(1.0 / lk, norm_L, norm_k1 / scale_y)
                if not math.isfinite(omega_loc):
                    raise ValueError("rate_function returned non-finite stress rate")
                if rem * omega_loc <= 1.2 and norm_y <= 2.0 * max(g_k, 1e-300):
                    hs = rem
                    single_step = True
                else:
                    hs = min(rem, 0.25 / omega_loc)
                    n_rem = max(1, min(1_000_000, int(math.ceil(rem / max(hs, 1e-300)))))
                    hs = rem / n_rem
                    single_step = False

                while True:
                    with np.errstate(over="ignore", invalid="ignore"):
                        l_half = grad(ts + 0.5 * hs)
                        k2 = rate_function(yk + 0.5 * hs * k1, l_half, ek, lk)
                        k3 = rate_function(yk + 0.5 * hs * k2, l_half, ek, lk)
                        k4 = rate_function(yk + hs * k3, grad(ts + hs), ek, lk)
                        y_next = yk + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    ok = (
                        np.all(np.isfinite(k2))
                        and np.all(np.isfinite(k3))
                        and np.all(np.isfinite(k4))
                        and np.all(np.isfinite(y_next))
                    )
                    if ok:
                        limit = 1.5 * scale_y if single_step else 0.5 * scale_y
                        if _fro_norm(y_next - yk) <= limit:
                            break
                    hs *= 0.5
                    single_step = False
                    if ts + hs == ts or hs <= 1e-15 * max(abs(ts), rem, 1e-300):
                        raise RuntimeError("integrate_stress step size underflow (unstable trajectory)")

                if const_grad and not single_step and np.array_equal(y_next, yk):
                    yk = y_next
                    break
                yk = y_next
                ts = t_end if hs == rem else ts + hs
            tau[k] = yk
        out[i] = tau.sum(axis=0) + 0.0
    return out + 0.0


def ucm_startup_shear(t, rate: float, eta0: float, lam: float):
    """Shear stress and first normal stress difference of a UCM mode after start-up of steady shear from rest."""
    rate = as_real_float(rate, "rate")
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    t_arr = as_real_array(t, "t", non_negative=True)
    x = t_arr / lam
    small = x <= 1.0
    xc = np.minimum(x, 750.0)
    ts = np.where(small, t_arr, 0.0)
    g_mod = eta0 / lam
    eta_big = np.where(small, 0.0, eta0)
    lam_big = np.where(small, 0.0, lam)
    with np.errstate(over="ignore"):
        t12 = np.where(
            small,
            g_mod * rate * ts * _phi0(np.minimum(x, 1.0)),
            eta_big * rate * (-np.expm1(-np.where(small, 1.0, x))),
        ) + 0.0
        n1 = np.where(
            small,
            2.0 * g_mod * (rate * ts) ** 2 * _phi1(np.minimum(x, 1.0)),
            2.0 * g_mod * (lam_big * rate) ** 2 * (1.0 - np.where(x > 750.0, 0.0, np.exp(-xc) * (1.0 + xc))),
        ) + 0.0
    return t12, n1


def ucm_cessation_shear(t, rate: float, eta0: float, lam: float):
    """Shear stress and first normal stress difference of a UCM mode after cessation of steady shear."""
    rate = as_real_float(rate, "rate")
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    e = np.exp(-as_real_array(t, "t", non_negative=True) / lam)
    return eta0 * rate * e + 0.0, 2.0 * eta0 * lam * rate**2 * e + 0.0


def ucm_steady_uniaxial(rate, eta0: float, lam: float):
    """Steady uniaxial extensional viscosity of a UCM mode, ``2 eta0/(1 - 2 lam rate) + eta0/(1 + lam rate)``.

    It exists only for ``-1 < lam rate < 1/2``; outside this range ``nan`` is returned.
    """
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    x = lam * as_real_array(rate, "rate")
    ok = (x > -1.0) & (x < 0.5)
    xs = np.where(ok, x, 0.0)
    return np.where(ok, 2.0 * eta0 / (1.0 - 2.0 * xs) + eta0 / (1.0 + xs), np.nan)


def ucm_startup_uniaxial(t, rate, eta0: float, lam: float):
    """Uniaxial stress growth coefficient ``(tau11 - tau22)/rate`` of a UCM mode after start-up from rest (any rate)."""
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    scalar = np.ndim(t) == 0 and np.ndim(rate) == 0
    u = as_real_array(t, "t", non_negative=True) / lam
    r = as_real_array(rate, "rate")
    g1 = u * _phi0((1.0 - 2.0 * lam * r) * u)
    g2 = u * _phi0((1.0 + lam * r) * u)
    out = 2.0 * eta0 * g1 + eta0 * g2 + 0.0
    return float(out) + 0.0 if scalar else out


def ucm_steady_stress(L, eta0: float, lam: float) -> np.ndarray:
    """Steady stress of a UCM mode in a homogeneous flow, from ``tau - lam (L tau + tau L^T) = 2 eta0 D``.

    Returns ``nan`` if the relaxation-convection operator is unstable (eigenvalues with non-positive real part) or
    the conformation tensor ``I + (lam/eta0) tau`` is not positive definite.
    """
    L_arr = as_real_array(L, "L", shape=(3, 3))
    eta0 = as_real_float(eta0, "eta0", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    eye = np.eye(3)
    M = np.eye(9) - lam * (np.kron(L_arr, eye) + np.kron(eye, L_arr))
    if np.linalg.eigvals(M).real.min() <= 1e-12:
        return np.full((3, 3), np.nan)
    tau = np.linalg.solve(M, (2.0 * eta0 * rate_of_deformation(L_arr)).ravel()).reshape(3, 3)
    tau = 0.5 * (tau + tau.T)
    if eta0 > 0.0 and np.linalg.eigvalsh(eye + (lam / eta0) * tau).min() <= 0.0:
        return np.full((3, 3), np.nan)
    return tau + 0.0


def material_functions_shear(tau, rate: float) -> tuple[float, float, float]:
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` from a stress tensor in simple shear."""
    tau = _sym(tau)
    rate = as_real_float(rate, "rate")
    if rate == 0.0:
        raise ValueError("rate must be non-zero")
    return (
        float(tau[0, 1] / rate) + 0.0,
        float((tau[0, 0] - tau[1, 1]) / rate**2) + 0.0,
        float((tau[1, 1] - tau[2, 2]) / rate**2) + 0.0,
    )
