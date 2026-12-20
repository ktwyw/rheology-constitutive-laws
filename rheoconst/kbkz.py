"""K-BKZ and related factorable integral models with strain-dependent kernels (Chapter 15).

``sigma(t) = int M(t - t') [phi1(I1, I2) B(t, t') + phi2(I1, I2) B(t, t')^(-1)] dt'`` with the memory function
of a discrete spectrum and the invariants ``I1 = tr B``, ``I2 = tr B^(-1)`` of the relative Finger tensor.  A
kernel is a function ``kernel(I1, I2) -> (phi1, phi2)``; it is of K-BKZ type if ``phi1 = 2 dU/dI1`` and
``phi2 = -2 dU/dI2`` for a potential ``U``.  Stresses include an isotropic part.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .lve import memory_function, modes, relaxation_modulus

__all__ = [
    "kernel_lodge",
    "kernel_wagner",
    "kernel_psm",
    "kernel_wagner_demarmels",
    "kernel_doi_edwards",
    "potential_doi_edwards",
    "strain_measure",
    "shear_kernel",
    "matrix_exponential",
    "step_stress",
    "startup_stress",
    "stress_history",
    "shear_material_functions",
    "damping_from_step",
    "fit_damping",
]


def kernel_lodge():
    """Kernel of the Lodge liquid: ``phi1 = 1``, ``phi2 = 0``."""

    def kernel(i1, i2):
        a1 = np.asarray(i1, float)
        return np.ones_like(a1), np.zeros_like(a1)

    return kernel


def kernel_wagner(terms=((0.57, 0.31), (0.43, 0.106)), alpha: float = 0.032):
    """Sum of exponentials in ``sqrt(I - 3)`` with ``I = alpha I1 + (1 - alpha) I2``; ``phi2 = 0``."""
    terms_arr = np.atleast_2d(as_real_array(terms, "terms"))
    bad_shape = terms_arr.ndim != 2 or terms_arr.shape[1] != 2
    if bad_shape or np.any(terms_arr < 0) or abs(terms_arr[:, 0].sum() - 1.0) > 1e-9:
        raise ValueError("terms must be pairs (f_j, n_j) with non-negative entries and weights summing to one")
    alpha = as_real_float(alpha, "alpha")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")

    def kernel(i1, i2):
        i1_a, i2_a = np.asarray(i1, float), np.asarray(i2, float)
        inv = (alpha * i1_a if alpha != 0.0 else 0.0) + ((1.0 - alpha) * i2_a if alpha != 1.0 else 0.0)
        strain = np.sqrt(np.maximum(inv - 3.0, 0.0))
        p1 = np.sum(terms_arr[:, 0] * np.exp(-terms_arr[:, 1] * strain[..., None]), axis=-1)
        return p1, np.zeros_like(strain)

    return kernel


def kernel_psm(a: float, b: float):
    """Sigmoidal kernel ``phi1 = 1/(1 + a (I1 - 3) + b (I2 - 3))``, ``phi2 = 0`` (Papanastasiou et al. 1983)."""
    a = as_real_float(a, "a", non_negative=True)
    b = as_real_float(b, "b", non_negative=True)

    def kernel(i1, i2):
        i1_a, i2_a = np.asarray(i1, float), np.asarray(i2, float)
        t1 = a * (i1_a - 3.0) if a != 0.0 else 0.0
        t2 = b * (i2_a - 3.0) if b != 0.0 else 0.0
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + t1 + t2), np.zeros_like(i1_a)

    return kernel


def kernel_wagner_demarmels(a: float, beta: float):
    """Kernel with N2: ``phi1 = (1 + beta) f``, ``phi2 = beta f``, ``f = 1/(1 + a sqrt((I1 - 3)(I2 - 3)))``."""
    a = as_real_float(a, "a", non_negative=True)
    beta = as_real_float(beta, "beta")

    def kernel(i1, i2):
        i1_a, i2_a = np.asarray(i1, float), np.asarray(i2, float)
        with np.errstate(over="ignore"):
            prod_root = np.sqrt(np.maximum(i1_a - 3.0, 0.0)) * np.sqrt(np.maximum(i2_a - 3.0, 0.0))
            f = 1.0 / (1.0 + a * prod_root)
        return (1.0 + beta) * f + 0.0, beta * f + 0.0

    return kernel


def potential_doi_edwards(i1, i2):
    """Currie's potential for the Doi-Edwards model: ``U = (5/2) ln[(J - 1)/7]``, ``J = I1 + 2 sqrt(I2 + 13/4)``."""
    i1_a, i2_a = np.asarray(i1, float), np.asarray(i2, float)
    return 2.5 * np.log1p(((i1_a - 3.0) + 2.0 * (i2_a - 3.0) / (np.sqrt(i2_a + 3.25) + 2.5)) / 7.0) + 0.0


def kernel_doi_edwards():
    """Kernel from Currie's potential: ``phi1 = 5/(J - 1)``, ``phi2 = -5/[(J - 1) sqrt(I2 + 13/4)]``."""

    def kernel(i1, i2):
        i1_a, i2_a = np.asarray(i1, float), np.asarray(i2, float)
        root = np.sqrt(i2_a + 3.25)
        with np.errstate(over="ignore"):
            j = i1_a + 2.0 * root
            p1 = 5.0 / (j - 1.0)
            p2 = -5.0 / (j - 1.0) / root + 0.0
        return p1, p2

    return kernel


def strain_measure(B, kernel, Binv=None) -> np.ndarray:
    """Strain measure ``phi1 B + phi2 B^(-1)`` for a Finger tensor or a stack of Finger tensors."""
    raw_B = np.asarray(B)
    if isinstance(B, (bool, np.bool_)) or raw_B.dtype == bool or np.iscomplexobj(raw_B):
        raise ValueError("B must be a real numeric array")
    B_arr = np.asarray(raw_B, dtype=float)
    if B_arr.ndim < 2 or B_arr.shape[-2:] != (3, 3):
        raise ValueError("B must have trailing shape (3, 3)")
    if np.any(np.isnan(B_arr)):
        raise ValueError("B must not contain NaN")
    if Binv is None:
        with np.errstate(over="ignore", invalid="ignore"):
            Binv_arr = np.linalg.inv(B_arr)
    else:
        raw_Bi = np.asarray(Binv)
        if isinstance(Binv, (bool, np.bool_)) or raw_Bi.dtype == bool or np.iscomplexobj(raw_Bi):
            raise ValueError("Binv must be a real numeric array")
        Binv_arr = np.asarray(raw_Bi, dtype=float)
        if Binv_arr.shape != B_arr.shape:
            raise ValueError("Binv must have the same shape as B")
        if np.any(np.isnan(Binv_arr)):
            raise ValueError("Binv must not contain NaN")

    with np.errstate(over="ignore", invalid="ignore"):
        i1 = np.trace(B_arr, axis1=-2, axis2=-1)
        i2 = np.trace(Binv_arr, axis1=-2, axis2=-1)

    nonfin = ~np.isfinite(i1) | ~np.isfinite(i2)
    if np.any(nonfin):
        # Replace overflowed inf stretches with asymptotic scale 1e150 so O(1/I1) algebraic kernels do not collapse to 0
        b_inf = np.any(np.isinf(B_arr), axis=(-2, -1), keepdims=True)
        bi_inf = np.any(np.isinf(Binv_arr), axis=(-2, -1), keepdims=True)
        B_work = np.where(
            nonfin[..., None, None],
            np.where(b_inf, np.where(np.isinf(B_arr), 1e150 * np.sign(B_arr), 0.0), np.clip(B_arr, -1e75, 1e75)),
            B_arr,
        )
        bi_rep = np.where(np.isinf(Binv_arr), 1e150 * np.sign(Binv_arr), 0.0)
        Binv_work = np.where(
            nonfin[..., None, None],
            np.where(bi_inf, bi_rep, np.clip(Binv_arr, -1e75, 1e75)),
            Binv_arr,
        )
        i1 = np.trace(B_work, axis1=-2, axis2=-1)
        i2 = np.trace(Binv_work, axis1=-2, axis2=-1)
    else:
        B_work, Binv_work = B_arr, Binv_arr

    p1, p2 = kernel(i1, i2)
    p1_e = np.asarray(p1, float)[..., None, None]
    p2_e = np.asarray(p2, float)[..., None, None]
    with np.errstate(invalid="ignore", over="ignore"):
        t1 = np.where(p1_e == 0.0, 0.0, p1_e * B_work)
        t2 = np.where(p2_e == 0.0, 0.0, p2_e * Binv_work)
    return np.nan_to_num(t1, nan=0.0) + np.nan_to_num(t2, nan=0.0) + 0.0


def shear_kernel(gamma, kernel):
    """Damping function ``h = phi1 - phi2`` and ratio ``N2/N1 = phi2/(phi1 - phi2)`` in simple shear ``gamma``."""
    g = as_real_array(gamma, "gamma")
    with np.errstate(over="ignore"):
        g2 = g**2
    p1, p2 = kernel(3.0 + g2, 3.0 + g2)
    p1_a, p2_a = np.asarray(p1, float), np.asarray(p2, float)
    h = p1_a - p2_a + 0.0
    ratio = np.where(p2_a == 0.0, 0.0, p2_a / np.where(h != 0.0, h, 1.0)) + 0.0
    if np.ndim(gamma) == 0:
        return float(h) + 0.0, float(ratio) + 0.0
    return h, ratio


def matrix_exponential(A) -> np.ndarray:
    """Matrix exponential by scaling and squaring with a Taylor series of 16 terms."""
    A_arr = as_real_array(A, "A", ndim=2, min_size=1)
    if A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("A must be a square 2D array")
    a_max = float(np.max(np.abs(A_arr)))
    if a_max == 0.0:
        return np.eye(A_arr.shape[0])
    norm = a_max * float(np.max(np.sum(np.abs(A_arr) / a_max, axis=-1)))
    k = max(0, int(np.ceil(np.log2(max(norm, 1e-300)))) + 2)
    X = np.ldexp(A_arr, -k)
    n_dim = A_arr.shape[0]
    out, term = np.eye(n_dim), np.eye(n_dim)
    for n in range(1, 17):
        term = term @ X / n
        out = out + term
    with np.errstate(over="ignore"):
        for _ in range(k):
            out = out @ out
    return out + 0.0


def _expm1_or_scaled(A: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, float]:
    """Return ``(expm1(A), F_hat, log_scale)`` where ``expm(A) = exp(log_scale) * F_hat`` with ``||F_hat||_F = 1``."""
    a_max = float(np.max(np.abs(A)))
    if a_max == 0.0:
        inv_r3 = 1.0 / math.sqrt(3.0)
        return np.zeros((3, 3)), np.eye(3) * inv_r3, 0.5 * math.log(3.0)
    norm = a_max * float(np.max(np.sum(np.abs(A) / a_max, axis=-1)))
    k = max(0, int(math.ceil(math.log2(max(norm, 1e-300)))) + 2)
    X = np.ldexp(A, -k)
    em1 = np.zeros((3, 3))
    term = np.eye(3)
    for n in range(1, 17):
        term = term @ X / n
        em1 = em1 + term
    if k <= 7:
        for _ in range(k):
            em1 = 2.0 * em1 + em1 @ em1
        F = np.eye(3) + em1
        nrm = float(np.linalg.norm(F))
        return em1, F / nrm, math.log(nrm)
    F_hat = np.eye(3) + em1
    nrm = float(np.linalg.norm(F_hat))
    F_hat = F_hat / nrm
    log_s = math.log(nrm)
    for _ in range(k):
        F_hat = F_hat @ F_hat
        nrm = float(np.linalg.norm(F_hat))
        F_hat = F_hat / nrm
        log_s = 2.0 * log_s + math.log(nrm)
    if 2.0 * log_s <= 300.0:
        return math.exp(log_s) * F_hat - np.eye(3), F_hat, log_s
    return None, F_hat, log_s


def _extrap_ray(ca: np.ndarray, cb: np.ndarray, mu_val: np.ndarray) -> np.ndarray:
    """Asymptotic power-law/constant extrapolation from ``u = 280`` and ``u = 300`` to ``u = mu_val > 300``."""
    same = np.isfinite(ca) & np.isfinite(cb) & ((np.sign(ca) * np.sign(cb)) > 0.0)
    log_a = np.log(np.where(same, np.abs(ca), 1.0))
    log_b = np.log(np.where(same, np.abs(cb), 1.0))
    slope = (log_b - log_a) / 20.0
    slope = np.where(np.abs(slope) < 1e-11, 0.0, slope)
    with np.errstate(over="ignore"):
        return np.where(same, cb * np.exp(slope * (mu_val - 300.0)), 0.0)


def _strain_measure_steady(L: np.ndarray, s: np.ndarray, kernel) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(S_ex, s_iso)`` such that ``S(B(s)) = S_ex + s_iso * I`` without cancellation or stretch overflow."""
    s = np.asarray(s, float)
    m = s.size
    idx = np.arange(3)

    # Fast exact path 1: diagonal L (all standard uniaxial / planar / equibiaxial / general extensions)
    if np.array_equal(L, np.diag(np.diag(L))):
        two_d = 2.0 * s[:, None] * np.diag(L)[None, :]
        mu = np.max(np.abs(two_d), axis=1)
        mod = mu <= 300.0
        td_mod = np.where(mod[:, None], two_d, 0.0)
        bm1_d = np.expm1(td_mod)
        bim1_d = np.expm1(-td_mod)
        i1 = 3.0 + np.sum(bm1_d, axis=1)
        i2 = 3.0 + np.sum(bim1_d, axis=1)
        p1, p2 = kernel(i1, i2)
        p1_a, p2_a = np.asarray(p1, float), np.asarray(p2, float)
        S_ex = np.zeros((m, 3, 3))
        S_ex[:, idx, idx] = p1_a[:, None] * bm1_d + p2_a[:, None] * bim1_d
        s_iso = p1_a + p2_a
        if np.any(~mod):
            ext = np.flatnonzero(~mod)
            td_e = two_d[ext]
            mu_e = mu[ext]
            m_pos = np.max(td_e, axis=1)
            m_neg = np.max(-td_e, axis=1)
            p_plus = np.exp(np.maximum(td_e - m_pos[:, None], -750.0))
            p_minus = np.exp(np.maximum(-td_e - m_neg[:, None], -750.0))
            ta, tb = 280.0 / mu_e[:, None], 300.0 / mu_e[:, None]
            p1_a_e, p2_a_e = kernel(np.sum(np.exp(ta * td_e), axis=1), np.sum(np.exp(-ta * td_e), axis=1))
            p1_b_e, p2_b_e = kernel(np.sum(np.exp(tb * td_e), axis=1), np.sum(np.exp(-tb * td_e), axis=1))
            c1 = _extrap_ray(
                np.asarray(p1_a_e, float) * np.exp((280.0 / mu_e) * m_pos),
                np.asarray(p1_b_e, float) * np.exp((300.0 / mu_e) * m_pos),
                mu_e,
            )
            c2 = _extrap_ray(
                np.asarray(p2_a_e, float) * np.exp((280.0 / mu_e) * m_neg),
                np.asarray(p2_b_e, float) * np.exp((300.0 / mu_e) * m_neg),
                mu_e,
            )
            S_ext = np.zeros((ext.size, 3, 3))
            with np.errstate(over="ignore", invalid="ignore"):
                t_plus = np.where(p_plus == 0.0, 0.0, c1[:, None] * p_plus)
                t_minus = np.where(p_minus == 0.0, 0.0, c2[:, None] * p_minus)
            S_ext[:, idx, idx] = t_plus + t_minus
            S_ex[ext] = S_ext
            s_iso[ext] = 0.0
        return S_ex, s_iso

    # Fast exact path 2: nilpotent L (L^2 == 0, e.g. simple shear)
    if np.array_equal(L @ L, np.zeros((3, 3))):
        l_norm = float(np.linalg.norm(L))
        sn = s * l_norm
        mod = sn <= 1e65
        s_mod = np.where(mod, s, 0.0)
        E = s_mod[:, None, None] * L
        ET = np.swapaxes(E, -1, -2)
        bm1 = E + ET + E @ ET
        bim1 = -(E + ET) + ET @ E
        i1 = 3.0 + np.trace(bm1, axis1=-2, axis2=-1)
        i2 = 3.0 + np.trace(bim1, axis1=-2, axis2=-1)
        p1, p2 = kernel(i1, i2)
        p1_a, p2_a = np.asarray(p1, float), np.asarray(p2, float)
        S_ex = p1_a[:, None, None] * bm1 + p2_a[:, None, None] * bim1
        s_iso = p1_a + p2_a
        if np.any(~mod):
            ext = np.flatnonzero(~mod)
            sa = np.array([1e60 / l_norm, 1e65 / l_norm])
            S_ab, iso_ab = _strain_measure_steady(L, sa, kernel)
            tot_a = S_ab[0] + iso_ab[0] * np.eye(3)
            tot_b = S_ab[1] + iso_ab[1] * np.eye(3)
            mu_e = (20.0 / math.log(1e5)) * np.log(sn[ext] / 1e65) + 300.0
            for r_i in range(3):
                for c_i in range(3):
                    S_ex[ext, r_i, c_i] = _extrap_ray(
                        np.full(ext.size, tot_a[r_i, c_i]),
                        np.full(ext.size, tot_b[r_i, c_i]),
                        mu_e,
                    )
            s_iso[ext] = 0.0
        return S_ex, s_iso

    # General 3D homogeneous flow L
    bm1_list = np.zeros((m, 3, 3))
    bim1_list = np.zeros((m, 3, 3))
    ext_indices = []
    ext_data = []
    tr_L = float(np.trace(L))
    for j in range(m):
        sj = float(s[j])
        ep, fp_hat, lp = _expm1_or_scaled(L * sj)
        em, fm_hat, lm = _expm1_or_scaled(-L * sj)
        if ep is not None and em is not None:
            bm1_list[j] = ep + ep.T + ep @ ep.T
            bim1_list[j] = em + em.T + em.T @ em
        else:
            bp_hat = fp_hat @ fp_hat.T
            bm_hat = fm_hat.T @ fm_hat
            lam_p = float(np.linalg.eigvalsh(bp_hat)[-1])
            lam_m = float(np.linalg.eigvalsh(bm_hat)[-1])
            td1 = 2.0 * lp + math.log(max(lam_p, 1e-300))
            neg_td3 = 2.0 * lm + math.log(max(lam_m, 1e-300))
            td3 = -neg_td3
            td2 = 2.0 * sj * tr_L - td1 - td3
            ext_indices.append(j)
            ext_data.append((bp_hat / max(lam_p, 1e-300), bm_hat / max(lam_m, 1e-300), td1, td2, td3))

    i1 = 3.0 + np.trace(bm1_list, axis1=-2, axis2=-1)
    i2 = 3.0 + np.trace(bim1_list, axis1=-2, axis2=-1)
    p1, p2 = kernel(i1, i2)
    p1_a, p2_a = np.asarray(p1, float), np.asarray(p2, float)
    S_ex = p1_a[:, None, None] * bm1_list + p2_a[:, None, None] * bim1_list
    s_iso = p1_a + p2_a

    if ext_indices:
        ext_arr = np.array(ext_indices, dtype=int)
        td_e = np.array([[d[2], d[3], d[4]] for d in ext_data], dtype=float)
        m_pos = td_e[:, 0]
        m_neg = -td_e[:, 2]
        mu_e = np.maximum(m_pos, m_neg)
        ta, tb = 280.0 / mu_e[:, None], 300.0 / mu_e[:, None]
        p1_a_e, p2_a_e = kernel(np.sum(np.exp(ta * td_e), axis=1), np.sum(np.exp(-ta * td_e), axis=1))
        p1_b_e, p2_b_e = kernel(np.sum(np.exp(tb * td_e), axis=1), np.sum(np.exp(-tb * td_e), axis=1))
        c1 = _extrap_ray(
            np.asarray(p1_a_e, float) * np.exp((280.0 / mu_e) * m_pos),
            np.asarray(p1_b_e, float) * np.exp((300.0 / mu_e) * m_pos),
            mu_e,
        )
        c2 = _extrap_ray(
            np.asarray(p2_a_e, float) * np.exp((280.0 / mu_e) * m_neg),
            np.asarray(p2_b_e, float) * np.exp((300.0 / mu_e) * m_neg),
            mu_e,
        )
        for idx_k, j in enumerate(ext_arr):
            p_plus, p_minus = ext_data[idx_k][0], ext_data[idx_k][1]
            with np.errstate(over="ignore", invalid="ignore"):
                tp = np.where(p_plus == 0.0, 0.0, c1[idx_k] * p_plus)
                tm = np.where(p_minus == 0.0, 0.0, c2[idx_k] * p_minus)
            S_ex[j] = tp + tm
            s_iso[j] = 0.0

    return S_ex, s_iso


def step_stress(t, F, G, lam, kernel) -> np.ndarray:
    """Stress after a sudden deformation ``F`` at time zero: ``G(t)`` times the strain measure of ``F F^T``."""
    F_arr = as_real_array(F, "F")
    if F_arr.ndim < 2 or F_arr.shape[-2:] != (3, 3):
        raise ValueError("F must have trailing shape (3, 3)")
    t_arr = as_real_array(t, "t", non_negative=True)
    Finv = np.linalg.inv(F_arr)
    S = strain_measure(F_arr @ np.swapaxes(F_arr, -1, -2), kernel, Binv=np.swapaxes(Finv, -1, -2) @ Finv)
    gt = np.asarray(relaxation_modulus(t_arr, G, lam))[..., None, None]
    return gt * S + 0.0


def _finger_steady_pair(L, s) -> tuple[np.ndarray, np.ndarray]:
    """Relative Finger tensors ``(B(s), B(s)^(-1))`` for elapsed times ``s`` without inverting ill-conditioned ``B``."""
    L = as_real_array(L, "L", shape=(3, 3))
    s = as_real_array(s, "s")
    if np.array_equal(L, np.diag(np.diag(L))):
        d = np.diag(L)[None, :] * s[:, None]
        b_diag = np.zeros((s.size, 3, 3))
        bi_diag = np.zeros((s.size, 3, 3))
        idx = np.arange(3)
        with np.errstate(over="ignore"):
            b_diag[:, idx, idx] = np.exp(2.0 * d)
            bi_diag[:, idx, idx] = np.exp(-2.0 * d)
        return b_diag, bi_diag
    if np.array_equal(L @ L, np.zeros((3, 3))):
        F = np.eye(3) + s[:, None, None] * L
        Finv = np.eye(3) - s[:, None, None] * L
    else:
        F = np.array([matrix_exponential(L * float(x)) for x in s])
        Finv = np.array([matrix_exponential(-L * float(x)) for x in s])
    with np.errstate(over="ignore"):
        B = F @ np.swapaxes(F, -1, -2)
        Binv = np.swapaxes(Finv, -1, -2) @ Finv
    return B, Binv


def _finger_steady(L, s):
    """Relative Finger tensors for elapsed times ``s`` in a steady flow with the velocity gradient ``L``."""
    return _finger_steady_pair(L, s)[0]


def startup_stress(t, L, G, lam, kernel, order: int = 8, panels: int = 60) -> np.ndarray:
    """Stress after start-up from rest of a steady homogeneous flow with the velocity gradient ``L``.

    ``sigma(t) = int_0^t M(s) S(B(s)) ds + G(t) S(B(t))`` with the strain measure ``S`` of the kernel, by
    Gauss-Legendre quadrature on panels spaced logarithmically in the elapsed time ``s``.  Returns an array of
    shape ``(len(t), 3, 3)`` (or ``(3, 3)`` for a scalar time).
    """
    G, lam = modes(G, lam)
    L_arr = as_real_array(L, "L", shape=(3, 3))
    order = as_int_param(order, "order", min_value=1)
    panels = as_int_param(panels, "panels", min_value=1)
    t_arr = as_real_array(t, "t")
    times = np.atleast_1d(t_arr).ravel()
    out = np.zeros((times.size, 3, 3))

    x, w = np.polynomial.legendre.leggauss(order)
    lam_min = float(lam.min())
    lam_max = float(lam.max())
    l_norm = float(np.linalg.norm(L_arr))
    eye3 = np.eye(3)

    for i, ti_val in enumerate(times):
        ti = float(ti_val)
        if ti <= 0.0:
            out[i] = float(G.sum()) * strain_measure(eye3, kernel, Binv=eye3)
            continue
        s_hi = min(ti, 800.0 * lam_max)
        s_lo = min(1e-8 * s_hi, 1e-6 * lam_min)
        if l_norm > 0.0:
            s_lo = min(s_lo, 1e-6 / l_norm)
        s_lo = max(s_lo, np.finfo(float).tiny)
        n_pan = max(panels, int(8 * math.ceil(math.log10(max(s_hi / s_lo, 10.0)))))
        edges = np.concatenate([[0.0], np.geomspace(s_lo, s_hi, n_pan + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        mem = memory_function(s, G, lam)
        nz = mem > 0.0
        dev_total = np.zeros((3, 3))
        iso_total = 0.0
        if np.any(nz):
            wm_nz = ws[nz] * mem[nz]
            S_ex_nz, s_iso_nz = _strain_measure_steady(L_arr, s[nz], kernel)
            with np.errstate(over="ignore", invalid="ignore"):
                dev_total += np.einsum("j,jab->ab", wm_nz, S_ex_nz)
                iso_total += float(np.sum(wm_nz * s_iso_nz))
        gt = float(relaxation_modulus(ti, G, lam))
        if gt > 0.0:
            S_ex_t, s_iso_t = _strain_measure_steady(L_arr, np.array([ti]), kernel)
            with np.errstate(over="ignore", invalid="ignore"):
                dev_total += gt * S_ex_t[0]
                iso_total += gt * float(s_iso_t[0])
        out[i] = dev_total + iso_total * eye3 + 0.0

    out_shaped = out.reshape(t_arr.shape + (3, 3)) + 0.0
    return out_shaped if np.ndim(t) else out[0]


def stress_history(t, F, G, lam, kernel) -> np.ndarray:
    """Stress along a sampled deformation history (material at rest before ``t[0]``), by the trapezoidal rule.

    The same algorithm as :func:`rheoconst.lodge.lodge_stress`, with the strain measure of the kernel in place of
    the Finger tensor.
    """
    G, lam = modes(G, lam)
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    F_arr = as_real_array(F, "F", shape=(t_arr.size, 3, 3))
    out = np.zeros_like(F_arr)
    Finv = np.linalg.inv(F_arr)
    for i in range(t_arr.size):
        gt = float(relaxation_modulus(t_arr[i] - t_arr[0], G, lam))
        if gt > 0.0:
            out[i] = gt * strain_measure(F_arr[i] @ F_arr[i].T, kernel, Binv=Finv[i].T @ Finv[i])
        if i == 0:
            continue
        rel = F_arr[i] @ Finv[: i + 1]
        rel_inv = F_arr[: i + 1] @ Finv[i]
        S = strain_measure(
            rel @ np.swapaxes(rel, -1, -2),
            kernel,
            Binv=np.swapaxes(rel_inv, -1, -2) @ rel_inv,
        )
        w = np.zeros(i + 1)
        dt = np.diff(t_arr[: i + 1])
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        out[i] += np.einsum("j,jab->ab", w * memory_function(t_arr[i] - t_arr[: i + 1], G, lam), S)
    return out + 0.0


def shear_material_functions(rate, G, lam, kernel, t: float | None = None):
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` in shear at ``rate``.

    With ``t = None`` the steady values are returned (start-up evaluated at 50 times the longest relaxation time,
    beyond which all modes have decayed by ``e^(-50)``); otherwise the values at time ``t`` after start-up.
    """
    G, lam = modes(G, lam)
    r_arr = as_real_array(rate, "rate")
    rates = np.atleast_1d(r_arr).ravel()
    out = np.zeros((rates.size, 3))
    ti = 50.0 * float(lam.max()) if t is None else as_real_float(t, "t")
    if ti <= 0.0:
        out_shaped = out.reshape(r_arr.shape + (3,))
        return out_shaped if np.ndim(rate) else out[0]

    x, w = np.polynomial.legendre.leggauss(8)
    lam_min = float(lam.min())
    lam_max = float(lam.max())
    gt = float(relaxation_modulus(ti, G, lam))
    s_hi = min(ti, 800.0 * lam_max)

    for i, r_val in enumerate(rates):
        r = float(r_val)
        s_lo = min(1e-8 * s_hi, 1e-6 * lam_min)
        if r != 0.0:
            s_lo = min(s_lo, 1e-6 / abs(r))
        s_lo = max(s_lo, np.finfo(float).tiny)
        n_pan = max(60, int(8 * math.ceil(math.log10(max(s_hi / s_lo, 10.0)))))
        edges = np.concatenate([[0.0], np.geomspace(s_lo, s_hi, n_pan + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        mem = memory_function(s, G, lam)
        nz = mem > 0.0
        eta = psi1 = psi2 = 0.0
        if np.any(nz):
            s_nz, wm_nz = s[nz], ws[nz] * mem[nz]
            with np.errstate(over="ignore"):
                g2 = (r * s_nz) ** 2
            p1, p2 = kernel(3.0 + g2, 3.0 + g2)
            h = np.asarray(p1, float) - np.asarray(p2, float)
            p2_a = np.asarray(p2, float)
            eta = float(np.sum(wm_nz * h * s_nz))
            psi1 = float(np.sum(wm_nz * h * s_nz**2))
            psi2 = float(np.sum(wm_nz * p2_a * s_nz**2))
        if gt > 0.0:
            with np.errstate(over="ignore"):
                gt2 = (r * ti) ** 2
            p1_t, p2_t = kernel(3.0 + gt2, 3.0 + gt2)
            ht = float(p1_t - p2_t)
            eta += gt * ht * ti
            psi1 += gt * ht * ti**2
            psi2 += gt * float(p2_t) * ti**2
        out[i] = eta + 0.0, psi1 + 0.0, psi2 + 0.0

    out_shaped = out.reshape(r_arr.shape + (3,)) + 0.0
    return out_shaped if np.ndim(rate) else out[0]


def damping_from_step(modulus_nonlinear, modulus_linear) -> tuple[float, float]:
    """Damping function from step-strain data: mean vertical shift on logarithmic axes, and its scatter."""
    mn = as_real_array(modulus_nonlinear, "modulus_nonlinear", positive=True, min_size=1)
    ml = as_real_array(modulus_linear, "modulus_linear", positive=True, shape=mn.shape)
    ratio = np.log(mn / ml)
    return float(np.exp(ratio.mean())), float(ratio.std()) + 0.0


def fit_damping(gamma, h, form: str = "psm") -> float:
    """Least-squares parameter of a one-parameter damping function fitted to ``h(gamma)``."""
    g = as_real_array(gamma, "gamma", min_size=1)
    h_arr = as_real_array(h, "h", positive=True, shape=g.shape)
    if not np.any(g != 0.0):
        raise ValueError("require positive h and at least one non-zero strain gamma")
    if form == "exponential":
        return float(-np.sum(np.abs(g) * np.log(h_arr)) / np.sum(g**2)) + 0.0
    if form == "psm":
        x, y = g**2 / 3.0, 1.0 / h_arr - 1.0
        wgt = h_arr**2  # d(1/h) = dh/h^2: equal relative errors of h
        return float(np.sum(wgt * x * y) / np.sum(wgt * x**2)) + 0.0
    raise ValueError("form must be 'psm' or 'exponential'")
