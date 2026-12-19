"""K-BKZ and related factorable integral models with strain-dependent kernels (Chapter 15).

``sigma(t) = int M(t - t') [phi1(I1, I2) B(t, t') + phi2(I1, I2) B(t, t')^(-1)] dt'`` with the memory function
of a discrete spectrum and the invariants ``I1 = tr B``, ``I2 = tr B^(-1)`` of the relative Finger tensor.  A
kernel is a function ``kernel(I1, I2) -> (phi1, phi2)``; it is of K-BKZ type if ``phi1 = 2 dU/dI1`` and
``phi2 = -2 dU/dI2`` for a potential ``U``.  Stresses include an isotropic part.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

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
        return np.ones_like(np.asarray(i1, float)), np.zeros_like(np.asarray(i1, float))
    return kernel


def kernel_wagner(terms=((0.57, 0.31), (0.43, 0.106)), alpha: float = 0.032):
    """Sum of exponentials in ``sqrt(I - 3)`` with ``I = alpha I1 + (1 - alpha) I2``; ``phi2 = 0``."""
    terms = np.atleast_2d(np.asarray(terms, float))

    def kernel(i1, i2):
        i1, i2 = np.asarray(i1, float), np.asarray(i2, float)
        strain = np.sqrt(np.maximum(alpha * i1 + (1.0 - alpha) * i2 - 3.0, 0.0))
        return np.sum(terms[:, 0] * np.exp(-terms[:, 1] * strain[..., None]), axis=-1), np.zeros_like(strain)
    return kernel


def kernel_psm(a: float, b: float):
    """Sigmoidal kernel ``phi1 = 1/(1 + a (I1 - 3) + b (I2 - 3))``, ``phi2 = 0`` (Papanastasiou et al. 1983)."""
    def kernel(i1, i2):
        i1, i2 = np.asarray(i1, float), np.asarray(i2, float)
        return 1.0 / (1.0 + a * (i1 - 3.0) + b * (i2 - 3.0)), np.zeros_like(i1)
    return kernel


def kernel_wagner_demarmels(a: float, beta: float):
    """Kernel with a second normal stress difference: ``phi1 = (1 + beta) f``, ``phi2 = beta f``, ``f = 1/(1 + a sqrt((I1 - 3)(I2 - 3)))``."""
    def kernel(i1, i2):
        i1, i2 = np.asarray(i1, float), np.asarray(i2, float)
        f = 1.0 / (1.0 + a * np.sqrt(np.maximum((i1 - 3.0) * (i2 - 3.0), 0.0)))
        return (1.0 + beta) * f, beta * f
    return kernel


def potential_doi_edwards(i1, i2):
    """Currie's potential for the Doi-Edwards model: ``U = (5/2) ln[(J - 1)/7]``, ``J = I1 + 2 sqrt(I2 + 13/4)``."""
    i1, i2 = np.asarray(i1, float), np.asarray(i2, float)
    return 2.5 * np.log((i1 + 2.0 * np.sqrt(i2 + 3.25) - 1.0) / 7.0)


def kernel_doi_edwards():
    """Kernel from Currie's potential: ``phi1 = 5/(J - 1)``, ``phi2 = -5/[(J - 1) sqrt(I2 + 13/4)]``."""
    def kernel(i1, i2):
        i1, i2 = np.asarray(i1, float), np.asarray(i2, float)
        root = np.sqrt(i2 + 3.25)
        j = i1 + 2.0 * root
        return 5.0 / (j - 1.0), -5.0 / ((j - 1.0) * root)
    return kernel


def strain_measure(B, kernel, Binv=None) -> np.ndarray:
    """Strain measure ``phi1 B + phi2 B^(-1)`` for a Finger tensor or a stack of Finger tensors."""
    B = np.asarray(B, float)
    if Binv is None:
        Binv = np.linalg.inv(B)
    else:
        Binv = np.asarray(Binv, float)
    i1, i2 = np.trace(B, axis1=-2, axis2=-1), np.trace(Binv, axis1=-2, axis2=-1)
    p1, p2 = kernel(i1, i2)
    p1_e = np.asarray(p1, float)[..., None, None]
    p2_e = np.asarray(p2, float)[..., None, None]
    # Avoid 0.0 * inf = NaN when extreme stretch overflows B while exponential damping has already driven p1 or p2 to 0
    with np.errstate(invalid="ignore", over="ignore"):
        t1 = np.where(p1_e == 0.0, 0.0, p1_e * B)
        t2 = np.where(p2_e == 0.0, 0.0, p2_e * Binv)
    return np.nan_to_num(t1, nan=0.0) + np.nan_to_num(t2, nan=0.0)


def shear_kernel(gamma, kernel):
    """Damping function ``h = phi1 - phi2`` and the ratio ``N2/N1 = phi2/(phi1 - phi2)`` in simple shear of strain ``gamma``."""
    g2 = np.asarray(gamma, float) ** 2
    p1, p2 = kernel(3.0 + g2, 3.0 + g2)
    return p1 - p2, p2 / (p1 - p2)


def matrix_exponential(A) -> np.ndarray:
    """Matrix exponential by scaling and squaring with a Taylor series of 16 terms."""
    A = np.asarray(A, float)
    norm = np.abs(A).sum(axis=-1).max()
    k = max(0, int(np.ceil(np.log2(max(norm, 1e-300)))) + 2)
    X = A / 2.0**k
    out, term = np.eye(A.shape[0]), np.eye(A.shape[0])
    for n in range(1, 17):
        term = term @ X / n
        out = out + term
    for _ in range(k):
        out = out @ out
    return out


def step_stress(t, F, G, lam, kernel) -> np.ndarray:
    """Stress after a sudden deformation ``F`` at time zero: ``G(t)`` times the strain measure of ``F F^T``."""
    F = np.asarray(F, float)
    Finv = np.linalg.inv(F)
    S = strain_measure(F @ np.swapaxes(F, -1, -2), kernel, Binv=np.swapaxes(Finv, -1, -2) @ Finv)
    return np.asarray(relaxation_modulus(t, G, lam))[..., None, None] * S


def _finger_steady_pair(L, s) -> tuple[np.ndarray, np.ndarray]:
    """Relative Finger tensors ``(B(s), B(s)^(-1))`` for elapsed times ``s`` without inverting ill-conditioned ``B``."""
    L = np.asarray(L, float)
    s = np.asarray(s, float)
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
    x, w = np.polynomial.legendre.leggauss(order)
    times = np.atleast_1d(np.asarray(t, float))
    out = np.zeros((times.size, 3, 3))
    lam_min = float(lam.min())
    for i, ti in enumerate(times):
        if ti <= 0.0:
            out[i] = G.sum() * strain_measure(np.eye(3), kernel, Binv=np.eye(3))
            continue
        s_lo = min(1e-8 * ti, 1e-6 * lam_min)
        edges = np.concatenate([[0.0], np.geomspace(s_lo, ti, panels + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        mem = memory_function(s, G, lam)
        nz = mem > 0.0
        if np.any(nz):
            B_nz, Binv_nz = _finger_steady_pair(L, s[nz])
            S_nz = strain_measure(B_nz, kernel, Binv=Binv_nz)
            out[i] = np.einsum("j,jab->ab", ws[nz] * mem[nz], S_nz)
        gt = float(relaxation_modulus(ti, G, lam))
        if gt > 0.0:
            Bt, Binvt = _finger_steady_pair(L, np.array([ti]))
            out[i] += gt * strain_measure(Bt[0], kernel, Binv=Binvt[0])
    return out if np.ndim(t) else out[0]


def stress_history(t, F, G, lam, kernel) -> np.ndarray:
    """Stress along a sampled deformation history (material at rest before ``t[0]``), by the trapezoidal rule.

    The same algorithm as :func:`rheoconst.lodge.lodge_stress`, with the strain measure of the kernel in place of
    the Finger tensor.
    """
    t = np.asarray(t, float)
    F = np.asarray(F, float)
    out = np.zeros_like(F)
    Finv = np.linalg.inv(F)
    for i in range(t.size):
        gt = float(relaxation_modulus(t[i] - t[0], G, lam))
        if gt > 0.0:
            out[i] = gt * strain_measure(F[i] @ F[i].T, kernel, Binv=Finv[i].T @ Finv[i])
        if i == 0:
            continue
        rel = F[i] @ Finv[: i + 1]
        rel_inv = F[: i + 1] @ Finv[i]
        S = strain_measure(
            rel @ np.swapaxes(rel, -1, -2),
            kernel,
            Binv=np.swapaxes(rel_inv, -1, -2) @ rel_inv,
        )
        w = np.zeros(i + 1)
        dt = np.diff(t[: i + 1])
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        out[i] += np.einsum("j,jab->ab", w * memory_function(t[i] - t[: i + 1], G, lam), S)
    return out


def shear_material_functions(rate, G, lam, kernel, t: float | None = None):
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` in shear at ``rate``.

    With ``t = None`` the steady values are returned (start-up evaluated at 50 times the longest relaxation time,
    beyond which all modes have decayed by ``e^(-50)``); otherwise the values at time ``t`` after start-up.
    """
    G, lam = modes(G, lam)
    rates = np.atleast_1d(np.asarray(rate, float))
    out = np.zeros((rates.size, 3))
    ti = 50.0 * float(lam.max()) if t is None else float(t)
    if ti <= 0.0:
        return out if np.ndim(rate) else out[0]
    x, w = np.polynomial.legendre.leggauss(8)
    s_lo = min(1e-8 * ti, 1e-6 * float(lam.min()))
    edges = np.concatenate([[0.0], np.geomspace(s_lo, ti, 61)])
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
    ws = (half[:, None] * w[None, :]).ravel()
    mem = memory_function(s, G, lam)
    nz = mem > 0.0
    s_nz, wm_nz = s[nz], ws[nz] * mem[nz]
    gt = float(relaxation_modulus(ti, G, lam))
    for i, r in enumerate(rates):
        g2 = (r * s_nz) ** 2
        p1, p2 = kernel(3.0 + g2, 3.0 + g2)
        h = np.asarray(p1, float) - np.asarray(p2, float)
        p2_a = np.asarray(p2, float)
        eta = float(np.sum(wm_nz * h * s_nz))
        psi1 = float(np.sum(wm_nz * h * s_nz**2))
        psi2 = float(np.sum(wm_nz * p2_a * s_nz**2))
        if gt > 0.0:
            gt2 = (r * ti) ** 2
            p1_t, p2_t = kernel(3.0 + gt2, 3.0 + gt2)
            ht = float(p1_t - p2_t)
            eta += gt * ht * ti
            psi1 += gt * ht * ti**2
            psi2 += gt * float(p2_t) * ti**2
        out[i] = eta, psi1, psi2 + 0.0
    return out if np.ndim(rate) else out[0]


def damping_from_step(modulus_nonlinear, modulus_linear) -> tuple[float, float]:
    """Damping function from step-strain data: the mean vertical shift on logarithmic axes, and its scatter.

    Returns ``(h, spread)`` with ``h = exp(mean(ln(G(gamma, t)/G(t))))`` and ``spread`` the standard deviation of
    the logarithm (zero for a perfectly factorable material).
    """
    mn, ml = np.asarray(modulus_nonlinear, float), np.asarray(modulus_linear, float)
    if mn.size == 0 or mn.shape != ml.shape or np.any(mn <= 0.0) or np.any(ml <= 0.0):
        raise ValueError("nonlinear and linear moduli must be positive arrays of equal shape")
    ratio = np.log(mn / ml)
    return float(np.exp(ratio.mean())), float(ratio.std())


def fit_damping(gamma, h, form: str = "psm") -> float:
    """Least-squares parameter of a one-parameter damping function fitted to ``h(gamma)``.

    ``form="psm"``: ``h = 1/(1 + alpha gamma^2/3)``, returns ``alpha`` (linear fit of ``1/h - 1`` against
    ``gamma^2/3`` with relative weights); ``form="exponential"``: ``h = exp(-n gamma)``, returns ``n`` (linear fit
    of ``ln h`` against ``gamma``).
    """
    gamma, h = np.asarray(gamma, float), np.asarray(h, float)
    if gamma.size == 0 or gamma.shape != h.shape or np.any(h <= 0.0) or not np.any(gamma != 0.0):
        raise ValueError("require positive h and at least one non-zero strain gamma")
    if form == "exponential":
        return float(-np.sum(np.abs(gamma) * np.log(h)) / np.sum(gamma**2))
    if form == "psm":
        x, y = gamma**2 / 3.0, 1.0 / h - 1.0
        wgt = h**2                                      # d(1/h) = dh/h^2: equal relative errors of h
        return float(np.sum(wgt * x * y) / np.sum(wgt * x**2))
    raise ValueError("form must be 'psm' or 'exponential'")
