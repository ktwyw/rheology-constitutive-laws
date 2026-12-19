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


def strain_measure(B, kernel) -> np.ndarray:
    """Strain measure ``phi1 B + phi2 B^(-1)`` for a Finger tensor or a stack of Finger tensors."""
    B = np.asarray(B, float)
    Binv = np.linalg.inv(B)
    i1, i2 = np.trace(B, axis1=-2, axis2=-1), np.trace(Binv, axis1=-2, axis2=-1)
    p1, p2 = kernel(i1, i2)
    return np.asarray(p1)[..., None, None] * B + np.asarray(p2)[..., None, None] * Binv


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
    S = strain_measure(F @ F.T, kernel)
    return np.asarray(relaxation_modulus(t, G, lam))[..., None, None] * S


def _finger_steady(L, s):
    """Relative Finger tensors for elapsed times ``s`` in a steady flow with the velocity gradient ``L``."""
    L = np.asarray(L, float)
    if np.allclose(L, np.diag(np.diag(L))):
        return np.exp(2.0 * np.diag(L)[None, :] * s[:, None])[:, :, None] * np.eye(3)
    if np.allclose(L @ L, 0.0):
        F = np.eye(3) + s[:, None, None] * L
    else:
        F = np.array([matrix_exponential(L * x) for x in s])
    return F @ np.swapaxes(F, -1, -2)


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
    for i, ti in enumerate(times):
        if ti <= 0.0:
            out[i] = G.sum() * strain_measure(np.eye(3), kernel)
            continue
        edges = np.concatenate([[0.0], ti * np.logspace(-8, 0, panels + 1)])
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        S = strain_measure(_finger_steady(L, s), kernel)
        out[i] = np.einsum("j,jab->ab", ws * memory_function(s, G, lam), S)
        out[i] += float(relaxation_modulus(ti, G, lam)) * strain_measure(_finger_steady(L, np.array([ti]))[0], kernel)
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
        out[i] = float(relaxation_modulus(t[i] - t[0], G, lam)) * strain_measure(F[i] @ F[i].T, kernel)
        if i == 0:
            continue
        rel = F[i] @ Finv[: i + 1]
        S = strain_measure(rel @ np.swapaxes(rel, -1, -2), kernel)
        w = np.zeros(i + 1)
        dt = np.diff(t[: i + 1])
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        out[i] += np.einsum("j,jab->ab", w * memory_function(t[i] - t[: i + 1], G, lam), S)
    return out


def shear_material_functions(rate, G, lam, kernel, t: float | None = None):
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` in shear at ``rate``.

    With ``t = None`` the steady values are returned (start-up evaluated at 50 times the longest relaxation time
    or a strain of 2000, whichever is later); otherwise the values at time ``t`` after start-up.
    """
    G, lam = modes(G, lam)
    rates = np.atleast_1d(np.asarray(rate, float))
    out = np.zeros((rates.size, 3))
    for i, r in enumerate(rates):
        L = np.zeros((3, 3))
        L[0, 1] = r
        ti = max(50.0 * lam.max(), 2000.0 / r) if t is None else t
        s = startup_stress(ti, L, G, lam, kernel)
        out[i] = s[0, 1] / r, (s[0, 0] - s[1, 1]) / r**2, (s[1, 1] - s[2, 2]) / r**2
    return out if np.ndim(rate) else out[0]


def damping_from_step(modulus_nonlinear, modulus_linear) -> tuple[float, float]:
    """Damping function from step-strain data: the mean vertical shift on logarithmic axes, and its scatter.

    Returns ``(h, spread)`` with ``h = exp(mean(ln(G(gamma, t)/G(t))))`` and ``spread`` the standard deviation of
    the logarithm (zero for a perfectly factorable material).
    """
    ratio = np.log(np.asarray(modulus_nonlinear, float) / np.asarray(modulus_linear, float))
    return float(np.exp(ratio.mean())), float(ratio.std())


def fit_damping(gamma, h, form: str = "psm") -> float:
    """Least-squares parameter of a one-parameter damping function fitted to ``h(gamma)``.

    ``form="psm"``: ``h = 1/(1 + alpha gamma^2/3)``, returns ``alpha`` (linear fit of ``1/h - 1`` against
    ``gamma^2/3`` with relative weights); ``form="exponential"``: ``h = exp(-n gamma)``, returns ``n`` (linear fit
    of ``ln h`` against ``gamma``).
    """
    gamma, h = np.asarray(gamma, float), np.asarray(h, float)
    if form == "exponential":
        return float(-np.sum(gamma * np.log(h)) / np.sum(gamma**2))
    if form == "psm":
        x, y = gamma**2 / 3.0, 1.0 / h - 1.0
        wgt = h**2                                      # d(1/h) = dh/h^2: equal relative errors of h
        return float(np.sum(wgt * x * y) / np.sum(wgt * x**2))
    raise ValueError("form must be 'psm' or 'exponential'")
