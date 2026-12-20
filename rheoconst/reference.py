"""Independent solutions used to check the models of the chapters.

Everything here is a second route to a result that the core modules obtain in a different way.  SciPy is
imported only inside the functions that need it, so that the core package works with NumPy alone.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "eigh_lapack",
    "random_rotation",
    "random_symmetric",
    "tetrahedron_balance",
    "cube_torque",
    "polar_scipy",
    "gradient_fd",
    "torsion_map",
    "sphere_average",
    "random_directions",
    "cauchy_stress_fd",
    "isochoric_invariants",
    "work_quadrature",
    "divergence_fd",
    "torsion_grid",
    "tube_grid",
    "expm_scipy",
    "deformation_ode",
    "surface_power",
    "tube_fv",
    "cross_flow_fv",
    "couette_heating_fd",
    "couette_heating_transient",
    "barus_tube_ode",
    "boltzmann_quad",
    "box_spectrum_modulus",
    "maxwell_ode",
    "moduli_fourier",
    "convolution_identity",
    "kramers_kronig_storage",
    "nnls_scipy",
    "nonlinear_fit_scipy",
    "factorable_shear_quad",
    "factorable_uniaxial_quad",
    "stress_ode",
    "finger_history",
    "doi_edwards_orientation",
    "kernel_startup_quad",
    "steady_root_scipy",
]


def eigh_lapack(T):
    """Eigenvalues and eigenvectors of a symmetric tensor from LAPACK (``scipy.linalg.eigh``)."""
    from scipy.linalg import eigh

    return eigh(0.5 * (np.asarray(T, float) + np.asarray(T, float).T))


def random_rotation(rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """Uniformly distributed proper rotation matrices (``scipy.spatial.transform.Rotation``)."""
    from scipy.spatial.transform import Rotation

    return Rotation.random(size, random_state=rng).as_matrix()


def random_symmetric(rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Symmetric 3 x 3 tensor with normally distributed components."""
    A = rng.normal(scale=scale, size=(3, 3))
    return 0.5 * (A + A.T)


def tetrahedron_balance(T, n, size: float = 1.0) -> np.ndarray:
    """Residual of the force balance on a tetrahedron cut from a body with uniform stress.

    The tetrahedron has the origin and the points ``(h/n_1, 0, 0)`` etc. as corners, so that its slanted face has
    the unit normal ``n`` (all components of ``n`` positive) at distance ``size`` from the origin.  The three faces on
    the coordinate planes carry the tractions ``-e_i . T`` times their areas (outward normals ``-e_i``); the slanted
    face carries ``n . T`` times its area.  The areas come from the cross products of the edge vectors, not from the
    projection formula, so the residual tests Cauchy's formula itself.  It is zero (to rounding) for any ``T``.
    """
    T = np.asarray(T, float)
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    if np.any(n <= 0):
        raise ValueError("all components of n must be positive")
    pts = np.diag(size / n)  # corners on the three axes
    e = np.eye(3)
    force = np.zeros(3)
    # coordinate faces: outward normal is -e_i
    for i in range(3):
        a, b = pts[(i + 1) % 3], pts[(i + 2) % 3]
        area = 0.5 * np.linalg.norm(np.cross(a, b))
        force += area * (-e[i]) @ T
    # slanted face
    area_n = 0.5 * np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
    cross = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    out = cross / np.linalg.norm(cross)
    if out @ n < 0:
        out = -out
    force += area_n * out @ T
    return force


def cube_torque(T, edge: float = 1.0, order: int = 6) -> np.ndarray:
    """Net torque on a cube of side ``edge`` centred at the origin, by Gauss quadrature of ``x`` cross traction.

    Each face carries the traction ``n . T`` of the uniform stress.  The torque equals ``edge^3`` times the axial
    vector ``eps_ijk T_jk`` of the stress tensor, and so vanishes for a symmetric tensor.
    """
    T = np.asarray(T, float)
    xg, wg = np.polynomial.legendre.leggauss(order)
    xg, wg = 0.5 * edge * xg, 0.5 * edge * wg
    torque = np.zeros(3)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sign
            t = n @ T
            u, v = [(1, 2), (2, 0), (0, 1)][axis]
            for xi, wi in zip(xg, wg, strict=True):
                for yi, wj in zip(xg, wg, strict=True):
                    x = np.zeros(3)
                    x[axis] = sign * 0.5 * edge
                    x[u], x[v] = xi, yi
                    torque += wi * wj * np.cross(x, t)
    return torque


def polar_scipy(F):
    """Polar decomposition ``F = R . U = V . R`` from the singular value decomposition (``scipy.linalg.polar``)."""
    from scipy.linalg import polar

    R, U = polar(np.asarray(F, float), side="right")
    _, V = polar(np.asarray(F, float), side="left")
    return R, U, V


def gradient_fd(mapping, X, h: float = 1e-5) -> np.ndarray:
    """Deformation gradient of ``x = mapping(X)`` at the reference point ``X`` by central differences."""
    X = np.asarray(X, float)
    F = np.empty((3, 3))
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        F[:, j] = (np.asarray(mapping(X + d)) - np.asarray(mapping(X - d))) / (2.0 * h)
    return F


def torsion_map(kappa: float, lam: float = 1.0):
    """Mapping ``X -> x`` of a rod twisted by ``kappa`` per reference length and extended by ``lam`` along 3."""
    c = lam**-0.5

    def mapping(X):
        phi = kappa * X[2]
        return np.array(
            [c * (X[0] * np.cos(phi) - X[1] * np.sin(phi)), c * (X[0] * np.sin(phi) + X[1] * np.cos(phi)), lam * X[2]]
        )

    return mapping


def sphere_average(func, order: int = 24) -> float:
    """Average of ``func(n)`` over all unit vectors ``n`` by Gauss-Legendre (polar) times uniform (azimuth) quadrature.

    ``func`` takes an array of unit vectors of shape ``(m, 3)`` and returns ``m`` values.
    """
    mu, w = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + 0.5) * np.pi / order
    s = np.sqrt(1.0 - mu**2)
    n = np.stack(
        [np.outer(s, np.cos(phi)).ravel(), np.outer(s, np.sin(phi)).ravel(), np.outer(mu, np.ones_like(phi)).ravel()],
        axis=1,
    )
    weights = np.outer(w, np.ones_like(phi)).ravel() / (2.0 * 2 * order)
    return float(np.sum(weights * np.asarray(func(n))))


def random_directions(rng: np.random.Generator, size: int) -> np.ndarray:
    """Unit vectors distributed uniformly over the sphere."""
    v = rng.normal(size=(size, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def isochoric_invariants(F) -> tuple[float, float]:
    """First and second invariant of the Finger tensor of the volume-preserving part ``det(F)**(-1/3) F``."""
    F = np.asarray(F, float)
    Fb = F * np.linalg.det(F) ** (-1.0 / 3.0)
    B = Fb @ Fb.T
    i1 = float(np.trace(B))
    return i1, float(0.5 * (i1**2 - np.trace(B @ B)))


def cauchy_stress_fd(energy, F, h: float = 1e-6) -> np.ndarray:
    """Deviatoric Cauchy stress ``(dW/dF) . F^T / det F`` of a hyperelastic solid by central differences.

    ``energy(F)`` must return the strain energy per reference volume for any deformation gradient near ``F``; if it
    depends on the volume-preserving part of ``F`` only, the result is the deviator of the stress.
    """
    F = np.asarray(F, float)
    P = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            d = np.zeros((3, 3))
            d[i, j] = h
            P[i, j] = (energy(F + d) - energy(F - d)) / (2.0 * h)
    return P @ F.T / np.linalg.det(F)


def work_quadrature(force, lam_end: float, order: int = 40) -> float:
    """Work per reference volume ``int_1^lam_end force(lam) d lam`` by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(order)
    lam = 1.0 + 0.5 * (lam_end - 1.0) * (x + 1.0)
    return float(0.5 * (lam_end - 1.0) * np.sum(w * force(lam)))


def divergence_fd(stress_field, x, h: float = 1e-4) -> np.ndarray:
    """Divergence ``d T_ij / d x_i`` of a stress field ``stress_field(x) -> 3 x 3`` by central differences."""
    x = np.asarray(x, float)
    div = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = h
        div += (np.asarray(stress_field(x + d))[i, :] - np.asarray(stress_field(x - d))[i, :]) / (2.0 * h)
    return div


def torsion_grid(kappa: float, R: float, shear_function, n: int = 200):
    """Twisted rod on a uniform radial grid: integrate the stress balance and sum torque and axial force.

    ``shear_function(gamma) -> (T12, N1, N2)``.  The radial balance ``dT_rr/dr = (N1 + N2)/r`` is integrated inwards
    from the free surface with the trapezoidal rule, ``T_zz = T_rr + N2``, and the torque and force are trapezoidal
    sums.  Returns ``(r, T_rr, T_zz, torque, force)``; all errors are second order in the grid spacing.
    """
    r = np.linspace(0.0, R, n + 1)
    t12, n1, n2 = shear_function(kappa * r)
    g = np.zeros_like(r)
    g[1:] = (n1[1:] + n2[1:]) / r[1:]
    g[0] = 2.0 * g[1] - g[2]  # the integrand is smooth at the axis
    dr = r[1] - r[0]
    trr = np.zeros_like(r)
    for k in range(n - 1, -1, -1):
        trr[k] = trr[k + 1] - 0.5 * dr * (g[k] + g[k + 1])
    tzz = trr + n2

    def trap(y):
        return float(dr * (np.sum(y) - 0.5 * (y[0] + y[-1])))

    return r, trr, tzz, 2.0 * np.pi * trap(r**2 * t12), 2.0 * np.pi * trap(r * tzz)


def tube_grid(a: float, A: float, B: float, hoop_minus_radial, n: int = 200) -> float:
    """Thick-walled tube: integrate ``dT_rr/dr = (T_theta_theta - T_rr)/r`` over ``n`` reference shells.

    ``hoop_minus_radial(lam)`` is the stress difference at the hoop stretch ``lam``.  The grid is uniform in the
    reference radius, mapped to the present state by volume conservation; trapezoidal rule (second order).
    """
    Rp = np.linspace(A, B, n + 1)
    r = np.sqrt(Rp**2 + a**2 - A**2)
    f = hoop_minus_radial(r / Rp) / r
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(r)))


def expm_scipy(A) -> np.ndarray:
    """Matrix exponential from ``scipy.linalg.expm`` (Pade approximation)."""
    from scipy.linalg import expm

    return expm(np.asarray(A, float))


def deformation_ode(L, t: float, rtol: float = 1e-11) -> np.ndarray:
    """Deformation gradient from integrating ``dF/dt = L . F``, ``F(0) = I`` (``scipy.integrate.solve_ivp``)."""
    from scipy.integrate import solve_ivp

    L = np.asarray(L, float)
    sol = solve_ivp(lambda _, f: (L @ f.reshape(3, 3)).ravel(), (0.0, t), np.eye(3).ravel(), rtol=rtol, atol=1e-13)
    return sol.y[:, -1].reshape(3, 3)


def surface_power(T, L, edge: float = 1.0, order: int = 4) -> float:
    """Rate of work done by the tractions ``n . T`` on the faces of a cube in the flow ``v = L . x``.

    Gauss quadrature of ``(n . T) . v`` over the six faces of a cube of the given edge centred at the origin.
    For a uniform stress it equals ``edge^3 T : L``.
    """
    T, L = np.asarray(T, float), np.asarray(L, float)
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = 0.5 * edge * x, 0.5 * edge * w
    total = 0.0
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = np.zeros(3)
            n[axis] = sign
            t = n @ T
            for xi, wi in zip(x, w, strict=True):
                for xj, wj in zip(x, w, strict=True):
                    pos = np.zeros(3)
                    pos[axis] = 0.5 * edge * sign
                    pos[(axis + 1) % 3], pos[(axis + 2) % 3] = xi, xj
                    total += wi * wj * float(t @ (L @ pos))
    return total


def _solve_tridiagonal(lower, diag, upper, rhs):
    """Thomas algorithm for a tridiagonal system."""
    n = len(diag)
    c, d = np.zeros(n), np.zeros(n)
    c[0], d[0] = upper[0] / diag[0], rhs[0] / diag[0]
    for i in range(1, n):
        den = diag[i] - lower[i] * c[i - 1]
        c[i] = upper[i] / den if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / den
    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def tube_fv(G: float, R: float, viscosity, n: int = 200, iterations: int = 400, relax: float = 0.6):
    """Finite-volume solution of ``(1/r) d/dr (r eta dv/dr) = -G`` in a tube with no slip, by Picard iteration.

    ``G`` is the pressure drop per length.  Cells are uniform in ``r``; the viscosity is evaluated at the cell faces
    from the local shear rate and under-relaxed.  Returns ``(r_centres, v, Q)``.
    """
    dr = R / n
    rc = (np.arange(n) + 0.5) * dr
    rf = np.arange(1, n + 1) * dr  # outer faces of the cells
    eta_f = np.full(n, float(viscosity(1.0)))
    v = np.zeros(n)
    for _ in range(iterations):
        a_out = rf * eta_f / dr
        a_out[-1] = rf[-1] * eta_f[-1] / (0.5 * dr)  # wall face: v = 0 at half a cell
        lower, diag, upper = np.zeros(n), np.zeros(n), np.zeros(n)
        for i in range(n):
            a_in = a_out[i - 1] if i > 0 else 0.0
            diag[i] = a_in + a_out[i]
            lower[i] = -a_in
            upper[i] = -a_out[i] if i < n - 1 else 0.0
        v_new = _solve_tridiagonal(lower, diag, upper, G * rc * dr)
        rate = np.empty(n)
        rate[:-1] = np.abs(np.diff(v_new)) / dr
        rate[-1] = abs(v_new[-1]) / (0.5 * dr)
        eta_new = viscosity(np.maximum(rate, 1e-12))
        change = np.max(np.abs(v_new - v)) / max(np.max(np.abs(v_new)), 1e-300)
        v = v_new
        eta_f = relax * eta_new + (1.0 - relax) * eta_f
        if change < 1e-13:
            break
    return rc, v, float(2.0 * np.pi * np.sum(rc * v) * dr)


def cross_flow_fv(G: float, V: float, B: float, viscosity, n: int = 200, iterations: int = 2000, relax: float = 0.5):
    """Finite-volume solution of pressure flow along a slit with a wall moving sideways (Picard iteration).

    Solves ``d/dy (eta dv_z/dy) = -G`` with ``v_z = 0`` on both walls and ``d/dy (eta dv_x/dy) = 0`` with
    ``v_x(0) = 0``, ``v_x(B) = V``; the viscosity depends on ``sqrt((dv_z/dy)^2 + (dv_x/dy)^2)`` at the cell faces.
    Returns the axial flow rate per width.
    """
    dy = B / n
    eta_f = np.full(n + 1, float(viscosity(1.0)))  # faces 0..n (walls included)
    vz = np.zeros(n)
    w = np.full(n + 1, 1.0 / dy)
    w[0] = w[-1] = 2.0 / dy
    for _ in range(iterations):
        a = eta_f * w
        diag = a[:-1] + a[1:]
        lower = np.r_[0.0, -a[1:-1]]
        upper = np.r_[-a[1:-1], 0.0]
        vz_new = _solve_tridiagonal(lower, diag, upper, np.full(n, G * dy))
        rhs_x = np.zeros(n)
        rhs_x[-1] = a[-1] * V
        vx_new = _solve_tridiagonal(lower, diag, upper, rhs_x)
        gz = np.r_[vz_new[0] * w[0], np.diff(vz_new) / dy, -vz_new[-1] * w[-1]]
        gx = np.r_[vx_new[0] * w[0], np.diff(vx_new) / dy, (V - vx_new[-1]) * w[-1]]
        eta_new = viscosity(np.maximum(np.hypot(gz, gx), 1e-12))
        change = np.max(np.abs(vz_new - vz)) / max(np.max(np.abs(vz_new)), 1e-300)
        vz = vz_new
        eta_f = relax * eta_new + (1.0 - relax) * eta_f
        if change < 1e-13:
            break
    return float(np.sum(vz) * dy)


def couette_heating_fd(Na: float, n: int = 200, iterations: int = 20000, tol: float = 1e-13, relax: float = 0.3):
    """Plane Couette flow with the viscosity ``exp(-theta)`` and viscous heating, by finite differences.

    Solves ``(exp(-theta) u')' = 0`` and ``theta'' + Na exp(-theta) (u')^2 = 0`` with ``u(0) = 0``, ``u(1) = 1``,
    ``theta(0) = theta(1) = 0`` on ``n`` intervals.  For a given ``theta`` the momentum equation gives
    ``u' = C exp(theta)`` with ``C = 1/int exp(theta)``; the energy equation with this source is a linear
    tridiagonal system, and the two are iterated with under-relaxation.  Returns ``(xi, theta, u, C)``, where
    ``C`` is the stress divided by its isothermal value.
    """
    xi = np.linspace(0.0, 1.0, n + 1)
    h = xi[1] - xi[0]
    theta = np.zeros(n + 1)
    lower = np.r_[0.0, np.full(n - 2, 1.0 / h**2)]
    upper = np.r_[np.full(n - 2, 1.0 / h**2), 0.0]
    diag = np.full(n - 1, -2.0 / h**2)

    def trap(y):
        return h * (np.sum(y) - 0.5 * (y[0] + y[-1]))

    for _ in range(iterations):
        e = np.exp(theta)
        C = 1.0 / trap(e)
        new = _solve_tridiagonal(lower, diag, upper, -Na * C**2 * e[1:-1])
        change = np.max(np.abs(new - theta[1:-1]))
        theta[1:-1] = (1.0 - relax) * theta[1:-1] + relax * new
        if change < tol:
            break
    e = np.exp(theta)
    C = 1.0 / trap(e)
    u = np.concatenate([[0.0], np.cumsum(0.5 * h * (e[1:] + e[:-1]))]) * C
    return xi, theta, u, float(C)


def couette_heating_transient(Na: float, t_end: float, n: int = 50, safety: float = 0.4):
    """Start-up of viscous heating in plane Couette flow at fixed plate speed, explicit finite differences.

    ``d theta/d t = theta'' + Na C(t)^2 exp(theta)`` with time in units of ``B^2/alpha`` and the momentum equation
    quasi-steady (``C = 1/int exp(theta)``).  Returns ``(times, theta_max(t), C(t))``.
    """
    xi = np.linspace(0.0, 1.0, n + 1)
    h = xi[1] - xi[0]
    dt = safety * h**2
    steps = int(np.ceil(t_end / dt))
    dt = t_end / steps
    theta = np.zeros(n + 1)
    times, tmax, cs = [0.0], [0.0], [1.0]
    for k in range(steps):
        e = np.exp(theta)
        C = 1.0 / (h * (np.sum(e) - 0.5 * (e[0] + e[-1])))
        theta[1:-1] += dt * ((theta[:-2] - 2.0 * theta[1:-1] + theta[2:]) / h**2 + Na * C**2 * e[1:-1])
        times.append((k + 1) * dt)
        tmax.append(theta.max())
        cs.append(C)
    return np.array(times), np.array(tmax), np.array(cs)


def barus_tube_ode(dp0: float, a_p: float, rtol: float = 1e-11) -> float:
    """Inlet pressure of tube flow with the viscosity ``exp(a_p p)`` by integrating ``dp/dz = -dp0 exp(a_p p)``.

    ``z`` runs from the outlet (``p = 0``) upstream over unit length (``scipy.integrate.solve_ivp``).
    """
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda _, p: dp0 * np.exp(a_p * p), (0.0, 1.0), [0.0], rtol=rtol, atol=1e-12)
    return float(sol.y[0, -1])


def boltzmann_quad(rate, t: float, G, lam, Ge: float = 0.0, t_start: float = 0.0, points=None) -> float:
    """Superposition integral ``int G(t - t') rate(t') dt'`` from ``t_start`` to ``t`` by adaptive quadrature.

    ``rate`` is the strain rate as a function of time; ``points`` lists times where it is discontinuous.
    """
    from scipy.integrate import quad

    from .lve import relaxation_modulus

    pts = None if points is None else [p for p in points if t_start < p < t]
    val, _ = quad(lambda tp: float(relaxation_modulus(t - tp, G, lam, Ge)) * rate(tp), t_start, t,
                  points=pts or None, epsabs=0.0, epsrel=1e-11, limit=400)
    return float(val)


def box_spectrum_modulus(t, H0: float, lam_min: float, lam_max: float):
    """Box-spectrum relaxation modulus ``H = H0`` on ``(lam_min, lam_max)``: ``H0 [E1(t/lam_max) - E1(t/lam_min)]``."""
    from scipy.special import exp1

    t = np.asarray(t, float)
    return H0 * (exp1(t / lam_max) - exp1(t / lam_min))


def maxwell_ode(rate, t_eval, G, lam, rtol: float = 1e-10) -> np.ndarray:
    """Total stress of a set of Maxwell modes for the strain-rate function ``rate(t)``, by an implicit ODE solver."""
    from scipy.integrate import solve_ivp

    G = np.asarray(G, float)
    lam = np.asarray(lam, float)
    t_eval = np.asarray(t_eval, float)
    t0 = float(t_eval[0])
    g_scale = float(G.sum())
    atol = 1e-13 * (g_scale if g_scale > 0.0 else 1.0)
    sol = solve_ivp(
        lambda t, y: -y / lam + G * rate(t),
        (t0, float(t_eval[-1])),
        np.zeros_like(G),
        t_eval=t_eval,
        method="Radau",
        rtol=rtol,
        atol=atol,
        jac=lambda t, y: np.diag(-1.0 / lam),
    )
    return sol.y.sum(axis=0)


def moduli_fourier(omega: float, modulus, t_max: float) -> tuple[float, float]:
    """Dynamic moduli of a liquid by Fourier quadrature of a relaxation modulus ``modulus(s)``.

    ``G' = w int_0^inf G(s) sin(ws) ds`` and ``G'' = w int_0^inf G(s) cos(ws) ds``, truncated at ``t_max``.
    """
    from scipy.integrate import quad

    a = quad(modulus, 0.0, t_max, weight="sin", wvar=omega, limit=2000, epsabs=0.0, epsrel=1e-10)[0]
    b = quad(modulus, 0.0, t_max, weight="cos", wvar=omega, limit=2000, epsabs=0.0, epsrel=1e-10)[0]
    return float(omega * a), float(omega * b)


def convolution_identity(t: float, G, lam, Ge: float = 0.0) -> float:
    """Value of ``int_0^t G(t - s) J(s) ds`` by adaptive quadrature; for an exact pair ``G``, ``J`` it equals ``t``.

    ``J`` is taken from :func:`rheoconst.matfunc.creep_compliance`.  The integrand has thin layers at both ends,
    which are resolved by breakpoints spaced logarithmically from each end.
    """
    from scipy.integrate import quad

    from .lve import relaxation_modulus
    from .matfunc import retardation_spectrum

    Jg, J, tau, fluidity = retardation_spectrum(G, lam, Ge)

    def compliance(s):
        return Jg + float(np.sum(J * (-np.expm1(-s / tau)))) + fluidity * s

    edges = np.concatenate([[0.0], np.logspace(-9, 0, 28) * 0.5 * t])
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        total += quad(
            lambda s: float(relaxation_modulus(t - s, G, lam, Ge)) * compliance(s), a, b, epsabs=0.0, epsrel=1e-12
        )[0]
        total += quad(
            lambda s: float(relaxation_modulus(s, G, lam, Ge)) * compliance(t - s), a, b, epsabs=0.0, epsrel=1e-12
        )[0]
    return float(total)


def kramers_kronig_storage(omega: float, loss_modulus, w_low: float = 1e-9, w_high: float = 1e9) -> float:
    """Storage modulus (minus the equilibrium modulus) from the loss modulus by the Kramers-Kronig relation.

    ``G'(w) - Ge = (2 w^2/pi) P int_0^inf G''(x)/(x (w^2 - x^2)) dx``; the principal value is taken with the
    Cauchy weight of ``scipy.integrate.quad`` and the rest of the range is integrated in ``ln x``.
    """
    from scipy.integrate import quad

    lo = max(min(w_low, 1e-9 * omega), np.finfo(float).tiny)
    hi = min(max(w_high, 1e9 * omega), np.finfo(float).max)
    log_w = math.log(omega)
    u_lo, u_mid_lo = math.log(lo), math.log(0.5 * omega)
    u_mid_hi, u_hi = math.log(2.0 * omega), math.log(hi)
    pts_lo = [0.0] if u_lo < 0.0 < u_mid_lo else None
    pts_hi = [0.0] if u_mid_hi < 0.0 < u_hi else None

    low = quad(
        lambda u: loss_modulus(math.exp(u)) / (1.0 - math.exp(2.0 * (u - log_w))),
        u_lo,
        u_mid_lo,
        points=pts_lo,
        epsabs=0.0,
        epsrel=1e-11,
        limit=400,
    )[0]
    high = quad(
        lambda u: -loss_modulus(math.exp(u)) * math.exp(2.0 * (log_w - u)) / (1.0 - math.exp(2.0 * (log_w - u))),
        u_mid_hi,
        u_hi,
        points=pts_hi,
        epsabs=0.0,
        epsrel=1e-11,
        limit=400,
    )[0]
    scale = max(abs(low + high), abs(loss_modulus(omega)), 1e-300)
    pv = quad(
        lambda s: -(loss_modulus(s * omega) / s) / (s + 1.0),
        0.5,
        2.0,
        weight="cauchy",
        wvar=1.0,
        epsabs=1e-12 * scale,
        epsrel=1e-11,
        limit=200,
    )[0]
    return float(2.0 / math.pi * (pv + low + high))


def nnls_scipy(A, b) -> np.ndarray:
    """Non-negative least squares by ``scipy.optimize.nnls``."""
    from scipy.optimize import nnls

    return nnls(np.asarray(A, float), np.asarray(b, float))[0]


def nonlinear_fit_scipy(omega, Gp, Gpp, G_init, lam_init):
    """Fit of moduli and relaxation times to dynamic moduli with ``scipy.optimize.least_squares`` (trust region).

    Same residuals (relative deviations) and variables (logarithms) as :func:`rheoconst.spectra.fit_nonlinear`.
    Returns ``(G, lam, rms)`` sorted by relaxation time.
    """
    from scipy.optimize import least_squares

    from .matfunc import dynamic_moduli

    omega = np.asarray(omega, float)
    data = np.concatenate([np.asarray(Gp, float), np.asarray(Gpp, float)])
    n = len(G_init)

    def res(p):
        g1, g2 = dynamic_moduli(omega, np.exp(p[:n]), np.exp(p[n:]))
        return np.concatenate([g1, g2]) / data - 1.0

    sol = least_squares(res, np.concatenate([np.log(G_init), np.log(lam_init)]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    order = np.argsort(sol.x[n:])
    return np.exp(sol.x[:n])[order], np.exp(sol.x[n:])[order], float(np.sqrt(np.mean(sol.fun**2)))


def factorable_shear_quad(t: float, rate: float, G, lam, damping) -> tuple[float, float]:
    """Shear stress and first normal stress difference in start-up of shear for a factorable integral model.

    ``T12 = int_0^t M(s) h(rate s) rate s ds + G(t) h(rate t) rate t`` and the same with the strain squared for
    ``N1``; adaptive quadrature in ``ln s``.  ``damping`` is a function of the shear strain.
    """
    from scipy.integrate import quad

    from .lve import memory_function, relaxation_modulus

    if t <= 0.0:
        return 0.0, 0.0
    u_hi = float(np.log(t))
    u_lo = min(u_hi, float(np.log(float(np.min(lam))))) - 40.0
    pts = [p for p in (float(np.log(float(np.min(lam)))), float(np.log(float(np.max(lam))))) if u_lo < p < u_hi]
    gt = float(relaxation_modulus(t, G, lam))
    out = []
    for power in (1, 2):

        def integrand(u, power=power):
            s = float(np.exp(u))
            mem = float(memory_function(s, G, lam))
            if mem == 0.0:
                return 0.0
            return mem * float(damping(rate * s)) * (rate * s) ** power * s

        val = quad(integrand, u_lo, u_hi, points=pts or None, epsabs=0.0, epsrel=1e-12, limit=400)[0]
        tail = gt * float(damping(rate * t)) * (rate * t) ** power if gt > 0.0 else 0.0
        out.append(float(val + tail))
    return out[0], out[1]


def factorable_uniaxial_quad(t: float, rate: float, G, lam, damping, alpha: float) -> float:
    """Tensile stress ``T11 - T22`` in start-up of uniaxial extension for the same model (adaptive quadrature)."""
    from scipy.integrate import quad

    from .lve import memory_function, relaxation_modulus

    if t <= 0.0:
        return 0.0
    u_hi = float(np.log(t))
    u_lo = min(u_hi, float(np.log(float(np.min(lam))))) - 40.0
    pts = [p for p in (float(np.log(float(np.min(lam)))), float(np.log(float(np.max(lam))))) if u_lo < p < u_hi]

    def kernel(s):
        rs = float(rate * s)
        if abs(rs) <= 150.0:
            stretch = math.exp(rs)
            i1, i2 = stretch**2 + 2.0 / stretch, stretch**-2 + 2.0 * stretch
            return float(damping(math.sqrt(max(alpha * i1 + (1.0 - alpha) * i2 - 3.0, 0.0)))) * (
                stretch**2 - 1.0 / stretch
            )
        rs_c = max(min(rs, 340.0), -340.0)
        if rs >= 0.0:
            strain = math.exp(rs_c) * math.sqrt(max(alpha + 2.0 * (1.0 - alpha) * math.exp(-rs_c), 0.0))
            d_val = float(damping(strain))
            if d_val == 0.0 or abs(rs) > 340.0 and d_val < 1e-200:
                return 0.0
            return d_val * math.exp(2.0 * rs_c)
        strain = math.exp(-rs_c) * math.sqrt(max((1.0 - alpha) + 2.0 * alpha * math.exp(rs_c), 0.0))
        d_val = float(damping(strain))
        if d_val == 0.0 or abs(rs) > 340.0 and d_val < 1e-200:
            return 0.0
        return -d_val * math.exp(-rs_c)

    def integrand(u):
        s = float(np.exp(u))
        mem = float(memory_function(s, G, lam))
        if mem == 0.0:
            return 0.0
        return mem * kernel(s) * s

    val = quad(integrand, u_lo, u_hi, points=pts or None, epsabs=0.0, epsrel=1e-12, limit=400)[0]
    gt = float(relaxation_modulus(t, G, lam))
    tail = gt * kernel(t) if gt > 0.0 else 0.0
    return float(val + tail)


def stress_ode(rate_function, velocity_gradient, t_eval, eta0: float, lam: float, rtol: float = 1e-11) -> np.ndarray:
    """Stress of one Maxwell-type mode along a homogeneous flow by an adaptive library ODE solver.

    ``velocity_gradient`` is a 3 x 3 array or a function of time.  Returns an array of shape ``(len(t_eval), 3, 3)``.
    """
    from scipy.integrate import solve_ivp

    if callable(velocity_gradient):
        grad = velocity_gradient
    else:
        L_const = np.asarray(velocity_gradient, float)

        def grad(_t):
            return L_const

    t_eval = np.asarray(t_eval, float)
    t0 = float(t_eval[0])
    g_scale = float(eta0 / lam)
    atol = 1e-13 * (g_scale if g_scale > 0.0 else 1.0)
    sol = solve_ivp(
        lambda t, y: rate_function(y.reshape(3, 3), grad(t), eta0, lam).ravel(),
        (t0, float(t_eval[-1])),
        np.zeros(9),
        t_eval=t_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    return sol.y.T.reshape(-1, 3, 3)


def finger_history(L, t: float, h: float = 1e-4):
    """Finger tensor ``B = F F^T`` with ``F = expm(L t)`` and its time derivative by central differences."""
    from scipy.linalg import expm

    L = np.asarray(L, float)

    def B(tt):
        F = expm(L * tt)
        return F @ F.T

    return B(t), (B(t + h) - B(t - h)) / (2.0 * h)


def doi_edwards_orientation(F, order: int = 60) -> np.ndarray:
    """Doi-Edwards strain measure with independent alignment, ``5 <(F u)(F u)/|F u|^2>`` over unit vectors ``u``.

    The average over the unit sphere uses Gauss-Legendre points in the polar cosine and equally spaced azimuths.
    For small strains its deviatoric part is that of the Finger tensor.
    """
    F = np.asarray(F, float)
    F = F / max(float(np.max(np.abs(F))), 1e-300)
    x, w = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + 0.5) * np.pi / order
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1.0 - ct**2)
    u = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    wt = np.repeat(w, 2 * order) / (4.0 * order)
    v = u @ F.T
    v2 = np.sum(v * v, axis=1)
    safe_v2 = np.where(v2 > 0.0, v2, 1.0)
    w_v2 = np.where(v2 > 0.0, wt / safe_v2, 0.0)
    return 5.0 * np.einsum("n,na,nb->ab", w_v2, v, v)


def kernel_startup_quad(t: float, L, G, lam, kernel) -> np.ndarray:
    """Start-up stress of a factorable integral model by adaptive quadrature in the logarithm of the elapsed time."""
    from scipy.integrate import quad_vec
    from scipy.linalg import expm

    from .kbkz import strain_measure
    from .lve import memory_function, relaxation_modulus

    L = np.asarray(L, float)
    if t <= 0.0:
        return float(relaxation_modulus(0.0, G, lam)) * strain_measure(np.eye(3), kernel)

    u_hi = float(np.log(t))
    u_lo = min(u_hi, float(np.log(float(np.min(lam))))) - 40.0
    pts = [p for p in (float(np.log(float(np.min(lam)))), float(np.log(float(np.max(lam))))) if u_lo < p < u_hi]

    l_norm = float(np.linalg.norm(L))

    def S(s):
        k_sq = max(0, int(np.ceil(np.log2(max(l_norm * s / 50.0, 1.0)))))
        s_scaled = float(np.ldexp(s, -k_sq))
        F = expm(L * s_scaled)
        Finv = expm(-L * s_scaled)
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(k_sq):
                F = F @ F
                Finv = Finv @ Finv
            B = F @ F.T
            Binv = Finv.T @ Finv
        return strain_measure(B, kernel, Binv=Binv)

    def integrand(u):
        s = float(np.exp(u))
        mem = float(memory_function(s, G, lam))
        if mem == 0.0:
            return np.zeros((3, 3))
        return mem * S(s) * s

    val = quad_vec(integrand, u_lo, u_hi, points=pts or None, epsabs=0.0, epsrel=1e-11, limit=2000)[0]
    gt = float(relaxation_modulus(t, G, lam))
    tail = gt * S(t) if gt > 0.0 else np.zeros((3, 3))
    return val + tail


def steady_root_scipy(rate_function, L, eta0: float, lam: float, guess=None) -> np.ndarray:
    """Steady stress of one Maxwell-type mode from a library root finder applied to all nine components."""
    from scipy.optimize import root

    L = np.asarray(L, float)
    G = eta0 / lam
    x0 = (eta0 * (L + L.T) if guess is None else np.asarray(guess, float)).ravel() / G
    sol = root(
        lambda y: rate_function(G * y.reshape(3, 3), L, eta0, lam).ravel() * lam / G,
        x0,
        method="hybr",
        tol=1e-13,
    )
    if not sol.success:
        return np.full((3, 3), np.nan)
    return G * sol.x.reshape(3, 3)
