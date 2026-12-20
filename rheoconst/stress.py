"""The stress tensor: traction, symmetry, pressure, principal stresses and invariants (Chapter 1).

Conventions
-----------
``T[i, j]`` is the component in direction ``j`` of the force per unit area on the plane whose normal is
``e_i``.  The traction on a plane with unit normal ``n`` is ``t_n = n . T``, that is ``t_j = n_i T[i, j]``.
Tension is positive, so the stress tensor of a fluid at rest is ``-p I``.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float

__all__ = [
    "traction",
    "normal_shear",
    "rod_plane_stress",
    "symmetric_part",
    "antisymmetric_part",
    "axial_vector",
    "split_pressure",
    "normal_stress_differences",
    "invariants",
    "characteristic_roots",
    "principal_stresses",
    "jacobi_eigh",
    "rotate",
    "mohr_extremes",
    "plane_rotation",
    "principal_axes_shear",
    "stress_from_tractions",
]


def _as_tensor(T) -> np.ndarray:
    return as_real_array(T, "T", shape=(3, 3))


def _as_normals(n) -> np.ndarray:
    raw = as_real_array(n, "n")
    if raw.ndim not in (1, 2) or raw.shape[-1] != 3 or raw.size == 0:
        raise ValueError("normals must have three components")
    arr = np.atleast_2d(raw)
    scale = np.max(np.abs(arr), axis=-1, keepdims=True)
    if np.any(scale == 0.0):
        raise ValueError("a normal vector must not be zero")
    scaled = arr / scale
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return (scaled / length) + 0.0


def traction(T, n) -> np.ndarray:
    """Stress vector ``t_n = n . T`` on the plane with normal ``n`` (normals are normalised).

    ``n`` may be a single vector or an array of shape ``(m, 3)``; the result has the same shape.
    """
    T = _as_tensor(T)
    one = np.ndim(n) == 1
    t = (_as_normals(n) @ T) + 0.0
    return t[0] if one else t


def normal_shear(T, n) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Normal stress ``T_nn = n . T . n`` and magnitude of the shear stress on the plane with normal ``n``.

    The shear stress is the part of the traction tangent to the plane, computed from the deviatoric stress
    so hydrostatic pressure cannot cancel tangential traction.
    """
    T = _as_tensor(T)
    one = np.ndim(n) == 1
    nn = _as_normals(n)
    mean_s = float(np.trace(T)) / 3.0
    dev = T - mean_s * np.eye(3)
    t_dev = nn @ dev
    tnn_dev = np.einsum("ij,ij->i", t_dev, nn)
    tnn = (mean_s + tnn_dev) + 0.0
    shear = np.linalg.norm(t_dev - tnn_dev[:, None] * nn, axis=-1) + 0.0
    if one:
        return (float(tnn[0]) + 0.0, float(shear[0]) + 0.0)
    return tnn, shear


def rod_plane_stress(sigma, theta):
    """Normal and shear stress on a plane through a rod in uniaxial tension ``sigma = f/a``.

    ``theta`` is the angle between the plane normal and the axis of the rod.  Returns
    ``(sigma cos^2 theta, sigma sin theta cos theta)``; the shear stress is the magnitude.
    """
    sigma_arr = as_real_array(sigma, "sigma")
    theta_arr = as_real_array(theta, "theta")
    c, s = np.cos(theta_arr), np.sin(theta_arr)
    return (sigma_arr * c**2) + 0.0, np.abs(sigma_arr * s * c) + 0.0


def symmetric_part(T) -> np.ndarray:
    """Symmetric part ``(T + T^T)/2``."""
    T = _as_tensor(T)
    return 0.5 * (T + T.T) + 0.0


def antisymmetric_part(T) -> np.ndarray:
    """Antisymmetric part ``(T - T^T)/2``."""
    T = _as_tensor(T)
    return 0.5 * (T - T.T) + 0.0


def axial_vector(T) -> np.ndarray:
    """Vector ``w_i = eps_ijk T_jk`` whose components are the net torque per unit volume of a stress tensor.

    It vanishes exactly when ``T`` is symmetric, which is what the balance of angular momentum requires
    in the absence of body couples.
    """
    T = _as_tensor(T)
    return np.array([T[1, 2] - T[2, 1], T[2, 0] - T[0, 2], T[0, 1] - T[1, 0]], dtype=float) + 0.0


def split_pressure(T, p) -> np.ndarray:
    """Extra stress ``tau = T + p I`` for the total stress ``T = -p I + tau``."""
    p_val = as_real_float(p, "p")
    return (_as_tensor(T) + p_val * np.eye(3)) + 0.0


def normal_stress_differences(T) -> tuple[float, float]:
    """First and second normal stress differences ``N1 = T11 - T22`` and ``N2 = T22 - T33``.

    Direction 1 is the flow direction, 2 the direction of the velocity gradient and 3 the neutral direction.
    The isotropic pressure cancels in both, so they are the same for ``T`` and for the extra stress.
    """
    T = _as_tensor(T)
    return float(T[0, 0] - T[1, 1]) + 0.0, float(T[1, 1] - T[2, 2]) + 0.0


def invariants(T) -> tuple[float, float, float]:
    """Invariants ``I = tr T``, ``II = sum of principal 2x2 minors`` and ``III = det T``."""
    T = _as_tensor(T)
    with np.errstate(over="ignore"):
        i1 = float(np.trace(T)) + 0.0
        m01 = T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]
        m12 = T[1, 1] * T[2, 2] - T[1, 2] * T[2, 1]
        m02 = T[0, 0] * T[2, 2] - T[0, 2] * T[2, 0]
        i2 = float(m01 + m12 + m02) + 0.0
        i3 = float(np.linalg.det(T)) + 0.0
    return i1, i2, i3


def characteristic_roots(i1: float, i2: float, i3: float) -> np.ndarray:
    """Real roots of ``s^3 - I s^2 + II s - III = 0`` in ascending order (trigonometric solution).

    The roots of the characteristic equation of a symmetric tensor are real.  Rounding can push the argument
    of the arccosine slightly outside ``[-1, 1]`` when two roots coincide; it is clipped there.
    """
    i1 = as_real_float(i1, "i1")
    i2 = as_real_float(i2, "i2")
    i3 = as_real_float(i3, "i3")
    a = i1 / 3.0
    p = i1**2 / 9.0 - i2 / 3.0  # = (1/6) sum (s_i - s_j)^2 / 3 >= 0
    if p <= 0.0:
        return np.full(3, a) + 0.0
    r = 2.0 * np.sqrt(p)
    q = i1**3 / 27.0 - i1 * i2 / 6.0 + i3 / 2.0
    arg = np.clip(q / np.sqrt(p) ** 3, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    roots = a + r * np.cos(phi + 2.0 * np.pi * np.arange(3) / 3.0)
    return np.sort(roots) + 0.0


def principal_stresses(T) -> np.ndarray:
    """Principal stresses of a symmetric tensor in ascending order, from its deviatoric invariants."""
    S = symmetric_part(T)
    s0 = float(np.max(np.abs(S)))
    if s0 == 0.0:
        return np.zeros(3)
    if s0 > 1e300:
        _, e0 = math.frexp(s0)
        S_work = np.ldexp(S, -e0)
    else:
        e0 = 0
        S_work = S
    a = float(np.trace(S_work)) / 3.0
    dev = S_work - a * np.eye(3)
    s = float(np.max(np.abs(dev)))
    if s == 0.0:
        out = np.full(3, a)
        return (np.ldexp(out, e0) if e0 else out) + 0.0
    d = dev / s
    i2_dev = -0.5 * float(np.trace(d @ d))
    i3_dev = float(np.linalg.det(d))
    out = a + s * characteristic_roots(0.0, i2_dev, i3_dev)
    return (np.ldexp(out, e0) if e0 else out) + 0.0


def jacobi_eigh(T, tol: float = 1e-14, max_sweeps: int = 50):
    """Eigenvalues and eigenvectors of a symmetric 3 x 3 tensor by cyclic Jacobi rotations.

    Returns ``(values, vectors, history)``: values ascending, ``vectors[:, k]`` the unit principal direction of
    ``values[k]``, and ``history`` the Frobenius norm of the off-diagonal part before each sweep and after the
    last (so ``history[0]`` is the starting value).
    """
    tol = as_real_float(tol, "tol", non_negative=True)
    max_sweeps = as_int_param(max_sweeps, "max_sweeps", min_value=1)
    A = symmetric_part(T).copy()
    s_max = float(np.max(np.abs(A)))
    if s_max == 0.0:
        return np.zeros(3), np.eye(3), np.array([0.0])
    A = A / s_max
    V = np.eye(3)
    dev_scale = max(
        float(np.linalg.norm(A - np.trace(A) / 3.0 * np.eye(3))),
        1e-15 * float(np.linalg.norm(A)),
        1e-300,
    )
    history = []
    for _ in range(max_sweeps):
        off = float(np.sqrt(2.0 * (A[0, 1] ** 2 + A[0, 2] ** 2 + A[1, 2] ** 2)))
        history.append(s_max * off)
        if off == 0.0 or off <= tol * dev_scale:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if A[p, q] == 0.0:
                continue
            theta = (A[q, q] - A[p, p]) / (2.0 * A[p, q])
            t = np.sign(theta) / (abs(theta) + np.hypot(theta, 1.0)) if theta != 0.0 else 1.0
            c = 1.0 / np.hypot(t, 1.0)
            s = t * c
            J = np.eye(3)
            J[p, p] = J[q, q] = c
            J[p, q], J[q, p] = s, -s
            A = J.T @ A @ J
            V = V @ J
    else:
        off = float(np.sqrt(2.0 * (A[0, 1] ** 2 + A[0, 2] ** 2 + A[1, 2] ** 2)))
        history.append(s_max * off)
    order = np.argsort(np.diag(A))
    vals = (s_max * np.diag(A)[order]) + 0.0
    vecs = V[:, order]
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 0] = -vecs[:, 0]
    return vals, vecs + 0.0, np.array(history, dtype=float) + 0.0


def rotate(T, Q) -> np.ndarray:
    """Components of ``T`` in a rotated coordinate system: ``Q T Q^T`` with ``Q`` orthogonal (rows are new axes)."""
    T = _as_tensor(T)
    Q_arr = as_real_array(Q, "Q", shape=(3, 3))
    if not np.allclose(Q_arr @ Q_arr.T, np.eye(3), atol=1e-12):
        raise ValueError("Q must be an orthogonal (3, 3) matrix")
    return (Q_arr @ T @ Q_arr.T) + 0.0


def mohr_extremes(sigma) -> dict:
    """Largest normal stress, smallest normal stress and largest shear stress over all planes.

    ``sigma`` are the three principal stresses.  The largest shear stress is half the difference between the
    largest and smallest of them.
    """
    arr = as_real_array(sigma, "sigma", shape=(3,))
    s = np.sort(arr)
    return {
        "max_normal": float(s[2]) + 0.0,
        "min_normal": float(s[0]) + 0.0,
        "max_shear": float(0.5 * (s[2] - s[0])) + 0.0,
    }


def plane_rotation(T, axis: int, angle) -> np.ndarray:
    """Tensor ``T`` seen from axes rotated by ``angle`` about coordinate axis ``axis`` (0, 1 or 2)."""
    axis = as_int_param(axis, "axis")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    ang = as_real_float(angle, "angle")
    c, s = np.cos(ang), np.sin(ang)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    Q = np.eye(3)
    Q[i, i] = Q[j, j] = c
    Q[i, j], Q[j, i] = s, -s
    return rotate(T, Q)


def principal_axes_shear(tau12: float, n1: float) -> tuple[float, float]:
    """Principal-axis angle and principal-stress difference in the plane of a simple shear.

    For the stress ``T11 - T22 = N1`` and ``T12 = tau12`` the principal directions in the 1-2 plane make the
    angle ``chi`` with the flow direction, ``tan 2 chi = 2 tau12 / N1``, and the difference of the two principal
    stresses is ``sqrt(N1^2 + 4 tau12^2)``.  ``chi`` is returned in radians in ``(0, pi/2]`` for positive
    ``tau12``; the second value is the (positive) principal-stress difference.
    """
    tau12_val = as_real_float(tau12, "tau12")
    n1_val = as_real_float(n1, "n1")
    tau12_val = 0.0 if tau12_val == 0.0 else tau12_val
    n1_val = 0.0 if n1_val == 0.0 else n1_val
    chi = 0.5 * np.arctan2(2.0 * tau12_val, n1_val)
    return float(chi) + 0.0, float(np.hypot(n1_val, 2.0 * tau12_val)) + 0.0


def stress_from_tractions(t1, t2, t3) -> np.ndarray:
    """Stress tensor from tractions on the three coordinate planes: row ``i`` is the traction on plane ``i``."""
    r1 = as_real_array(t1, "t1", shape=(3,))
    r2 = as_real_array(t2, "t2", shape=(3,))
    r3 = as_real_array(t3, "t3", shape=(3,))
    return np.array([r1, r2, r3], dtype=float) + 0.0
