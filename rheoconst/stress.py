"""The stress tensor: traction, symmetry, pressure, principal stresses and invariants (Chapter 1).

Conventions
-----------
``T[i, j]`` is the component in direction ``j`` of the force per unit area on the plane whose normal is
``e_i``.  The traction on a plane with unit normal ``n`` is ``t_n = n . T``, that is ``t_j = n_i T[i, j]``.
Tension is positive, so the stress tensor of a fluid at rest is ``-p I``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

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
    T = np.asarray(T, dtype=float)
    if T.shape != (3, 3):
        raise ValueError("a stress tensor must have shape (3, 3)")
    return T


def _as_normals(n) -> np.ndarray:
    n = np.atleast_2d(np.asarray(n, dtype=float))
    if n.shape[-1] != 3:
        raise ValueError("normals must have three components")
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if np.any(length == 0.0):
        raise ValueError("a normal vector must not be zero")
    return n / length


def traction(T, n) -> np.ndarray:
    """Stress vector ``t_n = n . T`` on the plane with normal ``n`` (normals are normalised).

    ``n`` may be a single vector or an array of shape ``(m, 3)``; the result has the same shape.
    """
    T = _as_tensor(T)
    one = np.ndim(n) == 1
    t = _as_normals(n) @ T
    return t[0] if one else t


def normal_shear(T, n) -> tuple[np.ndarray, np.ndarray]:
    """Normal stress ``T_nn = n . T . n`` and magnitude of the shear stress on the plane with normal ``n``.

    The shear stress is the part of the traction tangent to the plane, ``sqrt(|t|^2 - T_nn^2)``.
    """
    T = _as_tensor(T)
    one = np.ndim(n) == 1
    nn = _as_normals(n)
    t = nn @ T
    tnn = np.einsum("ij,ij->i", t, nn)
    shear2 = np.einsum("ij,ij->i", t, t) - tnn**2
    shear = np.sqrt(np.maximum(shear2, 0.0))
    return (tnn[0], shear[0]) if one else (tnn, shear)


def rod_plane_stress(sigma, theta):
    """Normal and shear stress on a plane through a rod in uniaxial tension ``sigma = f/a``.

    ``theta`` is the angle between the plane normal and the axis of the rod.  Returns
    ``(sigma cos^2 theta, sigma sin theta cos theta)``; the shear stress is the magnitude.
    """
    sigma_arr = np.asarray(sigma, dtype=float)
    theta_arr = np.asarray(theta, dtype=float)
    c, s = np.cos(theta_arr), np.sin(theta_arr)
    return sigma_arr * c**2, np.abs(sigma_arr * s * c)


def symmetric_part(T) -> np.ndarray:
    """Symmetric part ``(T + T^T)/2``."""
    T = _as_tensor(T)
    return 0.5 * (T + T.T)


def antisymmetric_part(T) -> np.ndarray:
    """Antisymmetric part ``(T - T^T)/2``."""
    T = _as_tensor(T)
    return 0.5 * (T - T.T)


def axial_vector(T) -> np.ndarray:
    """Vector ``w_i = eps_ijk T_jk`` whose components are the net torque per unit volume of a stress tensor.

    It vanishes exactly when ``T`` is symmetric, which is what the balance of angular momentum requires
    in the absence of body couples.
    """
    T = _as_tensor(T)
    return np.array([T[1, 2] - T[2, 1], T[2, 0] - T[0, 2], T[0, 1] - T[1, 0]])


def split_pressure(T, p) -> np.ndarray:
    """Extra stress ``tau = T + p I`` for the total stress ``T = -p I + tau``."""
    return _as_tensor(T) + p * np.eye(3)


def normal_stress_differences(T) -> tuple[float, float]:
    """First and second normal stress differences ``N1 = T11 - T22`` and ``N2 = T22 - T33``.

    Direction 1 is the flow direction, 2 the direction of the velocity gradient and 3 the neutral direction.
    The isotropic pressure cancels in both, so they are the same for ``T`` and for the extra stress.
    """
    T = _as_tensor(T)
    return float(T[0, 0] - T[1, 1]), float(T[1, 1] - T[2, 2])


def invariants(T) -> tuple[float, float, float]:
    """Invariants ``I = tr T``, ``II = (I^2 - tr T^2)/2`` and ``III = det T``."""
    T = _as_tensor(T)
    i1 = float(np.trace(T))
    i2 = 0.5 * (i1**2 - float(np.trace(T @ T)))
    i3 = float(np.linalg.det(T))
    return i1, i2, i3


def characteristic_roots(i1: float, i2: float, i3: float) -> np.ndarray:
    """Real roots of ``s^3 - I s^2 + II s - III = 0`` in ascending order (trigonometric solution).

    The roots of the characteristic equation of a symmetric tensor are real.  Rounding can push the argument
    of the arccosine slightly outside ``[-1, 1]`` when two roots coincide; it is clipped there.
    """
    a = i1 / 3.0
    p = i1**2 / 9.0 - i2 / 3.0  # = (1/6) sum (s_i - s_j)^2 / 3 >= 0
    if p <= 0.0:
        return np.full(3, a)
    r = 2.0 * np.sqrt(p)
    q = (i1**3 / 27.0 - i1 * i2 / 6.0 + i3 / 2.0)
    arg = np.clip(q / np.sqrt(p) ** 3, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    roots = a + r * np.cos(phi + 2.0 * np.pi * np.arange(3) / 3.0)
    return np.sort(roots)


def principal_stresses(T) -> np.ndarray:
    """Principal stresses of a symmetric tensor in ascending order, from its deviatoric invariants."""
    S = symmetric_part(T)
    a = float(np.trace(S)) / 3.0
    dev = S - a * np.eye(3)
    i2_dev = -0.5 * float(np.trace(dev @ dev))
    i3_dev = float(np.linalg.det(dev))
    return a + characteristic_roots(0.0, i2_dev, i3_dev)


def jacobi_eigh(T, tol: float = 1e-14, max_sweeps: int = 50):
    """Eigenvalues and eigenvectors of a symmetric 3 x 3 tensor by cyclic Jacobi rotations.

    Returns ``(values, vectors, history)``: values ascending, ``vectors[:, k]`` the unit principal direction of
    ``values[k]``, and ``history`` the Frobenius norm of the off-diagonal part before each sweep and after the
    last (so ``history[0]`` is the starting value).
    """
    A = symmetric_part(T).copy()
    V = np.eye(3)
    dev_scale = max(
        float(np.linalg.norm(A - np.trace(A) / 3.0 * np.eye(3))),
        1e-15 * float(np.linalg.norm(A)),
        1e-300,
    )
    history = []
    for _ in range(max_sweeps):
        off = float(np.sqrt(2.0 * (A[0, 1] ** 2 + A[0, 2] ** 2 + A[1, 2] ** 2)))
        history.append(off)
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
        history.append(float(np.sqrt(2.0 * (A[0, 1] ** 2 + A[0, 2] ** 2 + A[1, 2] ** 2))))
    order = np.argsort(np.diag(A))
    return np.diag(A)[order], V[:, order], np.array(history)


def rotate(T, Q) -> np.ndarray:
    """Components of ``T`` in a rotated coordinate system: ``Q T Q^T`` with ``Q`` orthogonal (rows are new axes)."""
    T = _as_tensor(T)
    Q = np.asarray(Q, dtype=float)
    if Q.shape != (3, 3) or not np.allclose(Q @ Q.T, np.eye(3), atol=1e-12):
        raise ValueError("Q must be an orthogonal (3, 3) matrix")
    return Q @ T @ Q.T


def mohr_extremes(sigma) -> dict:
    """Largest normal stress, smallest normal stress and largest shear stress over all planes.

    ``sigma`` are the three principal stresses.  The largest shear stress is half the difference between the
    largest and smallest of them.
    """
    arr = np.asarray(sigma, dtype=float)
    if arr.shape != (3,):
        raise ValueError("sigma must have shape (3,)")
    s = np.sort(arr)
    return {"max_normal": s[2], "min_normal": s[0], "max_shear": 0.5 * (s[2] - s[0])}


def plane_rotation(T, axis: int, angle) -> np.ndarray:
    """Tensor ``T`` seen from axes rotated by ``angle`` about coordinate axis ``axis`` (0, 1 or 2)."""
    if isinstance(axis, (bool, np.bool_)) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    c, s = np.cos(angle), np.sin(angle)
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
    chi = 0.5 * np.arctan2(2.0 * tau12, n1)
    return float(chi), float(np.hypot(n1, 2.0 * tau12))


def stress_from_tractions(t1, t2, t3) -> np.ndarray:
    """Stress tensor from the tractions measured on the three coordinate planes: row ``i`` is the traction on plane ``i``."""
    T = np.array([t1, t2, t3], dtype=float)
    if T.shape != (3, 3):
        raise ValueError("each traction vector must have 3 components")
    return T
