"""Predictors: the direction t of the next continuation step from the last converged point."""
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm
from scipy.linalg import null_space

from .jacobian.jfnk.krylov_solver import ScipyGMRES


@dataclass
class Linearization:
    """What the predictor knows about R at the last converged point x.

    :param x: converged point, (n + 1, 1)
    :param residual: R(x), (n, 1)
    :param matrix: [dR/dX | dR/domega], (n, n + 1); the corrector's last Jacobian, so it may
        come from an earlier Newton iterate. None for a Jacobian-free solver
    :param function: R as a function of x (Jacobian-free: for the J v products)
    :param jvp: Jacobian-vector product of a Jacobian-free solver, else None
    """
    x: np.ndarray
    residual: np.ndarray
    matrix: np.ndarray = None
    function: object = None
    jvp: object = None


def _scaled_inputs(jacobian, reference_direction, dscale):
    """Physical J, r -> J*diag(sigma), r/sigma."""
    size = jacobian.shape[1]
    scale = np.ones((size, 1)) if dscale is None else np.asarray(dscale, float).reshape(-1, 1)
    if scale.shape != (size, 1) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("dscale must contain one finite positive scale per unknown")
    reference = np.asarray(reference_direction, float).reshape(size, 1) / scale
    return np.asarray(jacobian) * scale.T, reference, scale


def _physical_tangent(tangent, reference, scale):
    """Normalise and orient in scaled coordinates, then return physical t."""
    length = norm(tangent)
    if not np.isfinite(length) or length == 0:
        return None
    tangent = tangent / length
    alignment = float(np.vdot(reference, tangent).real)
    if not np.isfinite(alignment) or alignment == 0:
        return None
    return scale * tangent * (1.0 if alignment > 0 else -1.0)


class TangentPredictor:
    """
    Tangent of the branch from the bordered system

        [dR/dx D; (r / D)^T] t_scaled = [0; 1],   t = D t_scaled,

    with r the reference direction (the last secant, or omega = +-1 at the start) and
    D = diag(scale). Normalisation and orientation use the scaled coordinates, so
    ||t / D|| = 1.

    With a dense Jacobian the system is solved directly; a singular system falls back to
    the projection of r onto the null space of dR/dx D. With a Jacobian-free solver it is
    solved by a Krylov method with J v products at the converged point.

    :param krylov_solver: Krylov solver of the Jacobian-free case; ScipyGMRES() by default
    """

    def __init__(self, krylov_solver=None):
        self.krylov_solver = krylov_solver

    def direction(self, linearization: Linearization, reference_direction, scale):
        """Tangent t, (n + 1, 1), or None if it cannot be determined."""
        if linearization.matrix is not None:
            return self._dense(linearization.matrix, reference_direction, scale)
        return self._krylov(linearization, reference_direction, scale)

    @staticmethod
    def _dense(jacobian, reference_direction, scale):
        matrix, reference, scale = _scaled_inputs(jacobian, reference_direction, scale)
        rhs = np.zeros((matrix.shape[1], 1))
        rhs[-1] = 1.0
        try:
            tangent = np.linalg.solve(np.vstack((matrix, reference.T)), rhs)
        except np.linalg.LinAlgError:
            basis = null_space(matrix)
            if basis.shape[1] == 0:
                return None
            tangent = basis @ (basis.T @ reference)
        return _physical_tangent(tangent, reference, scale)

    def _krylov(self, linearization: Linearization, reference_direction, scale):
        krylov_solver = ScipyGMRES() if self.krylov_solver is None else self.krylov_solver
        scale = np.asarray(scale, float).reshape(-1, 1)
        reference_scaled = reference_direction / scale
        n = len(reference_scaled) - 1
        jvp = linearization.jvp
        # J v at the converged point, with the finite-difference step chosen in this scaling
        jvp.store_parameters(linearization.function, linearization.x, linearization.residual, scale)

        def apply_A(w):
            return np.vstack((jvp.evaluate_JVP(scale * w)[:n],
                              reference_scaled.T @ w))

        b = np.zeros((n + 1, 1))
        b[-1] = 1.0
        w, converged, iterations = krylov_solver.solve(apply_A, b)
        return _physical_tangent(w, reference_scaled, scale)


class SecantPredictor:
    """
    The step continues along the reference direction: the secant through the last two
    points (omega = +-1 at the start). Needs no Jacobian, so it suits every Jacobian
    choice.
    """

    def direction(self, linearization: Linearization, reference_direction, scale):
        """Unit secant in the scaled coordinates, (n + 1, 1)."""
        scale = np.asarray(scale, float).reshape(-1, 1)
        reference_direction_scaled = reference_direction / scale
        return _physical_tangent(reference_direction_scaled, reference_direction_scaled, scale)
