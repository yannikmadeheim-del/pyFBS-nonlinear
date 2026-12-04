"""Complex stiffness joint: first-harmonic, amplitude-dependent joint law in the frequency
domain."""
import warnings

import numpy as np

from ..solver.fourier import Fourier
from .joint import Joint, JointPoint
from .laws import ComplexStiffnessLaw


def _per_dof(values, amplitude):
    """values as a complex array with one entry per DoF."""
    return np.broadcast_to(np.asarray(values, dtype=complex), np.shape(amplitude))


class ComplexStiffnessJoint(Joint):
    """
    First-harmonic joint force from an amplitude-dependent complex stiffness,
    Lambda_j = k*_j(omega, a_j) Q_j with a_j = 2/N_t |Q_j|.

    Assumptions: only the first harmonic is retained (harmonics = [1]); K* is diagonal and
    each k*_j depends only on the amplitude of its own DoF.

    :param law: :class:`~.laws.ComplexStiffnessLaw` on the n_j pairs of the joint
    :param pairs: row indices of B, or "all" for every compliant pair
    """

    def __init__(self, law: ComplexStiffnessLaw, pairs="all"):
        if not isinstance(law, ComplexStiffnessLaw):
            raise TypeError(f"ComplexStiffnessJoint needs a ComplexStiffnessLaw, got {type(law).__name__}")
        super().__init__(pairs)
        self.law = law

    def setup(self, n_pairs):
        if list(Fourier.harmonics) != [1]:
            raise ValueError(f"ComplexStiffnessJoint requires harmonics = [1], got {list(Fourier.harmonics)}")
        self.n_pairs = n_pairs

    @staticmethod
    def _amplitude(point: JointPoint):
        """Physical first-harmonic amplitudes a_j = 2/N_t |Q_j|, shape (n_j,)."""
        return 2 / Fourier.number_of_time_samples * np.abs(point.Q.reshape(-1))

    @staticmethod
    def _phasor_squared(point: JointPoint):
        """(Q_j/|Q_j|)^2, 0 where Q_j = 0, shape (n_j,)."""
        Q = point.Q.reshape(-1)
        magnitude = np.abs(Q)
        phasor_squared = np.zeros_like(Q)
        nonzero = magnitude > 0
        phasor_squared[nonzero] = (Q[nonzero] / magnitude[nonzero]) ** 2
        return phasor_squared

    def force(self, point):
        Q = point.Q.reshape(-1)
        amplitude = self._amplitude(point)
        K_star = _per_dof(self.law.stiffness(point.omega, amplitude), amplitude)
        if np.any(K_star.imag < 0):
            warnings.warn("ComplexStiffnessJoint: negative loss stiffness Im(k*) < 0 - "
                          "the joint law is not passive and feeds energy into the system")
        return (K_star * Q).reshape(1, -1, 1)

    def dforce_dQ_RI(self, point):
        """[[Re(D+E), -Im(D-E)], [Im(D+E), Re(D-E)]] with D = diag(k* + a/2 dk*/da) and
        E = diag(a/2 dk*/da (Q/|Q|)^2)."""
        amplitude = self._amplitude(point)
        phasor_squared = self._phasor_squared(point)
        dK_da = _per_dof(self.law.derivative_amplitude(point.omega, amplitude), amplitude)
        K_star = _per_dof(self.law.stiffness(point.omega, amplitude), amplitude)
        D = np.diag(K_star + amplitude / 2 * dK_da)
        E = np.diag(amplitude / 2 * dK_da * phasor_squared)
        D_plus_E, D_minus_E = D + E, D - E
        return np.block([[D_plus_E.real, -D_minus_E.imag], [D_plus_E.imag, D_minus_E.real]])

    def dforce_domega_RI(self, point):
        Q = point.Q.reshape(-1)
        amplitude = self._amplitude(point)
        values = _per_dof(self.law.derivative_omega(point.omega, amplitude), amplitude) * Q
        return np.concatenate((values.real, values.imag)).reshape(-1, 1)
