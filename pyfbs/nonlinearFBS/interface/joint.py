"""Common contract of all joints and the view of one evaluation point a joint receives."""
from abc import ABC, abstractmethod

import numpy as np
from numpy import eye, kron, diag, zeros_like, block

from ..solver.fourier import Fourier, JacobianFourierReal, time_series, velocity_time_series


class JointPoint:
    """What a joint sees of one evaluation point of the FBSProblem.

    :param Q: relative displacement coefficients of the joint's pairs, (Nh, n_j, 1)
    :param omega: angular frequency [rad/s]
    :param coupling: :class:`CompliantCoupling` of the compliant pairs; given only to
        joints that read the coupled admittance (DLFT)
    """

    def __init__(self, Q, omega, coupling=None):
        self.Q = Q
        self.omega = omega
        self.coupling = coupling
        self._q = None
        self._qdot = None

    def q(self):
        """Relative displacement over one period, (N_t, n_j, 1)."""
        if self._q is None:
            self._q = time_series(self.Q)
        return self._q

    def qdot(self):
        """Physical relative velocity over one period, (N_t, n_j, 1)."""
        if self._qdot is None:
            self._qdot = velocity_time_series(self.Q, self.omega)
        return self._qdot


class CompliantCoupling:
    """The coupled admittance quantities of the compliant pairs J at one point, as a DLFT
    joint needs them. For the compliant pairs the rigid interface forces act as additional
    external forces on the substructures, so

        Y_int = L^J B Y B_f^T L^J,T,        F_ext = F^ext - B_f^T L^rig,T Lambda^rig,
        F_adm = L^J B Y F_ext,              B_dY  = L^J B dY/domega.

    The values are computed by the FBSProblem on first use and cached here.
    """

    def __init__(self, Y_int, F_adm, B_dY, F_ext, B_f):
        self._Y_int, self._F_adm, self._B_dY, self._F_ext = Y_int, F_adm, B_dY, F_ext
        self.B_f = B_f          # L^J B_f, (n_J, n_in)

    def Y_int(self):
        """(Nh, n_J, n_J)"""
        return self._Y_int()

    def F_adm(self):
        """(Nh, n_J, 1)"""
        return self._F_adm()

    def B_dY(self):
        """(Nh, n_J, n_in)"""
        return self._B_dY()

    def F_ext(self):
        """(Nh, n_in, 1)"""
        return self._F_ext()


class Joint(ABC):
    """A joint: a law plus the scheme that turns it into the harmonic interface force
    Lambda_j(Q_j, omega) of its pairs, with the derivatives Newton needs.

    :param pairs: interface pairs the joint acts on, row indices of B, or "all" for every
        compliant pair

    Subclasses set ``needs_coupling = True`` if the force reads the coupled admittance
    (then :class:`JointPoint` carries a :class:`CompliantCoupling`), and
    ``allows_amplitude_unknowns = False`` if the force must not depend on amplitude-dependent
    substructures.
    """

    needs_coupling = False
    allows_amplitude_unknowns = True

    def __init__(self, pairs="all"):
        self.pairs = pairs
        self._memo_point = None
        self._memo_values = {}

    def setup(self, n_pairs: int) -> None:
        """Check the joint against its pair count and the current discretisation; called by
        the FBSProblem once the Solver has set harmonics and N_t."""

    def memo(self, point: JointPoint) -> dict:
        """Values this joint has already computed at point (one point is remembered)."""
        if point is not self._memo_point:
            self._memo_point, self._memo_values = point, {}
        return self._memo_values

    @abstractmethod
    def force(self, point: JointPoint) -> np.ndarray:
        """Interface force Lambda_j, (Nh, n_j, 1), complex."""

    @abstractmethod
    def dforce_dQ_RI(self, point: JointPoint) -> np.ndarray:
        """dLambda_j/dQ_j in real form, (2 Nh n_j, 2 Nh n_j)."""

    @abstractmethod
    def dforce_domega_RI(self, point: JointPoint) -> np.ndarray:
        """dLambda_j/domega in real form, (2 Nh n_j, 1)."""

    def dforce_dFadm_RI(self, point: JointPoint):
        """dLambda_j/dF_adm in real form, (2 Nh n_j, 2 Nh n_j); None if Lambda_j does not
        depend on F_adm."""
        return None


def velocity_scaled_tangent(G: JacobianFourierReal, Gdot: JacobianFourierReal,
                            omega: float, n_cols: int) -> JacobianFourierReal:
    """G_{n-m} + i omega m Gdot_{n-m}: tangent of a force law that depends on displacement
    and velocity. dqdot_k/dQ_m = i omega m dq_k/dQ_m, so the velocity part enters as the
    harmonic column scale omega m, and the factor i shuffles the RI blocks
    (Re <- -Im, Im <- Re). n_cols is the column dimension of the two kernels.
    """
    col_scale = omega * kron(diag(Fourier.harmonics), eye(n_cols))
    return JacobianFourierReal(
        RR=G.RR + Gdot.RI @ col_scale,
        RI=G.RI - Gdot.RR @ col_scale,
        IR=G.IR + Gdot.II @ col_scale,
        II=G.II - Gdot.IR @ col_scale,
    )


def localisation_to_RI(L: np.ndarray) -> np.ndarray:
    """RI embedding of a real, harmonic-independent localisation matrix: it acts identically
    on the real and the imaginary part of every harmonic."""
    LL = kron(eye(Fourier.number_of_harmonics), L)
    O = zeros_like(LL)
    return block([[LL, O], [O, LL]])
