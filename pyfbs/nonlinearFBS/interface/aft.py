"""Alternating Frequency-Time (AFT) joint: a time-domain law evaluated on one period."""
import numpy as np

from ..solver.fourier import Fourier, FourierReal, JacobianFourierReal
from .joint import Joint, JointPoint, velocity_scaled_tangent
from .laws import TimeDomainLaw


class AFTJoint(Joint):
    r"""
    Time-domain law f(q, qdot) on a set of interface pairs, by AFT:

        q(t), qdot(t) = iDFT[Q], iDFT[i omega k Q]   ->   f(t)   ->   Lambda = DFT[f]

    The Jacobian is the Fourier form G + i omega m Gdot of the time-domain tangents
    df/dq and df/dqdot.

    :param law: :class:`~.laws.TimeDomainLaw` on the n_j pairs of the joint
    :param pairs: row indices of B, or "all" for every compliant pair
    """

    def __init__(self, law: TimeDomainLaw, pairs="all"):
        if not isinstance(law, TimeDomainLaw):
            raise TypeError(f"AFTJoint needs a TimeDomainLaw, got {type(law).__name__}")
        super().__init__(pairs)
        self.law = law

    def setup(self, n_pairs):
        self.n_pairs = n_pairs

    def _force_coefficients(self, point: JointPoint):
        memo = self.memo(point)
        if "force" not in memo:
            f = self.law.force(point.q(), point.qdot(), Fourier.adimensional_time_samples)
            memo["force"] = FourierReal.new_from_time_series(f).coefficients
        return memo["force"]

    def _Gdot(self, point: JointPoint) -> JacobianFourierReal:
        memo = self.memo(point)
        if "Gdot" not in memo:
            df_dqdot = self.law.jacobian_qdot(point.q(), point.qdot(), Fourier.adimensional_time_samples)
            memo["Gdot"] = JacobianFourierReal.new_from_time_series(df_dqdot)
        return memo["Gdot"]

    def force(self, point):
        return self._force_coefficients(point)

    def dforce_dQ_RI(self, point):
        df_dq = self.law.jacobian_q(point.q(), point.qdot(), Fourier.adimensional_time_samples)
        G = JacobianFourierReal.new_from_time_series(df_dq)
        return velocity_scaled_tangent(G, self._Gdot(point), point.omega, self.n_pairs).to_RI()

    def dforce_domega_RI(self, point):
        # Lambda depends on omega only through qdot = omega dq/dtau: dLambda/domega = Gdot (i k Q)
        qdot_adim = Fourier(point.Q).get_adimensional_time_derivative()
        Gdot = self._Gdot(point)
        qdot_R = qdot_adim.real.reshape(-1, 1)
        qdot_I = qdot_adim.imag.reshape(-1, 1)
        return np.concatenate((Gdot.RR @ qdot_R + Gdot.RI @ qdot_I,
                               Gdot.IR @ qdot_R + Gdot.II @ qdot_I))
