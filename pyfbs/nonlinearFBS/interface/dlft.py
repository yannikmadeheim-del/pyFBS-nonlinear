"""Dynamic Lagrangian Frequency-Time (DLFT) joint: unilateral normal contact, optionally
with friction driven by the contact force and an AFT law on all compliant pairs."""
import warnings

import numpy as np
from numpy import eye

from ..solver.fourier import (Fourier, FourierReal, JacobianFourierReal, block_diag_stack_to_RI,
                              time_series)
from .joint import Joint, JointPoint, velocity_scaled_tangent, localisation_to_RI
from .laws import TimeDomainLaw, FrictionLaw


class DLFTJoint(Joint):
    r"""
    DLFT normal contact, friction and an optional AFT law on the compliant pairs.

    Two localisation matrices split the relative interface vector q_rel of the n_J
    compliant pairs into n_N normal and n_F friction DoFs. Three forces act together:

        f^N    = f^N(q_rel)                       DLFT prediction/correction
        f^F    = f^F(q^F_rel, qdot^F_rel, f^N)    friction law, driven by the normal force
        f^nl,A = f^nl,A(q_rel, qdot_rel)          optional AFT law on all compliant pairs

        Lambda^J = L^N,T F^N + L^F,T F^F + F^nl,A

    L^N L^F,T = 0 is required: projecting the residual with L^N isolates F^N, and F^F only
    drops out of that projection when the friction DoFs are orthogonal to the normal
    ones. f^nl,A carries no localisation, does not drop out and enters the prediction.

    Evaluation order, an explicit chain without inner fixed point (f^N depends on f^nl,A
    but not on f^F; f^F depends on f^N):

        1. AFT   f^nl,A(t), F^nl,A
        2. DLFT  f^N,pred(t) = L^N [z_r(t) - f^nl,A(t)] + eps (L^N q_rel(t) - g_0)
                 f^N(t) = max(0, f^N,pred(t)),  b_k = 1[f^N,pred_k > 0],  F^N = DFT[f^N]
        3. AFT   f^F(t) from (L^F q_rel, L^F qdot_rel, f^N),  F^F = DFT[f^F]
        4. Lambda^J = L^N,T F^N + L^F,T F^F + F^nl,A

    with z_r = Y_int^-1 (F_adm - Q_rel) the force the linear coupled system needs to hold
    the interface at Q_rel. The converged force does not depend on eps; eps only
    conditions the iteration.

    Sign convention: the gap is positive in penetration (contact when L^N q_rel > g_0), so
    the penalty enters as +eps (L^N q_rel - g_0) and the derivatives contain (eps I - Z_r).

    Every time series an AFT block sees is rebuilt from the retained harmonics, so the
    analytic Jacobian stays consistent with the residual when a law generates harmonics
    above H; max(0, .) always does. The contact indicator b_k is piecewise constant, so
    Newton is semismooth: at a switching sample the Jacobian is one element of the
    Clarke subdifferential.

    A DLFT joint acts on all compliant pairs and is the only joint of its interface. It
    cannot be combined with amplitude-dependent substructures, because its prediction
    contains the admittance.

    :param L_N: (n_N, n_J) normal localisation, orthonormal rows
    :param L_F: (n_F, n_J) friction localisation, orthonormal rows, orthogonal to L_N;
        None for no friction DoFs
    :param friction_law: :class:`~.laws.FrictionLaw` on the n_F friction DoFs; required if n_F > 0
    :param law: optional :class:`~.laws.TimeDomainLaw` f^nl,A on all n_J compliant pairs
    :param epsilon: DLFT penalty factor; conditions the iteration only
    :param gap: normal gap offset g_0, scalar or (n_N, 1); contact when L^N q_rel > g_0
    """

    needs_coupling = True
    allows_amplitude_unknowns = False

    def __init__(self, L_N, L_F=None, friction_law: FrictionLaw = None, law: TimeDomainLaw = None,
                 epsilon: float = 1.0, gap=0.0):
        super().__init__(pairs="all")
        self.L_N = np.asarray(L_N, dtype=float)
        if self.L_N.ndim != 2:
            raise ValueError("L_N must be a 2D (n_N, n_J) matrix")
        n_J = self.L_N.shape[1]
        self.L_F = np.zeros((0, n_J)) if L_F is None else np.asarray(L_F, dtype=float)
        self.friction_law, self.law = friction_law, law
        self.epsilon, self.gap = epsilon, gap
        self.n_N, self.n_F = self.L_N.shape[0], self.L_F.shape[0]
        if self.L_F.ndim != 2 or self.L_F.shape[1] != n_J:
            raise ValueError(f"L_N has {n_J} columns but L_F has shape {self.L_F.shape}; both "
                             f"localise the same relative interface vector q_rel.")
        if not np.allclose(self.L_N @ self.L_F.T, 0.0):
            raise ValueError(
                "L_N L_F^T must be zero. The normal force is isolated by projecting the residual "
                "with L_N, which removes the friction force only if the friction DoFs are "
                "orthogonal to the normal ones; the whole scheme and its Jacobian assume it.")
        if not np.allclose(self.L_N @ self.L_N.T, eye(self.n_N)):
            raise ValueError("L_N must have orthonormal rows (L_N L_N^T = I).")
        if not np.allclose(self.L_F @ self.L_F.T, eye(self.n_F)):
            raise ValueError("L_F must have orthonormal rows (L_F L_F^T = I).")
        if friction_law is not None and not isinstance(friction_law, FrictionLaw):
            raise TypeError(f"friction_law must be a FrictionLaw, got {type(friction_law).__name__}")
        if law is not None and not isinstance(law, TimeDomainLaw):
            raise TypeError(f"law must be a TimeDomainLaw, got {type(law).__name__}")
        if self.n_F > 0 and friction_law is None:
            raise ValueError("Friction DoFs (L_F with rows) need a friction_law")

    def setup(self, n_pairs):
        if self.L_N.shape[1] != n_pairs:
            raise ValueError(f"L_N/L_F have {self.L_N.shape[1]} columns but there are {n_pairs} "
                             f"compliant pairs.")
        self.n_pairs = n_pairs
        # the Jacobian kernels are indexed by n - m in [-2H, 2H]; below 4H+1 samples those
        # bins alias onto each other
        Nt, H = Fourier.number_of_time_samples, Fourier.harmonic_truncation_order
        if Nt < 4 * H + 1:
            warnings.warn(f"n_time_samples={Nt} < 4H+1={4 * H + 1}: the Jacobian Toeplitz kernels "
                          f"wrap around and the analytic Jacobian is no longer exact.")
        # the localisation matrices do not depend on frequency: their RI forms are built once
        self.LN_RI = localisation_to_RI(self.L_N)
        self.LF_RI = localisation_to_RI(self.L_F)

    # --- the force chain ---

    def _z_r(self, point: JointPoint):
        memo = self.memo(point)
        if "z_r" not in memo:
            coupling = point.coupling
            memo["z_r"] = np.linalg.solve(coupling.Y_int(), coupling.F_adm() - point.Q)
        return memo["z_r"]

    def _Z_r(self, point: JointPoint):
        """Dynamic interface stiffness Y_int^-1 per harmonic, (Nh, n_J, n_J)."""
        Nh = Fourier.number_of_harmonics
        return np.linalg.solve(point.coupling.Y_int(),
                               np.broadcast_to(eye(self.n_pairs), (Nh, self.n_pairs, self.n_pairs)))

    def _aft(self, point: JointPoint):
        """F^nl,A of the optional AFT law, (Nh, n_J, 1)."""
        memo = self.memo(point)
        if "F_A" not in memo:
            f = self.law.force(point.q(), point.qdot(), Fourier.adimensional_time_samples)
            memo["F_A"] = FourierReal.new_from_time_series(f).coefficients
        return memo["F_A"]

    def _aft_Gdot(self, point):
        memo = self.memo(point)
        if "Gdot_A" not in memo:
            memo["Gdot_A"] = JacobianFourierReal.new_from_time_series(
                self.law.jacobian_qdot(point.q(), point.qdot(), Fourier.adimensional_time_samples))
        return memo["Gdot_A"]

    def _evaluate(self, point: JointPoint):
        """One pass of the chain f^nl,A -> f^N -> f^F; returns the memo with the results."""
        memo = self.memo(point)
        if "force" in memo:
            return memo
        q_t, qdot_t = point.q(), point.qdot()
        prediction = time_series(self._z_r(point))
        if self.law is not None:
            prediction = prediction - time_series(self._aft(point))
        f_pred = self.L_N @ prediction + self.epsilon * (self.L_N @ q_t - self.gap)
        memo["contact"] = f_pred > 0.0
        F_N = FourierReal.new_from_time_series(np.where(memo["contact"], f_pred, 0.0)).coefficients
        memo["f_normal"] = time_series(F_N)

        force = self.L_N.T @ F_N
        if self.n_F > 0:
            F_F = FourierReal.new_from_time_series(self.friction_law.force(
                *self._friction_arguments(point))).coefficients
            force = force + self.L_F.T @ F_F
        if self.law is not None:
            force = force + self._aft(point)
        memo["force"] = force
        return memo

    def _friction_arguments(self, point):
        return (self.L_F @ point.q(), self.L_F @ point.qdot(), self.memo(point)["f_normal"],
                Fourier.adimensional_time_samples)

    def _H(self, point):
        """Fourier form of the contact indicator b_k, real (2 Nh n_N, 2 Nh n_N)."""
        memo = self._evaluate(point)
        if "H" not in memo:
            indicator = memo["contact"] * eye(self.n_N)                  # (N_t, n_N, n_N)
            memo["H"] = JacobianFourierReal.new_from_time_series(indicator).to_RI()
        return memo["H"]

    def _P(self, point):
        """Fourier form of df^F/df^N, real (2 Nh n_F, 2 Nh n_N)."""
        memo = self._evaluate(point)
        if "P" not in memo:
            memo["P"] = JacobianFourierReal.new_from_time_series(
                self.friction_law.jacobian_normal(*self._friction_arguments(point))).to_RI()
        return memo["P"]

    def _Gdot_F(self, point):
        memo = self._evaluate(point)
        if "Gdot_F" not in memo:
            memo["Gdot_F"] = JacobianFourierReal.new_from_time_series(
                self.friction_law.jacobian_qdot(*self._friction_arguments(point)))
        return memo["Gdot_F"]

    # --- Joint contract ---

    def force(self, point):
        return self._evaluate(point)["force"]

    def dforce_dQ_RI(self, point):
        # dF^N/dQ = H [ L^N (eps I - Z_r) - L^N dF^nl,A/dQ ]
        LN_M_RI = block_diag_stack_to_RI(self.L_N @ (self.epsilon * eye(self.n_pairs) - self._Z_r(point)))
        if self.law is not None:
            G_A = JacobianFourierReal.new_from_time_series(
                self.law.jacobian_q(point.q(), point.qdot(), Fourier.adimensional_time_samples))
            J_A = velocity_scaled_tangent(G_A, self._aft_Gdot(point), point.omega, self.n_pairs).to_RI()
            J_N = self._H(point) @ (LN_M_RI - self.LN_RI @ J_A)
        else:
            J_N = self._H(point) @ LN_M_RI
        J = self.LN_RI.T @ J_N
        if self.n_F > 0:
            # dF^F/dQ = (G^F + i omega m Gdot^F) L^F + P dF^N/dQ; i omega m is a per-harmonic
            # scalar, so it commutes with the right multiplication by L^F
            G_F = JacobianFourierReal.new_from_time_series(
                self.friction_law.jacobian_q(*self._friction_arguments(point)))
            J_F = (velocity_scaled_tangent(G_F, self._Gdot_F(point), point.omega, self.n_F).to_RI()
                   @ self.LF_RI + self._P(point) @ J_N)
            J = J + self.LF_RI.T @ J_F
        if self.law is not None:
            J = J + J_A
        return J

    def dforce_domega_RI(self, point):
        coupling = point.coupling
        # how the prediction's source term shifts with omega at frozen Q_rel:
        #   Z'_r (F_adm - Q_rel) + Z_r B Y' F_ext = solve(Y_int, B dY/domega (F_ext - B_f^T z_r))
        dlambda_pred = np.linalg.solve(
            coupling.Y_int(), coupling.B_dY() @ (coupling.F_ext() - coupling.B_f.T @ self._z_r(point)))
        dlambda_pred_RI = Fourier.coefficients_to_RI(dlambda_pred)
        if self.law is not None:
            # f^nl,A sits inside the normal prediction and differentiates along with it
            qdot_adim = Fourier(point.Q).get_adimensional_time_derivative()
            Gdot_A = self._aft_Gdot(point)
            qdot_R, qdot_I = qdot_adim.real.reshape(-1, 1), qdot_adim.imag.reshape(-1, 1)
            dF_A = np.concatenate((Gdot_A.RR @ qdot_R + Gdot_A.RI @ qdot_I,
                                   Gdot_A.IR @ qdot_R + Gdot_A.II @ qdot_I))
            dF_N = self._H(point) @ (self.LN_RI @ (dlambda_pred_RI - dF_A))
        else:
            dF_N = self._H(point) @ (self.LN_RI @ dlambda_pred_RI)
        dF = self.LN_RI.T @ dF_N
        if self.n_F > 0:
            # dF^F/domega = Gdot^F L^F (i k Q) + P dF^N/domega
            qdot_adim_RI = Fourier.coefficients_to_RI(Fourier(point.Q).get_adimensional_time_derivative())
            dF_F = (self._Gdot_F(point).to_RI() @ (self.LF_RI @ qdot_adim_RI)
                    + self._P(point) @ dF_N)
            dF = dF + self.LF_RI.T @ dF_F
        if self.law is not None:
            dF = dF + dF_A
        return dF

    def dforce_dFadm_RI(self, point):
        """F_adm enters the normal prediction through z_r and, through the normal force,
        the friction force; f^nl,A does not depend on it:
            dF^N/dF_adm = H L^N Z_r,   dF^F/dF_adm = P dF^N/dF_adm"""
        J_N = self._H(point) @ block_diag_stack_to_RI(self.L_N @ self._Z_r(point))
        J = self.LN_RI.T @ J_N
        if self.n_F > 0:
            J = J + self.LF_RI.T @ (self._P(point) @ J_N)
        return J
