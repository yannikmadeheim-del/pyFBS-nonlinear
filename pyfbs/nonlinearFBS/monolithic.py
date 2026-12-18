"""MonolithicProblem: the harmonic balance of reduced substructures (M, C, K) coupled
through the interface joints, with all reduced coordinates as unknowns (primal form)."""
from dataclasses import dataclass

import numpy as np
from numpy import eye, kron
from numpy.linalg import norm
from scipy.linalg import block_diag

from .solver.fourier import Fourier, FourierReal, block_diag_stack_to_RI, set_discretisation
from .interface import Interface
from .interface.joint import JointPoint


@dataclass
class MonolithicState:
    """Unknowns of a MonolithicProblem at one point.

    Coefficients are in the rfft convention of :class:`~.solver.fourier.Fourier`: the
    physical amplitude of harmonic k >= 1 is 2/N_t |c_k|.

    :param Q: coefficients of all reduced coordinates, (Nh, n, 1) complex
    :param omega: angular frequency [rad/s]
    :param Q_rel: relative displacement B_c Q of the interface pairs, (Nh, n_int, 1); derived
        from Q by the problem, read by the Solver and by Branch.Q_rel
    """
    Q: np.ndarray
    omega: float
    Q_rel: np.ndarray


class MonolithicProblem:
    r"""
    Harmonic balance of reduced substructures coupled through the interface joints, in
    primal form:

        M q'' + C q' + K q + B_load Lambda(B_c q, omega) = F

    M, C, K are block-diagonal over the substructures, and with their stacked output and
    input maps O and I

        B_c = B O,    B_load = I B_f^T,    F = I F^ext.

    Unknowns x = [Re Q; Im Q; omega] (harmonic-major), residual per harmonic n:

        R_n = (Z(n omega) Q_n + B_load Lambda_n(B_c Q, omega) - F_n) / s,
        Z(Omega) = K - Omega^2 M + i Omega C,

    with s the largest excitation coefficient (1 without excitation), so the Newton
    tolerance is relative to the excitation. With the harmonic 0, the imaginary part of
    Q_0 has no equation of its own (the mean value is real); its residual rows are Im Q_0.

    Outputs and inputs are numbered as the models are stacked (model 0 first), as in
    :class:`~.substructures.Substructures`, so B, B_f, the excitation DoFs and
    full_response(dofs) are those of the FBS pipeline.

    Supported: AFT and complex-stiffness joints. Not supported: rigid pairs and joints that
    read the coupled admittance (DLFT); both need :class:`~.problem.FBSProblem`.

    The Jacobian is dense, of size 2 Nh n.

    :param models: :class:`~.substructures.craig_bampton.ReducedModel` of every substructure
    :param interface: :class:`~.interface.Interface`
    :param excitation: :class:`~.substructures.excitation.Excitation` on the input DoFs, or None
    """

    def __init__(self, models, interface: Interface, excitation=None):
        if interface.n_rig > 0:
            raise ValueError("MonolithicProblem has no rigid pairs: tie rigidly with RBE2, or "
                             "use FBSProblem")
        if any(joint.needs_coupling for joint in interface.joints):
            raise ValueError("Joints that read the coupled admittance (DLFT) need FBSProblem")
        self.models = list(models)
        self.interface = interface
        self.excitation = excitation

        self.M = block_diag(*[model.M for model in self.models])
        self.C = block_diag(*[model.C for model in self.models])
        self.K = block_diag(*[model.K for model in self.models])
        self.outputs = block_diag(*[model.outputs for model in self.models])     # O, (n_out, n)
        self.inputs = block_diag(*[model.inputs for model in self.models])       # I, (n, n_in)
        self.n = self.M.shape[0]
        self.n_dofs_out, self.n_dofs_in = self.outputs.shape[0], self.inputs.shape[1]
        if interface.B.shape[1] != self.n_dofs_out:
            raise ValueError(f"B has {interface.B.shape[1]} columns but the models have "
                             f"{self.n_dofs_out} output DoFs")
        if interface.B_f.shape[1] != self.n_dofs_in:
            raise ValueError(f"B_f has {interface.B_f.shape[1]} columns but the models have "
                             f"{self.n_dofs_in} input DoFs")
        self.B_c = interface.B @ self.outputs                                    # (n_int, n)
        self.B_load = self.inputs @ interface.B_f.T                              # (n, n_int)
        self.n_int = interface.n_int
        self.joints = interface.joints
        self.joint_positions = interface.joint_positions     # every pair is compliant

        self.harmonics = None
        self.n_time_samples = None
        self._harmonics_table = None
        self._memo = {}
        self.residual_evaluations = 0       # computed residuals (repeated calls at the same x are not counted)

    # --- discretisation ---

    def setup(self, harmonics, n_time_samples: int):
        """Set the discretisation: harmonic coefficients of the excitation and the checks of
        the joints. Called by the Solver."""
        set_discretisation(harmonics, n_time_samples)
        self.harmonics = np.array(Fourier.harmonics)
        self.n_time_samples = int(n_time_samples)
        self._harmonics_table = Fourier.harmonics
        self.Nh = Fourier.number_of_harmonics
        self.n_unknowns = 2 * self.Nh * self.n

        if self.excitation is None:
            F_ext = np.zeros((self.Nh, self.n_dofs_in, 1), dtype=complex)
        else:
            F_ext = FourierReal.new_from_time_series(self.excitation.time_series(
                Fourier.adimensional_time_samples, self.n_dofs_in)).coefficients
        self.F = self.inputs @ F_ext                                             # (Nh, n, 1)
        largest = np.abs(self.F).max()
        self.residual_scale = largest if largest > 0 else 1.0

        for joint, positions in zip(self.joints, self.joint_positions):
            joint.setup(len(positions))
        # real-form index of every joint's pairs within [Re Q_rel; Im Q_rel]
        self._joint_RI = []
        for positions in self.joint_positions:
            real = np.concatenate([h * self.n_int + positions for h in range(self.Nh)])
            self._joint_RI.append(np.concatenate((real, self.Nh * self.n_int + real)))
        # B_c and B_load act alike on every harmonic and on the real and imaginary parts
        self._B_c_RI = kron(eye(2 * self.Nh), self.B_c)
        self._B_load_RI = kron(eye(2 * self.Nh), self.B_load)
        # rows of Im Q_0 within x (none without the harmonic 0)
        if 0 in self.harmonics:
            start = (self.Nh + list(self.harmonics).index(0)) * self.n
            self._mean_imaginary = np.arange(start, start + self.n)
        else:
            self._mean_imaginary = np.zeros(0, dtype=int)
        self._memo = {}

    def _activate(self):
        """Make the shared Fourier tables this problem's discretisation again, in case
        another problem has changed them since."""
        if self.harmonics is None:
            raise RuntimeError("MonolithicProblem has no discretisation yet: pass it to a Solver, or "
                               "call solver.setup(problem) before building start states by hand")
        if Fourier.harmonics is not self._harmonics_table:
            set_discretisation(self.harmonics, self.n_time_samples)
            self._harmonics_table = Fourier.harmonics

    # --- states and vectors ---

    def state(self, omega, Q=None) -> MonolithicState:
        """A state with the coefficients Q, (Nh, n, 1); zero if not given."""
        self._activate()
        Q = np.zeros((self.Nh, self.n, 1), dtype=complex) if Q is None else np.asarray(Q, dtype=complex)
        return MonolithicState(Q, float(omega), self.B_c @ Q)

    def zero_state(self, omega) -> MonolithicState:
        """Zero response."""
        return self.state(omega)

    def pack(self, state: MonolithicState) -> np.ndarray:
        """Real vector x of a state, (n_unknowns + 1, 1)."""
        return np.vstack((Fourier.coefficients_to_RI(state.Q), [[state.omega]]))

    def unpack(self, x) -> MonolithicState:
        """State of a real vector x, (n_unknowns + 1, 1)."""
        Q = Fourier.RI_to_coefficients(x[:-1], self.n)
        return MonolithicState(Q, x[-1, 0], self.B_c @ Q)

    # --- values at one x, remembered until x changes ---

    def _at(self, x) -> dict:
        if "x" not in self._memo or not np.array_equal(self._memo["x"], x):
            state = self.unpack(x)
            self._memo = {"x": np.array(x, dtype=float, copy=True), "state": state,
                          "points": [JointPoint(state.Q_rel[:, positions], state.omega)
                                     for positions in self.joint_positions]}
        return self._memo

    def _Lambda(self, memo) -> np.ndarray:
        """Interface forces of all pairs, the sum over the joints, (Nh, n_int, 1)."""
        if "Lambda" not in memo:
            Lambda = np.zeros((self.Nh, self.n_int, 1), dtype=complex)
            for joint, point, positions in zip(self.joints, memo["points"], self.joint_positions):
                Lambda[:, positions] += joint.force(point)
            memo["Lambda"] = Lambda
        return memo["Lambda"]

    def _dynamic_stiffness(self, omega) -> np.ndarray:
        """Z(n omega) = K - (n omega)^2 M + i n omega C of every harmonic n, (Nh, n, n)."""
        Omega = self.harmonics[:, None, None] * omega
        return self.K - Omega**2 * self.M + 1j * Omega * self.C

    # --- residual and derivatives ---

    def residual(self, x) -> np.ndarray:
        """R(x), real (n_unknowns, 1)."""
        memo = self._at(x)
        if "R" not in memo:
            self.residual_evaluations += 1
            state = memo["state"]
            R = (self._dynamic_stiffness(state.omega) @ state.Q
                 + self.B_load @ self._Lambda(memo) - self.F) / self.residual_scale
            R = Fourier.coefficients_to_RI(R)
            R[self._mean_imaginary] = x[self._mean_imaginary]
            memo["R"] = R
        return memo["R"]

    def jacobian(self, x) -> np.ndarray:
        """dR/dX with X = x without omega, real (n_unknowns, n_unknowns)."""
        memo = self._at(x)
        n_RI = 2 * self.Nh * self.n_int
        dLambda = np.zeros((n_RI, n_RI))
        for joint, point, index in zip(self.joints, memo["points"], self._joint_RI):
            dLambda[np.ix_(index, index)] += joint.dforce_dQ_RI(point)
        J = (block_diag_stack_to_RI(self._dynamic_stiffness(memo["state"].omega))
             + self._B_load_RI @ dLambda @ self._B_c_RI) / self.residual_scale
        J[self._mean_imaginary] = 0.0
        J[self._mean_imaginary, self._mean_imaginary] = 1.0      # the diagonal entries of these rows
        return J

    def dR_domega(self, x) -> np.ndarray:
        """dR/domega, real (n_unknowns, 1)."""
        memo = self._at(x)
        state = memo["state"]
        n = self.harmonics[:, None, None]
        dZ = -2.0 * n**2 * state.omega * self.M + 1j * n * self.C          # dZ(n omega)/domega
        dLambda = np.zeros((self.Nh, self.n_int, 1), dtype=complex)
        for joint, point, positions in zip(self.joints, memo["points"], self.joint_positions):
            dLambda[:, positions] += Fourier.RI_to_coefficients(joint.dforce_domega_RI(point),
                                                                len(positions))
        dR = Fourier.coefficients_to_RI((dZ @ state.Q + self.B_load @ dLambda) / self.residual_scale)
        dR[self._mean_imaginary] = 0.0
        return dR

    # --- continuation support ---

    def coordinate_scale(self, x, x_reference, relative_state_step, frequency_scale) -> np.ndarray:
        """Continuation scale of every unknown: relative_state_step times the norm of the
        coefficients (at least that of x_reference), and frequency_scale for omega."""
        floor = np.sqrt(np.finfo(float).eps)
        scale = np.empty(self.n_unknowns + 1)
        scale[:-1] = relative_state_step * max(norm(x[:-1]), norm(x_reference[:-1]), floor)
        scale[-1] = frequency_scale
        return scale

    # --- recovery ---

    def interface_force(self, state: MonolithicState) -> np.ndarray:
        """Interface forces Lambda of all pairs, (Nh, n_int, 1)."""
        return self._Lambda(self._at(self.pack(state))).copy()

    def full_response(self, state: MonolithicState, dofs=None) -> np.ndarray:
        """Response O Q at the output DoFs dofs (default: all), (Nh, |dofs|, 1)."""
        dofs = np.arange(self.n_dofs_out) if dofs is None else np.atleast_1d(dofs)
        return self.outputs[dofs] @ state.Q
