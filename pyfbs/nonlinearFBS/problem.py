"""FBSProblem: the harmonic balance residual that couples the substructures through the
interface."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from numpy import eye
from numpy.linalg import norm

from .solver.fourier import (Fourier, FourierReal, block_diag_stack_to_RI, set_discretisation,
                             time_series)
from .substructures import Substructures
from .interface import Interface
from .interface.joint import JointPoint, CompliantCoupling


@dataclass
class State:
    """Unknowns of an FBSProblem at one point.

    Coefficients are in the rfft convention of :class:`~.solver.fourier.Fourier`: the
    physical amplitude of harmonic k >= 1 is 2/N_t |c_k|.

    :param Q_rel: relative displacement of the compliant pairs, (Nh, n_J, 1) complex
    :param Lambda_rig: Lagrange multipliers of the rigid pairs, (Nh, n_rig, 1) complex
    :param a: physical first-harmonic amplitudes of the amplitude-dependent substructures, (n_a,)
    :param omega: angular frequency [rad/s]
    """
    Q_rel: np.ndarray
    Lambda_rig: np.ndarray
    a: np.ndarray
    omega: float


class FBSProblem:
    r"""
    Harmonic balance of substructures coupled through an interface, in admittance form.

    Interface pairs are split into compliant pairs J, whose force comes from the joints,
    and rigid pairs, whose relative displacement is zero and whose Lagrange multipliers
    are unknowns:

        Lambda = L^J,T Lambda^J(Q^rel, omega) + L^rig,T Lambda^rig,
        Lambda^J = sum over joints j of L_j^T Lambda_j(L_j Q^rel, omega).

    Unknowns, as one real vector x = [Re Q^rel; Im Q^rel; Re Lambda^rig; Im Lambda^rig; a; omega]
    (harmonic-major inside each block). Residual per harmonic n:

        R^J_n   = Q^rel_n + L^J (Y^int_n Lambda_n - F^adm_n)
        R^rig_n = L^rig (Y^int_n Lambda_n - F^adm_n)
        Y^int_n = B Y(n omega) B_f^T,   F^adm_n = B Y(n omega) F^ext_n

    Amplitude-dependent substructures add their amplitudes a^s as unknowns, each with the
    row (N_t/2) a^s - |Q^s_c,1| = 0 (first harmonic only, scaled to Fourier-coefficient size).

    The problem holds no discretisation of its own: the Solver sets harmonics and N_t via
    :meth:`setup` before it solves. Only the interface rows and the excitation columns of
    the admittance are ever evaluated in the Newton loop.

    :param substructures: :class:`~.substructures.Substructures`
    :param interface: :class:`~.interface.Interface`
    """

    def __init__(self, substructures: Substructures, interface: Interface):
        self.substructures = substructures
        self.interface = interface
        B, B_f = interface.B, interface.B_f
        if B.shape[1] != substructures.n_dofs_out:
            raise ValueError(f"B has {B.shape[1]} columns but the substructures have "
                             f"{substructures.n_dofs_out} output DoFs")
        if B_f.shape[1] != substructures.n_dofs_in:
            raise ValueError(f"B_f has {B_f.shape[1]} columns but the substructures have "
                             f"{substructures.n_dofs_in} input DoFs")
        self.J, self.rig = interface.compliant_pairs, interface.rigid_pairs
        self.n_int, self.n_J, self.n_rig = interface.n_int, interface.n_J, interface.n_rig
        self.n_a = substructures.n_amplitudes
        if self.n_a > 0 and not all(joint.allows_amplitude_unknowns for joint in interface.joints):
            raise ValueError("DLFT cannot be combined with amplitude-dependent substructures")
        self.joints = interface.joints
        self.joint_positions = interface.joint_positions
        self.coupled_joints = any(joint.needs_coupling for joint in self.joints)

        # outputs: the interface rows and the control DoFs of the amplitude-dependent substructures
        self.control_dofs = substructures.control_dofs
        self.out_dofs = np.union1d(np.nonzero(np.any(B != 0.0, axis=0))[0], self.control_dofs)
        self.control_rows = np.searchsorted(self.out_dofs, self.control_dofs)
        self.B = B[:, self.out_dofs]                          # (n_int, n_out)
        self.B_J = self.B[self.J]                             # (n_J, n_out)

        self.harmonics = None
        self.n_time_samples = None
        self._harmonics_table = None
        self.residual_evaluations = 0       # computed residuals (repeated calls at the same x are not counted)

    # --- discretisation ---

    def setup(self, harmonics, n_time_samples: int):
        """Set the discretisation: harmonic coefficients of the excitation, the input DoFs
        and the checks of the joints. Called by the Solver."""
        set_discretisation(harmonics, n_time_samples)
        self.harmonics = np.array(Fourier.harmonics)
        self.n_time_samples = int(n_time_samples)
        self._harmonics_table = Fourier.harmonics
        if self.n_a > 0 and list(self.harmonics) != [1]:
            raise ValueError("Amplitude-dependent substructures require harmonics = [1], "
                             f"got {list(self.harmonics)}")
        self.Nh = Fourier.number_of_harmonics
        self.n_unknowns = 2 * self.Nh * (self.n_J + self.n_rig) + self.n_a

        F_ext_all = FourierReal.new_from_time_series(
            self.substructures.external_force(Fourier.adimensional_time_samples)).coefficients
        # inputs: the interface columns and wherever the excitation acts
        interface_inputs = np.nonzero(np.any(self.interface.B_f != 0.0, axis=0))[0]
        excited_inputs = np.nonzero(np.any(F_ext_all[:, :, 0] != 0.0, axis=0))[0]
        self.in_dofs = np.union1d(interface_inputs, excited_inputs)
        self.B_f = self.interface.B_f[:, self.in_dofs]        # (n_int, n_in)
        self.B_f_J, self.B_f_rig = self.B_f[self.J], self.B_f[self.rig]
        self.F_ext = F_ext_all[:, self.in_dofs, :]             # (Nh, n_in, 1)

        for joint, positions in zip(self.joints, self.joint_positions):
            joint.setup(len(positions))
        # real-form index of every joint's pairs within [Re Q^rel; Im Q^rel]
        self._joint_RI = []
        for positions in self.joint_positions:
            real = np.concatenate([h * self.n_J + positions for h in range(self.Nh)])
            self._joint_RI.append(np.concatenate((real, self.Nh * self.n_J + real)))
        # the common case: no rigid pairs and one joint on all compliant pairs; the force and
        # the residual then need no assembly over subsets of pairs
        self._single_joint_on_all_pairs = (self.n_rig == 0 and len(self.joints) == 1 and
                                           np.array_equal(self.joint_positions[0], np.arange(self.n_J)))
        self._no_multipliers = np.zeros((self.Nh, 0, 1), dtype=complex)
        self._admittances = OrderedDict()
        self._last_point = None

    def _activate(self):
        """Make the shared Fourier tables this problem's discretisation again, in case
        another problem has changed them since."""
        if self.harmonics is None:
            raise RuntimeError("FBSProblem has no discretisation yet: pass it to a Solver, or call "
                               "solver.setup(problem) before building start states by hand")
        if Fourier.harmonics is not self._harmonics_table:
            set_discretisation(self.harmonics, self.n_time_samples)
            self._harmonics_table = Fourier.harmonics

    # --- states and vectors ---

    def pack(self, state: State) -> np.ndarray:
        """Real vector x of a state, (n_unknowns + 1, 1)."""
        return np.vstack((Fourier.coefficients_to_RI(state.Q_rel), Fourier.coefficients_to_RI(state.Lambda_rig),
                          np.asarray(state.a, dtype=float).reshape(-1, 1), [[state.omega]]))

    def unpack(self, x) -> State:
        """State of a real vector x, (n_unknowns + 1, 1)."""
        end_J = 2 * self.Nh * self.n_J
        end_rig = end_J + 2 * self.Nh * self.n_rig
        end_a = end_rig + self.n_a
        Lambda_rig = (self._no_multipliers if self.n_rig == 0
                      else Fourier.RI_to_coefficients(x[end_J:end_rig], self.n_rig))
        return State(Fourier.RI_to_coefficients(x[:end_J], self.n_J), Lambda_rig,
                     x[end_rig:end_a, 0], x[end_a, 0])

    def state(self, omega, Q_rel=None, Lambda_rig=None, a=None) -> State:
        """A state with the given parts; missing parts are zero (a: the reference amplitudes)."""
        self._activate()
        zeros = lambda n: np.zeros((self.Nh, n, 1), dtype=complex)
        if a is None:
            a = self.substructures.reference_amplitudes if self.n_a > 0 else np.zeros(0)
        return State(zeros(self.n_J) if Q_rel is None else np.asarray(Q_rel, dtype=complex),
                     zeros(self.n_rig) if Lambda_rig is None else np.asarray(Lambda_rig, dtype=complex),
                     np.asarray(a, dtype=float).reshape(-1), float(omega))

    def zero_state(self, omega) -> State:
        """Zero relative displacement and multipliers; amplitudes 0."""
        self._activate()
        return State(np.zeros((self.Nh, self.n_J, 1), dtype=complex),
                     np.zeros((self.Nh, self.n_rig, 1), dtype=complex), np.zeros(self.n_a), float(omega))

    def first_harmonic(self, values) -> np.ndarray:
        """Coefficients (Nh, n, 1) of a signal whose only harmonic is the first, with the
        physical complex amplitudes values, shape (n, 1)."""
        self._activate()
        return Fourier.new_from_first_harmonic(np.asarray(values, dtype=complex)).coefficients

    def coefficients(self, signal) -> np.ndarray:
        """Coefficients (Nh, n, 1) of one period of a real signal, shape (N_t, n, 1)."""
        self._activate()
        return FourierReal.new_from_time_series(np.asarray(signal, dtype=float)).coefficients

    def time_series(self, coefficients) -> np.ndarray:
        """One period (N_t, n, 1) of the signal with coefficients (Nh, n, 1)."""
        self._activate()
        return time_series(coefficients)

    # --- admittance quantities, remembered per (omega, a) ---

    def _admittance(self, omega, a):
        key = (float(omega), tuple(a))
        if key not in self._admittances:
            self._admittances[key] = {}
            if len(self._admittances) > 2:
                self._admittances.popitem(last=False)
        return self._admittances[key], key

    def _amplitudes(self, a):
        return a if self.n_a > 0 else None

    def _Y(self, point):
        memo = point.admittance
        if "Y" not in memo:
            memo["Y"] = self.substructures.frf(point.state.omega, Fourier.harmonics, self.out_dofs,
                                               self.in_dofs, self._amplitudes(point.state.a))
        return memo["Y"]                                       # (Nh, n_out, n_in)

    def _dY_domega(self, point):
        memo = point.admittance
        if "dY" not in memo:
            memo["dY"] = self.substructures.dfrf_domega(point.state.omega, Fourier.harmonics, self.out_dofs,
                                                        self.in_dofs, self._amplitudes(point.state.a))
        return memo["dY"]

    def _dY_da(self, point):
        memo = point.admittance
        if "dY_da" not in memo:
            memo["dY_da"] = self.substructures.dfrf_damplitude(point.state.omega, Fourier.harmonics,
                                                               self.out_dofs, self.in_dofs, point.state.a)
        return memo["dY_da"]                                   # (n_a, Nh, n_out, n_in)

    def _BY(self, point):
        memo = point.admittance
        if "BY" not in memo:
            memo["BY"] = self.B @ self._Y(point)
        return memo["BY"]                                      # (Nh, n_int, n_in)

    def _Y_int(self, point):
        """Interface admittance B Y B_f^T over all pairs, (Nh, n_int, n_int)."""
        memo = point.admittance
        if "Y_int" not in memo:
            memo["Y_int"] = self._BY(point) @ self.B_f.T
        return memo["Y_int"]

    def _Y_int_block(self, point, rows, cols):
        """Projected interface admittance, e.g. L^J Y_int L^rig,T."""
        return self._Y_int(point)[:, rows[:, None], cols[None, :]]

    def _Y_int_RI(self, point):
        """The four blocks of Y_int (JJ, Jrig, rigJ, rigrig) in real form."""
        memo = point.admittance
        if "Y_int_RI" not in memo:
            J, rig = self.J, self.rig
            memo["Y_int_RI"] = tuple(block_diag_stack_to_RI(self._Y_int_block(point, rows, cols))
                                     for rows, cols in ((J, J), (J, rig), (rig, J), (rig, rig)))
        return memo["Y_int_RI"]

    def _F_adm(self, point):
        """Free relative excitation response B Y F^ext over all pairs, (Nh, n_int, 1)."""
        memo = point.admittance
        if "F_adm" not in memo:
            memo["F_adm"] = self._BY(point) @ self.F_ext
        return memo["F_adm"]

    # --- evaluation points ---

    def _point(self, x) -> "_Point":
        """The evaluation point of x; the last one is remembered, so residual, Jacobian and
        dR/domega at the same x share their intermediate results."""
        self._activate()
        last = self._last_point
        if last is not None and last.x.shape == x.shape and np.array_equal(last.x, x):
            return last
        point = _Point(self, x)
        self._last_point = point
        return point

    def _coupling(self, point) -> CompliantCoupling:
        """Coupled admittance of the compliant pairs, with the rigid interface forces as
        additional external forces."""
        def F_ext():
            if "F_ext_J" not in point.values:
                point.values["F_ext_J"] = (self.F_ext if self.n_rig == 0 else
                                           self.F_ext - self.B_f_rig.T @ point.state.Lambda_rig)
            return point.values["F_ext_J"]

        def Y_int():
            return self._Y_int(point) if self.n_rig == 0 else self._Y_int_block(point, self.J, self.J)

        def F_adm():
            if "F_adm_J" not in point.values:
                BY = self._BY(point)
                point.values["F_adm_J"] = (BY if self.n_rig == 0 else BY[:, self.J]) @ F_ext()
            return point.values["F_adm_J"]

        def B_dY():
            return self.B_J @ self._dY_domega(point)

        return CompliantCoupling(Y_int, F_adm, B_dY, F_ext, self.B_f_J)

    def _joint_points(self, point):
        if "joint_points" not in point.values:
            coupling = self._coupling(point) if self.coupled_joints else None
            if self._single_joint_on_all_pairs:
                point.values["joint_points"] = [JointPoint(point.state.Q_rel, point.state.omega, coupling)]
            else:
                point.values["joint_points"] = [
                    JointPoint(point.state.Q_rel[:, positions], point.state.omega,
                               coupling if joint.needs_coupling else None)
                    for joint, positions in zip(self.joints, self.joint_positions)]
        return point.values["joint_points"]

    def _Lambda(self, point):
        """Interface forces of all pairs, L^J,T Lambda^J + L^rig,T Lambda^rig, (Nh, n_int, 1)."""
        if "Lambda" not in point.values:
            if self._single_joint_on_all_pairs:
                point.values["Lambda"] = self.joints[0].force(self._joint_points(point)[0])
                return point.values["Lambda"]
            Lambda = np.zeros((self.Nh, self.n_int, 1), dtype=complex)
            if self.n_J > 0:
                Lambda_J = np.zeros((self.Nh, self.n_J, 1), dtype=complex)
                for k, (joint, joint_point, positions) in enumerate(
                        zip(self.joints, self._joint_points(point), self.joint_positions)):
                    if k == 0:
                        Lambda_J[:, positions] = joint.force(joint_point)
                    else:
                        Lambda_J[:, positions] += joint.force(joint_point)
                Lambda[:, self.J] = Lambda_J
            Lambda[:, self.rig] = point.state.Lambda_rig
            point.values["Lambda"] = Lambda
        return point.values["Lambda"]

    def _load(self, point):
        """Total load on the substructure inputs, F^ext - B_f^T Lambda, (Nh, n_in, 1)."""
        return self.F_ext - self.B_f.T @ self._Lambda(point)

    def _control_response(self, point):
        """Response at the control DoFs, Q^s_c,1, complex, (n_a,)."""
        return (self._Y(point) @ self._load(point))[0, self.control_rows, 0]

    @staticmethod
    def _unit_phasor(Q):
        """Q/|Q|, 0 where Q = 0."""
        magnitude = np.abs(Q)
        phasor = np.zeros_like(Q)
        nonzero = magnitude > 0
        phasor[nonzero] = Q[nonzero] / magnitude[nonzero]
        return phasor

    # --- residual and derivatives ---

    def residual(self, x) -> np.ndarray:
        """R(x), real (n_unknowns, 1)."""
        point = self._point(x)
        if "R" not in point.values:
            self.residual_evaluations += 1
            YLambda = self._Y_int(point) @ self._Lambda(point)
            F_adm = self._F_adm(point)
            if self.n_rig == 0:
                # every pair is compliant: the residual rows are the pairs in their own order
                parts = [Fourier.coefficients_to_RI(point.state.Q_rel + YLambda - F_adm)]
            else:
                R_J = point.state.Q_rel + YLambda[:, self.J] - F_adm[:, self.J]
                R_rig = YLambda[:, self.rig] - F_adm[:, self.rig]
                parts = [Fourier.coefficients_to_RI(R_J), Fourier.coefficients_to_RI(R_rig)]
            if self.n_a > 0:
                amplitude_rows = (0.5 * self.n_time_samples * point.state.a
                                  - np.abs(self._control_response(point)))
                parts.append(amplitude_rows.reshape(-1, 1))
            point.values["R"] = np.concatenate(parts)
        return point.values["R"]

    def _dLambda_J_dQ_RI(self, point):
        n = 2 * self.Nh * self.n_J
        dLambda = np.zeros((n, n))
        for k, (joint, joint_point, index) in enumerate(
                zip(self.joints, self._joint_points(point), self._joint_RI)):
            if k == 0:
                dLambda[np.ix_(index, index)] = joint.dforce_dQ_RI(joint_point)
            else:
                dLambda[np.ix_(index, index)] += joint.dforce_dQ_RI(joint_point)
        return dLambda

    def jacobian(self, x) -> np.ndarray:
        """dR/dX with X = x without omega, real (n_unknowns, n_unknowns)."""
        point = self._point(x)
        J, rig = self.J, self.rig
        n_J_RI, n_rig_RI = 2 * self.Nh * self.n_J, 2 * self.Nh * self.n_rig
        dLambda_J_dQ = self._dLambda_J_dQ_RI(point) if self.n_J > 0 else np.zeros((0, 0))
        Y_JJ, Y_Jrig, Y_rigJ, Y_rigrig = self._Y_int_RI(point)
        # Lambda^J depends on Lambda^rig only through F_adm (DLFT):
        # dLambda^J/dLambda^rig = dLambda^J/dF_adm dF_adm/dLambda^rig = -dLambda^J/dF_adm Y^J,rig
        dLambda_J_dFadm = (self.joints[0].dforce_dFadm_RI(self._joint_points(point)[0])
                           if self.coupled_joints and self.n_rig > 0 else None)
        dLambda_J_dLambda_rig = (np.zeros((n_J_RI, n_rig_RI)) if dLambda_J_dFadm is None
                                 else -dLambda_J_dFadm @ Y_Jrig)
        interface_block = np.block([
            [eye(n_J_RI) + Y_JJ @ dLambda_J_dQ, Y_Jrig + Y_JJ @ dLambda_J_dLambda_rig],
            [Y_rigJ @ dLambda_J_dQ, Y_rigrig + Y_rigJ @ dLambda_J_dLambda_rig]])
        if self.n_a == 0:
            return interface_block

        load = self._load(point)                                                   # (1, n_in, 1)
        dY_da = self._dY_da(point)                                                 # (n_a, 1, n_out, n_in)
        # amplitude columns of R^J, R^rig: d(Y_int Lambda - F_adm)/da^s = -B dY/da^s (F^ext - B_f^T Lambda)
        dG_da = -(self.B @ dY_da @ load)                                           # (n_a, 1, n_int, 1)
        amplitude_columns = np.hstack([
            np.concatenate((Fourier.coefficients_to_RI(dG_da[s][:, J]),
                            Fourier.coefficients_to_RI(dG_da[s][:, rig])))
            for s in range(self.n_a)])

        # amplitude rows: d(-|Q_c|) = -(Re u Re dQ_c + Im u Im dQ_c), u = Q_c/|Q_c|
        phasor = self._unit_phasor(self._control_response(point))                 # (n_a,)
        SY = self._Y(point)[:, self.control_rows, :]                              # (1, n_a, n_in)
        dQc_dLambda_J = block_diag_stack_to_RI(-SY @ self.B_f_J.T)                # Q_c is linear in Lambda
        dQc_dLambda_rig = block_diag_stack_to_RI(-SY @ self.B_f_rig.T)

        def magnitude_rows(dQc_RI):
            return -(phasor.real[:, None] * dQc_RI[:self.n_a] + phasor.imag[:, None] * dQc_RI[self.n_a:])

        rows_Q = magnitude_rows(dQc_dLambda_J @ dLambda_J_dQ)
        rows_rig = magnitude_rows(dQc_dLambda_rig + dQc_dLambda_J @ dLambda_J_dLambda_rig)
        # dQ^s_c/da^s': only s' = s is nonzero (block-diagonal dY/da); entry [s', s]
        dQc_da = (dY_da[:, :, self.control_rows, :] @ load)[:, 0, :, 0]
        rows_a = (0.5 * self.n_time_samples * eye(self.n_a)
                  - (phasor.conj()[:, None] * dQc_da.T).real)
        return np.block([[interface_block, amplitude_columns],
                         [rows_Q, rows_rig, rows_a]])

    def dR_domega(self, x) -> np.ndarray:
        """dR/domega, real (n_unknowns, 1)."""
        point = self._point(x)
        # the force is evaluated first: DLFT derives dLambda^J/domega from its contact mask
        Lambda = self._Lambda(point)
        dLambda = np.zeros((self.Nh, self.n_int, 1), dtype=complex)                # Lambda^rig: independent of omega
        if self.n_J > 0:
            dLambda_J = np.zeros((self.Nh, self.n_J, 1), dtype=complex)
            for k, (joint, joint_point, positions) in enumerate(
                    zip(self.joints, self._joint_points(point), self.joint_positions)):
                d_RI = joint.dforce_domega_RI(joint_point)
                half = len(d_RI) // 2
                d = (d_RI[:half] + 1j * d_RI[half:]).reshape(self.Nh, len(positions), 1)
                if k == 0:
                    dLambda_J[:, positions] = d
                else:
                    dLambda_J[:, positions] += d
            dLambda[:, self.J] = dLambda_J
        dY = self._dY_domega(point)
        dG = self.B @ dY @ (self.B_f.T @ Lambda - self.F_ext) + self._Y_int(point) @ dLambda
        parts = [Fourier.coefficients_to_RI(dG[:, self.J]), Fourier.coefficients_to_RI(dG[:, self.rig])]
        if self.n_a > 0:
            phasor = self._unit_phasor(self._control_response(point))
            dQc_domega = (dY[:, self.control_rows, :] @ (self.F_ext - self.B_f.T @ Lambda)
                          - self._Y(point)[:, self.control_rows, :] @ self.B_f.T @ dLambda)[0, :, 0]
            parts.append(-(phasor.conj() * dQc_domega).real.reshape(-1, 1))
        return np.concatenate(parts)

    # --- start states and continuation support ---

    def free_relative_response(self, omega, a=None) -> np.ndarray:
        """F^adm = B Y(n omega) F^ext over all pairs at the amplitudes a (default: the
        reference amplitudes), (Nh, n_int, 1): the relative displacement of the uncoupled
        substructures under the external force."""
        return self._F_adm(self._point(self.pack(self.state(omega, a=a)))).copy()

    def linear_state(self, omega, stiffness=None, damping=None, amplitudes=None) -> State:
        """Solution for a linear joint law Lambda^J_n = (K + i n omega C) Q^rel_n; the residual
        is then linear and solved harmonic by harmonic. K and C may be diagonal vectors or
        (n_J, n_J) matrices.

        Amplitude-dependent substructures: the admittance is evaluated at amplitudes
        (default: the reference amplitudes); the returned amplitudes are (2/N_t) |Q_c| of
        the linear solution."""
        self._activate()

        def matrix(values):
            if values is None:
                return np.zeros((self.n_J, self.n_J))
            result = np.asarray(values, dtype=float)
            if result.ndim == 1:
                result = np.diag(result)
            if result.shape != (self.n_J, self.n_J) or not np.all(np.isfinite(result)):
                raise ValueError("Joint matrices must be finite and of size (n_J, n_J)")
            return result

        J, rig = self.J, self.rig
        start = self.state(omega, a=amplitudes)
        point = self._point(self.pack(start))
        impedance = (matrix(stiffness)
                     + 1j * np.asarray(Fourier.harmonics)[:, None, None] * omega * matrix(damping))
        top = np.concatenate((eye(self.n_J) + self._Y_int_block(point, J, J) @ impedance,
                              self._Y_int_block(point, J, rig)), axis=2)
        bottom = np.concatenate((self._Y_int_block(point, rig, J) @ impedance,
                                 self._Y_int_block(point, rig, rig)), axis=2)
        F_adm = self._F_adm(point)
        solution = np.linalg.solve(np.concatenate((top, bottom), axis=1),
                                   np.concatenate((F_adm[:, J], F_adm[:, rig]), axis=1))
        Q_J, Lambda_rig = solution[:, :self.n_J], solution[:, self.n_J:]

        a = start.a
        if self.n_a > 0:
            # Q_c of the linear solution, with the linearized multipliers
            Lambda = np.zeros((self.Nh, self.n_int, 1), dtype=complex)
            Lambda[:, J] = impedance @ Q_J
            Lambda[:, rig] = Lambda_rig
            Q_c = (self._Y(point) @ (self.F_ext - self.B_f.T @ Lambda))[0, self.control_rows, 0]
            a = 2.0 / self.n_time_samples * np.abs(Q_c)
        return State(Q_J, Lambda_rig, a, float(omega))

    def coordinate_scale(self, x, x_reference, relative_state_step, frequency_scale) -> np.ndarray:
        """Continuation scale of every unknown: relative_state_step times the block norm of
        x (at least that of x_reference), and frequency_scale for omega."""
        floor = np.sqrt(np.finfo(float).eps)
        end_J = 2 * self.Nh * self.n_J
        end_rig = end_J + 2 * self.Nh * self.n_rig
        end_a = end_rig + self.n_a

        def block_scale(start, end):
            return relative_state_step * max(norm(x[start:end]), norm(x_reference[start:end]), floor)

        scale = np.empty(self.n_unknowns + 1)
        scale[:end_J] = block_scale(0, end_J)
        scale[end_J:end_rig] = block_scale(end_J, end_rig)
        scale[end_rig:end_a] = block_scale(end_rig, end_a)
        scale[-1] = frequency_scale
        return scale

    # --- recovery ---

    def interface_force(self, state: State) -> np.ndarray:
        """Interface forces Lambda of all pairs, (Nh, n_int, 1)."""
        return self._Lambda(self._point(self.pack(state))).copy()

    def full_response(self, state: State, dofs=None) -> np.ndarray:
        """Substructure response Y (F^ext - B_f^T Lambda) at the output DoFs dofs (default:
        all), (Nh, |dofs|, 1)."""
        point = self._point(self.pack(state))
        dofs = np.arange(self.substructures.n_dofs_out) if dofs is None else np.atleast_1d(dofs)
        Y = self.substructures.frf(state.omega, Fourier.harmonics, dofs, self.in_dofs,
                                   self._amplitudes(state.a))
        return Y @ self._load(point)


class _Point:
    """One evaluation point: the unpacked state and the values computed at it."""

    def __init__(self, problem: FBSProblem, x):
        self.x = np.array(x, dtype=float, copy=True)
        self.state = problem.unpack(self.x)
        self.admittance, _ = problem._admittance(self.state.omega, self.state.a)
        self.values = {}
