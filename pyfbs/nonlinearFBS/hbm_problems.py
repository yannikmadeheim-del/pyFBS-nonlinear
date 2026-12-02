import numpy as np
from numpy import eye
from numpy.linalg import norm

from .frequency_domain import (Fourier, Fourier_Real, FourierOmegaPoint, ExtendedOmegaPoint,
                               block_diag_stack_to_RI)
from .frf_provider import FRFProvider
from .nonlinear_method import NonlinearMethod, DLFTContact, DLFTContactAFT
from .finite_difference import FiniteDifferenceJacobian


class FBSProblem:
    """
    HBM problem for Frequency Based Substructuring (FBS).

    Newton unknown: Q_rel — interface DOFs, size n_int = fbs.B_coupling.shape[0].
    All frequency-domain operators are kept as per-harmonic stacks: the
    admittance Y is (Nh, d_total, d_total), the interface admittance
    Y_r = B Y B^T is (Nh, n_int, n_int). Dense matrices are only assembled
    at interface size for the Newton solver.

    Residual:  R = Q_rel + Y_r F_nl - F_adm,      F_adm = B Y F_ext
    Jacobian:  J = I + (Y_r)_RI J_nl_RI
    dR/dω:     B dY (B^T F_nl - F_ext) + Y_r dF_nl/dω   (complex, then to RI)
    """

    def __init__(self, fbs, frf_provider: FRFProvider, method: NonlinearMethod, finite_difference=None):
        """
        :param fbs: FBS_System subclass supplying B_coupling, external_term and
            (with AFT) the interface force law + Jacobians. If the channel and
            impact grids differ (rectangular Y), it additionally supplies
            B_coupling_f; otherwise B_coupling serves both roles.
        :param frf_provider: FRFProvider with frf_type='receptance' (enforced);
            its n_dofs must match the B_coupling column count.
        :param method: NonlinearMethod (AFT / DLFTContact / DLFTContactAFT);
            method.bind(self) lets the DLFT methods read the admittance caches.
        :param finite_difference: None for analytic Jacobians; ForwardDifference/CentralDifference
            for Residual-Jacobian evaluations through finite differences
        """
        self.ode = fbs
        self.frf_provider = frf_provider
        self.method = method
        self.finite_difference = finite_difference
        if self.finite_difference is not None:
            self.FD = FiniteDifferenceJacobian(self.compute_residue_RI, self.finite_difference)

        # The residual R = Q_rel + Y_r F_nl - F_adm lives in displacements, so
        # the provider must synthesize receptance; mobility/accelerance would
        # silently solve a different (wrong) problem.
        frf_type = getattr(frf_provider, "frf_type", "receptance")
        if frf_type != "receptance":
            raise ValueError(
                f"FBSProblem requires an FRF provider with frf_type='receptance', "
                f"got '{frf_type}'. Non-receptance synthesis is meant for "
                f"standalone FRF evaluation, not for the FBS solver.")

        self.d_int = fbs.B_coupling.shape[0]        # n_int: interface DOFs, from the Boolean matrix
        # Compatibility acts on displacements (outputs), equilibrium on forces
        # (inputs) -- B_c = B*Tu and B_e = B*Tf. They coincide only when the
        # channel and impact grids are collocated, which is the usual case.
        B_c_full = fbs.B_coupling
        B_e_full = getattr(fbs, "B_coupling_f", B_c_full)
        self.d_total = getattr(frf_provider, "n_dofs_out", frf_provider.n_dofs)
        d_in         = getattr(frf_provider, "n_dofs_in",  frf_provider.n_dofs)
        Nh = Fourier.number_of_harmonics
        self.complex_dimension = Nh * self.d_int
        self.real_dimension    = 2 * self.complex_dimension
        omega_ref = float(getattr(fbs, 'omega_ref', 1.0))
        self.Dscale = np.ones(self.real_dimension + 1)
        self.Dscale[-1] = omega_ref

        external_ts = fbs.external_term(Fourier.adimensional_time_samples)
        self.external_term = Fourier_Real.new_from_time_series(external_ts)
        F_ext_full = self.external_term.coefficients         # (Nh, d_in, 1)

        # the Boolean matrices and the FRF data must agree on the DOF counts
        assert B_c_full.shape[1] == self.d_total, (
            f"B_coupling has {B_c_full.shape[1]} columns but the provider "
            f"exposes {self.d_total} output DOFs")
        assert B_e_full.shape[1] == d_in, (
            f"B_coupling_f has {B_e_full.shape[1]} columns but the provider "
            f"exposes {d_in} input DOFs")

        # Outputs: only the interface rows are ever read (B_c weights them).
        # Inputs: interface columns plus wherever the excitation acts.
        self.out_dofs = np.nonzero(np.any(B_c_full != 0.0, axis=0))[0]
        idof_f = np.nonzero(np.any(B_e_full != 0.0, axis=0))[0]
        xdof   = np.nonzero(np.any(F_ext_full[:, :, 0] != 0.0, axis=0))[0]
        self.in_dofs  = np.union1d(idof_f, xdof)                         # sorted unique
        self.all_dofs = np.arange(self.d_total)
        self.B     = B_c_full[:, self.out_dofs]                          # (n_int, n_out)
        self.B_f   = B_e_full[:, self.in_dofs]                           # (n_int, n_in)
        self.F_ext = F_ext_full[:, self.in_dofs, :]                      # (Nh, n_in, 1)

        self.method.bind(self)

    def linear_initialization(self, omega, joint_stiffness, joint_damping=None):
        """Seed a fixed-frequency solve with the linearized joint response.

        Stiffness/damping may be diagonal vectors or interface-sized matrices.
        Coefficients use the same unnormalised FFT convention as the residual.
        This evaluates only FRFs, never their frequency derivatives.
        """
        def matrix(values):
            result = np.asarray(values, dtype=float)
            if result.ndim == 1:
                result = np.diag(result)
            if result.shape != (self.d_int, self.d_int) or not np.all(np.isfinite(result)):
                raise ValueError("Joint matrices must be finite and interface-sized")
            return result
        stiffness = matrix(joint_stiffness)
        damping = np.zeros_like(stiffness) if joint_damping is None else matrix(joint_damping)
        point = FourierOmegaPoint.zero_amplitude(self.d_int, float(omega))
        admittance = self._get_Yr(point)
        impedance = stiffness + 1j * np.asarray(Fourier.harmonics)[:, None, None] * omega * damping
        coefficients = np.linalg.solve(
            np.eye(self.d_int) + admittance @ impedance, self._get_Fadm(point))
        return FourierOmegaPoint(Fourier(coefficients), float(omega))

    def _get_FRF(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.Y_cache is None:
            x.Y_cache = self.frf_provider.compute_FRF(
                x.omega, Fourier.harmonics, self.out_dofs, self.in_dofs
            )                                                   # (Nh, n_out, n_in)
        return x.Y_cache

    def _get_BY(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.BY_cache is None:
            x.BY_cache = self.B @ self._get_FRF(x)          # (Nh, n_int, d_total)
        return x.BY_cache

    def _get_Yr(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.Yr_cache is None:
            x.Yr_cache = self._get_BY(x) @ self.B_f.T       # (Nh, n_int, n_int)
        return x.Yr_cache

    def _get_Fadm(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.Fext_admr_cache is None:
            x.Fext_admr_cache = self._get_BY(x) @ self.F_ext   # (Nh, n_int, 1)
        return x.Fext_admr_cache

    def _get_Fext(self, x: FourierOmegaPoint) -> np.ndarray:
        """External force coefficients on the input DoFs, (Nh, n_in, 1).

        Read through a getter so that a problem whose effective excitation
        depends on the state can supply it per point."""
        return self.F_ext

    def _get_BYBT_RI(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.BYBT_RI_cache is None:
            x.BYBT_RI_cache = block_diag_stack_to_RI(self._get_Yr(x))
        return x.BYBT_RI_cache

    def _get_dY(self, x: FourierOmegaPoint) -> np.ndarray:
        if x.dY_cache is None:
            x.dY_cache = self.frf_provider.compute_FRF_derivative(
                x.omega, Fourier.harmonics, self.out_dofs, self.in_dofs, self._get_FRF(x))
        return x.dY_cache

    def compute_residue_RI(self, x: FourierOmegaPoint) -> np.ndarray:
        Q_rel = x.fourier.coefficients                                  # (Nh, n_int, 1)
        Fnl   = self.method.compute_F_int(x, self.ode).reshape(Q_rel.shape)
        R     = Q_rel + self._get_Yr(x) @ Fnl - self._get_Fadm(x)       # per harmonic
        return np.concatenate((R.real.reshape(-1, 1), R.imag.reshape(-1, 1)))

    def compute_jacobian_of_residue_RI(self, x: FourierOmegaPoint) -> np.ndarray:
        if self.finite_difference is not None:
            dR_RI = self.FD.wrt_coefficients(x)
        else:
            J_nl_RI = self.method.compute_J_int_RI(x, self.ode)
            dR_RI = eye(self.real_dimension) + self._get_BYBT_RI(x) @ J_nl_RI
        return dR_RI

    def compute_derivative_wrt_omega_RI(self, x: FourierOmegaPoint) -> np.ndarray:
        if self.finite_difference is not None:
            dR_RI = self.FD.wrt_omega(x)
        else:
            Fnl = self.method.compute_F_int(x, self.ode).reshape(
                Fourier.number_of_harmonics, self.d_int, 1)
            BdY = self.B @ self._get_dY(x)                                  # (Nh, n_int, d_total)
            dF_nl_dw_RI = self.method.compute_dF_int_domega_RI(x, self.ode)
            # reinterpret the RI vector [Re; Im] as a complex per-harmonic stack
            dF_nl_dw = (dF_nl_dw_RI[:self.complex_dimension]
                        + 1j * dF_nl_dw_RI[self.complex_dimension:]).reshape(Fnl.shape)
            dR = BdY @ (self.B_f.T @ Fnl - self.F_ext) + self._get_Yr(x) @ dF_nl_dw
            dR_RI = np.concatenate((dR.real.reshape(-1, 1), dR.imag.reshape(-1, 1)))
        return dR_RI

    def compute_full_response(self, fourier: Fourier, omega: float) -> Fourier:
        """Post-processing: full response for all d_total DOFs from a converged x_r.

        Uses Y[all_dofs, in_dofs] (one extra provider call, once per converged point)
        so every physical DOF is recovered while the Newton loop stays reduced.
        """
        x   = FourierOmegaPoint(fourier, omega)
        Fnl = self.method.compute_F_int(x, self.ode).reshape(
            Fourier.number_of_harmonics, self.d_int, 1)
        Y_full = self.frf_provider.compute_FRF(
            omega, Fourier.harmonics, self.all_dofs, self.in_dofs)     # (Nh, d_total, n_in)
        Q_full = Y_full @ (self.F_ext - self.B_f.T @ Fnl)             # (Nh, d_total, 1)
        return Fourier(Q_full)


class _CompliantPairView:
    """What an interface method sees of FBSProblem_inc_rigid: the compliant
    pairs as the whole interface. For them, the rigid interface forces act as
    additional external forces on the substructures, so the method's residual
    form Q^rel + Y_r Lambda - F_adm holds with
        Y_r   = L^J B Y B^T L^J,T,
        F_ext = F^ext - B^T L^rig,T Lambda^rig,   F_adm = L^J B Y F_ext.
    """

    def __init__(self, problem):
        self._problem = problem
        self.ode = problem.ode
        self.d_int = problem.n_J
        self.B = problem.B[problem.compliant_pairs]          # (n_J, n_out)
        self.B_f = problem.B_f[problem.compliant_pairs]      # (n_J, n_in)

    def _get_FRF(self, x):
        return self._problem._get_FRF(x)

    def _get_dY(self, x):
        return self._problem._get_dY(x)

    def _get_Yr(self, x):
        pairs = self._problem.compliant_pairs
        return self._problem._get_Y_int_block(x, pairs, pairs)

    def _get_Fext(self, x):
        return self._problem._get_Fext_with_rigid(x)

    def _get_Fadm(self, x):
        return self.B @ self._problem._get_FRF(x) @ self._get_Fext(x)


class FBSProblem_inc_rigid:
    """
    HBM problem for FBS with compliant and rigid interface pairs.

    The rows of the Boolean matrix (interface pairs) are split into compliant
    pairs J, which carry a joint law, and rigid pairs, whose relative
    displacement is zero and whose Lagrange multipliers are unknowns:
        Lambda_n = L^J,T Lambda^J_n(Q^rel,J, omega) + L^rig,T Lambda^rig_n.
    Newton unknown: ExtendedOmegaPoint(Q^rel,J, Lambda^rig, amplitudes, omega),
    real vector [Re Q^J; Im Q^J; Re Lambda^rig; Im Lambda^rig; a; omega].

    Residual per harmonic n, with G_n = B Y(n omega) B^T Lambda_n - F_adm_n:
        R^J_n   = Q^rel,J_n + L^J G_n
        R^rig_n = L^rig G_n
    The interface method computes Lambda^J on the compliant pairs only
    (_CompliantPairView); its joint law is defined on the n_J compliant pairs.
    Without compliant pairs, method may be None (rigid coupling, LM-FBS).

    Amplitude-dependent substructures (provider with n_amplitudes > 0, e.g. a
    BlockDiagonalFRF with an AmplitudeFRFProvider): the physical amplitudes a^s
    at the control DoFs are additional unknowns, each with the amplitude
    equation (N_t/2) a^s - |Q^s_c,1| = 0 (scaled by N_t/2, so that all rows
    are Fourier-coefficient sized). First harmonic only; DLFT is not allowed,
    because its prediction contains the admittance and would depend on a.
    """

    def __init__(self, fbs, frf_provider: FRFProvider, method: NonlinearMethod = None, rigid_pairs=()):
        """
        :param fbs: FBSSetup subclass with B_coupling and external_term; for the
            method it also supplies the joint law on the compliant pairs.
        :param frf_provider: receptance provider, e.g. BlockDiagonalFRF.
        :param method: interface method acting on the compliant pairs.
        :param rigid_pairs: row indices of B_coupling that are coupled rigidly;
            all other rows are compliant.
        """
        self.ode = fbs
        self.frf_provider = frf_provider
        self.method = method

        frf_type = getattr(frf_provider, "frf_type", "receptance")
        if frf_type != "receptance":
            raise ValueError(f"FBSProblem_inc_rigid requires frf_type='receptance', got '{frf_type}'")

        self.n_int = fbs.B_coupling.shape[0]
        requested = np.asarray(rigid_pairs, dtype=int).reshape(-1)
        self.rigid_pairs = np.unique(requested)
        if (len(self.rigid_pairs) != len(requested) or np.any(self.rigid_pairs < 0)
                or np.any(self.rigid_pairs >= self.n_int)):
            raise ValueError(f"rigid_pairs must be distinct row indices of B_coupling in [0, {self.n_int})")
        self.compliant_pairs = np.setdiff1d(np.arange(self.n_int), self.rigid_pairs)
        self.n_J, self.n_rig = len(self.compliant_pairs), len(self.rigid_pairs)
        self.n_a = int(getattr(frf_provider, "n_amplitudes", 0))

        if self.n_J > 0 and method is None:
            raise ValueError("Compliant pairs need an interface method")
        if self.n_a > 0 and list(Fourier.harmonics) != [1]:
            raise ValueError("Amplitude-dependent substructures require harmonics = [1], "
                             f"got {list(Fourier.harmonics)}")
        if self.n_a > 0 and isinstance(method, (DLFTContact, DLFTContactAFT)):
            raise ValueError("DLFT cannot be combined with amplitude-dependent substructures")

        B_c_full = fbs.B_coupling
        B_e_full = getattr(fbs, "B_coupling_f", B_c_full)
        self.d_total = getattr(frf_provider, "n_dofs_out", frf_provider.n_dofs)
        d_in = getattr(frf_provider, "n_dofs_in", frf_provider.n_dofs)
        Nh = Fourier.number_of_harmonics
        self.real_dimension = 2 * Nh * (self.n_J + self.n_rig) + self.n_a
        self.Dscale = np.ones(self.real_dimension + 1)
        self.Dscale[-1] = float(getattr(fbs, 'omega_ref', 1.0))

        external_ts = fbs.external_term(Fourier.adimensional_time_samples)
        self.external_term = Fourier_Real.new_from_time_series(external_ts)
        F_ext_full = self.external_term.coefficients                     # (Nh, d_in, 1)

        assert B_c_full.shape[1] == self.d_total, (
            f"B_coupling has {B_c_full.shape[1]} columns but the provider exposes {self.d_total} output DOFs")
        assert B_e_full.shape[1] == d_in, (
            f"B_coupling_f has {B_e_full.shape[1]} columns but the provider exposes {d_in} input DOFs")

        # outputs: the interface rows and the control DoFs of the amplitude-dependent substructures
        control_dofs = np.asarray(getattr(frf_provider, "control_dofs", []), dtype=int)
        self.out_dofs = np.union1d(np.nonzero(np.any(B_c_full != 0.0, axis=0))[0], control_dofs)
        self.control_rows = np.searchsorted(self.out_dofs, control_dofs)   # rows of Q_c within out_dofs
        idof_f = np.nonzero(np.any(B_e_full != 0.0, axis=0))[0]
        xdof = np.nonzero(np.any(F_ext_full[:, :, 0] != 0.0, axis=0))[0]
        self.in_dofs = np.union1d(idof_f, xdof)
        self.all_dofs = np.arange(self.d_total)
        self.B = B_c_full[:, self.out_dofs]                              # (n_int, n_out)
        self.B_f = B_e_full[:, self.in_dofs]                             # (n_int, n_in)
        self.F_ext = F_ext_full[:, self.in_dofs, :]                      # (Nh, n_in, 1)

        self.compliant_view = _CompliantPairView(self)
        if method is not None:
            self.method.bind(self.compliant_view)

    # --- frequency-domain operators, cached on the point ---

    def _amplitude_arguments(self, x):
        """Keyword arguments of the provider queries: the amplitudes, if any."""
        return {"amplitudes": x.amplitudes} if self.n_a > 0 else {}

    def _get_FRF(self, x):
        if x.Y_cache is None:
            x.Y_cache = self.frf_provider.compute_FRF(
                x.omega, Fourier.harmonics, self.out_dofs, self.in_dofs,
                **self._amplitude_arguments(x))                                   # (Nh, n_out, n_in)
        return x.Y_cache

    def _get_dY(self, x):
        """dY/domega, at fixed amplitudes."""
        if x.dY_cache is None:
            x.dY_cache = self.frf_provider.compute_FRF_derivative(
                x.omega, Fourier.harmonics, self.out_dofs, self.in_dofs, self._get_FRF(x),
                **self._amplitude_arguments(x))
        return x.dY_cache

    def _get_dY_da(self, x):
        """dY/da^s at fixed omega for every amplitude, (N_a, Nh, n_out, n_in)."""
        if x.dY_da_cache is None:
            x.dY_da_cache = self.frf_provider.compute_FRF_derivative_amplitude(
                x.omega, Fourier.harmonics, self.out_dofs, self.in_dofs, x.amplitudes)
        return x.dY_da_cache

    def _get_BY(self, x):
        if x.BY_cache is None:
            x.BY_cache = self.B @ self._get_FRF(x)                                # (Nh, n_int, n_in)
        return x.BY_cache

    def _get_Y_int(self, x):
        """Interface admittance B Y B^T over all pairs, (Nh, n_int, n_int)."""
        if x.Yr_cache is None:
            x.Yr_cache = self._get_BY(x) @ self.B_f.T
        return x.Yr_cache

    def _get_Y_int_block(self, x, rows, cols):
        """Projected interface admittance, e.g. L^J B Y B^T L^rig,T for
        rows = compliant_pairs, cols = rigid_pairs."""
        return self._get_Y_int(x)[:, rows[:, None], cols[None, :]]

    def _get_Fadm(self, x):
        """Free relative excitation response B Y F_ext over all pairs, (Nh, n_int, 1)."""
        if x.Fext_admr_cache is None:
            x.Fext_admr_cache = self._get_BY(x) @ self.F_ext
        return x.Fext_admr_cache

    def _get_Fext_with_rigid(self, x):
        """External force plus the rigid interface forces, F^ext - B^T L^rig,T Lambda^rig, (Nh, n_in, 1)."""
        return self.F_ext - self.B_f[self.rigid_pairs].T @ x.lambda_rig.coefficients

    def _get_Lambda(self, x):
        """Lagrange multipliers of all pairs, L^J,T Lambda^J + L^rig,T Lambda^rig, (Nh, n_int, 1)."""
        Nh = Fourier.number_of_harmonics
        Lambda = np.zeros((Nh, self.n_int, 1), dtype=complex)
        if self.n_J > 0:
            Lambda[:, self.compliant_pairs] = self.method.compute_F_int(x, self.ode).reshape(Nh, self.n_J, 1)
        Lambda[:, self.rigid_pairs] = x.lambda_rig.coefficients
        return Lambda

    def _get_load(self, x):
        """Total first-harmonic load on the substructures, F^ext - B^T Lambda, (Nh, n_in, 1)."""
        return self.F_ext - self.B_f.T @ self._get_Lambda(x)

    def _get_control_response(self, x):
        """Response at the control DoFs, Q^s_c,1, complex, (N_a,)."""
        return (self._get_FRF(x) @ self._get_load(x))[0, self.control_rows, 0]

    @staticmethod
    def _unit_phasor(Q):
        """Q/|Q|, set to 0 where Q = 0 (zero response at the control DoF)."""
        magnitude = np.abs(Q)
        phasor = np.zeros_like(Q)
        nonzero = magnitude > 0
        phasor[nonzero] = Q[nonzero] / magnitude[nonzero]
        return phasor

    # --- residual and Jacobian ---

    def compute_residue_RI(self, x: ExtendedOmegaPoint) -> np.ndarray:
        G = self._get_Y_int(x) @ self._get_Lambda(x) - self._get_Fadm(x)         # (Nh, n_int, 1)
        R_J = x.fourier.coefficients + G[:, self.compliant_pairs]
        R_rig = G[:, self.rigid_pairs]
        parts = [Fourier.coefficients_to_RI(R_J), Fourier.coefficients_to_RI(R_rig)]
        if self.n_a > 0:
            amplitude_rows = (0.5 * Fourier.number_of_time_samples * x.amplitudes
                              - np.abs(self._get_control_response(x)))
            parts.append(amplitude_rows.reshape(-1, 1))
        return np.concatenate(parts)

    def compute_jacobian_of_residue_RI(self, x: ExtendedOmegaPoint) -> np.ndarray:
        J, rig = self.compliant_pairs, self.rigid_pairs
        Nh = Fourier.number_of_harmonics
        J_nl = (self.method.compute_J_int_RI(x, self.ode) if self.n_J > 0
                else np.zeros((0, 0)))                                            # dLambda^J/dQ^rel,J
        Y_JJ = block_diag_stack_to_RI(self._get_Y_int_block(x, J, J))
        Y_Jrig = block_diag_stack_to_RI(self._get_Y_int_block(x, J, rig))
        Y_rigJ = block_diag_stack_to_RI(self._get_Y_int_block(x, rig, J))
        Y_rigrig = block_diag_stack_to_RI(self._get_Y_int_block(x, rig, rig))
        # Lambda^J depends on Lambda^rig only through F_adm (DLFT):
        # dLambda^J/dLambda^rig = dLambda^J/dF_adm dF_adm/dLambda^rig = -dLambda^J/dF_adm Y^J,rig
        J_Fadm = self.method.compute_J_int_wrt_Fadm_RI(x, self.ode) if self.n_J > 0 else None
        dLambda_J_dLambda_rig = (np.zeros((2 * Nh * self.n_J, 2 * Nh * self.n_rig)) if J_Fadm is None
                                 else -J_Fadm @ Y_Jrig)
        interface_block = np.block([[eye(2 * Nh * self.n_J) + Y_JJ @ J_nl, Y_Jrig + Y_JJ @ dLambda_J_dLambda_rig],
                                    [Y_rigJ @ J_nl, Y_rigrig + Y_rigJ @ dLambda_J_dLambda_rig]])
        if self.n_a == 0:
            return interface_block

        load = self._get_load(x)                                                  # (1, n_in, 1)
        dY_da = self._get_dY_da(x)                                                # (N_a, 1, n_out, n_in)
        # amplitude columns of R^J, R^rig: dG/da^s = -B dY/da^s (F^ext - B^T Lambda)
        dG_da = -(self.B @ dY_da @ load)                                          # (N_a, 1, n_int, 1)
        amplitude_columns = np.hstack([
            np.concatenate((Fourier.coefficients_to_RI(dG_da[s][:, J]),
                            Fourier.coefficients_to_RI(dG_da[s][:, rig])))
            for s in range(self.n_a)])

        # amplitude rows: d(-|Q_c|) = -(Re u Re dQ_c + Im u Im dQ_c), u = Q_c/|Q_c|
        phasor = self._unit_phasor(self._get_control_response(x))                 # (N_a,)
        SY = self._get_FRF(x)[:, self.control_rows, :]                            # (1, N_a, n_in)
        dQc_dLambda_J = block_diag_stack_to_RI(-SY @ self.B_f[J].T)               # Q_c is linear in Lambda
        dQc_dLambda_rig = block_diag_stack_to_RI(-SY @ self.B_f[rig].T)

        def magnitude_rows(dQc_RI):
            return -(phasor.real[:, None] * dQc_RI[:self.n_a] + phasor.imag[:, None] * dQc_RI[self.n_a:])

        rows_QJ = magnitude_rows(dQc_dLambda_J @ J_nl)
        rows_rig = magnitude_rows(dQc_dLambda_rig + dQc_dLambda_J @ dLambda_J_dLambda_rig)
        # dQ^s_c/da^s': only s' = s is nonzero (block-diagonal dY/da); entry [s', s]
        dQc_da = (dY_da[:, :, self.control_rows, :] @ load)[:, 0, :, 0]
        rows_a = (0.5 * Fourier.number_of_time_samples * eye(self.n_a)
                  - (phasor.conj()[:, None] * dQc_da.T).real)
        return np.block([[interface_block, amplitude_columns],
                         [rows_QJ, rows_rig, rows_a]])

    def compute_derivative_wrt_omega_RI(self, x: ExtendedOmegaPoint) -> np.ndarray:
        Nh = Fourier.number_of_harmonics
        # the force is evaluated first: DLFT derives dLambda^J/domega from its contact mask
        Lambda = self._get_Lambda(x)
        dLambda = np.zeros((Nh, self.n_int, 1), dtype=complex)                    # Lambda^rig: independent of omega
        if self.n_J > 0:
            dLambda_J_RI = self.method.compute_dF_int_domega_RI(x, self.ode)
            half = len(dLambda_J_RI) // 2
            dLambda[:, self.compliant_pairs] = (dLambda_J_RI[:half] + 1j * dLambda_J_RI[half:]).reshape(
                Nh, self.n_J, 1)
        dG = (self.B @ self._get_dY(x) @ (self.B_f.T @ Lambda - self.F_ext)
              + self._get_Y_int(x) @ dLambda)
        parts = [Fourier.coefficients_to_RI(dG[:, self.compliant_pairs]),
                 Fourier.coefficients_to_RI(dG[:, self.rigid_pairs])]
        if self.n_a > 0:
            phasor = self._unit_phasor(self._get_control_response(x))
            dQc_dw = (self._get_dY(x)[:, self.control_rows, :] @ (self.F_ext - self.B_f.T @ Lambda)
                      - self._get_FRF(x)[:, self.control_rows, :] @ self.B_f.T @ dLambda)[0, :, 0]
            parts.append(-(phasor.conj() * dQc_dw).real.reshape(-1, 1))
        return np.concatenate(parts)

    # --- continuation support ---

    def zero_initialization(self, omega):
        return ExtendedOmegaPoint.zero_amplitude(self.n_J, self.n_rig, self.n_a, omega)

    def coordinate_scale(self, point, reference, relative_state_step, frequency_scale):
        """Per-block continuation scales: relative_state_step times the block
        norm of the last accepted point (at least that of the first point),
        and frequency_scale for omega."""
        floor = np.sqrt(np.finfo(float).eps)

        def block_scale(block, reference_block):
            return relative_state_step * max(norm(np.asarray(block)), norm(np.asarray(reference_block)), floor)

        Nh = Fourier.number_of_harmonics
        end_J = 2 * Nh * self.n_J
        end_rig = end_J + 2 * Nh * self.n_rig
        scale = np.empty(self.real_dimension + 1)
        scale[:end_J] = block_scale(point.fourier, reference.fourier)
        scale[end_J:end_rig] = block_scale(point.lambda_rig, reference.lambda_rig)
        scale[end_rig:end_rig + self.n_a] = block_scale(point.amplitudes, reference.amplitudes)
        scale[-1] = frequency_scale
        return scale

    def linear_initialization(self, omega, joint_stiffness=None, joint_damping=None, amplitudes=None):
        """Starting point for a linearized joint law Lambda^J_n = (K + i n omega C) Q^rel,J_n.
        The residual is then linear and is solved harmonic by harmonic.
        K and C may be diagonal vectors or (n_J, n_J) matrices.

        Amplitude-dependent substructures: the admittance is evaluated at the
        start amplitudes (default: the providers' reference_amplitudes); the
        returned amplitudes are (2/N_t) |Q_c| of that linear solution."""
        def matrix(values):
            if values is None:
                return np.zeros((self.n_J, self.n_J))
            result = np.asarray(values, dtype=float)
            if result.ndim == 1:
                result = np.diag(result)
            if result.shape != (self.n_J, self.n_J) or not np.all(np.isfinite(result)):
                raise ValueError("Joint matrices must be finite and of size (n_J, n_J)")
            return result

        J, rig = self.compliant_pairs, self.rigid_pairs
        if self.n_a == 0:
            start_amplitudes = np.zeros(0)
        else:
            start_amplitudes = np.asarray(self.frf_provider.reference_amplitudes if amplitudes is None
                                          else amplitudes, dtype=float).reshape(-1)
        point = ExtendedOmegaPoint(Fourier.zeros(self.n_J), Fourier.zeros(self.n_rig),
                                   start_amplitudes, float(omega))
        impedance = (matrix(joint_stiffness)
                     + 1j * np.asarray(Fourier.harmonics)[:, None, None] * omega * matrix(joint_damping))
        top = np.concatenate((eye(self.n_J) + self._get_Y_int_block(point, J, J) @ impedance,
                              self._get_Y_int_block(point, J, rig)), axis=2)
        bottom = np.concatenate((self._get_Y_int_block(point, rig, J) @ impedance,
                                 self._get_Y_int_block(point, rig, rig)), axis=2)
        F_adm = self._get_Fadm(point)
        solution = np.linalg.solve(np.concatenate((top, bottom), axis=1),
                                   np.concatenate((F_adm[:, J], F_adm[:, rig]), axis=1))
        Q_J, Lambda_rig = solution[:, :self.n_J], solution[:, self.n_J:]

        amplitudes = start_amplitudes
        if self.n_a > 0:
            # Q_c of the linear solution, with the linearized multipliers
            Lambda = np.zeros((Fourier.number_of_harmonics, self.n_int, 1), dtype=complex)
            Lambda[:, J] = impedance @ Q_J
            Lambda[:, rig] = Lambda_rig
            Q_c = (self._get_FRF(point) @ (self.F_ext - self.B_f.T @ Lambda))[0, self.control_rows, 0]
            amplitudes = 2.0 / Fourier.number_of_time_samples * np.abs(Q_c)
        return ExtendedOmegaPoint(Fourier(Q_J), Fourier(Lambda_rig), amplitudes, float(omega))

    # --- post-processing ---

    @staticmethod
    def solution_point(solution_set, index):
        """The converged point number index of a SolutionSet as an ExtendedOmegaPoint."""
        return ExtendedOmegaPoint(solution_set.fourier[index], solution_set.lambda_rig[index],
                                  solution_set.amplitudes[index], solution_set.omega[index])

    def compute_full_response(self, point: ExtendedOmegaPoint):
        """Response of all d_total DoFs and Lagrange multipliers of all pairs
        at a converged point: (Fourier (Nh, d_total, 1), Fourier (Nh, n_int, 1))."""
        x = point.at_omega(point.omega)                                           # fresh caches
        Lambda = self._get_Lambda(x)
        Y_full = self.frf_provider.compute_FRF(x.omega, Fourier.harmonics, self.all_dofs, self.in_dofs,
                                               **self._amplitude_arguments(x))
        return Fourier(Y_full @ (self.F_ext - self.B_f.T @ Lambda)), Fourier(Lambda)

