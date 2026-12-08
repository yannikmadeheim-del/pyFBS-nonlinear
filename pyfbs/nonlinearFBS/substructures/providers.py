"""FRF providers: the admittance Y(n omega) of one uncoupled substructure (or of several,
already assembled), restricted to requested output and input DoFs.

One contract for all providers::

    frf(omega, harmonics, out_dofs, in_dofs, amplitude=None)          -> (Nh, |out|, |in|)
    dfrf_domega(omega, harmonics, out_dofs, in_dofs, amplitude=None)  -> (Nh, |out|, |in|)

out_dofs / in_dofs index the provider's own output (channel) and input (impact) DoFs.
Linear providers ignore ``amplitude``. Amplitude-dependent providers set
``amplitude_dependent = True``, name their ``control_dof`` and ``reference_amplitude``
and add ``dfrf_damplitude``; they exist for harmonics = [1] only.
All providers synthesize receptance (displacement per force).
"""
from abc import ABC, abstractmethod
import warnings

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.linalg import block_diag

from ...mck.mck import Model, _active_static_dofs


def _validate_static_correction(enabled):
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError("static_correction must be True or False")
    return bool(enabled)


def _rigid_mode_mask(angular_eig_freq):
    eigenvalues = np.abs(np.asarray(angular_eig_freq)) ** 2
    tolerance = np.sqrt(np.finfo(float).eps) * np.max(eigenvalues)
    return eigenvalues <= tolerance


def _retained_static_flexibility(omega, phi_out, phi_in, flexible):
    return (phi_out[:, flexible] / np.asarray(omega)[flexible] ** 2) @ phi_in[:, flexible].T


def _residual_matrix(matrix, shape):
    if matrix is None:
        raise ValueError(
            "static_correction=True requires residual_flexibility when only "
            "modal data are supplied; use a model-based constructor to compute it.")
    matrix = np.asarray(matrix)
    if matrix.shape != shape:
        raise ValueError(f"residual_flexibility must have shape {shape}, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("residual_flexibility must contain finite values")
    return matrix.copy()


class _ModelStaticFlexibility:
    """Selected entries of the constrained FE static flexibility; no dense FE inverse."""

    def __init__(self, model, rigid):
        if model.k is None:
            raise ValueError("Static correction requires the physical stiffness matrix k")
        self.dimension = model.eig_vec.shape[0]
        stiffness = sparse.csc_matrix(model.k)
        if stiffness.shape != (self.dimension, self.dimension):
            raise ValueError("Stiffness dimensions must match the physical modal basis")
        self.active = _active_static_dofs(stiffness, model.m)
        self.lookup = np.full(self.dimension, -1, dtype=int)
        self.lookup[self.active] = np.arange(len(self.active))
        stiffness = stiffness[self.active][:, self.active]
        self.matrix = stiffness
        if np.any(rigid):
            if model.m is None:
                raise ValueError("Free-free static correction requires the mass matrix")
            constraint = (sparse.csc_matrix(model.m) @ model.eig_vec[:, rigid])[self.active]
            self.matrix = sparse.bmat(
                [[stiffness, constraint], [constraint.conj().T, None]], format="csc")
        self.factor = None
        try:
            import pypardiso
        except ImportError:
            pypardiso = None
        self.pardiso = pypardiso

    def project(self, out_dofs, in_dofs):
        rhs = np.zeros((self.matrix.shape[0], len(in_dofs)), dtype=self.matrix.dtype)
        inp = self.lookup[in_dofs]
        rhs[inp[inp >= 0], np.flatnonzero(inp >= 0)] = 1.0
        if self.pardiso is not None and self.matrix.dtype == np.float64:
            try:
                solution = self.pardiso.spsolve(self.matrix.tocsr(), rhs, squeeze=False)
            finally:
                self.pardiso.ps.free_memory(everything=True)
        else:
            if self.factor is None:
                try:
                    self.factor = splu(self.matrix)
                except RuntimeError as error:
                    raise ValueError(
                        "Static correction requires a nonsingular constrained "
                        "stiffness system") from error
            solution = self.factor.solve(rhs)
        out = self.lookup[out_dofs]
        result = np.zeros((len(out_dofs), len(in_dofs)), dtype=solution.dtype)
        result[out >= 0] = solution[out[out >= 0]]
        return result


class FRFProvider(ABC):
    """Admittance of an uncoupled substructure per harmonic, see the module docstring."""

    frf_type = "receptance"
    amplitude_dependent = False

    @property
    @abstractmethod
    def n_dofs_out(self) -> int:
        """Number of output (channel) DoFs."""

    @property
    @abstractmethod
    def n_dofs_in(self) -> int:
        """Number of input (impact) DoFs."""

    @abstractmethod
    def frf(self, omega: float, harmonics, out_dofs, in_dofs, amplitude=None) -> np.ndarray:
        """Y(n omega)[out_dofs, in_dofs] per harmonic n, shape (Nh, |out|, |in|), complex."""

    @abstractmethod
    def dfrf_domega(self, omega: float, harmonics, out_dofs, in_dofs, amplitude=None) -> np.ndarray:
        """d/domega of Y(n omega)[out_dofs, in_dofs], shape (Nh, |out|, |in|), complex."""


class AmplitudeFRFProvider(FRFProvider):
    """First-harmonic admittance Y(omega, a) of one amplitude-dependent substructure, with
    a the physical first-harmonic amplitude at the control DoF ``control_dof`` (a local
    output index). ``frf`` and ``dfrf_domega`` take the amplitude as a float."""

    amplitude_dependent = True
    reference_amplitude = 0.0      # small-amplitude limit, start value of the linear start

    @property
    @abstractmethod
    def control_dof(self) -> int:
        """Local output index of the control DoF c."""

    @abstractmethod
    def dfrf_damplitude(self, omega: float, harmonics, out_dofs, in_dofs, amplitude) -> np.ndarray:
        """dY/da at fixed omega, shape (1, |out|, |in|), complex."""

    @staticmethod
    def check_first_harmonic(harmonics):
        if list(np.atleast_1d(harmonics)) != [1]:
            raise ValueError(f"Amplitude-dependent admittances exist for harmonics = [1] only, "
                             f"got {list(np.atleast_1d(harmonics))}")


class NumericalFRF(FRFProvider):
    r"""
    Receptance by mode superposition from a real modal basis:

        Y(omega) = Psi_out D(omega) Psi_in^T,   D = diag(1 / (Omega_r^2 - omega^2 + i omega c_r))

    ``Psi_out`` and ``Psi_in`` are the mode shapes at the output and input DoFs. With a
    Virtual Point Transformation they are the VP-projected shapes Psi_out = T_u Phi_c and
    Psi_in = T_f^T Phi_i: the VPT is a constant spatial projection, so it commutes through
    the modal sum and the physical admittance is never assembled. The poles are the
    physical ones in every case.

    Constructors:

    - :meth:`from_modal`: modal data on one DoF set (outputs = inputs)
    - :meth:`from_model`: a pyFBS Model on all of its FE DoFs, reusing its eigensolution
    - :meth:`from_substructures`: channel/impact DoFs of one or more Models, each
      optionally with a VPT; the substructures are stacked block-diagonally

    Damping: a modal damping ratio (scalar or per mode) or ``rayleigh_damping=(alpha, beta)``
    for C = alpha M + beta K, not both. ``limit_modes`` truncates the modal sum.
    ``static_correction=True`` adds frequency-independent residual flexibility, which
    contributes zero to dY/domega.
    """

    def __init__(self, angular_eig_freq, modes_out, modes_in=None, modal_damping=None,
                 limit_modes=None, static_correction=False, residual_flexibility=None,
                 rayleigh_damping=None):
        """
        :param angular_eig_freq: eigenfrequencies Omega_r [rad/s], shape (n_modes,)
        :param modes_out: mode shapes at the output DoFs, shape (n_dofs_out, n_modes)
        :param modes_in: mode shapes at the input DoFs, shape (n_dofs_in, n_modes);
            None uses modes_out (collocated outputs and inputs)
        :param modal_damping: modal damping ratio, scalar or (n_modes,)
        :param limit_modes: number of modes used in the synthesis (None = all)
        :param static_correction: add residual_flexibility
        :param residual_flexibility: static flexibility minus the static contribution of
            the retained flexible modes, shape (n_dofs_out, n_dofs_in)
        :param rayleigh_damping: (alpha [1/s], beta [s]); instead of modal_damping
        """
        self.angular_eig_freq = np.asarray(angular_eig_freq, dtype=float)
        self.modes_out = np.asarray(modes_out)
        self.modes_in = self.modes_out if modes_in is None else np.asarray(modes_in)
        if self.modes_out.shape[1] != self.modes_in.shape[1]:
            raise ValueError("modes_out and modes_in must share the mode count; got "
                             f"{self.modes_out.shape} and {self.modes_in.shape}")
        count = len(self.angular_eig_freq) if limit_modes is None else limit_modes
        Model._modal_damping_rates(self.angular_eig_freq[:count], modal_damping, rayleigh_damping)
        self.modal_damping = modal_damping
        self.rayleigh_damping = rayleigh_damping
        self.limit_modes = limit_modes
        self.static_correction = _validate_static_correction(static_correction)
        self.residual_flexibility = None
        if self.static_correction:
            self.residual_flexibility = _residual_matrix(
                residual_flexibility, (self.n_dofs_out, self.n_dofs_in))
        self._static_model = None
        self._flexible_modes = None
        self._static_cache = {}

    @classmethod
    def from_modal(cls, angular_eig_freq, eig_vec, modal_damping=None, limit_modes=None,
                   static_correction=False, residual_flexibility=None, rayleigh_damping=None):
        """Modal data on one DoF set: outputs and inputs are the rows of eig_vec.

        :param eig_vec: real mass-normalized mode shapes, shape (n_dofs, n_modes)
        """
        return cls(angular_eig_freq, eig_vec, None, modal_damping, limit_modes,
                   static_correction, residual_flexibility, rayleigh_damping)

    @classmethod
    def from_model(cls, model, modal_damping=None, limit_modes=None, static_correction=False,
                   rayleigh_damping=None):
        """All FE DoFs of a pyFBS Model (e.g. Model.from_ansys), reusing its eigensolution
        model.angular_eig_freq / model.eig_vec. With static_correction=True the residual
        flexibility is computed from model.k (and model.m to constrain free-free rigid
        modes) for the requested DoF blocks and cached."""
        if getattr(model, "damped_solver", False):
            raise NotImplementedError("NumericalFRF supports real (proportionally damped) modes only; "
                                      "this model has a complex eigensolution.")
        enabled = _validate_static_correction(static_correction)
        provider = cls(model.angular_eig_freq, model.eig_vec, None, modal_damping, limit_modes,
                       rayleigh_damping=rayleigh_damping)
        if enabled:
            rigid = _rigid_mode_mask(model.angular_eig_freq)
            provider.static_correction = True
            provider._flexible_modes = ~rigid
            provider._static_model = _ModelStaticFlexibility(model, rigid)
        return provider

    @classmethod
    def from_substructures(cls, subsystems, modal_damping=None, limit_modes=None,
                           static_correction=False, rayleigh_damping=None):
        """Channel/impact DoFs of one or more substructures, stacked block-diagonally.

        A substructure's modes have zero participation on the DoFs of the others, which
        keeps the substructures uncoupled.

        :param subsystems: list of (model, vpt, df_chn, df_imp) per substructure: model a
            pyFBS Model with a real modal solution, df_chn/df_imp its location-updated
            channel/impact dataframes, vpt a pyfbs.interface.VPT built from them, or None
            for the channel/impact DoFs themselves
        :param modal_damping: modal damping ratio, scalar or per mode
        :param limit_modes: number of modes kept per substructure (None = all). The cut
            happens before stacking, so it removes high modes of every substructure.
        :param static_correction: residual flexibility from each model's stiffness matrix,
            projected with that substructure's VPT
        :param rayleigh_damping: common (alpha, beta) for all substructures
        """
        enabled = _validate_static_correction(static_correction)
        Psi_out, Psi_in, Omega, damping, residuals = [], [], [], [], []
        for model, vpt, df_chn, df_imp in subsystems:
            if rayleigh_damping is not None and getattr(model, "damped_solver", False):
                raise ValueError("Rayleigh damping requires real, undamped mode shapes")
            if enabled and getattr(model, "damped_solver", False):
                raise ValueError("Static correction requires real, undamped mode shapes")
            eigval2, d_modal, Phi_c = model.transform_modal_parameters(
                df_chn, limit_modes=limit_modes, modal_damping=modal_damping,
                return_channel_only=True)
            _, _, Phi_i = model.transform_modal_parameters(
                df_imp, limit_modes=limit_modes, modal_damping=modal_damping,
                return_channel_only=True)
            Psi_out.append(Phi_c if vpt is None else vpt.tu @ Phi_c)
            Psi_in.append(Phi_i if vpt is None else vpt.tf.T @ Phi_i)
            Omega.append(np.sqrt(eigval2))
            damping.append(np.atleast_1d(d_modal))
            if enabled:
                rigid = _rigid_mode_mask(model.angular_eig_freq)
                exact = model._projected_static_flexibility(
                    df_chn, df_imp, rigid_modes=model.eig_vec[:, rigid])
                retained = _retained_static_flexibility(
                    np.sqrt(eigval2), Phi_c, Phi_i, ~rigid[:len(eigval2)])
                residual = exact - retained
                residuals.append(residual if vpt is None else vpt.tu @ residual @ vpt.tf)
        return cls(np.concatenate(Omega), block_diag(*Psi_out), block_diag(*Psi_in),
                   np.concatenate(damping) if rayleigh_damping is None else modal_damping,
                   static_correction=enabled,
                   residual_flexibility=block_diag(*residuals) if enabled else None,
                   rayleigh_damping=rayleigh_damping)

    @property
    def n_dofs_out(self) -> int:
        return self.modes_out.shape[0]

    @property
    def n_dofs_in(self) -> int:
        return self.modes_in.shape[0]

    def _static_part(self, out_dofs, in_dofs):
        if self.residual_flexibility is not None:
            return self.residual_flexibility[np.ix_(out_dofs, in_dofs)]
        key = (tuple(out_dofs), tuple(in_dofs))
        if key not in self._static_cache:
            count = len(self.angular_eig_freq) if self.limit_modes is None else self.limit_modes
            exact = self._static_model.project(out_dofs, in_dofs)
            retained = _retained_static_flexibility(
                self.angular_eig_freq[:count], self.modes_out[out_dofs, :count],
                self.modes_in[in_dofs, :count], self._flexible_modes[:count])
            self._static_cache[key] = exact - retained
        return self._static_cache[key]

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        omegas = np.asarray(harmonics, dtype=float) * omega
        _, frf = Model.custom_frf_synth(
            self.angular_eig_freq, self.modes_out[out_dofs], self.modes_in[in_dofs],
            modal_damping=self.modal_damping, omegas=omegas,
            limit_modes=self.limit_modes, frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping)
        if self.static_correction:
            frf += self._static_part(out_dofs, in_dofs)[None]
        return frf

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        n = np.asarray(harmonics, dtype=float)
        _, dfrf = Model.custom_dfrf_domega_synth(
            self.angular_eig_freq, self.modes_out[out_dofs], self.modes_in[in_dofs],
            modal_damping=self.modal_damping, omegas=n * omega,
            limit_modes=self.limit_modes, frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping)
        return dfrf * n[:, None, None]


class ExperimentalFRF(FRFProvider):
    """
    Receptance interpolated from sampled (e.g. measured) frequency-domain data, with
    Y(-omega) = conj(Y(omega)).

    :param omega_frf: sample frequencies, finite, nonnegative, strictly increasing [rad/s]
    :param Y: complex receptance at each sample, shape (N_freq, n_dofs_out, n_dofs_in)
    :param fd_step: step of the central difference for dY/domega [rad/s]
    :param interpolation: 'cubic' (spline per entry) or 'none'. 'none' requires every
        harmonic frequency to coincide with a sample and has no derivative; it is meant
        for fixed-frequency sweeps.
    """

    def __init__(self, omega_frf, Y, fd_step: float = 1e-6, interpolation: str = "cubic"):
        self.omega_frf = np.asarray(omega_frf, dtype=float)
        self.Y = np.asarray(Y)
        if (self.omega_frf.ndim != 1 or not len(self.omega_frf)
                or not np.all(np.isfinite(self.omega_frf))
                or np.any(self.omega_frf < 0) or np.any(np.diff(self.omega_frf) <= 0)):
            raise ValueError("omega_frf must be finite, nonnegative and strictly increasing")
        if self.Y.ndim != 3 or self.Y.shape[0] != len(self.omega_frf):
            raise ValueError("Y must have shape (N_freq, N_output, N_input)")
        if interpolation not in ("cubic", "none"):
            raise ValueError("interpolation must be 'cubic' or 'none'")
        if interpolation == "cubic" and len(self.omega_frf) < 2:
            raise ValueError("Cubic interpolation requires at least two samples")
        self.interpolation = interpolation
        self.fd_step = fd_step
        self._spline_cache = {}   # (out, in) -> (CubicSpline of Re, CubicSpline of Im)

    @property
    def n_dofs_out(self) -> int:
        return self.Y.shape[1]

    @property
    def n_dofs_in(self) -> int:
        return self.Y.shape[2]

    def _splines(self, out_dofs, in_dofs):
        # spline only the requested entries, cached per DoF set, so the cost per query
        # does not grow with the number of sampled DoFs
        key = (tuple(np.atleast_1d(out_dofs)), tuple(np.atleast_1d(in_dofs)))
        if key not in self._spline_cache:
            Y_selected = self.Y[:, out_dofs][:, :, in_dofs]
            self._spline_cache[key] = (CubicSpline(self.omega_frf, Y_selected.real),
                                       CubicSpline(self.omega_frf, Y_selected.imag))
        return self._spline_cache[key]

    def _interpolate(self, omega, out_dofs, in_dofs):
        spline_real, spline_imag = self._splines(out_dofs, in_dofs)
        omega = np.asarray(omega)
        negative = omega < 0
        omega_abs = np.abs(omega)
        if np.any(omega_abs > self.omega_frf[-1]):
            warnings.warn(f"omega outside FRF data range [0, {self.omega_frf[-1]:.4f}]. Extrapolating.")
        result = spline_real(omega_abs) + 1j * spline_imag(omega_abs)
        if np.ndim(omega) == 0:
            if bool(negative):
                result = np.conj(result)
        elif np.any(negative):
            result[negative] = np.conj(result[negative])
        return result

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        if self.interpolation == "none":
            queries = np.asarray(harmonics, dtype=float) * omega
            values = np.abs(queries)
            upper = np.clip(np.searchsorted(self.omega_frf, values), 0, len(self.omega_frf) - 1)
            lower = np.maximum(upper - 1, 0)
            indices = np.where(abs(self.omega_frf[upper] - values) <=
                               abs(self.omega_frf[lower] - values), upper, lower)
            if not np.all(np.isclose(self.omega_frf[indices], values, rtol=1e-10, atol=1e-10)):
                raise ValueError("interpolation='none' requires every harmonic frequency to match an FRF sample")
            result = self.Y[indices][:, np.atleast_1d(out_dofs)][:, :, np.atleast_1d(in_dofs)].copy()
            result[queries < 0] = result[queries < 0].conj()
            return result
        return self._interpolate(np.asarray(harmonics, dtype=float) * omega, out_dofs, in_dofs)

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        if self.interpolation == "none":
            raise ValueError("Sample-only FRFs have no frequency derivative; use Solver.sweep")
        h = self.fd_step
        return (self.frf(omega + h, harmonics, out_dofs, in_dofs)
                - self.frf(omega - h, harmonics, out_dofs, in_dofs)) / (2 * h)


class ExperimentalAmplitudeFRF(AmplitudeFRFProvider):
    """
    First-harmonic receptance of one amplitude-dependent substructure from
    response-controlled measurements.

    One run per input j (shaker position) and level a_q: the controller holds the
    first-harmonic amplitude at the control DoF c at |Q_c| = a_q, and the run records the
    shaker force F_j and the responses Q_o at all outputs on the frequency lines omega_p.

    Every run is first expressed in the phase reference of its control response, in which
    Q_c = a_c is real, with a_c = |Q_c| the measured amplitude at the control DoF. Between
    the levels, the response per control amplitude Q_o/a_c and the force per control
    amplitude F_j/a_c are interpolated with bicubic splines over (omega, ln a), separately
    for the real and imaginary part, and

        Y_oj(omega, a) = (Q_o/a_c) / (F_j/a_c).

    Both vary smoothly with a, whereas Y has a resonance peak that moves with a. The
    result does not depend on the phase reference the runs were recorded in. Q_c must not
    vanish in any run.

    Below the smallest level the value of the smallest level is held (linear
    small-amplitude limit, zero amplitude derivative) and a warning is issued; an
    amplitude above the largest level or a frequency outside the grid raises ValueError.

    :param omega: frequency lines, strictly increasing, shape (P,) [rad/s], P >= 4
    :param amplitude: levels a_q held at the control DoF, positive and strictly
        increasing, shape (M,), M >= 4, physical peak displacement amplitude
    :param Q: complex first-harmonic displacement responses, shape (P, M, n_out, n_in):
        Q[p, q, o, j] at output o in the run with the shaker at input j, level a_q,
        frequency line omega_p
    :param F: complex first-harmonic shaker forces, shape (P, M, n_in): F[p, q, j] in the
        same run and the same phase reference as Q
    :param control_dof: output index of the control DoF c
    """

    def __init__(self, omega, amplitude, Q, F, control_dof):
        self.omega_grid = np.asarray(omega, dtype=float)
        self.amplitude_grid = np.asarray(amplitude, dtype=float)
        self.Q = np.asarray(Q, dtype=complex)
        self.F = np.asarray(F, dtype=complex)
        if self.omega_grid.ndim != 1 or self.amplitude_grid.ndim != 1:
            raise ValueError("omega and amplitude must be 1D")
        grid = (len(self.omega_grid), len(self.amplitude_grid))
        if self.Q.ndim != 4 or self.Q.shape[:2] != grid:
            raise ValueError(f"Q must have shape (P, M, n_out, n_in) with (P, M) = {grid}, got {self.Q.shape}")
        if self.F.shape != grid + (self.Q.shape[3],):
            raise ValueError(f"F must have shape (P, M, n_in) = {grid + (self.Q.shape[3],)}, got {self.F.shape}")
        if not np.all(np.diff(self.omega_grid) > 0) or not np.all(np.diff(self.amplitude_grid) > 0):
            raise ValueError("omega and amplitude grids must be strictly increasing")
        if len(self.omega_grid) < 4 or len(self.amplitude_grid) < 4:
            raise ValueError("at least 4 samples along each axis are needed for bicubic splines")
        if self.amplitude_grid[0] <= 0:
            raise ValueError("amplitude levels must be positive: the table is interpolated in ln a")
        self._control_dof = int(control_dof)
        if not 0 <= self._control_dof < self.n_dofs_out:
            raise ValueError(f"control_dof must lie in [0, {self.n_dofs_out})")
        if np.any(self.Q[:, :, self._control_dof, :] == 0):
            raise ValueError("the control response Q_c must be nonzero in every run")
        self.reference_amplitude = float(self.amplitude_grid[0])
        self.log_amplitude_grid = np.log(self.amplitude_grid)
        self._force_splines = {}           # j -> splines (Re, Im) of F_j/a_c
        self._response_splines = {}        # (o, j) -> splines (Re, Im) of Q_o/a_c

    @property
    def n_dofs_out(self) -> int:
        return self.Q.shape[2]

    @property
    def n_dofs_in(self) -> int:
        return self.Q.shape[3]

    @property
    def control_dof(self) -> int:
        return self._control_dof

    def _complex_spline(self, values):
        """Bicubic splines (Re, Im) of values, shape (P, M), over (omega, ln a)."""
        return (RectBivariateSpline(self.omega_grid, self.log_amplitude_grid, values.real),
                RectBivariateSpline(self.omega_grid, self.log_amplitude_grid, values.imag))

    def _control_reference(self, column):
        """Measured control amplitude a_c = |Q_c| and phase factor Q_c/a_c of every run with
        the shaker at input j = column, shape (P, M) each."""
        control = self.Q[:, :, self._control_dof, column]
        a_c = np.abs(control)
        return a_c, control / a_c

    def _force_spline(self, column):
        """Splines of the force per control amplitude F_j/a_c, j = column."""
        if column not in self._force_splines:
            a_c, phase = self._control_reference(column)
            self._force_splines[column] = self._complex_spline(self.F[:, :, column] / phase / a_c)
        return self._force_splines[column]

    def _response_spline(self, row, column):
        """Splines of the response per control amplitude Q_o/a_c, o = row, j = column."""
        if (row, column) not in self._response_splines:
            a_c, phase = self._control_reference(column)
            self._response_splines[(row, column)] = self._complex_spline(self.Q[:, :, row, column] / phase / a_c)
        return self._response_splines[(row, column)]

    @staticmethod
    def _spline_value(splines, omega, log_amplitude, d_omega=0, d_log_amplitude=0):
        spline_re, spline_im = splines
        return (spline_re.ev(omega, log_amplitude, dx=d_omega, dy=d_log_amplitude)
                + 1j * spline_im.ev(omega, log_amplitude, dx=d_omega, dy=d_log_amplitude))

    def _evaluate(self, omega, amplitude, harmonics, out_dofs, in_dofs, d_omega=0, d_amplitude=0):
        """Y or one partial derivative at [out_dofs, in_dofs], shape (1, |out|, |in|).

        The splines give the partial derivatives of Q_o/a_c and F_j/a_c analytically (dx, dy of
        RectBivariateSpline.ev). From Y_oj = (Q_o/a_c) / (F_j/a_c), a partial derivative is
        dY_oj = (d(Q_o/a_c) - Y_oj d(F_j/a_c)) / (F_j/a_c), and d/da = (1/a) d/d(ln a)."""
        self.check_first_harmonic(harmonics)
        if not self.omega_grid[0] <= omega <= self.omega_grid[-1]:
            raise ValueError(f"omega = {omega:.6g} rad/s is outside the table "
                             f"[{self.omega_grid[0]:.6g}, {self.omega_grid[-1]:.6g}] rad/s")
        if amplitude > self.amplitude_grid[-1]:
            raise ValueError(f"amplitude {amplitude:.6g} above the largest measured level "
                             f"{self.amplitude_grid[-1]:.6g}")
        if amplitude < self.amplitude_grid[0]:
            warnings.warn(f"ExperimentalAmplitudeFRF: amplitude {amplitude:.6g} below the smallest measured level "
                          f"{self.amplitude_grid[0]:.6g} - holding the value of that level (linear "
                          f"small-amplitude limit)")
            if d_amplitude:
                return np.zeros((1, np.size(out_dofs), np.size(in_dofs)), dtype=complex)
            amplitude = self.amplitude_grid[0]
        log_amplitude = np.log(amplitude)
        derivative = d_omega or d_amplitude
        values = np.empty((np.size(out_dofs), np.size(in_dofs)), dtype=complex)
        for j, column in enumerate(np.atleast_1d(in_dofs)):
            force_spline = self._force_spline(int(column))
            force = self._spline_value(force_spline, omega, log_amplitude)
            if derivative:
                d_force = self._spline_value(force_spline, omega, log_amplitude, d_omega, d_amplitude)
            for i, row in enumerate(np.atleast_1d(out_dofs)):
                response_spline = self._response_spline(int(row), int(column))
                Y_entry = self._spline_value(response_spline, omega, log_amplitude) / force
                if derivative:
                    d_response = self._spline_value(response_spline, omega, log_amplitude, d_omega, d_amplitude)
                    values[i, j] = (d_response - Y_entry * d_force) / force
                else:
                    values[i, j] = Y_entry
        if d_amplitude:
            values /= amplitude
        return values[None]

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs)

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs, d_omega=1)

    def dfrf_damplitude(self, omega, harmonics, out_dofs, in_dofs, amplitude):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs, d_amplitude=1)
