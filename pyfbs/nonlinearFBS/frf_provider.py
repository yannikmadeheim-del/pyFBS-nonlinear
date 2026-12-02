import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu
from numpy import zeros, eye, array
from numpy.fft import rfft, irfft
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.linalg import block_diag
import warnings
from abc import ABC, abstractmethod
from ..mck.mck import Model, _active_static_dofs
from .frequency_domain import Fourier, FourierOmegaPoint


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
    """Selected entries of constrained FE static flexibility; no dense FE inverse."""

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
    """
    Computes the per-harmonic admittance Y_n(omega) and its omega-derivative,
    restricted to requested output/input DoFs: a stack of shape (Nh, |out|, |in|),
    one block per harmonic n.  (out_dofs, in_dofs are index arrays into the full DoF
    set; the solver passes the small interface/excitation set in the Newton loop.)
    """

    @abstractmethod
    def compute_FRF(self, omega: float, harmonics, out_dofs, in_dofs) -> array:
        """Return Y[out_dofs, in_dofs] per harmonic, shape (Nh, |out|, |in|), complex."""

    @abstractmethod
    def compute_FRF_derivative(self, omega: float, harmonics, out_dofs, in_dofs,
                               Y_cache: array) -> array:
        """Return dY/domega at [out_dofs, in_dofs], shape (Nh, |out|, |in|), complex."""

    @property
    @abstractmethod
    def n_dofs(self) -> int:
        """Number of physical DOFs in the underlying model (the full DoF set that
        out_dofs / in_dofs index into)."""


class NumericalFRF(FRFProvider):
    """
    FRF synthesized by mode superposition from a REAL modal basis.

    Build it from precomputed modal data with one of the constructors:
      - ``NumericalFRF.from_modal(angular_eig_freq, eig_vec, modal_damping)``
      - ``NumericalFRF.from_ansys_model(model, modal_damping)``
    The provider itself NEVER eigensolves -- the modes come from the caller (a
    system's own ``eigh``, or ``Model.from_ansys``).  Each query evaluates the
    modal-sum receptance (and its omega-derivative) at the EXACT requested
    frequencies via pyFBS's ``custom_frf_synth`` / ``custom_dfrf_domega_synth``.
    Exact for proportional/modal damping (constant or per-mode ratio).
    ``rayleigh_damping=(alpha, beta)`` instead uses the shared synthesis law
    ``C=alpha*M+beta*K``. Leave ``modal_damping=None`` in that case; rigid modes
    retain the mass-proportional term, without forming a singular damping ratio.
    The synthesis setting ``limit_modes`` (mode truncation) is stored on the
    provider and forwarded to every synthesis call.  The FRF type is fixed to
    ``receptance`` -- the displacement admittance :class:`FBSProblem` requires.

    ``static_correction=True`` adds frequency-independent residual flexibility.
    ``from_ansys_model`` computes requested entries from the constrained physical
    stiffness system and caches them. ``from_modal`` instead requires an explicit
    ``residual_flexibility`` matrix in the coordinates of ``eig_vec``. Static
    correction contributes zero to the analytical frequency derivative.
    """

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "NumericalFRF takes modal data, not (M, C, K). Use "
            "NumericalFRF.from_modal(angular_eig_freq, eig_vec, modal_damping) or "
            "NumericalFRF.from_ansys_model(model, modal_damping)."
        )

    @classmethod
    def from_modal(cls, angular_eig_freq, eig_vec, modal_damping=None,
                   limit_modes=None, static_correction=False,
                   residual_flexibility=None, rayleigh_damping=None):
        """Build from precomputed REAL modal data + a modal damping RATIO (scalar
        or per-mode). Skips the eigensolve -- proportional/modal damping only.

        :param limit_modes: number of modes used in the synthesis (``None`` = all)
        :type limit_modes: int or None
        :param static_correction: add the supplied residual flexibility.
        :param residual_flexibility: static flexibility minus the static modal
            contribution of the retained flexible modes, shape ``(n_dofs, n_dofs)``.
        :param rayleigh_damping: ``(alpha, beta)`` for ``C=alpha*M+beta*K``;
            mutually exclusive with ``modal_damping``. Units: 1/s, s.
        """
        self = cls.__new__(cls)
        self._set_modal(np.asarray(angular_eig_freq, dtype=float),
                        np.asarray(eig_vec), modal_damping,
                        limit_modes=limit_modes, rayleigh_damping=rayleigh_damping)
        self.static_correction = _validate_static_correction(static_correction)
        if self.static_correction:
            self.residual_flexibility = _residual_matrix(
                residual_flexibility, (self.n_dofs, self.n_dofs))
        return self

    @classmethod
    def from_ansys_model(cls, model, modal_damping=None,
                         limit_modes=None, static_correction=False,
                         rayleigh_damping=None):
        """Build from a pyFBS Model (e.g. Model.from_ansys), REUSING its cached
        eigensolution (model.angular_eig_freq / model.eig_vec) instead of
        re-solving. Proportional/modal damping only (constant ratio or per-mode).
        ``limit_modes`` as in :meth:`from_modal`. With ``static_correction=True``,
        compute static flexibility from ``model.k`` (and ``model.m`` to constrain
        free-free rigid modes), subtract the retained flexible-mode contribution,
        and cache requested blocks."""
        if getattr(model, "damped_solver", False):
            raise NotImplementedError(
                "from_ansys_model supports proportional (real-mode) damping only; "
                "this model has a complex/damped eigensolution."
            )
        enabled = _validate_static_correction(static_correction)
        provider = cls.from_modal(model.angular_eig_freq, model.eig_vec,
                                  modal_damping, limit_modes=limit_modes,
                                  rayleigh_damping=rayleigh_damping)
        if enabled:
            rigid = _rigid_mode_mask(model.angular_eig_freq)
            provider.static_correction = True
            provider._flexible_modes = ~rigid
            provider._static_model = _ModelStaticFlexibility(model, rigid)
        return provider

    def _set_modal(self, angular_eig_freq, eig_vec, modal_damping,
                   limit_modes=None, rayleigh_damping=None):
        count = len(angular_eig_freq) if limit_modes is None else limit_modes
        Model._modal_damping_rates(angular_eig_freq[:count], modal_damping, rayleigh_damping)
        self.angular_eig_freq = angular_eig_freq                    # Omega (n_modes,)
        self.eig_vec = eig_vec                                      # (d, n_modes)
        self.modal_damping = modal_damping                         # ratio: scalar or (n_modes,)
        self.rayleigh_damping = rayleigh_damping                    # (alpha [1/s], beta [s])
        self.limit_modes = limit_modes                             # mode truncation (None = all)
        self.frf_type = "receptance"
        self.static_correction = False
        self.residual_flexibility = None
        self._static_model = None
        self._static_cache = {}

    def _get_static_correction(self, out_dofs, in_dofs):
        if self.residual_flexibility is not None:
            return self.residual_flexibility[np.ix_(out_dofs, in_dofs)]
        key = (tuple(out_dofs), tuple(in_dofs))
        if key not in self._static_cache:
            count = len(self.angular_eig_freq) if self.limit_modes is None else self.limit_modes
            exact = self._static_model.project(out_dofs, in_dofs)
            retained = _retained_static_flexibility(
                self.angular_eig_freq[:count], self.eig_vec[out_dofs, :count],
                self.eig_vec[in_dofs, :count], self._flexible_modes[:count])
            self._static_cache[key] = exact - retained
        return self._static_cache[key]

    @property
    def n_dofs(self) -> int:
        return self.eig_vec.shape[0]                 # modal basis is (d, n_modes)

    def compute_FRF(self, omega: float, harmonics, out_dofs, in_dofs) -> array:
        omegas = np.asarray(harmonics, dtype=float) * omega
        _, frf = Model.custom_frf_synth(
            self.angular_eig_freq, self.eig_vec[out_dofs], self.eig_vec[in_dofs],
            modal_damping=self.modal_damping, omegas=omegas,
            limit_modes=self.limit_modes, frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping,
        )
        if self.static_correction:
            frf += self._get_static_correction(out_dofs, in_dofs)[None]
        return frf                                                 # (Nh, |out|, |in|)

    def compute_FRF_derivative(self, omega: float, harmonics, out_dofs, in_dofs,
                               Y_cache: array) -> array:
        n = np.asarray(harmonics, dtype=float)
        _, dfrf = Model.custom_dfrf_domega_synth(
            self.angular_eig_freq, self.eig_vec[out_dofs], self.eig_vec[in_dofs],
            modal_damping=self.modal_damping, omegas=n * omega,
            limit_modes=self.limit_modes, frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping,
        )
        return dfrf * n[:, None, None]          # (Nh, |out|, |in|)


class ModalVPFRF(FRFProvider):
    """
    Virtual-point admittance by mode superposition, with the Virtual Point
    Transformation (VPT) FOLDED INTO THE MODE SHAPES.

    Because the VPT (Tu on responses, Tf on loads) is a constant spatial
    projection and the modal denominator is diagonal in the modes and
    independent of DoF, Tu/Tf commute through the modal sum::

        Y_vp = Tu (Phi_c D(w) Phi_i^T) Tf = (Tu Phi_c) D(w) (Tf^T Phi_i)^T
             =     Psi_c            D(w)      Psi_i^T

    So we store the VP-projected participation matrices ``Psi_c = Tu @ Phi_c``
    (outputs) and ``Psi_i = Tf^T @ Phi_i`` (inputs); the poles ``angular_eig_freq``
    and ``modal_damping`` are the UNCHANGED physical ones (the VPT moves mode
    shapes, not poles). Each query synthesizes DIRECTLY in the N_vp virtual-point
    space -- the physical admittance ``Phi_c D Phi_i^T`` is never assembled, so the
    cost is O(n_modes * N_vp^2), flat in mesh size and below even forming Y_phys.

    ``n_dofs == N_vp`` equals the column count of the FBS Boolean matrix, so a
    plain :class:`FBSProblem` consumes it unchanged (no VPT branch in the solver).

    ``from_substructures(..., static_correction=True)`` computes residual
    flexibility once per substructure and transforms it with the same Tu/Tf.
    Direct construction requires the already transformed ``residual_flexibility``
    when static correction is enabled. Its frequency derivative is zero.
    ``rayleigh_damping=(alpha, beta)`` passes the same physical damping law to
    the shared synthesis and its analytical derivative, before or after VPT.
    """

    def __init__(self, angular_eig_freq, eig_vec_chn, eig_vec_imp, modal_damping=None,
                 static_correction=False, residual_flexibility=None,
                 rayleigh_damping=None):
        self.angular_eig_freq = np.asarray(angular_eig_freq, dtype=float)  # Omega (n_modes,)
        Model._modal_damping_rates(self.angular_eig_freq, modal_damping, rayleigh_damping)
        self.eig_vec_chn = np.asarray(eig_vec_chn)   # Psi_c (N_vp, n_modes): VP-projected OUTPUT modes
        self.eig_vec_imp = np.asarray(eig_vec_imp)   # Psi_i (N_vp, n_modes): VP-projected INPUT  modes
        self.modal_damping = modal_damping           # ratio: scalar or (n_modes,)
        self.rayleigh_damping = rayleigh_damping     # (alpha [1/s], beta [s])
        self.frf_type = "receptance"
        # Only the mode count has to agree. The DoF dimension may differ: with
        # non-collocated channel/impact grids the admittance is rectangular.
        if self.eig_vec_chn.shape[1] != self.eig_vec_imp.shape[1]:
            raise ValueError(
                "eig_vec_chn (Psi_c) and eig_vec_imp (Psi_i) must share the mode "
                f"count; got {self.eig_vec_chn.shape} and {self.eig_vec_imp.shape}")
        self.static_correction = _validate_static_correction(static_correction)
        self.residual_flexibility = None
        if self.static_correction:
            self.residual_flexibility = _residual_matrix(
                residual_flexibility, (self.n_dofs_out, self.n_dofs_in))

    @classmethod
    def from_substructures(cls, subsystems, modal_damping=None,
                           limit_modes=None, static_correction=False,
                           rayleigh_damping=None):
        """Fold each substructure's VPT into its mode shapes, then block-diagonal-stack.

        The block-diagonal stack keeps the substructures uncoupled (a substructure's
        modes get zero participation on the others' VP DoFs), exactly mirroring the
        block-diagonal ``Y = diag(Y_A, Y_B)`` assembled in the current example.

        :param subsystems: list of ``(model, vpt, df_chn, df_imp)`` per substructure:
            ``model`` a pyFBS Model with a REAL modal solution; ``vpt`` a
            ``pyfbs.interface.VPT`` built from ``(df_chn, df_imp)``; ``df_chn``/``df_imp``
            the location-updated physical channel/impact dataframes the VPT consumes.
        :param modal_damping: modal damping ratio (scalar or per-mode) for synthesis.
        :param limit_modes: number of modes kept PER SUBSTRUCTURE (``None`` = all).
            Truncation must happen here, before stacking: the stacked basis lists
            substructure A's modes first, then B's, so a global "first k" cut
            after stacking would drop whole substructures instead of high modes.
        :param static_correction: compute physical residual flexibility from each
            model's stiffness matrix and project it with that substructure's VPT.
        :param rayleigh_damping: common ``(alpha, beta)`` for all substructures;
            use instead of modal ratios. Units: 1/s, s.
        """
        enabled = _validate_static_correction(static_correction)
        Psi_c, Psi_i, Omega, damp, residuals = [], [], [], [], []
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
            Psi_c.append(vpt.tu @ Phi_c)        # (N_vp_s, n_modes_s)
            Psi_i.append(vpt.tf.T @ Phi_i)      # (N_vp_s, n_modes_s)
            Omega.append(np.sqrt(eigval2))
            damp.append(np.atleast_1d(d_modal))
            if enabled:
                rigid = _rigid_mode_mask(model.angular_eig_freq)
                exact = model._projected_static_flexibility(
                    df_chn, df_imp, rigid_modes=model.eig_vec[:, rigid])
                retained = _retained_static_flexibility(
                    np.sqrt(eigval2), Phi_c, Phi_i, ~rigid[:len(eigval2)])
                residuals.append(vpt.tu @ (exact - retained) @ vpt.tf)
        return cls(np.concatenate(Omega),
                   block_diag(*Psi_c), block_diag(*Psi_i),
                   np.concatenate(damp) if rayleigh_damping is None else modal_damping,
                   static_correction=enabled,
                   residual_flexibility=block_diag(*residuals) if enabled else None,
                   rayleigh_damping=rayleigh_damping)

    @property
    def n_dofs(self) -> int:
        return self.eig_vec_chn.shape[0]             # N_vp, alias of n_dofs_out

    @property
    def n_dofs_out(self) -> int:
        return self.eig_vec_chn.shape[0]             # channels (rows)

    @property
    def n_dofs_in(self) -> int:
        return self.eig_vec_imp.shape[0]             # impacts (columns)

    def compute_FRF(self, omega: float, harmonics, out_dofs, in_dofs) -> array:
        omegas = np.asarray(harmonics, dtype=float) * omega
        _, frf = Model.custom_frf_synth(
            self.angular_eig_freq, self.eig_vec_chn[out_dofs], self.eig_vec_imp[in_dofs],
            modal_damping=self.modal_damping, omegas=omegas,
            frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping,
        )
        if self.static_correction:
            frf += self.residual_flexibility[np.ix_(out_dofs, in_dofs)][None]
        return frf                                   # (Nh, |out|, |in|), already in VP space

    def compute_FRF_derivative(self, omega: float, harmonics, out_dofs, in_dofs,
                               Y_cache: array) -> array:
        n = np.asarray(harmonics, dtype=float)
        _, dfrf = Model.custom_dfrf_domega_synth(
            self.angular_eig_freq, self.eig_vec_chn[out_dofs], self.eig_vec_imp[in_dofs],
            modal_damping=self.modal_damping, omegas=n * omega,
            frf_type=self.frf_type,
            rayleigh_damping=self.rayleigh_damping,
        )
        return dfrf * n[:, None, None]               # (Nh, |out|, |in|)


class ExperimentalFRF(FRFProvider):
    """
    FRF interpolated from measured frequency-domain data.

    Parameters
    ----------
    omega_frf : array, shape (N_freq,)
        Measured frequency points (positive, rad/s).
    Y : array, shape (N_freq, d, d)
        Complex admittance matrices at each frequency point.
    fd_step : float
        Step size for central-difference dY/domega.
    interpolation : {'cubic', 'none'}
        'none' requires every harmonic query to coincide with a stored sample.
        It is intended for fixed-frequency sweeps and supplies no derivative.
    """

    def __init__(self, omega_frf: array, Y: array, fd_step: float = 1e-6,
                 interpolation: str = "cubic"):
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
        self._spline_cache = {}   # (out_key, in_key) -> (CubicSpline real, CubicSpline imag)

    @property
    def n_dofs(self) -> int:
        return self.Y.shape[1]                       # alias of n_dofs_out

    @property
    def n_dofs_out(self) -> int:
        return self.Y.shape[1]                       # channels (rows)

    @property
    def n_dofs_in(self) -> int:
        return self.Y.shape[2]                       # impacts (columns)

    def _splines(self, out_dofs, in_dofs):
        # project-then-interpolate: spline ONLY the requested Y[:, out, in] channels
        # (cached per DoF set), so the per-query cost is flat in the measured DoF count.
        key = (tuple(np.atleast_1d(out_dofs)), tuple(np.atleast_1d(in_dofs)))
        if key not in self._spline_cache:
            Yr = self.Y[:, out_dofs][:, :, in_dofs]              # (N_freq, |out|, |in|)
            self._spline_cache[key] = (CubicSpline(self.omega_frf, Yr.real),
                                       CubicSpline(self.omega_frf, Yr.imag))
        return self._spline_cache[key]

    def _interpolate(self, omega, out_dofs, in_dofs) -> array:
        """Interpolate the reduced channels at omega; Y(-omega) = conj(Y(omega))."""
        ir, ii = self._splines(out_dofs, in_dofs)
        omega = np.asarray(omega)
        neg_mask = omega < 0
        omega_abs = np.abs(omega)

        if np.any(omega_abs > self.omega_frf[-1]):
            import warnings
            warnings.warn(
                f"omega outside FRF data range [0, {self.omega_frf[-1]:.4f}]. Extrapolating."
            )

        result = ir(omega_abs) + 1j * ii(omega_abs)

        if np.ndim(omega) == 0:
            if bool(neg_mask):
                result = np.conj(result)
        elif np.any(neg_mask):
            result[neg_mask] = np.conj(result[neg_mask])

        return result

    def compute_FRF(self, omega: float, harmonics, out_dofs, in_dofs) -> array:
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
        return self._interpolate(np.asarray(harmonics, dtype=float) * omega,
                                 out_dofs, in_dofs)              # (Nh, |out|, |in|)

    def compute_FRF_derivative(self, omega: float, harmonics, out_dofs, in_dofs,
                               Y_cache: array) -> array:
        if self.interpolation == "none":
            raise ValueError("Sample-only FRFs have no frequency derivative; use solve_frequency_sweep")
        h = self.fd_step
        return (self.compute_FRF(omega + h, harmonics, out_dofs, in_dofs)
                - self.compute_FRF(omega - h, harmonics, out_dofs, in_dofs)) / (2 * h)


class AmplitudeFRFProvider(ABC):
    """
    First-harmonic admittance Y^s(omega, a) of one amplitude-dependent
    substructure, with a the physical first-harmonic amplitude at the control
    DoF control_dof (a local output index). Used inside BlockDiagonalFRF.
    Every method returns Y or a partial derivative restricted to the requested
    out/in DoFs, shape (Nh, |out|, |in|), and accepts only harmonics = [1].
    """
    frf_type = "receptance"
    reference_amplitude = 0.0      # small-amplitude limit, start value of the linear initialization

    @property
    @abstractmethod
    def n_dofs(self) -> int:
        """Number of DoFs of the substructure."""

    @property
    @abstractmethod
    def control_dof(self) -> int:
        """Local output index of the control DoF c."""

    @abstractmethod
    def compute_FRF(self, omega, amplitude, harmonics, out_dofs, in_dofs) -> array:
        """Y(omega, a) at [out_dofs, in_dofs]."""

    @abstractmethod
    def compute_FRF_derivative(self, omega, amplitude, harmonics, out_dofs, in_dofs, Y_cache) -> array:
        """dY/domega at fixed amplitude."""

    @abstractmethod
    def compute_FRF_derivative_amplitude(self, omega, amplitude, harmonics, out_dofs, in_dofs) -> array:
        """dY/da at fixed omega."""

    @staticmethod
    def _check_first_harmonic(harmonics):
        if list(np.atleast_1d(harmonics)) != [1]:
            raise ValueError(f"Amplitude-dependent admittances exist for harmonics = [1] only, "
                             f"got {list(np.atleast_1d(harmonics))}")


class ExperimentalAmplitudeFRF(AmplitudeFRFProvider):
    """
    First-harmonic admittance of one amplitude-dependent substructure from
    tabulated (e.g. response-controlled) measurements, Y(omega_p, a_q),
    interpolated with bicubic splines over (omega, a), separately for the real
    and the imaginary part of every entry.

    All columns of one table entry (omega_p, a_q) must belong to the same
    amplitude a_q at the control DoF. Below the smallest tabulated amplitude the
    value of the smallest level is held (linear small-amplitude limit, zero
    amplitude derivative); an amplitude above the largest level or a frequency
    outside the grid raises ValueError.

    :param omega: frequency grid, strictly increasing, shape (P,) [rad/s], P >= 4
    :param amplitude: amplitude grid at the control DoF, strictly increasing,
        shape (M,), M >= 4, physical peak amplitude in the units of Y
    :param Y: receptance table, shape (P, M, n_out, n_in), complex
    :param control_dof: local output index of the control DoF
    """

    def __init__(self, omega, amplitude, Y, control_dof):
        self.omega_grid = np.asarray(omega, dtype=float)
        self.amplitude_grid = np.asarray(amplitude, dtype=float)
        self.Y_table = np.asarray(Y, dtype=complex)
        if self.omega_grid.ndim != 1 or self.amplitude_grid.ndim != 1 or self.Y_table.ndim != 4:
            raise ValueError("omega and amplitude must be 1D and Y 4D (P, M, n_out, n_in)")
        if self.Y_table.shape[:2] != (len(self.omega_grid), len(self.amplitude_grid)):
            raise ValueError(f"Y must have shape (P, M, n_out, n_in) with (P, M) = "
                             f"({len(self.omega_grid)}, {len(self.amplitude_grid)}), got {self.Y_table.shape}")
        if not np.all(np.diff(self.omega_grid) > 0) or not np.all(np.diff(self.amplitude_grid) > 0):
            raise ValueError("omega and amplitude grids must be strictly increasing")
        if len(self.omega_grid) < 4 or len(self.amplitude_grid) < 4:
            raise ValueError("at least 4 samples along each axis are needed for bicubic splines")
        self._control_dof = int(control_dof)
        if not 0 <= self._control_dof < self.n_dofs_out:
            raise ValueError(f"control_dof must lie in [0, {self.n_dofs_out})")
        self.reference_amplitude = float(self.amplitude_grid[0])
        self._splines = {}                 # (out, in) -> (spline of Re, spline of Im), built on first use

    @property
    def n_dofs(self) -> int:
        return self.Y_table.shape[2]       # alias of n_dofs_out

    @property
    def n_dofs_out(self) -> int:
        return self.Y_table.shape[2]

    @property
    def n_dofs_in(self) -> int:
        return self.Y_table.shape[3]

    @property
    def control_dof(self) -> int:
        return self._control_dof

    def _spline(self, row, column):
        if (row, column) not in self._splines:
            entry = self.Y_table[:, :, row, column]                      # (P, M)
            self._splines[(row, column)] = (RectBivariateSpline(self.omega_grid, self.amplitude_grid, entry.real),
                                            RectBivariateSpline(self.omega_grid, self.amplitude_grid, entry.imag))
        return self._splines[(row, column)]

    def _evaluate(self, omega, amplitude, harmonics, out_dofs, in_dofs, d_omega=0, d_amplitude=0):
        """Y or one partial derivative at [out_dofs, in_dofs], (1, |out|, |in|)."""
        self._check_first_harmonic(harmonics)
        if not self.omega_grid[0] <= omega <= self.omega_grid[-1]:
            raise ValueError(f"omega = {omega:.6g} rad/s is outside the table "
                             f"[{self.omega_grid[0]:.6g}, {self.omega_grid[-1]:.6g}] rad/s")
        if amplitude > self.amplitude_grid[-1]:
            raise ValueError(f"amplitude {amplitude:.6g} above the largest tabulated level "
                             f"{self.amplitude_grid[-1]:.6g}")
        below = amplitude < self.amplitude_grid[0]
        if below:
            warnings.warn("ExperimentalAmplitudeFRF: amplitude below the smallest tabulated level - "
                          "holding the value of the smallest level (linear small-amplitude limit)")
            if d_amplitude:
                return np.zeros((1, np.size(out_dofs), np.size(in_dofs)), dtype=complex)
            amplitude = self.amplitude_grid[0]
        values = np.empty((np.size(out_dofs), np.size(in_dofs)), dtype=complex)
        for i, row in enumerate(np.atleast_1d(out_dofs)):
            for j, column in enumerate(np.atleast_1d(in_dofs)):
                spline_re, spline_im = self._spline(int(row), int(column))
                values[i, j] = (spline_re.ev(omega, amplitude, dx=d_omega, dy=d_amplitude)
                                + 1j * spline_im.ev(omega, amplitude, dx=d_omega, dy=d_amplitude))
        return values[None]

    def compute_FRF(self, omega, amplitude, harmonics, out_dofs, in_dofs):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs)

    def compute_FRF_derivative(self, omega, amplitude, harmonics, out_dofs, in_dofs, Y_cache):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs, d_omega=1)

    def compute_FRF_derivative_amplitude(self, omega, amplitude, harmonics, out_dofs, in_dofs):
        return self._evaluate(omega, amplitude, harmonics, out_dofs, in_dofs, d_amplitude=1)


class BlockDiagonalFRF(FRFProvider):
    """
    Uncoupled admittance of several substructures, each supplied by its own
    provider, as the block-diagonal Y = blkdiag(Y^1, ..., Y^Ns).

    Substructure s owns a contiguous range of output DoFs and of input DoFs,
    in the order of the providers list; the ranges must follow the column
    order of the FBS Boolean matrices. Output and input ranges are kept
    separately, so rectangular (non-collocated) providers are allowed.
    Entries between different substructures are zero.
    """

    def __init__(self, providers):
        self.providers = list(providers)
        if not self.providers:
            raise ValueError("BlockDiagonalFRF needs at least one provider")
        for provider in self.providers:
            frf_type = getattr(provider, "frf_type", "receptance")
            if frf_type != "receptance":
                raise ValueError(f"All providers must synthesize receptance, got '{frf_type}'")
        n_out = [getattr(provider, "n_dofs_out", provider.n_dofs) for provider in self.providers]
        n_in = [getattr(provider, "n_dofs_in", provider.n_dofs) for provider in self.providers]
        self._out_offsets = np.concatenate(([0], np.cumsum(n_out)))   # (Ns + 1,)
        self._in_offsets = np.concatenate(([0], np.cumsum(n_in)))
        self.frf_type = "receptance"
        # amplitude-dependent substructures: position in the amplitude vector a,
        # in the order of the providers list, and their global control DoFs
        self._amplitude_index = {}
        control_dofs = []
        for s, provider in enumerate(self.providers):
            if isinstance(provider, AmplitudeFRFProvider):
                self._amplitude_index[s] = len(control_dofs)
                control_dofs.append(self._out_offsets[s] + provider.control_dof)
        self.control_dofs = np.asarray(control_dofs, dtype=int)
        self.n_amplitudes = len(control_dofs)

    @property
    def reference_amplitudes(self) -> array:
        return np.array([self.providers[s].reference_amplitude for s in self._amplitude_index])

    def _amplitude(self, amplitudes, s):
        if amplitudes is None:
            raise ValueError("BlockDiagonalFRF with amplitude-dependent substructures needs amplitudes")
        return float(np.asarray(amplitudes)[self._amplitude_index[s]])

    @property
    def n_dofs(self) -> int:
        return int(self._out_offsets[-1])            # alias of n_dofs_out

    @property
    def n_dofs_out(self) -> int:
        return int(self._out_offsets[-1])

    @property
    def n_dofs_in(self) -> int:
        return int(self._in_offsets[-1])

    def _blocks(self, out_dofs, in_dofs):
        """Per substructure: its index, its provider, the positions within the
        requested out/in lists and the corresponding local DoF indices."""
        out_dofs, in_dofs = np.atleast_1d(out_dofs), np.atleast_1d(in_dofs)
        for s, provider in enumerate(self.providers):
            out_mask = (out_dofs >= self._out_offsets[s]) & (out_dofs < self._out_offsets[s + 1])
            in_mask = (in_dofs >= self._in_offsets[s]) & (in_dofs < self._in_offsets[s + 1])
            if np.any(out_mask) and np.any(in_mask):
                out_positions, in_positions = np.flatnonzero(out_mask), np.flatnonzero(in_mask)
                yield (s, provider, out_positions, in_positions,
                       out_dofs[out_mask] - self._out_offsets[s],
                       in_dofs[in_mask] - self._in_offsets[s])

    def compute_FRF(self, omega: float, harmonics, out_dofs, in_dofs, amplitudes=None) -> array:
        result = np.zeros((len(harmonics), np.size(out_dofs), np.size(in_dofs)), dtype=complex)
        for s, provider, out_positions, in_positions, local_out, local_in in self._blocks(out_dofs, in_dofs):
            if s in self._amplitude_index:
                block = provider.compute_FRF(omega, self._amplitude(amplitudes, s), harmonics, local_out, local_in)
            else:
                block = provider.compute_FRF(omega, harmonics, local_out, local_in)
            result[:, out_positions[:, None], in_positions[None, :]] = block
        return result                                # (Nh, |out|, |in|)

    def compute_FRF_derivative(self, omega: float, harmonics, out_dofs, in_dofs,
                               Y_cache: array, amplitudes=None) -> array:
        """dY/domega; amplitude-dependent blocks at fixed amplitude."""
        result = np.zeros((len(harmonics), np.size(out_dofs), np.size(in_dofs)), dtype=complex)
        for s, provider, out_positions, in_positions, local_out, local_in in self._blocks(out_dofs, in_dofs):
            block_cache = None if Y_cache is None else Y_cache[:, out_positions[:, None], in_positions[None, :]]
            if s in self._amplitude_index:
                block = provider.compute_FRF_derivative(omega, self._amplitude(amplitudes, s), harmonics,
                                                        local_out, local_in, block_cache)
            else:
                block = provider.compute_FRF_derivative(omega, harmonics, local_out, local_in, block_cache)
            result[:, out_positions[:, None], in_positions[None, :]] = block
        return result                                # (Nh, |out|, |in|)

    def compute_FRF_derivative_amplitude(self, omega: float, harmonics, out_dofs, in_dofs, amplitudes) -> array:
        """dY/da^s at fixed omega for every amplitude, (N_a, Nh, |out|, |in|);
        entry s is nonzero only in the block of substructure s."""
        result = np.zeros((self.n_amplitudes, len(harmonics), np.size(out_dofs), np.size(in_dofs)),
                          dtype=complex)
        for s, provider, out_positions, in_positions, local_out, local_in in self._blocks(out_dofs, in_dofs):
            if s in self._amplitude_index:
                result[self._amplitude_index[s]][:, out_positions[:, None], in_positions[None, :]] = \
                    provider.compute_FRF_derivative_amplitude(
                        omega, self._amplitude(amplitudes, s), harmonics, local_out, local_in)
        return result


