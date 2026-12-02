# Ported into pyFBS from pyhbm (branch vandcard_DLFT, commit 462a081).
# Original Fourier/HBM machinery by Tiago Martins; see https://github.com/tiagomrns/pyhbm.
from __future__ import annotations
import numpy as np
from numpy import array, concatenate, unique, hstack, array_split, vstack, einsum, pi, linspace, zeros, eye, kron, diag, where, block, zeros_like, vdot, sqrt
from numpy.fft import rfft, irfft, fft, ifft

class Fourier(object):
    """Multi-harmonic Fourier coefficient container, shape (Nh, d, 1) complex,
    in the rfft convention: c_0 = Nt*a_0 (no factor 2) and
    c_k = (Nt/2)*(a_k - i*b_k) for k >= 1.  The harmonic set, sample count and
    adimensional time grid are CLASS-level tables shared by every instance --
    size them via update_class_variables (normally through
    HarmonicBalanceMethod.update_dependencies) before building problems.
    """

    harmonics = unique(array([1,3]))
    sample_number = 400
    number_of_harmonics = len(harmonics)
    harmonic_truncation_order = max(abs(harmonics))
    number_of_time_samples = sample_number
    adimensional_time_samples = linspace(0, 2*pi, number_of_time_samples, endpoint=False)
    
    @staticmethod
    def update_class_variables(harmonics: array, sample_number: int):
        indexes = sorted(unique(harmonics, return_index=True)[1])
        Fourier.harmonics = array(harmonics)[indexes]
        Fourier.sample_number = sample_number

        Fourier.number_of_harmonics = len(Fourier.harmonics)
        Fourier.harmonic_truncation_order = max(abs(Fourier.harmonics))
        Fourier.number_of_time_samples = sample_number
        Fourier.adimensional_time_samples = linspace(0, 2*pi, Fourier.number_of_time_samples, endpoint=False)
        
    def __init__(self, coefficients: array) -> None:
        """
        Creates a Fourier instance from a set of Fourier coefficients
        """
        assert coefficients.shape[0] == Fourier.number_of_harmonics, \
            f"Number of harmonics is {Fourier.number_of_harmonics}, but {len(coefficients)} coefficients were provided."

        self.coefficients = coefficients
        self.time_series = None
        self.adimensional_time_derivative = None

    def compute_adimensional_time_derivative(self):
        self.adimensional_time_derivative = einsum('i,ijk->ijk', Fourier.harmonics, self.coefficients) * 1j
    
    def get_adimensional_time_derivative(self):
        if self.adimensional_time_derivative is None:
            self.compute_adimensional_time_derivative()
        return self.adimensional_time_derivative
    
    def new_from_time_series(time_series: array):
        pass
    
    def compute_time_series(self):
        pass

    def __add__(self, other):
        return Fourier(coefficients = self.coefficients + other.coefficients)

    def __sub__(self, other):
        return Fourier(coefficients = self.coefficients - other.coefficients)

    def __mul__(self, other: float):
        return Fourier(coefficients = self.coefficients * other)

    def __rmul__(self, other: float):
        return Fourier(coefficients = self.coefficients * other)
    
    def __array__(self):
        # (Nh, d, 1) -> (Nh*d, 1) is a plain C-order flatten, so reshape (a free
        # view) replaces the per-harmonic vstack copy.
        R = self.coefficients.real.reshape(-1, 1)
        I = self.coefficients.imag.reshape(-1, 1)
        return concatenate((R, I))
    
    @staticmethod
    def new_from_RI(RI: array):
        complex_dimension = len(RI) // 2
        fourier_C = RI[:complex_dimension] + 1j*RI[complex_dimension:]
        return Fourier(array(array_split(fourier_C, Fourier.number_of_harmonics)))
    
    @staticmethod
    def coefficients_to_RI(coeffs):
        # (Nh, d, 1) -> (Nh*d, 1) flatten via reshape view, then stack [Re; Im].
        R = coeffs.real.reshape(-1, 1)
        I = coeffs.imag.reshape(-1, 1)
        return concatenate((R, I))
    
    @staticmethod
    def zeros(dimension: int):
        return Fourier(zeros((Fourier.number_of_harmonics, dimension, 1), dtype=complex))
    
    @staticmethod
    def new_from_first_harmonic(first_harmonic: array):
        assert 1 in Fourier.harmonics, "Fourier: Harmonic 1 is not in the list of harmonics"
        z1 = first_harmonic * 0.5 * Fourier.number_of_time_samples
        zz = zeros_like(z1)
        zz_fill = [zz if h !=1 else z1 for h in Fourier.harmonics]
        return Fourier(array(zz_fill))
    
class Fourier_Real(Fourier):
    """Real-signal specialization: new_from_time_series samples via the rFFT
    and keeps only the retained harmonics; compute_time_series zero-pads the
    coefficients and inverse-rFFTs back to one period of Nt samples."""
    def new_from_time_series(time_series: array):
        """
        Computes the Fourier coefficients (Fourier instance) of a time series by executing the Real Fast Fourier transform (rFFT)
        """
        all_coefficients = rfft(time_series, axis=0)
        new = Fourier(all_coefficients[Fourier.harmonics])
        new.time_series = time_series
        return new
    
    def compute_time_series(self) -> None:
        if self.time_series is None:
            shape = list(self.coefficients.shape)
            shape[0] = Fourier.harmonic_truncation_order + 1
            new_coeff = zeros(shape, dtype=complex)
            new_coeff[Fourier.harmonics] = self.coefficients
            # inverse of Real FFT
            self.time_series = irfft(new_coeff, axis=0, n=Fourier.number_of_time_samples)
        return self.time_series


def block_diag_stack_to_RI(blocks: array) -> array:
    """Embed a block-diagonal complex operator, given as a (Nh, a, b) stack of
    per-harmonic blocks, into the dense real [[Re, -Im], [Im, Re]] form used by
    the Newton solver. Only interface-sized operators should pass through here:
    the result is a dense (2*Nh*a, 2*Nh*b) matrix.
    """
    Nh, a, b = blocks.shape
    Re = zeros((Nh * a, Nh * b))
    Im = zeros((Nh * a, Nh * b))
    for k in range(Nh):
        Re[k * a:(k + 1) * a, k * b:(k + 1) * b] = blocks[k].real
        Im[k * a:(k + 1) * a, k * b:(k + 1) * b] = blocks[k].imag
    return block([[Re, -Im], [Im, Re]])


class FourierOmegaPoint(object):
    """One continuation point (x, omega): multi-harmonic interface coefficients
    plus angular frequency [rad/s].  Doubles as a per-point memo -- the
    attributes initialized to None below cache frequency-domain operators and
    DLFT states evaluated at this point, so residue, Jacobian and dR/domega
    share one evaluation.  A fresh point is created for every Newton trial, so
    the caches never need invalidation.
    """
    def __init__(self, fourier: Fourier, omega: float):
        self.fourier: Fourier = fourier
        self.omega: float = omega
        self.RI = None
        self.time_series_derivative = None
        self.Gdot = None             # AFT: JacobianFourier of df_nl/dqdot
        self.Y_cache = None          # Y(n*omega) on in_dofs, (Nh, n_in, n_in) stack
        self.dY_cache = None         # dY/dω — reused by dR/dω and DLFT dF_int/dω
        self.nonlinear_term_cache = None
        self.BY_cache = None        # B @ Y  (FBSProblem: (Nh, n_int, d_total) stack; legacy classes: dense)
        self.BYBT_RI_cache = None   # dense RI form of B @ Y @ B.T  (reused by Jacobian + dR/dω)
        self.Yr_cache = None         # Y_r = B Y B^T  (FBSProblem: (Nh, n_int, n_int) stack; legacy: dense)
        self.Fext_admr_cache = None  # F_adm = B Y f_ext  ((Nh, n_int, 1) stack) — reused by residue and Zr_rhs
        self.Zr_rhs = None           # solve(Y_r, F_adm − Q_rel)  ((Nh, n_int, 1) stack in DLFT methods)
        self.lambda_corrected = None # corrected contact force λ̃ = DFT[max(0, λ_p)]
        self.contact_mask = None     # time-domain Boolean mask m = (λ_p > 0)
        self.F_int_cache = None      # DLFT+AFT: assembled L^N,T F^N + L^F,T F^F + F^nl,A
        self.f_normal = None         # DLFT+AFT: truncated normal force f^N(t), (Nt, n_N, 1)
        self.H_kernel = None         # DLFT+AFT: JacobianFourier of the contact indicator b_k
        self.P_kernel = None         # DLFT+AFT: JacobianFourier of df^F/df^N
        self.GdotF = None            # DLFT+AFT: JacobianFourier of df^F/dqdot^F,rel
        self.sub_points = None       # CombinedJointLaw: points of the AFT and stiffness-map pairs

    @staticmethod
    def new_from_RI_omega(RI_omega: array):
        # in case omega is not included in the array
        if len(RI_omega) % 2 == 0:
            RI_omega = vstack((RI_omega, 0))
            
        omega = RI_omega[-1,0]
        fourier = Fourier.new_from_RI(RI_omega[:-1])
        return FourierOmegaPoint(fourier=fourier, omega=omega)

    def __add__ (self, other):
        if isinstance(other, np.ndarray):
            other = FourierOmegaPoint.new_from_RI_omega(other)
        
        return FourierOmegaPoint(self.fourier + other.fourier, self.omega + other.omega)

    def __sub__ (self, other):
        if isinstance(other, np.ndarray):
            other = FourierOmegaPoint.new_from_RI_omega(other)
        
        return FourierOmegaPoint(self.fourier - other.fourier, self.omega - other.omega)
    
    def __mul__ (self, other: float| complex):
        return FourierOmegaPoint(self.fourier*other, self.omega*other)
    
    def __array__(self):
        if self.RI is None:
            self.RI = vstack((self.fourier.__array__(), self.omega))
        return self.RI

    def with_coefficients(self, fourier: Fourier):
        """A new point at the same omega with other coefficients. The caches that depend
        only on omega are carried over; all others start empty."""
        point = FourierOmegaPoint(fourier, self.omega)
        point.Y_cache = self.Y_cache
        point.dY_cache = self.dY_cache
        point.BY_cache = self.BY_cache
        point.Yr_cache = self.Yr_cache
        point.Fext_admr_cache = self.Fext_admr_cache
        point.BYBT_RI_cache = self.BYBT_RI_cache
        return point

    def at_omega(self, omega: float):
        """The same coefficients at another angular frequency, without caches."""
        return FourierOmegaPoint(self.fourier, float(omega))

    def adimensional_time_derivative_RI(self) -> array:
        adimensional_time_derivative = self.fourier.get_adimensional_time_derivative()
        R = vstack(adimensional_time_derivative.real)
        I = vstack(adimensional_time_derivative.imag)
        return vstack((R, I, 0.0))
    
    def zero_amplitude(dimension: int, omega: float):
        return FourierOmegaPoint(Fourier.zeros(dimension), omega)
    
    def new_from_first_harmonic(first_harmonic: array, omega: float):
        return FourierOmegaPoint(Fourier.new_from_first_harmonic(first_harmonic), omega)

    def compute_time_series_derivative(self):
        if self.time_series_derivative is None:
            qdot_coefficients = self.omega * self.fourier.get_adimensional_time_derivative()
            qdot_fourier = Fourier_Real(qdot_coefficients)
            Fourier_Real.compute_time_series(qdot_fourier)
            self.time_series_derivative = qdot_fourier.time_series
        return self.time_series_derivative


class ExtendedOmegaPoint(FourierOmegaPoint):
    """Continuation point of FBSProblem_inc_rigid.

    fourier:    relative displacement of the compliant pairs, (Nh, n_J, 1)
    lambda_rig: Lagrange multipliers of the rigid pairs, (Nh, n_rig, 1)
    amplitudes: physical amplitudes of the amplitude-dependent substructures, (N_a,)
    omega:      angular frequency [rad/s]

    Real vector layout [Re Q^J; Im Q^J; Re Lambda^rig; Im Lambda^rig; a; omega].
    The interface methods read only fourier and omega, so for them this is an
    ordinary FourierOmegaPoint, and their caches are stored on it as usual.
    """
    def __init__(self, fourier: Fourier, lambda_rig: Fourier, amplitudes, omega: float):
        super().__init__(fourier, omega)
        self.lambda_rig: Fourier = lambda_rig
        self.amplitudes = np.asarray(amplitudes, dtype=float).reshape(-1)
        self.dY_da_cache = None      # dY/da^s for every amplitude, (N_a, Nh, n_out, n_in)

    @staticmethod
    def zero_amplitude(n_J: int, n_rig: int, n_a: int, omega: float):
        return ExtendedOmegaPoint(Fourier.zeros(n_J), Fourier.zeros(n_rig), zeros(n_a), omega)

    def __array__(self):
        if self.RI is None:
            self.RI = vstack((self.fourier.__array__(), self.lambda_rig.__array__(),
                              self.amplitudes.reshape(-1, 1), [[self.omega]]))
        return self.RI

    def from_vector(self, vector: array):
        """A point with this point's block sizes from a real vector, with or
        without the trailing omega entry (omega = 0 if it is missing)."""
        Nh = Fourier.number_of_harmonics
        end_J = 2 * Nh * self.fourier.coefficients.shape[1]
        end_rig = end_J + 2 * Nh * self.lambda_rig.coefficients.shape[1]
        end_a = end_rig + len(self.amplitudes)
        omega = vector[end_a, 0] if len(vector) > end_a else 0.0
        return ExtendedOmegaPoint(Fourier.new_from_RI(vector[:end_J]),
                                  Fourier.new_from_RI(vector[end_J:end_rig]),
                                  vector[end_rig:end_a, 0], omega)

    def __add__(self, other):
        if isinstance(other, np.ndarray):
            other = self.from_vector(other)
        return ExtendedOmegaPoint(self.fourier + other.fourier, self.lambda_rig + other.lambda_rig,
                                  self.amplitudes + other.amplitudes, self.omega + other.omega)

    def __sub__(self, other):
        if isinstance(other, np.ndarray):
            other = self.from_vector(other)
        return ExtendedOmegaPoint(self.fourier - other.fourier, self.lambda_rig - other.lambda_rig,
                                  self.amplitudes - other.amplitudes, self.omega - other.omega)

    def __mul__(self, other: float):
        return ExtendedOmegaPoint(self.fourier * other, self.lambda_rig * other,
                                  self.amplitudes * other, self.omega * other)

    def at_omega(self, omega: float):
        return ExtendedOmegaPoint(self.fourier, self.lambda_rig, self.amplitudes, float(omega))

    def with_coefficients(self, fourier: Fourier):
        raise NotImplementedError("Finite-difference Jacobians are not supported for ExtendedOmegaPoint")

    def adimensional_time_derivative_RI(self) -> array:
        """Phase-shift direction for autonomous systems: the harmonic blocks
        rotate, amplitudes and omega do not change."""
        derivative_J = self.fourier.get_adimensional_time_derivative()
        derivative_rig = self.lambda_rig.get_adimensional_time_derivative()
        return vstack((Fourier.coefficients_to_RI(derivative_J), Fourier.coefficients_to_RI(derivative_rig),
                       zeros((len(self.amplitudes), 1)), [[0.0]]))


class JacobianFourier(object):
    """Real 2x2-block form of the AFT force Jacobian
    d(DFT[g(q(t))]) / d(Fourier coefficients):
    RR = dRe/dRe, RI = dRe/dIm, IR = dIm/dRe, II = dIm/dIm.
    The class tables harmonics_state = n - m (Toeplitz) and
    harmonics_state_conj = n + m (Hankel) index which FFT bins of the
    time-domain tangent enter block (n, m); rebuilt by update_class_variables
    whenever Fourier.harmonics changes.
    """

    harmonics_state = Fourier.harmonics[:, None] - Fourier.harmonics
    harmonics_state_conj = Fourier.harmonics[:, None] + Fourier.harmonics
    harmonics = unique(concatenate((unique(harmonics_state), unique(harmonics_state_conj))))
    number_of_harmonics = len(harmonics)
    harmonic_truncation_order = max(abs(harmonics))
    
    @staticmethod
    def update_class_variables():
        JacobianFourier.harmonics_state = Fourier.harmonics[:, None] - Fourier.harmonics
        JacobianFourier.harmonics_state_conj = Fourier.harmonics[:, None] + Fourier.harmonics
        JacobianFourier.harmonics = unique(concatenate((unique(JacobianFourier.harmonics_state), unique(JacobianFourier.harmonics_state_conj))))
        JacobianFourier.number_of_harmonics = len(JacobianFourier.harmonics)
        JacobianFourier.harmonic_truncation_order = max(JacobianFourier.harmonics)

    def __init__(self, RR: array, RI: array, IR: array, II: array) -> None:
        self.RR = RR
        self.RI = RI
        self.IR = IR
        self.II = II
        
    def new_from_time_series(time_series: array):
        pass
    
    def new_given_all_coefficients(all_coefficients: array):
        pass

class JacobianFourier_Real(JacobianFourier):

    def new_from_time_series(time_series: array):
        """
        Computes the JacobianFourier coefficients given a time series by executing the fast Fourier transform (FFT)
        """
        all_coefficients = fft(time_series, axis=0)
        return JacobianFourier_Real.new_given_all_coefficients(all_coefficients)

    def new_given_all_coefficients(all_coefficients: array):

        state = array([all_coefficients[harmonics] for harmonics in JacobianFourier.harmonics_state]) # row by row
        state_conj = array([all_coefficients[harmonics] for harmonics in JacobianFourier.harmonics_state_conj])

        plus  = state + state_conj
        minus = state - state_conj

        # Halve the DC column (harmonic m=0): in the rfft convention the DC bin
        # c_0 = N_t * a_0 has NO factor of 2, unlike c_k = (N_t/2)*(a_k - i b_k)
        # for k >= 1.  The Hankel doubling G_{n-m} + G_{n+m} is correct for
        # m >= 1; for m = 0 the two terms are identical (G_n) and naive addition
        # would over-count by a factor of 2.
        if 0 in Fourier.harmonics:
            m0 = list(Fourier.harmonics).index(0)
            plus[:, m0, :, :]  *= 0.5
            minus[:, m0, :, :] *= 0.5   # already zero by construction; kept for symmetry

        state_real = hstack(concatenate(plus,  axis=1)) / Fourier.number_of_time_samples
        state_imag = hstack(concatenate(minus, axis=1)) / Fourier.number_of_time_samples

        return JacobianFourier_Real(RR = state_real.real, RI = -state_imag.imag, IR = state_real.imag, II = state_imag.real)
