# Ported into pyFBS from pyhbm (branch vandcard_DLFT, commit 462a081).
# Original Fourier/HBM machinery by Tiago Martins; see https://github.com/tiagomrns/pyhbm.
"""Fourier discretisation of one period: harmonic coefficients, AFT transforms and the
Fourier form of time-domain force Jacobians.

The harmonic set and the number of time samples N_t are class-level tables shared by
every instance. Only :func:`set_discretisation` changes them; the :class:`~pyfbs.nonlinearFBS.Solver`
calls it before each solve, so a user never has to.
"""
from __future__ import annotations

import numpy as np
from numpy import array, concatenate, unique, hstack, array_split, einsum, pi, linspace, zeros, block
from numpy.fft import rfft, irfft, fft


class Fourier(object):
    """Multi-harmonic Fourier coefficients, shape (Nh, d, 1) complex, in the rfft
    convention: c_0 = N_t a_0 (no factor 2) and c_k = (N_t/2)(a_k - i b_k) for k >= 1,
    so the physical amplitude of harmonic k >= 1 is 2/N_t |c_k|.

    The harmonic set, N_t and the dimensionless time grid tau = omega t are class-level
    tables, set by :func:`set_discretisation`.
    """

    harmonics = unique(array([1, 3]))
    number_of_harmonics = len(harmonics)
    harmonic_truncation_order = max(abs(harmonics))
    number_of_time_samples = 400
    adimensional_time_samples = linspace(0, 2 * pi, number_of_time_samples, endpoint=False)

    @staticmethod
    def update_class_variables(harmonics: array, number_of_time_samples: int):
        indexes = sorted(unique(harmonics, return_index=True)[1])
        Fourier.harmonics = array(harmonics)[indexes]
        Fourier.number_of_harmonics = len(Fourier.harmonics)
        Fourier.harmonic_truncation_order = max(abs(Fourier.harmonics))
        Fourier.number_of_time_samples = number_of_time_samples
        Fourier.adimensional_time_samples = linspace(0, 2 * pi, number_of_time_samples, endpoint=False)

    def __init__(self, coefficients: array) -> None:
        assert coefficients.shape[0] == Fourier.number_of_harmonics, \
            f"Number of harmonics is {Fourier.number_of_harmonics}, but {len(coefficients)} coefficients were provided."
        self.coefficients = coefficients
        self.time_series = None
        self.adimensional_time_derivative = None

    def compute_adimensional_time_derivative(self):
        self.adimensional_time_derivative = einsum('i,ijk->ijk', Fourier.harmonics, self.coefficients) * 1j

    def get_adimensional_time_derivative(self):
        """Coefficients of d/dtau, i k c_k."""
        if self.adimensional_time_derivative is None:
            self.compute_adimensional_time_derivative()
        return self.adimensional_time_derivative

    def __array__(self):
        return Fourier.coefficients_to_RI(self.coefficients)

    @staticmethod
    def new_from_RI(RI: array):
        complex_dimension = len(RI) // 2
        fourier_C = RI[:complex_dimension] + 1j * RI[complex_dimension:]
        return Fourier(array(array_split(fourier_C, Fourier.number_of_harmonics)))

    @staticmethod
    def coefficients_to_RI(coefficients):
        """(Nh, d, 1) complex -> real (2 Nh d, 1) column [Re; Im], harmonic-major."""
        R = coefficients.real.reshape(-1, 1)
        I = coefficients.imag.reshape(-1, 1)
        return concatenate((R, I))

    @staticmethod
    def RI_to_coefficients(RI, dimension: int):
        """Real (2 Nh d, 1) column [Re; Im] -> (Nh, d, 1) complex; inverse of coefficients_to_RI."""
        half = len(RI) // 2
        return (RI[:half] + 1j * RI[half:]).reshape(Fourier.number_of_harmonics, dimension, 1)

    @staticmethod
    def zeros(dimension: int):
        return Fourier(zeros((Fourier.number_of_harmonics, dimension, 1), dtype=complex))

    @staticmethod
    def new_from_first_harmonic(first_harmonic: array):
        """Coefficients of a signal with the physical first-harmonic amplitudes
        first_harmonic (complex, shape (d, 1)) and no other harmonic."""
        assert 1 in Fourier.harmonics, "Fourier: Harmonic 1 is not in the list of harmonics"
        z1 = first_harmonic * 0.5 * Fourier.number_of_time_samples
        zz = np.zeros_like(z1)
        return Fourier(array([zz if h != 1 else z1 for h in Fourier.harmonics]))


class FourierReal(Fourier):
    """Real signals: new_from_time_series samples by the rFFT and keeps only the retained
    harmonics; compute_time_series zero-pads the coefficients and inverse-rFFTs back to
    one period of N_t samples."""

    @staticmethod
    def new_from_time_series(time_series: array):
        """Fourier coefficients of a real time series, shape (N_t, d, 1)."""
        all_coefficients = rfft(time_series, axis=0)
        new = Fourier(all_coefficients[Fourier.harmonics])
        new.time_series = time_series
        return new

    def compute_time_series(self) -> array:
        """One period, shape (N_t, d, 1), from the retained harmonics only."""
        if self.time_series is None:
            shape = list(self.coefficients.shape)
            shape[0] = Fourier.harmonic_truncation_order + 1
            new_coeff = zeros(shape, dtype=complex)
            new_coeff[Fourier.harmonics] = self.coefficients
            self.time_series = irfft(new_coeff, axis=0, n=Fourier.number_of_time_samples)
        return self.time_series


def time_series(coefficients) -> array:
    """One period of the signal with the given coefficients, shape (N_t, d, 1)."""
    return FourierReal.compute_time_series(Fourier(coefficients))


def velocity_time_series(coefficients, omega: float) -> array:
    """One period of d/dt of the signal: the coefficients omega i k c_k, inverse-rFFT."""
    derivative = Fourier(coefficients).get_adimensional_time_derivative()
    return FourierReal.compute_time_series(FourierReal(omega * derivative))


def block_diag_stack_to_RI(blocks: array) -> array:
    """Embed a block-diagonal complex operator, given as a (Nh, a, b) stack of
    per-harmonic blocks, into the dense real [[Re, -Im], [Im, Re]] form used by the
    Newton solver. Only interface-sized operators should pass through here: the result
    is a dense (2 Nh a, 2 Nh b) matrix.
    """
    Nh, a, b = blocks.shape
    Re = zeros((Nh * a, Nh * b))
    Im = zeros((Nh * a, Nh * b))
    for k in range(Nh):
        Re[k * a:(k + 1) * a, k * b:(k + 1) * b] = blocks[k].real
        Im[k * a:(k + 1) * a, k * b:(k + 1) * b] = blocks[k].imag
    return block([[Re, -Im], [Im, Re]])


class JacobianFourier(object):
    """Real 2x2-block form of the AFT force Jacobian d(DFT[g(q(t))]) / d(Fourier coefficients):
    RR = dRe/dRe, RI = dRe/dIm, IR = dIm/dRe, II = dIm/dIm.

    The class tables harmonics_state = n - m (Toeplitz) and harmonics_state_conj = n + m
    (Hankel) index which FFT bins of the time-domain tangent enter block (n, m); rebuilt
    by update_class_variables whenever Fourier.harmonics changes.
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
        JacobianFourier.harmonics = unique(concatenate((unique(JacobianFourier.harmonics_state),
                                                        unique(JacobianFourier.harmonics_state_conj))))
        JacobianFourier.number_of_harmonics = len(JacobianFourier.harmonics)
        JacobianFourier.harmonic_truncation_order = max(JacobianFourier.harmonics)

    def __init__(self, RR: array, RI: array, IR: array, II: array) -> None:
        self.RR = RR
        self.RI = RI
        self.IR = IR
        self.II = II

    def to_RI(self) -> array:
        """The dense real map on [Re Q; Im Q]."""
        return block([[self.RR, self.RI], [self.IR, self.II]])


class JacobianFourierReal(JacobianFourier):

    @staticmethod
    def new_from_time_series(time_series: array):
        """JacobianFourier of a time-domain tangent, shape (N_t, a, b), by the FFT."""
        all_coefficients = fft(time_series, axis=0)
        return JacobianFourierReal.new_given_all_coefficients(all_coefficients)

    @staticmethod
    def new_given_all_coefficients(all_coefficients: array):
        state = array([all_coefficients[harmonics] for harmonics in JacobianFourier.harmonics_state])
        state_conj = array([all_coefficients[harmonics] for harmonics in JacobianFourier.harmonics_state_conj])

        plus = state + state_conj
        minus = state - state_conj

        # Halve the DC column (harmonic m = 0): in the rfft convention the DC bin
        # c_0 = N_t a_0 has no factor 2, unlike c_k = (N_t/2)(a_k - i b_k) for k >= 1.
        # The Hankel doubling G_{n-m} + G_{n+m} is correct for m >= 1; for m = 0 the
        # two terms are identical (G_n) and plain addition would count it twice.
        if 0 in Fourier.harmonics:
            m0 = list(Fourier.harmonics).index(0)
            plus[:, m0, :, :] *= 0.5
            minus[:, m0, :, :] *= 0.5   # zero by construction; kept for symmetry

        state_real = hstack(concatenate(plus, axis=1)) / Fourier.number_of_time_samples
        state_imag = hstack(concatenate(minus, axis=1)) / Fourier.number_of_time_samples

        return JacobianFourierReal(RR=state_real.real, RI=-state_imag.imag,
                                   IR=state_real.imag, II=state_imag.real)


def set_discretisation(harmonics, number_of_time_samples: int):
    """Set the class tables of Fourier and JacobianFourier."""
    Fourier.update_class_variables(harmonics, number_of_time_samples)
    JacobianFourier.update_class_variables()


def physical_amplitude(coefficients, harmonic: int):
    """Physical complex amplitude of one retained harmonic, a_k - i b_k:
    2/N_t c_k for k >= 1 and c_0/N_t for the mean. The harmonic index runs over
    axis 1 of coefficients, shape (n_points, Nh, ...)."""
    position = [int(h) for h in Fourier.harmonics].index(harmonic)
    factor = 1.0 if harmonic == 0 else 2.0
    return coefficients[:, position] * factor / Fourier.number_of_time_samples
