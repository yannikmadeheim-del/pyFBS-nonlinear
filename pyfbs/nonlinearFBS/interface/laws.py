"""Joint laws: the physics of a joint, independent of how it is solved.

A law is a small class with a force and its derivatives. Which solution scheme uses it
(AFT, DLFT, complex stiffness) and on which interface pairs it acts is decided by the
joint that holds it (see aft.py, dlft.py, complex_stiffness.py).
"""
from abc import ABC, abstractmethod
import warnings

import numpy as np
from scipy.interpolate import RectBivariateSpline


class TimeDomainLaw(ABC):
    """f(q, qdot, tau) on n interface DoFs, evaluated at all N_t time samples at once.

    q and qdot are the relative displacement and the physical relative velocity,
    shape (N_t, n, 1); tau = omega t, shape (N_t,).
    """

    @abstractmethod
    def force(self, q, qdot, tau) -> np.ndarray:
        """f, shape (N_t, n, 1)."""

    @abstractmethod
    def jacobian_q(self, q, qdot, tau) -> np.ndarray:
        """df/dq, shape (N_t, n, n)."""

    @abstractmethod
    def jacobian_qdot(self, q, qdot, tau) -> np.ndarray:
        """df/dqdot, shape (N_t, n, n)."""


class FrictionLaw(ABC):
    """f^F(q^F, qdot^F, f^N, tau) on the n_F friction DoFs of a DLFT joint, driven by the
    DLFT normal force f^N on its n_N normal DoFs. Shapes: q, qdot (N_t, n_F, 1),
    f_normal (N_t, n_N, 1)."""

    @abstractmethod
    def force(self, q, qdot, f_normal, tau) -> np.ndarray:
        """f^F, shape (N_t, n_F, 1)."""

    @abstractmethod
    def jacobian_q(self, q, qdot, f_normal, tau) -> np.ndarray:
        """df^F/dq^F, shape (N_t, n_F, n_F)."""

    @abstractmethod
    def jacobian_qdot(self, q, qdot, f_normal, tau) -> np.ndarray:
        """df^F/dqdot^F, shape (N_t, n_F, n_F)."""

    @abstractmethod
    def jacobian_normal(self, q, qdot, f_normal, tau) -> np.ndarray:
        """df^F/df^N, shape (N_t, n_F, n_N)."""


class ComplexStiffnessLaw(ABC):
    """Diagonal first-harmonic joint law F_j = k*_j(omega, a_j) Q_j, with a_j the physical
    first-harmonic amplitude of DoF j, shape (n,), in the units of the FRF.

    The derivatives are partial: d/da_j at fixed omega, d/domega at fixed a_j. A constant
    may be returned as a scalar; it is broadcast to all DoFs.
    """

    @abstractmethod
    def stiffness(self, omega: float, amplitude: np.ndarray) -> np.ndarray:
        """k*_j, shape (n,), complex."""

    @abstractmethod
    def derivative_amplitude(self, omega: float, amplitude: np.ndarray) -> np.ndarray:
        """dk*_j/da_j, shape (n,), complex."""

    @abstractmethod
    def derivative_omega(self, omega: float, amplitude: np.ndarray) -> np.ndarray:
        """dk*_j/domega, shape (n,), complex."""


class ComplexStiffnessTable(ComplexStiffnessLaw):
    """
    Complex stiffness from tabulated data, interpolated with bicubic splines over
    (omega, amplitude), separately for the real and imaginary part of each DoF.

    Below the smallest tabulated amplitude the value of the smallest level is held
    (linear small-amplitude limit, zero amplitude derivative). A frequency outside the
    grid or an amplitude above the largest level raises ValueError.

    :param omega: frequency grid, strictly increasing, shape (P,) [rad/s], P >= 4
    :param amplitude: amplitude grid of each DoF (column j for DoF j), strictly increasing
        per column, shape (M, n), M >= 4, in the units of the FRF
    :param K: complex stiffness k*_j(omega_p, a_mj), shape (P, M, n)
    """

    def __init__(self, omega, amplitude, K):
        self.omega_grid = np.asarray(omega, dtype=float)
        self.amplitude_grid = np.asarray(amplitude, dtype=float)
        self.K_table = np.asarray(K, dtype=complex)
        if self.omega_grid.ndim != 1 or self.amplitude_grid.ndim != 2 or self.K_table.ndim != 3:
            raise ValueError("omega must be 1D, amplitude 2D (M, n) and K 3D (P, M, n)")
        if self.K_table.shape != (len(self.omega_grid), *self.amplitude_grid.shape):
            raise ValueError(f"K must have shape (P, M, n) = "
                             f"({len(self.omega_grid)}, {self.amplitude_grid.shape[0]}, {self.amplitude_grid.shape[1]}), "
                             f"got {self.K_table.shape}")
        if not np.all(np.diff(self.omega_grid) > 0):
            raise ValueError("omega-table is not strictly increasing")
        if not np.all(np.diff(self.amplitude_grid, axis=0) > 0):
            raise ValueError("amplitude-table is not strictly increasing")
        if self.omega_grid.shape[0] < 4:
            raise ValueError("at least 4 samples along the omega axis needed")
        if self.amplitude_grid.shape[0] < 4:
            raise ValueError("at least 4 samples along the amplitude axis needed")
        self._splines = []       # one (real, imag) pair per DoF
        for j in range(self.K_table.shape[2]):
            a_j = self.amplitude_grid[:, j]
            K_j = self.K_table[:, :, j]
            self._splines.append((RectBivariateSpline(self.omega_grid, a_j, K_j.real),
                                  RectBivariateSpline(self.omega_grid, a_j, K_j.imag)))

    def _evaluate(self, omega, amplitude, d_omega=0, d_amplitude=0):
        """k*_j or one of its partial derivatives for every DoF, shape (n,), complex."""
        if not self.omega_grid[0] <= omega <= self.omega_grid[-1]:
            raise ValueError(f"omega = {omega:.6g} rad/s is outside the table "
                             f"[{self.omega_grid[0]:.6g}, {self.omega_grid[-1]:.6g}] rad/s")
        above = amplitude > self.amplitude_grid[-1]
        if np.any(above):
            raise ValueError(f"amplitude above the largest tabulated level "
                             f"for DoFs {np.flatnonzero(above).tolist()}")
        below = amplitude < self.amplitude_grid[0]
        if np.any(below):
            warnings.warn("ComplexStiffnessTable: amplitude below the smallest tabulated level - "
                          "holding the value of the smallest level (linear small-amplitude limit)")
        amplitude = np.maximum(amplitude, self.amplitude_grid[0])
        values = np.empty(len(self._splines), dtype=complex)
        for j, (spline_re, spline_im) in enumerate(self._splines):
            values[j] = (spline_re.ev(omega, amplitude[j], dx=d_omega, dy=d_amplitude)
                         + 1j * spline_im.ev(omega, amplitude[j], dx=d_omega, dy=d_amplitude))
        if d_amplitude:
            values[below] = 0.0
        return values

    def stiffness(self, omega, amplitude):
        return self._evaluate(omega, amplitude)

    def derivative_amplitude(self, omega, amplitude):
        return self._evaluate(omega, amplitude, d_amplitude=1)

    def derivative_omega(self, omega, amplitude):
        return self._evaluate(omega, amplitude, d_omega=1)
