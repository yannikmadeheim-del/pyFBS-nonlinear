"""External force F^ext on the substructure input DoFs, given as one period in the
dimensionless time tau = omega t. The Solver samples it on its N_t time points and
transforms it into harmonic coefficients."""
from abc import ABC, abstractmethod

import numpy as np


class Excitation(ABC):
    """One period of the external force on the input DoFs."""

    @abstractmethod
    def time_series(self, tau: np.ndarray, n_dofs_in: int) -> np.ndarray:
        """f^ext(tau) on all input DoFs, shape (N_t, n_dofs_in, 1)."""


class HarmonicForce(Excitation):
    """f^ext(tau) = amplitude cos(tau) on the input DoFs dofs.

    :param dofs: input DoF indices (columns of B_f and of the admittance)
    :param amplitude: force amplitude, scalar or one value per DoF
    """

    def __init__(self, dofs, amplitude):
        self.dofs = np.atleast_1d(np.asarray(dofs, dtype=int))
        self.amplitude = amplitude

    def time_series(self, tau, n_dofs_in):
        force = np.zeros((len(tau), n_dofs_in, 1))
        force[:, self.dofs, 0] = self.amplitude * np.cos(tau)[:, None]
        return force


class ForceTimeSeries(Excitation):
    """Any periodic force, e.g. several harmonics or a static preload.

    :param function: callable tau -> f^ext(tau), shape (N_t, n_dofs_in, 1)
    """

    def __init__(self, function):
        self.function = function

    def time_series(self, tau, n_dofs_in):
        force = np.asarray(self.function(tau), dtype=float)
        if force.shape != (len(tau), n_dofs_in, 1):
            raise ValueError(f"The force function must return shape {(len(tau), n_dofs_in, 1)}, "
                             f"got {force.shape}")
        return force
