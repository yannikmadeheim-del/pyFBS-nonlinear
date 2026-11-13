"""Finite-difference Jacobians of a residual R(Q_rel, omega)."""
import numpy as np
from .frequency_domain import Fourier, FourierOmegaPoint

class ForwardDifference:
    """(f(x + h) - f(x)) / h, error of order h."""

    def __init__(self, relative_step=1e-7):
        self.relative_step = relative_step

    def quotient(self, evaluate, step):
        return (evaluate(step) - evaluate(0)) / step

class CentralDifference:
    """(f(x + h) - f(x - h)) / (2h), error of order h^2."""

    def __init__(self, relative_step=1e-6):
        self.relative_step = relative_step

    def quotient(self, evaluate, step):
        return (evaluate(step) - evaluate(-step)) / (2*step)

class FiniteDifferenceJacobian:
    """
    :param residual_func: function FourierOmegaPoint -> real array (n, 1)
    :param fd_scheme: ForwardDifference or CentralDifference
    """

    def __init__(self, residual_func, fd_scheme):
        self.residual_func = residual_func
        self.fd_scheme = fd_scheme

    def wrt_omega(self, x):
        """dR/domega at the point x, real, shape (n, 1)."""
        step = self.fd_scheme.relative_step * np.abs(x.omega)

        def evaluate(s):
            if s==0:
                return self.residual_func(x)
            else:
                disturbed_point = FourierOmegaPoint(Fourier(x.fourier.coefficients), x.omega + s)
                disturbed_residual = self.residual_func(disturbed_point)
                return disturbed_residual

        return self.fd_scheme.quotient(evaluate, step)

    def wrt_coefficients(self, x):
        """dR/dQ_rel at the point x, real, shape (n, n).
        Column j belongs to component j of [Re Q_rel; Im Q_rel]."""
        state = Fourier.coefficients_to_RI(x.fourier.coefficients)
        n = len(state)
        base_value = self.residual_func(x)
        step = self.fd_scheme.relative_step * max(np.max(np.abs(state)), np.max(np.abs(base_value)))
        jacobian = np.zeros((n, n))
        for j in range(n):
            direction = np.zeros((n,1))
            direction[j] = 1
            def evaluate(s):
                if s==0:
                    return base_value
                else:
                    disturbed_point = FourierOmegaPoint(Fourier.new_from_RI(state + direction*s), x.omega)
                    disturbed_residual = self.residual_func(disturbed_point)
                    return disturbed_residual
            jacobian[:, [j]] = self.fd_scheme.quotient(evaluate, step)
        return jacobian