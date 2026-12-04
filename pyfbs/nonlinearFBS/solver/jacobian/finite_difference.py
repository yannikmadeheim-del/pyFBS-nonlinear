"""Finite-difference Jacobians of a residual R(X, omega)."""
import numpy as np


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
    :param residual_func: function x -> real array (n, 1), with x = [X; omega] of shape (n + 1, 1)
    :param fd_scheme: ForwardDifference or CentralDifference
    """

    def __init__(self, residual_func, fd_scheme):
        self.residual_func = residual_func
        self.fd_scheme = fd_scheme

    def wrt_omega(self, x):
        """dR/domega at the point x, real, shape (n, 1)."""
        step = self.fd_scheme.relative_step * np.abs(x[-1, 0])

        def evaluate(s):
            if s==0:
                return self.residual_func(x)
            else:
                disturbed_point = x.copy()
                disturbed_point[-1, 0] = x[-1, 0] + s
                disturbed_residual = self.residual_func(disturbed_point)
                return disturbed_residual

        return self.fd_scheme.quotient(evaluate, step)

    def wrt_unknowns(self, x):
        """dR/dX at the point x, real, shape (n, n).
        Column j belongs to component j of X = x without omega."""
        state = x[:-1]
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
                    disturbed_point = x.copy()
                    disturbed_point[:-1] = state + direction*s
                    disturbed_residual = self.residual_func(disturbed_point)
                    return disturbed_residual
            jacobian[:, [j]] = self.fd_scheme.quotient(evaluate, step)
        return jacobian


class FiniteDifference:
    """
    Jacobian choice of the :class:`~..solver.Solver`: dR/dX and dR/domega by finite
    differences of the residual, column by column. One dR/dX costs n (forward) or 2n
    (central) residual evaluations.

    :param scheme: ForwardDifference or CentralDifference; CentralDifference() by default
    """
    jacobian_free = False

    def __init__(self, scheme=None):
        self.scheme = CentralDifference() if scheme is None else scheme

    def jacobian(self, problem, x):
        """dR/dX at x, (n, n)."""
        return FiniteDifferenceJacobian(problem.residual, self.scheme).wrt_unknowns(x)

    def dR_domega(self, problem, x):
        """dR/domega at x, (n, 1)."""
        return FiniteDifferenceJacobian(problem.residual, self.scheme).wrt_omega(x)
