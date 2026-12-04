"""Continuation constraints: the scalar equation g(x) = 0 that closes the system
[R(x); g(x)] = 0 of n + 1 equations in the n + 1 unknowns x = [X; omega]."""
from abc import ABC, abstractmethod

import numpy as np


class Constraint(ABC):
    """
    Pins the corrector to one point of the branch. The Solver calls :meth:`set_step`
    before every corrector solve.

    All distances are measured in the scaled coordinates x / D, D = diag(scale).
    """

    def set_step(self, predictor_vector, predicted_solution, last_solution, step_length, scale):
        """
        :param predictor_vector: tangent t of the predictor, (n + 1, 1)
        :param predicted_solution: last_solution + step_length t, (n + 1, 1)
        :param last_solution: last converged point, (n + 1, 1)
        :param step_length: arc length of the step
        :param scale: coordinate scale D, (n + 1,)
        """
        self.predictor_vector = predictor_vector
        self.predicted_solution = predicted_solution
        self.last_solution = last_solution
        self.step_length = step_length
        self.dinv2 = (1.0 / np.asarray(scale).reshape(-1, 1)) ** 2

    @abstractmethod
    def value(self, x) -> float:
        """g(x)."""

    @abstractmethod
    def gradient(self, x) -> np.ndarray:
        """dg/dx, (1, n + 1)."""


class ArcLengthConstraint(Constraint):
    """
    Keller pseudo-arclength: the corrected point lies on the sphere of radius
    step_length around the last solution. Quadratic in x, so Newton may need more
    iterations at sharp bends.

    g(x) = ||D^-1 (x - x_last)||^2 - step_length^2
    """

    def value(self, x):
        delta = x - self.last_solution
        return float((delta*self.dinv2*delta).sum()) - self.step_length**2

    def gradient(self, x):
        delta = x - self.last_solution
        return 2 * (self.dinv2 * delta).T


class OrthogonalConstraint(Constraint):
    """
    The correction lies in the hyperplane through the predicted point orthogonal to the
    tangent. Linear in x; passes turning points where omega is not monotonic in the arc
    length.

    g(x) = t^T D^-2 (x - x_predicted)
    """

    def value(self, x):
        delta = x - self.predicted_solution
        return float((self.predictor_vector * self.dinv2 * delta).sum())

    def gradient(self, x):
        return (self.dinv2 * self.predictor_vector).T
