import numpy as np
from abc import ABC, abstractmethod
from ..finite_difference import ForwardDifference

class EpsilonParameter(ABC):

    def __init__(self, precision=None):
        if precision is None:
            self.precision = np.finfo(float).eps
        else:
            self.precision = precision

    @abstractmethod
    def step(self, x_scaled, v_scaled):
        pass

class NitsolStep(EpsilonParameter):
    def step(self, x_scaled, v_scaled):
        x_scaled_norm = np.linalg.norm(x_scaled)
        v_scaled_norm = np.linalg.norm(v_scaled)
        return np.sqrt((1+x_scaled_norm)*self.precision)/v_scaled_norm

class JacobianVectorProduct(ABC):

    def __init__(self):
        self.function = None
        self.x = None
        self.residual = None
        self.scale = None

    @abstractmethod
    def store_parameters(self, function, x, residual, scale=None):
        """Store the point where J is taken. Called once per Newton iteration."""

    @abstractmethod
    def evaluate_JVP(self, v):
        """Return J(x) @ v, shape (len(v), 1)."""


class FiniteDifferenceJVP(JacobianVectorProduct):

    def __init__(self, scheme=None, step_rule=None):
        super().__init__()
        self.scheme = scheme
        self.step_rule = step_rule
        if scheme is None:
            self.scheme = ForwardDifference()
        else:
            self.scheme = scheme
        if step_rule is None:
            self.step_rule = NitsolStep()
        else:
            self.step_rule = step_rule

    def store_parameters(self, function, x, residual, scale=None):
        self.function = function
        self.x = x
        self.residual = residual
        self.scale = scale

    def evaluate_JVP(self, v):
        """Return J(x) @ v, shape (len(v), 1)."""
        n = len(v)
        x_vec = np.asarray(self.x)[:n]
        if self.scale is None:
            scale = np.ones_like(x_vec)
        else:
            scale = np.asarray(self.scale).reshape(-1, 1)[:n]

        if np.linalg.norm(v) == 0:
            return np.zeros_like(x_vec)

        x_scaled = x_vec/scale
        v_scaled = v/scale
        eps = self.step_rule.step(x_scaled, v_scaled)

        def evaluate(s):
            if s==0:
                return self.residual
            else:
                return self.function(self.x + s*v)

        return self.scheme.quotient(evaluate, eps)







