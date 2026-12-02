import numpy as np
from abc import ABC, abstractmethod
from scipy.linalg import lu_factor, lu_solve
from .directional_derivative import FiniteDifferenceJVP

class Preconditioner(ABC):

    @abstractmethod
    def update(self, function, x, residual, scale=None):
        "Updates the preconditioner-matrix"
        pass

    @abstractmethod
    def apply_inverse(self,w):
        "solves the linear system P*deltaX = w"
        pass

    def record_krylov_iterations(self, iterations):
        "Receives the iteration count of every Krylov solve; ignored unless a subclass needs it"
        pass


class IdentityPreconditioner(Preconditioner):

    def update(self, function, x, residual, scale=None):
        pass

    def apply_inverse(self, w):
        return w


class DelayedPreconditioner(Preconditioner):
    """Delayed frequency preconditioner (DFP): the preconditioner is built at one point
    and reused for the following Newton steps and branch points. It is rebuilt when a
    Krylov solve needs more than zeta times the iterations of the first solve after the
    last build (Kuether & Steyer 2024, Table 1), or when the system size changes (fixed
    frequency start: n unknowns, continuation: n+1).

    :param zeta: rebuild threshold; zeta < 1 rebuilds at every Newton step.
    """

    def __init__(self, zeta=2.0):
        self.zeta = zeta
        self.size = None                    # len(residual) at the last build
        self.scale = None                   # current coordinate scale D, (n, 1)
        self.reference_iterations = None    # first Krylov solve after the last build
        self.last_iterations = None         # latest Krylov solve
        self.factorizations = 0
        self.build_evaluations = 0          # residual evaluations spent on building

    def update(self, function, x, residual, scale=None):
        n = len(residual)
        self.scale = np.ones((n, 1)) if scale is None else np.asarray(scale, dtype=float).reshape(-1, 1)[:n]
        if self.needs_rebuild(n):
            self.build(function, x, residual, scale)
            self.size = n
            self.reference_iterations = None
            self.last_iterations = None
            self.factorizations += 1

    def needs_rebuild(self, n):
        if self.size != n:
            return True
        if self.reference_iterations is None or self.last_iterations is None:
            return False
        return self.last_iterations > self.zeta * max(self.reference_iterations, 1)

    def record_krylov_iterations(self, iterations):
        if self.reference_iterations is None:
            self.reference_iterations = iterations
        self.last_iterations = iterations

    @abstractmethod
    def build(self, function, x, residual, scale=None):
        "Builds and factorizes the preconditioner matrix at the point x"
        pass


class FullJacobianPreconditioner(DelayedPreconditioner):
    """Delayed preconditioner from the full Jacobian. Column j is J e_j by a finite
    difference of the residual, so one build costs n residual evaluations; the matrix
    is then LU-factorized.

    The unscaled Jacobian J_lag is stored. With P = J_lag D the right-preconditioned
    operator is J D P^-1 = J J_lag^-1: the coordinate scale D drops out and may change
    between builds.

    :param zeta: rebuild threshold, see DelayedPreconditioner.
    :param jacobian_vector_product: computes the columns J e_j; FiniteDifferenceJVP() by default.
    """

    def __init__(self, zeta=2.0, jacobian_vector_product=None):
        super().__init__(zeta)
        self.jvp = FiniteDifferenceJVP() if jacobian_vector_product is None else jacobian_vector_product
        self.matrix = None
        self.lu = None

    def build(self, function, x, residual, scale=None):
        n = len(residual)
        self.jvp.store_parameters(function, x, residual, scale)
        self.matrix = np.zeros((n, n))
        for j in range(n):
            unit = np.zeros((n, 1))
            unit[j] = 1.0
            self.matrix[:, [j]] = self.jvp.evaluate_JVP(unit)
        self.lu = lu_factor(self.matrix)
        self.build_evaluations += n

    def apply_inverse(self, w):
        return lu_solve(self.lu, w) / self.scale
