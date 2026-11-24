from abc import ABC, abstractmethod
from scipy.sparse.linalg import LinearOperator, gmres


class KrylovSolver(ABC):

    @abstractmethod
    def solve(self, apply_A, b):
        """Solve A y = b, where A is only known through apply_A: (n, 1) -> (n, 1).
        Returns (y, converged, iterations) with y of shape (n, 1)."""

class ScipyGMRES(KrylovSolver):
    """scipy.sparse.linalg.gmres. restart and maximum_iterations count inner
    iterations; None means n, i.e. unrestarted GMRES with at most n iterations."""

    def __init__(self, relative_tolerance=1e-6, restart=None, maximum_iterations=None):
        self.relative_tolerance = relative_tolerance
        self.restart = restart
        self.maximum_iterations = maximum_iterations

    def solve(self, apply_A, b):
        n = len(b)
        maximum_iterations = n if self.maximum_iterations is None else self.maximum_iterations
        restart = n if self.restart is None else self.restart
        restart = min(restart, n, maximum_iterations)
        # SciPy's maxiter counts restart cycles, not inner iterations
        restart_cycles = -(-maximum_iterations // restart)

        # SciPy works on 1-D arrays, the solver on (n, 1) columns
        A = LinearOperator((n, n), matvec=lambda y: apply_A(y.reshape(-1, 1)).ravel(),
                           dtype=float)

        iterations = 0
        def count(_):
            nonlocal iterations
            iterations += 1

        y, info = gmres(A, b.ravel(), rtol=self.relative_tolerance, atol=0.0,
                        restart=restart, maxiter=restart_cycles,
                        callback=count, callback_type='pr_norm')
        return y.reshape(-1, 1), info == 0, iterations
