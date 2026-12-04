"""Newton correctors: dense Newton-Raphson and Jacobian-free Newton-Krylov."""
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm, solve


@dataclass
class NewtonSettings:
    """
    Settings of the Newton corrector.

    :param maximum_iterations: iteration cap; the solve fails when it is reached
    :param tolerance: convergence when ||R|| < tolerance. A continuation multiplies it by
        sqrt(2)/N_t, so it acts as a time-domain-equivalent tolerance; sweeps and single
        points use it as given
    :param jacobian_update_frequency: the Jacobian is recomputed at most every k-th
        iteration (modified Newton) ...
    :param jacobian_reuse_threshold: ... but always while ||delta|| >= threshold ||x||,
        i.e. it is reused only near convergence
    """
    maximum_iterations: int = 50
    tolerance: float = 1e-8
    jacobian_update_frequency: int = 3
    jacobian_reuse_threshold: float = 1e-3


@dataclass
class NewtonResult:
    """Outcome of one Newton solve.

    :param x: last iterate, (n + 1, 1)
    :param iterations: Newton iterations (maximum_iterations on failure)
    :param converged: True if ||R|| < tolerance was reached
    :param residual: R at x, as last evaluated
    :param jacobian: the last Jacobian matrix (dense Newton), evaluated at an earlier
        iterate when it was reused; None for Newton-Krylov
    :param krylov_iterations: Krylov iterations summed over the Newton steps; None for dense Newton
    :param message: reason of a failure, empty on success
    """
    x: np.ndarray
    iterations: int
    converged: bool
    residual: np.ndarray
    jacobian: np.ndarray = None
    krylov_iterations: int = None
    message: str = ""


class NewtonRaphson:
    """
    Damped Newton with lazy Jacobian reuse.

    x is always the full vector [X; omega]. The residual may have fewer rows than x has
    entries (fixed frequency: n rows, omega is not an unknown); the Newton step then
    updates only the first n entries of x.

    :param residual: R(x)
    :param jacobian: dR/dx of the active entries
    :param maximum_iterations: iteration cap (failure when hit)
    :param tolerance: exit when ||R|| drops below this
    :param jacobian_update_frequency: recompute the Jacobian only every k-th iteration ...
    :param jacobian_reuse_threshold: ... but immediately while ||delta|| >= threshold ||x||
    :param column_scale: right preconditioner D: solve (J D) y = R and take delta = D y.
        This improves the conditioning while unknowns and residuals stay in physical
        coordinates. None = plain solve.
    :param merit_scale: (n + 1, 1) coordinate scale of the continuation system. The line
        search then divides the first n residual rows (in state units) by their scale, so
        they weigh like the dimensionless constraint row. Convergence is still tested on
        the unscaled residual. None = plain norm.
    """

    def __init__(self, residual, jacobian, maximum_iterations: int, tolerance: float,
                 jacobian_update_frequency: int = 3, jacobian_reuse_threshold: float = 1e-3,
                 column_scale=None, merit_scale=None):
        self.compute_residual = residual
        self.compute_jacobian = jacobian
        self.maximum_iterations = maximum_iterations
        self.tolerance = tolerance
        self.jacobian_update_frequency = jacobian_update_frequency
        self.jacobian_reuse_threshold = jacobian_reuse_threshold
        self.column_scale = None if column_scale is None else np.asarray(column_scale).reshape(-1, 1)
        self.merit_scale = None if merit_scale is None else np.asarray(merit_scale).reshape(-1, 1)

    def merit(self, residual) -> float:
        """Line-search merit: plain norm, or state rows divided by merit_scale."""
        if self.merit_scale is None or len(residual) != len(self.merit_scale):
            return norm(residual)
        scaled = np.array(residual, copy=True)
        scaled[:-1] /= self.merit_scale[:-1]
        return norm(scaled)

    def update_jacobian(self, iteration: int):
        if self._should_update_jacobian(iteration):
            self.jacobian = self.compute_jacobian(self.x)
            self._last_jacobian_update = iteration

    def _should_update_jacobian(self, iteration: int) -> bool:
        if (iteration - self._last_jacobian_update) >= self.jacobian_update_frequency:
            return True
        return norm(self.delta) >= self.jacobian_reuse_threshold * norm(self.x)

    def compute_increment(self):
        if self.column_scale is None:
            self.delta = solve(self.jacobian, self.residual)
        else:
            y = solve(self.jacobian * self.column_scale.T, self.residual)    # (J D) y = R
            self.delta = self.column_scale * y                                # delta = D y

    def _step(self, alpha):
        """x - alpha delta on the active entries of x."""
        x_trial = self.x.copy()
        x_trial[:len(self.delta)] -= alpha * self.delta
        return x_trial

    def update_solution(self):
        """Backtracking line search: halve the step until the merit decreases; after
        10 halvings without improvement, take the full step."""
        alpha = 1.0
        merit_old = self.merit(self.residual)
        for _ in range(10):
            x_trial = self._step(alpha)
            try:
                residual_trial = self.compute_residual(x_trial)
                if self.merit(residual_trial) < merit_old:
                    self.x = x_trial
                    return
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                pass
            alpha *= 0.5
        self.x = self._step(1.0)

    def _converged_result(self, iteration: int) -> NewtonResult:
        if iteration == 0:
            self.jacobian = self.compute_jacobian(self.x)
        return NewtonResult(self.x, iteration, True, self.residual, self.jacobian)

    def _failed_result(self, message: str) -> NewtonResult:
        return NewtonResult(self.x, self.maximum_iterations, False, self.residual, self.jacobian,
                            message=message)

    def solve(self, initial_guess) -> NewtonResult:
        self.x = np.array(initial_guess, dtype=float, copy=True)
        self.jacobian = None
        self._last_jacobian_update = -self.jacobian_update_frequency

        for iteration in range(self.maximum_iterations):
            self.residual = self.compute_residual(self.x)
            if not np.isfinite(norm(self.residual)):
                # overflow -> Inf -> (rfft) -> NaN: no exit test below can be met any more
                return self._failed_result(f"non-finite residual at iteration {iteration}")
            if norm(self.residual) < self.tolerance:
                return self._converged_result(iteration)
            self.update_jacobian(iteration)
            self.compute_increment()
            self.update_solution()
        return self._failed_result(f"maximum iterations reached ({self.maximum_iterations})")


class NewtonKrylov(NewtonRaphson):
    """
    Newton whose steps are solved by a Krylov method with J v products only.

    :param residual: R(x)
    :param maximum_iterations: iteration cap (failure when hit)
    :param tolerance: exit when ||R|| drops below this
    :param jacobian_vector_product: computes J v at the current iterate
    :param preconditioner: right preconditioner P: (J D P^-1) y = R, delta = D P^-1 y
    :param krylov_solver: Krylov solver of the Newton steps
    :param column_scale: coordinate scale D, see :class:`NewtonRaphson`
    :param merit_scale: see :class:`NewtonRaphson`
    """

    def __init__(self, residual, maximum_iterations, tolerance, jacobian_vector_product,
                 preconditioner, krylov_solver, column_scale=None, merit_scale=None):
        super().__init__(residual, None, maximum_iterations, tolerance,
                         column_scale=column_scale, merit_scale=merit_scale)
        self.jvp = jacobian_vector_product
        self.preconditioner = preconditioner
        self.krylov_solver = krylov_solver

    def _active(self):
        """Residual as a function of the active entries of x, and those entries: at fixed
        frequency, omega is held at its current value."""
        m = len(self.residual)
        if m == len(self.x):
            return self.compute_residual, self.x
        frozen = self.x[m:]
        return (lambda active: self.compute_residual(np.vstack((active, frozen)))), self.x[:m]

    def update_jacobian(self, iteration: int):
        function, x = self._active()
        self.jvp.store_parameters(function, x, self.residual, self.column_scale)
        self.preconditioner.update(function, x, self.residual, self.column_scale)

    def compute_increment(self):
        scale = np.ones((len(self.residual), 1)) if self.column_scale is None else self.column_scale

        def right(y):
            return scale * self.preconditioner.apply_inverse(y)

        def apply_A(y):
            return self.jvp.evaluate_JVP(right(y))

        y, converged, iterations = self.krylov_solver.solve(apply_A, self.residual)
        self.delta = right(y)
        self.krylov_iterations += iterations
        self.preconditioner.record_krylov_iterations(iterations)

    def _converged_result(self, iteration: int) -> NewtonResult:
        return NewtonResult(self.x, iteration, True, self.residual,
                            krylov_iterations=self.krylov_iterations)

    def _failed_result(self, message: str) -> NewtonResult:
        return NewtonResult(self.x, self.maximum_iterations, False, self.residual,
                            krylov_iterations=self.krylov_iterations, message=message)

    def solve(self, initial_guess) -> NewtonResult:
        self.krylov_iterations = 0
        return super().solve(initial_guess)
