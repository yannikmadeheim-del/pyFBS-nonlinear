"""Solver: harmonic balance discretisation, Newton corrector, predictor and step control."""
from time import time

import numpy as np
from numpy.linalg import norm

from ..results import Branch
from .constraint import ArcLengthConstraint, Constraint
from .jacobian import Analytic
from .newton import NewtonSettings, NewtonRaphson, NewtonKrylov
from .predictor import TangentPredictor, Linearization
from .step_control import StepLengthControl, FixedScaling


class Solver:
    """
    How an :class:`~..problem.FBSProblem` is solved: the harmonic balance discretisation
    and the numerical method.

    The Jacobian choice is made once, here; Newton corrector and tangent predictor both
    use it:

    - :class:`~.jacobian.Analytic`: closed-form dR/dX and dR/domega, dense LU solves
    - :class:`~.jacobian.FiniteDifference`: dR/dX and dR/domega by finite differences, dense LU solves
    - :class:`~.jacobian.JacobianFree`: Krylov solves with J v products only

    :param harmonics: retained harmonics, e.g. [1, 3, 5]; 0 for a mean value
    :param n_time_samples: time samples N_t per period of the AFT
    :param jacobian: Analytic() by default
    :param predictor: :class:`~.predictor.TangentPredictor` (default) or :class:`~.predictor.SecantPredictor`
    :param constraint: :class:`~.constraint.ArcLengthConstraint` (default) or :class:`~.constraint.OrthogonalConstraint`
    :param newton: :class:`~.newton.NewtonSettings`
    :param step: :class:`~.step_control.StepLengthControl`
    :param scaling: :class:`~.step_control.FixedScaling` (default, frequency_scale 1) or
        :class:`~.step_control.AutomaticScaling`
    """

    def __init__(self, harmonics, n_time_samples: int, jacobian=None, predictor=None,
                 constraint: Constraint = None, newton: NewtonSettings = None,
                 step: StepLengthControl = None, scaling=None):
        self.harmonics = np.array(harmonics, dtype=int).reshape(-1)
        self.n_time_samples = int(n_time_samples)
        self.jacobian = Analytic() if jacobian is None else jacobian
        self.predictor = TangentPredictor() if predictor is None else predictor
        self.constraint = ArcLengthConstraint() if constraint is None else constraint
        self.newton = NewtonSettings() if newton is None else newton
        self.step = StepLengthControl() if step is None else step
        self.scaling = FixedScaling() if scaling is None else scaling

    def setup(self, problem: "FBSProblem"):
        """Give the problem this solver's discretisation. Needed by hand only to build start
        states before solving; every solve calls it."""
        problem.setup(self.harmonics, self.n_time_samples)

    # --- Newton solves ---

    def _newton(self, problem, residual, jacobian, maximum_iterations, tolerance,
                jacobian_update_frequency=3, jacobian_reuse_threshold=1e-3):
        """Newton corrector of the Jacobian choice. Jacobian-free: the reuse settings do
        not apply (J v is always taken at the current iterate)."""
        if self.jacobian.jacobian_free:
            return NewtonKrylov(residual, maximum_iterations, tolerance, self.jacobian.jvp,
                                self.jacobian.preconditioner, self.jacobian.krylov_solver)
        return NewtonRaphson(residual, jacobian, maximum_iterations, tolerance,
                             jacobian_update_frequency, jacobian_reuse_threshold)

    def _fixed_frequency_newton(self, problem, maximum_iterations, tolerance, **reuse):
        return self._newton(problem, problem.residual, lambda x: self.jacobian.jacobian(problem, x),
                            maximum_iterations, tolerance, **reuse)

    def _start_vector(self, problem, start: "State"):
        if start.Q_rel.shape[0] != problem.Nh:
            raise ValueError(f"The start state has {start.Q_rel.shape[0]} harmonics, the solver "
                             f"{problem.Nh}: build it after solver.setup(problem)")
        return problem.pack(start)

    def solve_point(self, problem: "FBSProblem", start: "State") -> Branch:
        """Newton solve at the fixed frequency start.omega, with the Newton settings as given.

        :returns: :class:`~..results.Branch` with the solution as its only point (empty on failure)
        """
        t0 = time()
        self.setup(problem)
        settings = self.newton
        evaluations = problem.residual_evaluations
        result = self._fixed_frequency_newton(
            problem, settings.maximum_iterations, settings.tolerance,
            jacobian_update_frequency=settings.jacobian_update_frequency,
            jacobian_reuse_threshold=settings.jacobian_reuse_threshold).solve(self._start_vector(problem, start))
        branch = Branch(problem)
        if result.converged:
            branch.append(result.x, result.iterations, krylov_iterations=result.krylov_iterations,
                          residual_evaluations=problem.residual_evaluations - evaluations)
            branch.termination = "converged"
        else:
            branch.termination = f"solver failure: {result.message}"
        branch.time = time() - t0
        return branch

    # --- fixed-frequency sweep ---

    def sweep(self, problem: "FBSProblem", omegas, start: "State" = None, seed=None,
              on_failure="continue", verbose=False) -> Branch:
        """
        Warm-started Newton solves on a given frequency grid [rad/s]; its strictly
        increasing or decreasing order is the sweep direction. Only the last converged
        state is carried to the next frequency; there is no predictor, constraint or step
        control, and the frequencies are never changed.

        A point that fails is retried once at the same frequency from a fresh state with at
        least 80 iterations. The tolerance applies to ||R|| as given.

        :param omegas: frequency grid [rad/s]
        :param start: initial guess of the first point (taken at omegas[0]); None uses the fresh state
        :param seed: function omega -> State for fresh states (first point, retries);
            None uses the zero state
        :param on_failure: "continue" flags the point (``converged`` False) and goes on;
            "raise" stops with a RuntimeError
        :returns: :class:`~..results.Branch`, one point per frequency
        """
        t0 = time()
        frequencies = np.asarray(omegas, dtype=float)
        if frequencies.ndim != 1 or not len(frequencies) or not np.all(np.isfinite(frequencies)):
            raise ValueError("omegas must be a nonempty finite 1-D grid")
        difference = np.diff(frequencies)
        if len(difference) and not (np.all(difference > 0) or np.all(difference < 0)):
            raise ValueError("The frequency grid must be strictly increasing or decreasing")
        if on_failure not in ("continue", "raise"):
            raise ValueError("on_failure must be 'continue' or 'raise'")
        self.setup(problem)
        settings = self.newton
        reuse = dict(jacobian_update_frequency=settings.jacobian_update_frequency,
                     jacobian_reuse_threshold=settings.jacobian_reuse_threshold)
        attempts_iterations = (settings.maximum_iterations, max(settings.maximum_iterations, 80))
        branch, previous = Branch(problem), None

        def at_omega(x, omega):
            x = np.array(x, dtype=float, copy=True)
            x[-1, 0] = omega
            return x

        def fresh(omega):
            state = seed(omega) if seed is not None else problem.zero_state(omega)
            return at_omega(self._start_vector(problem, state), omega)

        for index, omega in enumerate(frequencies):
            evaluations = problem.residual_evaluations
            if previous is not None:
                guess = at_omega(previous, omega)
            elif index == 0 and start is not None:
                guess = at_omega(self._start_vector(problem, start), omega)
            else:
                guess = fresh(omega)
            iterations, krylov, success, residual_norm = 0, None, False, np.inf
            for attempt, maximum_iterations in enumerate(attempts_iterations, start=1):
                if attempt == 2:
                    guess = fresh(omega)
                newton = self._fixed_frequency_newton(problem, maximum_iterations, settings.tolerance, **reuse)
                try:
                    result = newton.solve(guess)
                    point, count = result.x, result.iterations
                    krylov = result.krylov_iterations
                    residual_norm = float(norm(problem.residual(point)))
                    success = bool(result.converged and np.isfinite(residual_norm)
                                   and residual_norm <= settings.tolerance)
                except (np.linalg.LinAlgError, FloatingPointError):
                    point, count, residual_norm = guess, maximum_iterations, np.inf
                iterations += count
                if success:
                    break
            branch.append(point, iterations, krylov_iterations=krylov,
                          residual_evaluations=problem.residual_evaluations - evaluations,
                          converged=success, residual_norm=residual_norm, attempts=attempt)
            if success:
                previous = point
            elif on_failure == "raise":
                raise RuntimeError(f"Fixed-frequency sweep failed at omega={omega:g} rad/s; "
                                   f"residual={residual_norm:g}")
            if verbose:
                print(f"Sweep {index + 1}/{len(frequencies)}: omega={omega:g}, converged={success}, "
                      f"attempts={attempt}")
        branch.termination = f"sweep finished, {sum(branch.converged)}/{len(branch)} points converged"
        branch.time = time() - t0
        return branch

    # --- continuation ---

    def continuation(self, problem: "FBSProblem", omega_range, start="zero", direction=+1,
                     maximum_points=10000, verbose=True) -> Branch:
        """
        Trace a branch across omega_range by predictor-corrector continuation.

        The start point is solved at fixed frequency; every further point is predicted
        along the tangent (or secant) and corrected on the constraint g(x) = 0. The
        continuation stops when a point leaves omega_range (that point is kept), the
        corrector fails with the step at its minimum or after 10 step reductions, the
        predictor fails, or maximum_points is reached.

        The Newton tolerance is multiplied by sqrt(2)/N_t, so it acts as a time-domain
        tolerance. The start point is solved with the default Jacobian reuse (every 3rd
        iteration, threshold 1e-3) and without coordinate scaling; the branch points use the
        Newton settings of this solver.

        :param omega_range: (omega_low, omega_high) [rad/s]
        :param start: "zero" (zero state at omega_low, or omega_high when direction < 0), or a
            :class:`~..problem.State` built after ``solver.setup(problem)``
        :param direction: +1 continues towards higher, -1 towards lower frequencies
        :param maximum_points: maximum number of points, start point included
        :param verbose: print the progress and the termination
        :returns: :class:`~..results.Branch`
        """
        t0 = time()
        self.setup(problem)
        omega_range = np.sort(np.asarray(omega_range, dtype=float))
        if direction not in (+1, -1):
            raise ValueError("direction must be +1 or -1")
        n = problem.n_unknowns
        settings = self.newton
        tolerance = settings.tolerance * (np.sqrt(2) / problem.n_time_samples)
        step_unit = self.scaling.step_unit(self.step)
        step = self.step.start(step_unit)
        branch = Branch(problem)

        def stop(reason):
            branch.termination = reason
            branch.time = time() - t0
            if verbose:
                print(f"\nTerminate: {reason}\nTotal solving time: {branch.time:.2f} s")
            return branch

        if isinstance(start, str):
            if start != "zero":
                raise ValueError(f"start must be 'zero' or a State, got '{start}'")
            start = problem.zero_state(omega_range[0] if direction > 0 else omega_range[1])

        # start point: fixed frequency
        evaluations = problem.residual_evaluations
        result = self._fixed_frequency_newton(problem, settings.maximum_iterations, tolerance).solve(
            self._start_vector(problem, start))
        if not result.converged:
            return stop(f"solver failure at the start point ({result.message}), omega = {start.omega:g} rad/s")
        solution = result.x
        branch.append(solution, result.iterations, step.step_length, result.krylov_iterations,
                      problem.residual_evaluations - evaluations)
        linearization = self._linearization(problem, result, first=True)
        initial_solution = solution

        # continuation system [R(x); g(x)] = 0
        constraint = self.constraint

        def extended_residual(x):
            return np.vstack((problem.residual(x), constraint.value(x)))

        def extended_jacobian(x):
            return np.vstack((np.hstack((self.jacobian.jacobian(problem, x), self.jacobian.dR_domega(problem, x))),
                              constraint.gradient(x)))

        corrector = self._newton(problem, extended_residual, extended_jacobian, settings.maximum_iterations,
                                 tolerance, settings.jacobian_update_frequency,
                                 settings.jacobian_reuse_threshold)
        reference_direction = np.zeros((n + 1, 1))
        reference_direction[-1, 0] = float(direction)
        width = omega_range[-1] - omega_range[0]

        for point_number in range(1, maximum_points):
            previous = solution
            evaluations = problem.residual_evaluations
            # the scale is frozen during this point's predictor and corrector attempts
            scale = self.scaling.coordinate_scale(problem, previous, initial_solution, step_unit)
            corrector.column_scale = np.asarray(scale).reshape(-1, 1)
            corrector.merit_scale = corrector.column_scale if self.scaling.scales_merit else None

            tangent = self.predictor.direction(linearization, reference_direction, scale)
            if tangent is None:
                return stop(f"predictor failure after {point_number} points, omega = {previous[-1, 0]:g} rad/s")

            minimum_step_count = 1 if step.at_minimum() else 0
            for _ in range(10):
                predicted = previous + tangent * step.step_length
                constraint.set_step(tangent, predicted, previous, step.step_length, scale)
                result = corrector.solve(predicted)
                minimum_step_count += step.update(result.iterations)
                if result.converged:
                    break
                if minimum_step_count > 1:
                    return stop(f"corrector failure with the step at its minimum after {point_number} points, "
                                f"omega = {predicted[-1, 0]:g} rad/s, step length {step.step_length:g}")
            else:
                return stop(f"corrector failure after {point_number} points, omega = {predicted[-1, 0]:g} rad/s, "
                            f"step length {step.step_length:g}")

            solution = result.x
            branch.append(solution, result.iterations, step.step_length, result.krylov_iterations,
                          problem.residual_evaluations - evaluations)
            linearization = self._linearization(problem, result, first=False)

            omega = solution[-1, 0]
            if verbose:
                progress = (omega - omega_range[0]) / width if direction > 0 else (omega_range[-1] - omega) / width
                # fixed-width fields without tabs: each line overwrites the previous one completely
                krylov = "" if result.krylov_iterations is None else f"   Krylov iterations {result.krylov_iterations:>4}"
                print(f"progress {100 * progress:7.3f} %   points {point_number + 1:>{len(str(maximum_points))}}"
                      f"/{maximum_points}   Newton iterations {result.iterations:>3}{krylov}"
                      f"   omega {omega:11.4f} rad/s", end="\r", flush=True)
            if not (omega_range[0] <= omega <= omega_range[-1]):
                return stop(f"left the frequency range after {point_number + 1} points")
            reference_direction = solution - previous

        return stop(f"maximum number of points reached, omega = {solution[-1, 0]:g} rad/s")

    def _linearization(self, problem, result, first):
        """What the predictor needs at the converged point of result. Dense: the corrector's
        last Jacobian, so it may come from an earlier iterate; at the start point dR/domega
        is added at the solution."""
        n = problem.n_unknowns
        x, residual = result.x, result.residual[:n]
        if self.jacobian.jacobian_free:
            return Linearization(x, residual, function=problem.residual, jvp=self.jacobian.jvp)
        if first:
            matrix = np.hstack((result.jacobian, self.jacobian.dR_domega(problem, x)))
        else:
            matrix = result.jacobian[:n]
        return Linearization(x, residual, matrix=matrix)
