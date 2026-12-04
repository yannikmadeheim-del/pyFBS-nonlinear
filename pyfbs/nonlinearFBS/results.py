"""Branch: the solution points of one continuation, sweep or single solve, with the
statistics of the solver and the recovery of physical quantities."""
import numpy as np

from .solver.fourier import physical_amplitude


class Branch:
    """
    Solution points in the order they were computed (a continuation can fold over, so
    omega is not sorted).

    Per point:

    - ``x``: real vector [X; omega], ``states``: the same as :class:`~.problem.State`
    - ``iterations``: Newton iterations of the accepted solve (a sweep: of all attempts)
    - ``krylov_iterations``: Krylov iterations of the accepted solve (None for a dense solver)
    - ``residual_evaluations``: residual evaluations spent on the point, including the
      predictor, rejected corrector attempts and finite-difference Jacobians
    - ``step_length``: arc length of the step that produced the point (0 for a sweep)
    - ``converged``: False only for failed sweep points; their state is the last iterate
    - ``residual_norm``, ``attempts``: sweep only

    ``termination`` states why the solver stopped, ``time`` is the wall-clock time [s].

    :param problem: the :class:`~.problem.FBSProblem` that was solved
    """

    def __init__(self, problem):
        self.problem = problem
        self.x, self.states = [], []
        self.iterations, self.krylov_iterations, self.residual_evaluations = [], [], []
        self.step_length, self.converged, self.residual_norm, self.attempts = [], [], [], []
        self.termination = ""
        self.time = 0.0

    def append(self, x, iterations, step_length=0.0, krylov_iterations=None, residual_evaluations=0,
               converged=True, residual_norm=None, attempts=1):
        x = np.array(x, dtype=float, copy=True)
        self.problem._activate()
        self.x.append(x)
        self.states.append(self.problem.unpack(x))
        self.iterations.append(int(iterations))
        self.krylov_iterations.append(krylov_iterations)
        self.residual_evaluations.append(int(residual_evaluations))
        self.step_length.append(step_length)
        self.converged.append(bool(converged))
        self.residual_norm.append(residual_norm)
        self.attempts.append(attempts)

    def __len__(self):
        return len(self.x)

    @property
    def omega(self) -> np.ndarray:
        """Angular frequency of every point [rad/s], (n_points,)."""
        return np.array([state.omega for state in self.states])

    @property
    def a(self) -> np.ndarray:
        """Amplitudes of the amplitude-dependent substructures, (n_points, n_a)."""
        return np.array([state.a for state in self.states]).reshape(len(self), -1)

    def _harmonic(self, coefficients, harmonic):
        """Physical complex amplitude of one harmonic for a stack (n_points, Nh, n, 1)."""
        self.problem._activate()
        return physical_amplitude(np.asarray(coefficients), harmonic)[:, :, 0]

    def Q_rel(self, harmonic=1) -> np.ndarray:
        """Relative displacement of the compliant pairs, physical complex amplitude of one
        harmonic, (n_points, n_J)."""
        return self._harmonic([state.Q_rel for state in self.states], harmonic)

    def interface_force(self, harmonic=1) -> np.ndarray:
        """Interface forces Lambda of all pairs, physical complex amplitude of one
        harmonic, (n_points, n_int)."""
        return self._harmonic([self.problem.interface_force(state) for state in self.states], harmonic)

    def response(self, dofs=None, harmonic=1) -> np.ndarray:
        """Substructure response at the output DoFs dofs (default: all), physical complex
        amplitude of one harmonic, (n_points, |dofs|)."""
        return self._harmonic([self.problem.full_response(state, dofs) for state in self.states], harmonic)

    def amplitude(self, dofs=None, harmonic=1) -> np.ndarray:
        """|response(dofs, harmonic)|, (n_points, |dofs|)."""
        return np.abs(self.response(dofs, harmonic))

    def summary(self) -> str:
        """One line with points, iterations, residual evaluations, time and termination."""
        krylov = [k for k in self.krylov_iterations if k is not None]
        krylov = f", {sum(krylov)} Krylov iterations" if krylov else ""
        return (f"{len(self)} points, {sum(self.iterations)} Newton iterations{krylov}, "
                f"{sum(self.residual_evaluations)} residual evaluations, {self.time:.1f} s: "
                f"{self.termination}")
