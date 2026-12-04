"""Step length control and coordinate scaling of the continuation."""
import numpy as np


class StepLengthControl:
    """
    Adapts the arc length of the continuation step to the Newton iterations of the last
    corrector solve:

        step <- step * growth^(target_iterations - iterations),

    clamped to [minimum, maximum]. With shrink, steps that took more iterations than
    the target are divided by shrink^(iterations - target_iterations) instead.

    The lengths are in the units of the coordinate scaling: dimensionless arc lengths
    for :class:`FixedScaling`, angular-frequency increments [rad/s] for
    :class:`AutomaticScaling`.

    :param initial: first step; None starts with maximum
    :param minimum: smallest step; the continuation stops when the corrector still fails there
    :param maximum: largest step
    :param target_iterations: Newton iterations per point that keep the step unchanged
    :param growth: base > 1 of the adaptation
    :param shrink: separate base > 1 for shrinking; None uses growth
    """

    def __init__(self, initial=0.01, minimum=1e-6, maximum=5.0, target_iterations=3,
                 growth=2.0, shrink=None):
        if growth <= 1.0 or (shrink is not None and shrink <= 1.0):
            raise ValueError("growth and shrink must be greater than 1")
        if not 0 < minimum <= maximum:
            raise ValueError("Step lengths must satisfy 0 < minimum <= maximum")
        self.initial = initial
        self.minimum = minimum
        self.maximum = maximum
        self.target_iterations = target_iterations
        self.growth = growth
        self.shrink = shrink

    def start(self, unit=1.0) -> "StepLength":
        """The adapting step of one continuation, with all lengths divided by unit."""
        initial = self.maximum if self.initial is None else self.initial
        return StepLength(self, initial / unit, self.minimum / unit, self.maximum / unit)


class StepLength:
    """The current step length of one continuation, see :class:`StepLengthControl`."""

    def __init__(self, control: StepLengthControl, initial, minimum, maximum):
        self.control = control
        self.step_length = initial
        self.minimum = minimum
        self.maximum = maximum

    def at_minimum(self) -> bool:
        return self.step_length == self.minimum

    def update(self, iterations) -> int:
        """Adapt the step to the iterations of the last corrector solve. Returns 1 when
        the step is clamped at the minimum, else 0; the Solver stops after two 1s in a
        row for the same point."""
        delta_iterations = self.control.target_iterations - iterations
        if delta_iterations == 0:
            return 0
        if self.control.shrink is None or delta_iterations > 0:
            self.step_length = self.step_length * (self.control.growth ** delta_iterations)
        else:
            self.step_length = self.step_length / (self.control.shrink ** (-delta_iterations))

        if self.step_length > self.maximum:
            self.step_length = self.maximum
        if self.step_length < self.minimum:
            self.step_length = self.minimum
            return 1
        return 0


class FixedScaling:
    """
    Constant coordinate scale D: 1 for every state unknown and frequency_scale for
    omega. Step lengths are dimensionless arc lengths in these units.

    :param frequency_scale: scale of omega [rad/s], e.g. the first eigenfrequency
    """
    scales_merit = False

    def __init__(self, frequency_scale=1.0):
        self.frequency_scale = float(frequency_scale)

    def step_unit(self, step: StepLengthControl) -> float:
        return 1.0

    def coordinate_scale(self, problem, x, x_reference, step_unit) -> np.ndarray:
        scale = np.ones(problem.n_unknowns + 1)
        scale[-1] = self.frequency_scale
        return scale


class AutomaticScaling:
    """
    Coordinate scale D rebuilt at every point from the last converged point x:

        D_block = relative_state_step * max(||x_block||, ||x_start,block||),   D_omega = maximum step,

    with one block each for Q^rel, Lambda^rig and a. The step settings are then
    angular-frequency increments [rad/s] (they are divided by D_omega), and the line
    search weighs the residual rows by the same scale, so it does not depend on the
    response amplitude.

    :param relative_state_step: relative state change per unit arc length
    """
    scales_merit = True

    def __init__(self, relative_state_step=0.02):
        if not np.isfinite(relative_state_step) or relative_state_step <= 0:
            raise ValueError("relative_state_step must be finite and positive")
        self.relative_state_step = relative_state_step

    def step_unit(self, step: StepLengthControl) -> float:
        return max(abs(step.maximum), np.finfo(float).eps)

    def coordinate_scale(self, problem, x, x_reference, step_unit) -> np.ndarray:
        return problem.coordinate_scale(x, x_reference, self.relative_state_step, step_unit)
