"""ComplexStiffnessJoint (Extension A): analytic Jacobians against finite differences,
the linear limit against closed-form LM-FBS, the first-harmonic equivalence with AFT
for a diagonal cubic spring-damper law, and the tabulated law ComplexStiffnessTable.

Self-contained: random modal data through NumericalFRF, whose dY/domega is analytic, so
the omega checks test the joint and not the FRF provider. The same substructures feed a
problem with an AFT joint and one with a complex stiffness joint.
"""
import warnings

import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFTJoint, ComplexStiffnessJoint, ComplexStiffnessLaw, ComplexStiffnessTable, FBSProblem,
    HarmonicForce, Interface, NewtonSettings, NumericalFRF, Solver, Substructures, TimeDomainLaw,
)
from pyfbs.nonlinearFBS.solver.fourier import Fourier

HARMONICS = np.array([1])
SAMPLE_NUMBER = 64            # first harmonic of a cubic law is alias-free for N_t > 4
N_INT = 3
OMEGA = 150.0
AMPLITUDE = 1.0e-3            # physical amplitude scale of the random test points

# f = k q + alpha q^3 + c qdot + beta qdot^3 on every interface DoF; at AMPLITUDE and
# OMEGA all four terms are of comparable size
CUBIC = dict(k=1.0e3, alpha=1.0e9, c=0.5, beta=10.0)
SPRING_DAMPER = dict(k=1.0e3, alpha=0.0, c=0.5, beta=0.0)
SPRING = dict(k=1.0e3, alpha=0.0, c=0.0, beta=0.0)
ACTIVE_DAMPER = dict(k=1.0e3, alpha=0.0, c=-0.5, beta=0.0)   # Im k* = omega c < 0: not passive


class _TimeDomain(TimeDomainLaw):
    """Diagonal law f = k q + alpha q^3 + c qdot + beta qdot^3, for AFT."""

    def __init__(self, k, alpha, c, beta):
        self.k, self.alpha, self.c, self.beta = k, alpha, c, beta

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot + self.beta * qdot ** 3

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3.0 * self.alpha * q[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return (self.c + 3.0 * self.beta * qdot[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])


class _FrequencyDomain(ComplexStiffnessLaw):
    """First-harmonic (describing-function) stiffness of the _TimeDomain law:
    k* = k + 3/4 alpha a^2 + i omega (c + 3/4 beta omega^2 a^2)."""

    def __init__(self, k, alpha, c, beta):
        self.k, self.alpha, self.c, self.beta = k, alpha, c, beta

    def stiffness(self, omega, amplitude):
        return (self.k + 0.75 * self.alpha * amplitude ** 2
                + 1j * omega * (self.c + 0.75 * self.beta * omega ** 2 * amplitude ** 2))

    def derivative_amplitude(self, omega, amplitude):
        return 1.5 * self.alpha * amplitude + 1j * omega * 1.5 * self.beta * omega ** 2 * amplitude

    def derivative_omega(self, omega, amplitude):
        return 1j * (self.c + 2.25 * self.beta * omega ** 2 * amplitude ** 2)


class _ScalarSpring(ComplexStiffnessLaw):
    """Constant law returned as plain scalars, to exercise the broadcast in the joint."""

    def __init__(self, k, **unused):
        self.k = k

    def stiffness(self, omega, amplitude):
        return self.k

    def derivative_amplitude(self, omega, amplitude):
        return 0.0

    def derivative_omega(self, omega, amplitude):
        return 0.0


def _build(joint, harmonics=HARMONICS, seed=0):
    """Two random modal substructures coupled on N_INT DoFs (q_rel = u_A - u_B)."""
    rng = np.random.default_rng(seed)
    n_modes = 6
    omega_r = np.sort(rng.uniform(40.0, 400.0, n_modes))
    modes = rng.standard_normal((2 * N_INT, n_modes))
    F0 = rng.standard_normal(2 * N_INT)
    substructures = Substructures(NumericalFRF.from_modal(omega_r, modes, 0.02),
                                  excitation=HarmonicForce(np.arange(2 * N_INT), F0))
    problem = FBSProblem(substructures, Interface(np.hstack([np.eye(N_INT), -np.eye(N_INT)]),
                                                  joints=[joint]))
    problem.setup(harmonics, SAMPLE_NUMBER)
    return problem


def _stiffness_problem(law=CUBIC, law_class=_FrequencyDomain):
    return _build(ComplexStiffnessJoint(law_class(**law)))


def _coefficients(seed=11):
    """Random first-harmonic coefficients of physical size AMPLITUDE, with the last DoF at
    exactly zero amplitude so the zero guard is always exercised."""
    rng = np.random.default_rng(seed)
    shape = (1, N_INT, 1)
    scale = 0.5 * SAMPLE_NUMBER * AMPLITUDE
    coefficients = scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    coefficients[0, -1, 0] = 0.0
    return coefficients


def _x(problem, coefficients, omega=OMEGA):
    return problem.pack(problem.state(omega, Q_rel=coefficients.copy()))


def _joint_point(problem, coefficients, omega=OMEGA):
    return problem._joint_points(problem._point(_x(problem, coefficients, omega)))[0]


def _joint_call(problem, name, coefficients, omega=OMEGA):
    return getattr(problem.joints[0], name)(_joint_point(problem, coefficients, omega))


def _force_RI(problem, coefficients, omega=OMEGA):
    return Fourier.coefficients_to_RI(_joint_call(problem, "force", coefficients, omega))


def _directions(n, count=3, seed=3):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        direction = rng.standard_normal((2 * n, 1))
        yield direction / np.linalg.norm(direction)


def _perturbation(step, direction):
    return Fourier.RI_to_coefficients(step * direction, N_INT)


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

def test_setup_rejects_higher_harmonics():
    with pytest.raises(ValueError):
        _build(ComplexStiffnessJoint(_FrequencyDomain(**CUBIC)), harmonics=np.array([1, 3]))


def test_rejects_time_domain_law():
    with pytest.raises(TypeError):
        ComplexStiffnessJoint(_TimeDomain(**CUBIC))


def test_scalar_law_is_broadcast():
    """A law that returns plain numbers yields one value per interface DoF."""
    problem = _stiffness_problem(SPRING, _ScalarSpring)
    coefficients = _coefficients()

    force = _joint_call(problem, "force", coefficients)
    assert force.shape == (1, N_INT, 1)
    assert np.allclose(force, SPRING["k"] * coefficients)
    assert _joint_call(problem, "dforce_dQ_RI", coefficients).shape == (2 * N_INT, 2 * N_INT)
    assert _joint_call(problem, "dforce_domega_RI", coefficients).shape == (2 * N_INT, 1)


def test_negative_loss_stiffness_warns():
    """Im k* < 0 feeds energy into the structure every cycle: the law is not passive."""
    problem = _stiffness_problem(ACTIVE_DAMPER)
    with pytest.warns(UserWarning, match="not passive"):
        _joint_call(problem, "force", _coefficients())


def test_passive_law_does_not_warn():
    problem = _stiffness_problem(CUBIC)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # any warning would fail the test
        _joint_call(problem, "force", _coefficients())


# ---------------------------------------------------------------------------
# V0: analytic Jacobians against finite differences
# ---------------------------------------------------------------------------

def test_force_jacobian_matches_finite_differences():
    problem = _stiffness_problem()
    coefficients = _coefficients()
    J = _joint_call(problem, "dforce_dQ_RI", coefficients)

    step = 1e-7 * np.abs(coefficients).max()
    for direction in _directions(N_INT):
        perturbation = _perturbation(step, direction)
        finite_difference = (_force_RI(problem, coefficients + perturbation)
                             - _force_RI(problem, coefficients - perturbation)) / (2.0 * step)
        analytic = J @ direction
        assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


def test_jacobian_converges_under_step_refinement():
    """Central differences converge with step^2 only if the analytic Jacobian is right."""
    problem = _stiffness_problem()
    coefficients = _coefficients()
    J = _joint_call(problem, "dforce_dQ_RI", coefficients)
    direction = next(_directions(N_INT))

    errors = []
    for step in 1e-2 * np.abs(coefficients).max() * np.array([1.0, 0.1, 0.01]):
        perturbation = _perturbation(step, direction)
        finite_difference = (_force_RI(problem, coefficients + perturbation)
                             - _force_RI(problem, coefficients - perturbation)) / (2.0 * step)
        errors.append(np.abs(finite_difference - J @ direction).max())

    assert errors[1] < errors[0] / 50.0
    assert errors[2] < errors[1] / 50.0


def test_domega_matches_finite_differences():
    problem = _stiffness_problem()
    coefficients = _coefficients()
    analytic = _joint_call(problem, "dforce_domega_RI", coefficients)

    step = 1e-6 * OMEGA
    finite_difference = (_force_RI(problem, coefficients, OMEGA + step)
                         - _force_RI(problem, coefficients, OMEGA - step)) / (2.0 * step)
    assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


def test_residual_jacobians_match_finite_differences():
    """The same checks through FBSProblem: real layout and admittance product."""
    problem = _stiffness_problem()
    coefficients = _coefficients()
    J = problem.jacobian(_x(problem, coefficients))

    step = 1e-7 * np.abs(coefficients).max()
    for direction in _directions(N_INT):
        perturbation = _perturbation(step, direction)
        finite_difference = (problem.residual(_x(problem, coefficients + perturbation))
                             - problem.residual(_x(problem, coefficients - perturbation))) / (2.0 * step)
        analytic = J @ direction
        assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())

    analytic = problem.dR_domega(_x(problem, coefficients))
    step = 1e-6 * OMEGA
    finite_difference = (problem.residual(_x(problem, coefficients, OMEGA + step))
                         - problem.residual(_x(problem, coefficients, OMEGA - step))) / (2.0 * step)
    assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


# ---------------------------------------------------------------------------
# V1/V2: linear limit against the closed-form relaxed-compatibility LM-FBS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("law", [SPRING, SPRING_DAMPER], ids=["real_stiffness", "spring_damper"])
def test_constant_stiffness_reproduces_linear_lmfbs(law):
    """linear_state solves (I + Y_int (K + i omega C)) Q = F_adm in closed form; the
    residual of the complex stiffness joint must vanish at that point."""
    problem = _stiffness_problem(law)
    state = problem.linear_state(OMEGA, law["k"] * np.ones(N_INT), law["c"] * np.ones(N_INT))

    residual = problem.residual(problem.pack(state))
    assert np.abs(residual).max() <= 1e-10 * np.abs(state.Q_rel).max()


# ---------------------------------------------------------------------------
# V3: equivalence with first-harmonic AFT
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("law", [SPRING_DAMPER, CUBIC], ids=["spring_damper", "cubic"])
def test_matches_first_harmonic_aft(law):
    """With harmonics [1], AFT returns exactly the first Fourier coefficient of the law,
    i.e. its describing function: force and both Jacobians must agree. The spring-damper
    case checks the sign and phase of the loss stiffness."""
    aft = _build(AFTJoint(_TimeDomain(**law)))
    complex_stiffness = _stiffness_problem(law)
    coefficients = _coefficients()

    for name in ("force", "dforce_dQ_RI", "dforce_domega_RI"):
        reference = _joint_call(aft, name, coefficients)
        result = _joint_call(complex_stiffness, name, coefficients)
        assert np.allclose(result, reference, rtol=1e-9, atol=1e-12 * np.abs(reference).max()), name


def test_solution_matches_first_harmonic_aft():
    """Fixed-frequency solves (Solver.solve_point) from the same linear start land on the
    same point."""
    solver = Solver(HARMONICS, SAMPLE_NUMBER, newton=NewtonSettings(maximum_iterations=100, tolerance=1e-10))
    solutions = []
    for joint in (AFTJoint(_TimeDomain(**CUBIC)), ComplexStiffnessJoint(_FrequencyDomain(**CUBIC))):
        problem = _build(joint)
        start = problem.linear_state(OMEGA, CUBIC["k"] * np.ones(N_INT), CUBIC["c"] * np.ones(N_INT))
        branch = solver.solve_point(problem, start)
        assert len(branch) == 1 and branch.converged[0], branch.termination
        assert branch.omega[0] == OMEGA
        solutions.append(branch.states[0].Q_rel)

    assert np.allclose(solutions[1], solutions[0], rtol=1e-8, atol=1e-10 * np.abs(solutions[0]).max())


# ---------------------------------------------------------------------------
# Tabulated law: ComplexStiffnessTable
# ---------------------------------------------------------------------------

# each DoF has its own amplitude grid; the grids enclose OMEGA and the test points
OMEGA_GRID = np.linspace(50.0, 300.0, 12)
AMPLITUDE_SCALE = np.array([1.0, 1.5, 2.0])
A_REF = 2.0e-3


def _amplitude_grid(n, start=0.0, stop=8.0e-3):
    return np.linspace(start, stop, n)[:, None] * AMPLITUDE_SCALE      # (n, N_INT)


def _cubic_law(omega, amplitude):
    """Describing function of CUBIC."""
    return _FrequencyDomain(**CUBIC).stiffness(omega, amplitude)


def _soft_law(omega, amplitude):
    """Smooth, non-polynomial law: amplitude softening and frequency-dependent loss."""
    return (CUBIC["k"] * (1.0 - 0.5 * np.tanh(amplitude / A_REF))
            + 1j * omega * CUBIC["c"] * (1.0 + 0.5 * np.sin(omega / 40.0)))


def _table(law, omega_grid=OMEGA_GRID, amplitude_grid=None):
    """K[p, m, j] = law(omega_p, a_mj) on the given grids."""
    amplitude_grid = _amplitude_grid(10) if amplitude_grid is None else amplitude_grid
    return omega_grid, amplitude_grid, law(omega_grid[:, None, None], amplitude_grid[None, :, :])


@pytest.mark.parametrize("case", ["1D amplitude", "wrong K shape", "decreasing omega",
                                  "decreasing amplitude", "3 amplitude levels"])
def test_table_rejects_invalid_input(case):
    omega, amplitude, K = _table(_cubic_law)
    broken = {
        "1D amplitude": (omega, amplitude[:, 0], K[:, :, 0]),
        "wrong K shape": (omega, amplitude, K[:, :-1]),
        "decreasing omega": (omega[::-1], amplitude, K),
        "decreasing amplitude": (omega, amplitude[::-1], K),
        "3 amplitude levels": (omega, amplitude[:3], K[:, :3]),
    }[case]
    with pytest.raises(ValueError):
        ComplexStiffnessTable(*broken)


def test_table_reproduces_polynomial_law():
    """CUBIC is at most cubic in omega and quadratic in a, so the cubic splines reproduce
    it exactly: force and both Jacobians equal the analytic law."""
    analytic = _stiffness_problem()
    tabulated = _build(ComplexStiffnessJoint(ComplexStiffnessTable(*_table(_cubic_law))))
    coefficients = _coefficients()

    for name in ("force", "dforce_dQ_RI", "dforce_domega_RI"):
        reference = _joint_call(analytic, name, coefficients)
        result = _joint_call(tabulated, name, coefficients)
        assert np.allclose(result, reference, rtol=1e-7, atol=1e-9 * np.abs(reference).max()), name


def test_table_interpolation_error_decreases_with_refinement():
    """For a non-polynomial law the interpolation error of cubic splines falls with about
    the fourth power of the grid spacing, once the grid resolves the law (16 points:
    spacing about A_REF / 4)."""
    rng = np.random.default_rng(5)
    omega_queries = rng.uniform(OMEGA_GRID[0], OMEGA_GRID[-1], 20)
    amplitude_queries = rng.uniform(0.0, 8.0e-3, (20, 1)) * AMPLITUDE_SCALE

    errors = []
    for n in (16, 32):
        table = ComplexStiffnessTable(*_table(_soft_law, np.linspace(OMEGA_GRID[0], OMEGA_GRID[-1], n),
                                              _amplitude_grid(n)))
        errors.append(max(np.abs(table.stiffness(w, a) - _soft_law(w, a)).max()
                          for w, a in zip(omega_queries, amplitude_queries)))

    assert errors[1] < errors[0] / 8.0


def test_table_jacobians_match_finite_differences():
    """The spline derivatives are consistent with the spline values, through the joint."""
    problem = _build(ComplexStiffnessJoint(ComplexStiffnessTable(*_table(_soft_law))))
    coefficients = _coefficients()
    J = _joint_call(problem, "dforce_dQ_RI", coefficients)

    step = 1e-7 * np.abs(coefficients).max()
    for direction in _directions(N_INT):
        perturbation = _perturbation(step, direction)
        finite_difference = (_force_RI(problem, coefficients + perturbation)
                             - _force_RI(problem, coefficients - perturbation)) / (2.0 * step)
        analytic = J @ direction
        assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())

    analytic = _joint_call(problem, "dforce_domega_RI", coefficients)
    step = 1e-6 * OMEGA
    finite_difference = (_force_RI(problem, coefficients, OMEGA + step)
                         - _force_RI(problem, coefficients, OMEGA - step)) / (2.0 * step)
    assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


def test_table_holds_value_below_smallest_amplitude():
    """Below the table the smallest level is held, with zero amplitude derivative and a warning."""
    amplitude_grid = _amplitude_grid(10, start=1.0e-3)
    table = ComplexStiffnessTable(*_table(_soft_law, amplitude_grid=amplitude_grid))
    amplitude = np.array([0.0, 4.0e-3, 4.0e-3])          # DoF 0 below its smallest level

    with pytest.warns(UserWarning, match="below the smallest"):
        value = table.stiffness(OMEGA, amplitude)
    with pytest.warns(UserWarning, match="below the smallest"):
        slope = table.derivative_amplitude(OMEGA, amplitude)

    held = table.stiffness(OMEGA, amplitude_grid[0])
    assert np.isclose(value[0], held[0])
    assert slope[0] == 0.0 and np.all(slope[1:] != 0.0)


@pytest.mark.parametrize("omega, amplitude", [(400.0, np.full(N_INT, 1.0e-3)),
                                              (OMEGA, np.array([1.0e-3, 1.0, 1.0e-3]))],
                         ids=["omega_above_table", "amplitude_above_table"])
def test_table_rejects_queries_outside(omega, amplitude):
    table = ComplexStiffnessTable(*_table(_soft_law))
    with pytest.raises(ValueError):
        table.stiffness(omega, amplitude)
