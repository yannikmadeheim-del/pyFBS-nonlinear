"""Solver routes on one small problem: the three Jacobian choices give the same
solutions; every predictor / constraint / scaling / Jacobian combination traces a branch
of converged points; sweep and solve_point; failure reporting; Branch recovery; two
problems with different discretisations solved alternately.

Self-contained: two random modal substructures coupled on three DoFs by a diagonal cubic
spring-damper law, monoharmonic excitation.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFTJoint, Analytic, ArcLengthConstraint, AutomaticScaling, CentralDifference, FBSProblem,
    FiniteDifference, FixedScaling, HarmonicForce, Interface, JacobianFree, NewtonSettings,
    NumericalFRF, OrthogonalConstraint, SecantPredictor, Solver, StepLengthControl, Substructures,
    TangentPredictor, TimeDomainLaw, physical_amplitude,
)

N_INT = 3
HARMONICS = [1, 3]
SAMPLE_NUMBER = 64
OMEGA_RANGE = (120.0, 160.0)
TOLERANCE = 1e-10


class _CubicLaw(TimeDomainLaw):
    """Diagonal law f = k q + alpha q^3 + c qdot."""

    def __init__(self, k=1.0e3, alpha=1.0e9, c=0.5):
        self.k, self.alpha, self.c = k, alpha, c

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3.0 * self.alpha * q[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return self.c * np.ones_like(q) * np.eye(q.shape[1])


def _problem(seed=0):
    rng = np.random.default_rng(seed)
    n_modes = 6
    omega_r = np.sort(rng.uniform(40.0, 400.0, n_modes))
    modes = rng.standard_normal((2 * N_INT, n_modes))
    F0 = 0.1 * rng.standard_normal(2 * N_INT)
    substructures = Substructures(NumericalFRF.from_modal(omega_r, modes, 0.02),
                                  excitation=HarmonicForce(np.arange(2 * N_INT), F0))
    interface = Interface(np.hstack([np.eye(N_INT), -np.eye(N_INT)]), joints=[AFTJoint(_CubicLaw())])
    return FBSProblem(substructures, interface)


def _solver(jacobian=None, predictor=None, constraint=None, scaling=None, harmonics=HARMONICS, **newton):
    newton = {"maximum_iterations": 30, "tolerance": TOLERANCE, **newton}
    return Solver(harmonics, SAMPLE_NUMBER, jacobian=jacobian, predictor=predictor, constraint=constraint,
                  newton=NewtonSettings(**newton),
                  step=StepLengthControl(initial=0.5, minimum=1e-4, maximum=2.0, target_iterations=4),
                  scaling=AutomaticScaling() if scaling is None else scaling)


def _residual_norms(problem, branch):
    return np.array([np.linalg.norm(problem.residual(x)) for x in branch.x])


# ---------------------------------------------------------------------------
# Jacobian choices
# ---------------------------------------------------------------------------

def test_jacobian_choices_give_the_same_sweep():
    omegas = np.linspace(*OMEGA_RANGE, 9)
    states = {}
    for name, jacobian in (("analytic", Analytic()), ("finite difference", FiniteDifference(CentralDifference())),
                           ("jacobian-free", JacobianFree())):
        problem = _problem()
        branch = _solver(jacobian).sweep(problem, omegas)
        assert all(branch.converged), name
        np.testing.assert_array_equal(branch.omega, omegas)
        states[name] = np.hstack(branch.x)[:-1]          # without omega

    reference = states["analytic"]
    for name in ("finite difference", "jacobian-free"):
        assert np.linalg.norm(states[name] - reference) <= 1e-6 * np.linalg.norm(reference), name


# ---------------------------------------------------------------------------
# continuation routes
# ---------------------------------------------------------------------------

ROUTES = {
    "tangent-arclength-auto": dict(),
    "secant": dict(predictor=SecantPredictor()),
    "orthogonal": dict(constraint=OrthogonalConstraint()),
    "fixed-scaling": dict(scaling=FixedScaling(frequency_scale=100.0)),
    "finite-difference": dict(jacobian=FiniteDifference()),
    "jacobian-free": dict(jacobian=JacobianFree()),
    "jacobian-free-secant": dict(jacobian=JacobianFree(), predictor=SecantPredictor()),
}


ROUTE_PARAMS = [pytest.param(name, id=name, marks=pytest.mark.xfail(
                    reason="dense secant: the first corrector lands on the backward arc-length "
                           "intersection; old-vs-new comparison (V5) pending")) if name == "secant"
                else pytest.param(name, id=name) for name in ROUTES]


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_continuation_route_traces_converged_branch(route):
    settings = dict(ROUTES[route])
    if route == "fixed-scaling":
        solver = Solver(HARMONICS, SAMPLE_NUMBER, newton=NewtonSettings(30, TOLERANCE),
                        step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=0.05, target_iterations=4),
                        scaling=settings["scaling"])
    else:
        solver = _solver(**settings)
    problem = _problem()
    branch = solver.continuation(problem, OMEGA_RANGE, verbose=False)

    assert branch.termination.startswith("left the frequency range"), branch.termination
    assert branch.omega[0] == OMEGA_RANGE[0] and branch.omega[-1] > OMEGA_RANGE[1]
    assert len(branch) > 5
    # every point solves R = 0 to the continuation tolerance tol sqrt(2)/N_t
    assert np.all(_residual_norms(problem, branch) <= TOLERANCE * np.sqrt(2) / SAMPLE_NUMBER * 1.0001)
    assert sum(branch.residual_evaluations) > 0
    krylov = [k for k in branch.krylov_iterations if k is not None]
    assert bool(krylov) == isinstance(settings.get("jacobian"), JacobianFree)


def test_continuation_downwards_starts_at_the_upper_end():
    problem = _problem()
    branch = _solver().continuation(problem, OMEGA_RANGE, direction=-1, verbose=False)
    assert branch.omega[0] == OMEGA_RANGE[1]
    assert branch.omega[1] < branch.omega[0]
    assert branch.omega[-1] < OMEGA_RANGE[0]


def test_continuation_from_a_given_state():
    problem = _problem()
    solver = _solver()
    solver.setup(problem)
    start = problem.linear_state(OMEGA_RANGE[0], stiffness=np.full(N_INT, 1.0e3), damping=np.full(N_INT, 0.5))
    branch = solver.continuation(problem, OMEGA_RANGE, start=start, verbose=False)
    reference = _solver().continuation(_problem(), OMEGA_RANGE, verbose=False)
    assert branch.termination.startswith("left the frequency range")
    # the same start point, reached from another initial guess
    assert np.linalg.norm(branch.x[0] - reference.x[0]) <= 1e-7 * np.linalg.norm(reference.x[0])


def test_continuation_reports_start_failure():
    problem = _problem()
    branch = _solver(maximum_iterations=1, tolerance=1e-30).continuation(problem, OMEGA_RANGE, verbose=False)
    assert len(branch) == 0
    assert branch.termination.startswith("solver failure at the start point")


def test_continuation_rejects_invalid_arguments():
    problem = _problem()
    with pytest.raises(ValueError):
        _solver().continuation(problem, OMEGA_RANGE, direction=2, verbose=False)
    with pytest.raises(ValueError):
        _solver().continuation(problem, OMEGA_RANGE, start="linear", verbose=False)


def test_start_with_other_harmonics_is_rejected():
    problem = _problem()
    _solver(harmonics=[1]).setup(problem)
    start = problem.zero_state(OMEGA_RANGE[0])
    with pytest.raises(ValueError, match="harmonics"):
        _solver().continuation(problem, OMEGA_RANGE, start=start, verbose=False)


def test_maximum_points_stops_the_continuation():
    branch = _solver().continuation(_problem(), OMEGA_RANGE, maximum_points=4, verbose=False)
    assert len(branch) == 4
    assert branch.termination.startswith("maximum number of points")


# ---------------------------------------------------------------------------
# sweep and solve_point
# ---------------------------------------------------------------------------

def test_solve_point_matches_sweep_point():
    omega = 140.0
    problem = _problem()
    solver = _solver()
    solver.setup(problem)
    point = solver.solve_point(problem, problem.zero_state(omega))
    sweep = solver.sweep(problem, [omega])
    assert point.termination == "converged" and len(point) == 1
    np.testing.assert_allclose(point.x[0], sweep.x[0], rtol=1e-10, atol=1e-14)


def test_solve_point_failure_gives_empty_branch():
    problem = _problem()
    solver = _solver(maximum_iterations=1, tolerance=1e-30)
    solver.setup(problem)
    branch = solver.solve_point(problem, problem.zero_state(140.0))
    assert len(branch) == 0 and branch.termination.startswith("solver failure")


def test_sweep_flags_or_raises_failed_points():
    problem = _problem()
    failing = _solver(maximum_iterations=1, tolerance=1e-30)
    branch = failing.sweep(problem, [130.0, 140.0])
    assert branch.converged == [False, False] and branch.attempts == [2, 2]
    with pytest.raises(RuntimeError):
        failing.sweep(problem, [130.0, 140.0], on_failure="raise")


@pytest.mark.parametrize("omegas", [[], [130.0, 120.0, 140.0], [130.0, np.nan]], ids=["empty", "unsorted", "nan"])
def test_sweep_rejects_invalid_grids(omegas):
    with pytest.raises(ValueError):
        _solver().sweep(_problem(), omegas)


def test_sweep_downwards_and_with_seed():
    problem = _problem()
    solver = _solver()
    omegas = np.linspace(*OMEGA_RANGE, 5)
    upwards = solver.sweep(problem, omegas)
    downwards = solver.sweep(problem, omegas[::-1], seed=lambda omega: problem.zero_state(omega))
    down, up = np.hstack(downwards.x[::-1])[:-1], np.hstack(upwards.x)[:-1]
    assert np.linalg.norm(down - up) <= 1e-6 * np.linalg.norm(up)


# ---------------------------------------------------------------------------
# Branch recovery and statistics
# ---------------------------------------------------------------------------

def test_branch_recovery():
    problem = _problem()
    solver = _solver()
    omegas = np.linspace(*OMEGA_RANGE, 4)
    evaluations = problem.residual_evaluations
    branch = solver.sweep(problem, omegas)
    assert sum(branch.residual_evaluations) == problem.residual_evaluations - evaluations

    dofs = [0, 4]
    response = branch.response(dofs, harmonic=1)
    assert response.shape == (len(omegas), len(dofs))
    expected = physical_amplitude(np.array([problem.full_response(state, dofs) for state in branch.states]), 1)
    np.testing.assert_allclose(response, expected[:, :, 0])
    np.testing.assert_allclose(branch.amplitude(dofs), np.abs(response))
    assert branch.response(harmonic=3).shape == (len(omegas), 2 * N_INT)
    assert branch.Q_rel().shape == branch.interface_force().shape == (len(omegas), N_INT)
    # the relative displacement of the compliant pairs is B q, up to the residual (physical units)
    np.testing.assert_allclose(branch.Q_rel(), branch.response([0, 1, 2]) - branch.response([3, 4, 5]),
                               rtol=0, atol=2.0 * TOLERANCE / SAMPLE_NUMBER)
    assert branch.a.shape == (len(omegas), 0)
    assert "4 points" in branch.summary()


def test_two_discretisations_solved_alternately():
    """Fourier tables are shared; each problem switches them back to its own discretisation."""
    first, second = _problem(), _problem(seed=1)
    solver_first, solver_second = _solver(harmonics=[1, 3]), _solver(harmonics=[1])
    alone = solver_first.sweep(first, [140.0])
    solver_second.sweep(second, [140.0])
    again = solver_first.sweep(first, [140.0])
    np.testing.assert_array_equal(again.x[0], alone.x[0])
    assert alone.response(harmonic=3).shape == (1, 2 * N_INT)
