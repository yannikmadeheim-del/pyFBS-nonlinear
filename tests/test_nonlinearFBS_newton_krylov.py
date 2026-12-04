"""Jacobian-free Newton-Krylov: finite-difference Jacobian-vector products, the GMRES
wrapper, the NewtonKrylov corrector, the preconditioners and the predictors, each
against its dense counterpart.

Self-contained: random modal data through NumericalFRF and a diagonal cubic
spring-damper law, whose analytic Jacobians are the reference.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFTJoint, FBSProblem, HarmonicForce, Interface, NumericalFRF, Substructures, TimeDomainLaw,
)
from pyfbs.nonlinearFBS.solver.newton import NewtonKrylov, NewtonRaphson
from pyfbs.nonlinearFBS.solver.predictor import Linearization, SecantPredictor, TangentPredictor
from pyfbs.nonlinearFBS.solver.jacobian import (
    CentralDifference, DelayedPreconditioner, FiniteDifferenceJVP, ForwardDifference,
    FullJacobianPreconditioner, IdentityPreconditioner, ScipyGMRES,
)

SAMPLE_NUMBER = 64
N_INT = 3
OMEGA = 150.0
AMPLITUDE = 1.0e-3            # physical amplitude scale of the random test points
HARMONICS = np.array([1, 3])


class _CubicLaw(TimeDomainLaw):
    """Diagonal law f = k q + alpha q^3 + c qdot + beta qdot^3; at AMPLITUDE and OMEGA
    all four terms are of comparable size."""

    def __init__(self, k=1.0e3, alpha=1.0e9, c=0.5, beta=10.0):
        self.k, self.alpha, self.c, self.beta = k, alpha, c, beta

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot + self.beta * qdot ** 3

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3.0 * self.alpha * q[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return (self.c + 3.0 * self.beta * qdot[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])


def _build(harmonics=HARMONICS, seed=0):
    """Two random modal substructures coupled on N_INT DoFs (q_rel = u_A - u_B)."""
    rng = np.random.default_rng(seed)
    n_modes = 6
    omega_r = np.sort(rng.uniform(40.0, 400.0, n_modes))
    modes = rng.standard_normal((2 * N_INT, n_modes))
    F0 = rng.standard_normal(2 * N_INT)
    substructures = Substructures(NumericalFRF.from_modal(omega_r, modes, 0.02),
                                  excitation=HarmonicForce(np.arange(2 * N_INT), F0))
    interface = Interface(np.hstack([np.eye(N_INT), -np.eye(N_INT)]), joints=[AFTJoint(_CubicLaw())])
    problem = FBSProblem(substructures, interface)
    problem.setup(harmonics, SAMPLE_NUMBER)
    return problem


def _x(problem, factor=1.0, seed=11):
    """Real vector [X; omega] at OMEGA with random coefficients of physical size AMPLITUDE."""
    rng = np.random.default_rng(seed)
    shape = (problem.Nh, N_INT, 1)
    Q = factor * 0.5 * SAMPLE_NUMBER * AMPLITUDE * (rng.standard_normal(shape)
                                                     + 1j * rng.standard_normal(shape))
    return problem.pack(problem.state(OMEGA, Q_rel=Q))


def _at_fixed_omega(problem, x):
    """R as a function of X alone (omega frozen at its value in x), and X: what the
    Jacobian-free corrector differentiates at fixed frequency."""
    omega = x[-1:]
    return (lambda X: problem.residual(np.vstack((X, omega)))), x[:-1]


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---------------------------------------------------------------------------
# Jacobian-vector product
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", [ForwardDifference, CentralDifference])
def test_jvp_unknowns_direction(scheme):
    problem = _build()
    x = _x(problem)
    residual = problem.residual(x)
    J = problem.jacobian(x)
    v = np.random.default_rng(1).standard_normal((len(residual), 1))

    jvp = FiniteDifferenceJVP(scheme=scheme())
    jvp.store_parameters(*_at_fixed_omega(problem, x), residual)
    assert _rel(jvp.evaluate_JVP(v), J @ v) < 1e-6


def test_jvp_with_omega():
    """A direction of length n+1 also perturbs omega, so dR/domega is included."""
    problem = _build()
    x = _x(problem)
    residual = problem.residual(x)
    J = np.hstack((problem.jacobian(x), problem.dR_domega(x)))
    n = len(residual)
    scale = np.vstack((np.full((n, 1), AMPLITUDE), [[OMEGA]]))
    v = scale * np.random.default_rng(2).standard_normal((n + 1, 1))

    jvp = FiniteDifferenceJVP()
    jvp.store_parameters(problem.residual, x, residual, scale)
    assert _rel(jvp.evaluate_JVP(v), J @ v) < 1e-6


def test_jvp_zero_direction():
    problem = _build()
    x = _x(problem)
    residual = problem.residual(x)
    jvp = FiniteDifferenceJVP()
    jvp.store_parameters(*_at_fixed_omega(problem, x), residual)
    result = jvp.evaluate_JVP(np.zeros((len(residual), 1)))
    assert result.shape == (len(residual), 1)
    assert np.all(result == 0.0)


# ---------------------------------------------------------------------------
# Krylov solver
# ---------------------------------------------------------------------------

def test_gmres_matches_direct_solve():
    rng = np.random.default_rng(3)
    n = 20
    A = np.eye(n) + 0.1 * rng.random((n, n))
    b = rng.random((n, 1))
    y, converged, iterations = ScipyGMRES().solve(lambda v: A @ v, b)
    assert y.shape == (n, 1)
    assert converged
    assert iterations <= n
    assert _rel(y, np.linalg.solve(A, b)) < 1e-5


def test_gmres_iteration_cap():
    rng = np.random.default_rng(4)
    n = 30
    A = np.diag(np.linspace(1.0, 100.0, n)) + np.triu(rng.random((n, n)), 1)
    b = rng.random((n, 1))
    y, converged, iterations = ScipyGMRES(maximum_iterations=5).solve(lambda v: A @ v, b)
    assert iterations == 5
    assert not converged


# ---------------------------------------------------------------------------
# Corrector
# ---------------------------------------------------------------------------

def _krylov(problem, preconditioner=None, column_scale=None):
    return NewtonKrylov(problem.residual, 30, 1e-9, FiniteDifferenceJVP(),
                        IdentityPreconditioner() if preconditioner is None else preconditioner,
                        ScipyGMRES(), column_scale=column_scale)


@pytest.mark.parametrize("scaled", [False, True])
def test_newton_krylov_matches_newton_raphson(scaled):
    """At fixed frequency both work on [X; omega] and leave omega unchanged."""
    problem = _build()
    x0 = _x(problem, factor=0.1)
    n = problem.n_unknowns
    column_scale = np.full((n, 1), 10.0) if scaled else None

    raphson = NewtonRaphson(problem.residual, problem.jacobian, 30, 1e-9).solve(x0)
    krylov = _krylov(problem, column_scale=column_scale).solve(x0)

    assert raphson.converged and krylov.converged
    assert krylov.x[-1, 0] == raphson.x[-1, 0] == OMEGA
    assert _rel(krylov.x[:-1], raphson.x[:-1]) < 1e-6
    assert krylov.jacobian is None                     # no matrix is ever formed
    assert 0 < krylov.krylov_iterations <= n * krylov.iterations


def test_newton_reports_non_finite_residual():
    problem = _build()
    x0 = _x(problem)
    x0[0, 0] = np.nan
    result = NewtonRaphson(problem.residual, problem.jacobian, 30, 1e-9).solve(x0)
    assert not result.converged
    assert "non-finite" in result.message


# ---------------------------------------------------------------------------
# Preconditioners
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scaled", [False, True])
def test_full_jacobian_preconditioner(scaled):
    """The finite-difference build matches the analytic Jacobian, and apply_inverse
    returns P^-1 w with P = J D."""
    problem = _build()
    x = _x(problem)
    residual = problem.residual(x)
    J = problem.jacobian(x)
    n = len(residual)
    scale = 10.0 ** np.random.default_rng(6).uniform(-1, 1, (n, 1)) * AMPLITUDE if scaled else None

    preconditioner = FullJacobianPreconditioner()
    preconditioner.update(*_at_fixed_omega(problem, x), residual, scale)
    assert _rel(preconditioner.matrix, J) < 1e-6
    assert preconditioner.factorizations == 1
    assert preconditioner.build_evaluations == n

    w = np.random.default_rng(7).standard_normal((n, 1))
    D = np.ones((n, 1)) if scale is None else scale
    assert _rel((J * D.T) @ preconditioner.apply_inverse(w), w) < 1e-6


class _CountingPreconditioner(DelayedPreconditioner):
    """Only counts builds, so the rebuild rule can be tested without a residual."""

    def build(self, function, x, residual, scale=None):
        pass

    def apply_inverse(self, w):
        return w


def test_delayed_rebuild_rule():
    residual = np.zeros((4, 1))
    preconditioner = _CountingPreconditioner(zeta=2.0)

    preconditioner.update(None, None, residual)              # first call: build
    preconditioner.record_krylov_iterations(5)               # reference = 5
    for iterations in (7, 10):                               # <= 2 * 5: reuse
        preconditioner.update(None, None, residual)
        preconditioner.record_krylov_iterations(iterations)
    assert preconditioner.factorizations == 1
    preconditioner.record_krylov_iterations(11)              # > 2 * 5: rebuild
    preconditioner.update(None, None, residual)
    assert preconditioner.factorizations == 2

    preconditioner.update(None, None, np.zeros((5, 1)))      # size n -> n+1: rebuild
    assert preconditioner.factorizations == 3

    every_step = _CountingPreconditioner(zeta=0.0)
    for _ in range(4):
        every_step.update(None, None, residual)
        every_step.record_krylov_iterations(3)
    assert every_step.factorizations == 4


def test_newton_krylov_with_full_jacobian_preconditioner():
    """Rebuilt at every Newton step (zeta = 0), P is the current Jacobian up to the
    finite-difference error, so GMRES needs only a few iterations per step."""
    problem = _build()
    x0 = _x(problem, factor=0.1)
    raphson = NewtonRaphson(problem.residual, problem.jacobian, 30, 1e-9).solve(x0)
    preconditioner = FullJacobianPreconditioner(zeta=0.0)
    krylov = _krylov(problem, preconditioner=preconditioner).solve(x0)

    assert raphson.converged and krylov.converged
    assert _rel(krylov.x[:-1], raphson.x[:-1]) < 1e-6
    assert preconditioner.factorizations == krylov.iterations
    assert krylov.krylov_iterations <= 3 * krylov.iterations


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scaled", [False, True])
def test_krylov_tangent_matches_dense(scaled):
    problem = _build()
    solution = NewtonRaphson(problem.residual, problem.jacobian, 30, 1e-10).solve(_x(problem, factor=0.1))
    assert solution.converged
    x = solution.x

    n = problem.n_unknowns
    reference = np.zeros((n + 1, 1))
    reference[-1] = 1.0
    scale = np.r_[np.full(n, 1e-3), 5.0] if scaled else np.ones(n + 1)
    residual = problem.residual(x)

    dense = TangentPredictor().direction(
        Linearization(x, residual, matrix=np.hstack((problem.jacobian(x), problem.dR_domega(x)))),
        reference, scale)
    krylov = TangentPredictor().direction(
        Linearization(x, residual, function=problem.residual, jvp=FiniteDifferenceJVP()),
        reference, scale)
    assert _rel(krylov, dense) < 1e-5
    assert np.isclose(np.linalg.norm(dense / scale.reshape(-1, 1)), 1.0)     # unit length in scaled coordinates
    assert dense[-1, 0] > 0                                                 # oriented along the reference


def test_secant_predictor():
    rng = np.random.default_rng(5)
    n = 7
    reference = rng.standard_normal((n, 1))
    scale = 10.0 ** rng.uniform(-3, 3, n)           # 1-D, as the coordinate scaling returns it

    tangent = SecantPredictor().direction(None, reference, scale)
    sigma = scale.reshape(-1, 1)
    assert tangent.shape == (n, 1)
    assert np.isclose(np.linalg.norm(tangent / sigma), 1.0)
    alignment = (tangent.T @ reference).item()
    assert np.isclose(abs(alignment), np.linalg.norm(tangent) * np.linalg.norm(reference))   # parallel
    assert alignment > 0                                                                      # same orientation

    assert SecantPredictor().direction(None, np.zeros((n, 1)), scale) is None
