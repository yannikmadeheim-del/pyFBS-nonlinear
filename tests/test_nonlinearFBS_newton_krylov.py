"""Jacobian-free Newton-Krylov: finite-difference Jacobian-vector products, the GMRES
wrapper, the NewtonKrylov corrector and the two Jacobian-free predictors, each against
its dense counterpart.

Self-contained: random modal data through NumericalFRF and a diagonal cubic
spring-damper law, whose analytic Jacobians are the reference.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFT, FBSProblem, FBS_System, Fourier, FourierOmegaPoint,
    HarmonicBalanceMethod, NumericalFRF,
    NewtonRaphson, NewtonKrylov,
    TangentPredictorBordered, TangentPredictorKrylov, SecantPredictor,
    FiniteDifferenceJVP, ScipyGMRES, ForwardDifference, CentralDifference,
    DelayedPreconditioner, FullJacobianPreconditioner,
)

SAMPLE_NUMBER = 64
N_INT = 3
OMEGA = 150.0
AMPLITUDE = 1.0e-3            # physical amplitude scale of the random test points
HARMONICS = np.array([1, 3])


class _CubicJoint(FBS_System):
    """Diagonal law f = k q + alpha q^3 + c qdot + beta qdot^3 between two
    random modal substructures; at AMPLITUDE and OMEGA all four terms are of
    comparable size."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        n_modes = 6
        self.angular_eig_freq = np.sort(rng.uniform(40.0, 400.0, n_modes))
        self.eig_vec = rng.standard_normal((2 * N_INT, n_modes))
        self.zeta = 0.02
        self.B_coupling = np.hstack([np.eye(N_INT), -np.eye(N_INT)])   # q_rel = u_A - u_B
        self.sample_number = SAMPLE_NUMBER
        self.omega_ref = self.angular_eig_freq[0]
        self.F0 = rng.standard_normal((2 * N_INT,))
        self.k, self.alpha, self.c, self.beta = 1.0e3, 1.0e9, 0.5, 10.0

    def external_term(self, tau):
        return self.F0[None, :, None] * np.cos(tau)[:, None, None]

    def interface_force(self, u_rel, udot_rel, tau):
        return (self.k * u_rel + self.alpha * u_rel ** 3
                + self.c * udot_rel + self.beta * udot_rel ** 3)

    def jacobian_interface_force(self, u_rel, udot_rel, tau):
        return (self.k + 3.0 * self.alpha * u_rel[:, :, 0][:, :, None] ** 2) * np.eye(N_INT)

    def jacobian_interface_force_qdot(self, u_rel, udot_rel, tau):
        return (self.c + 3.0 * self.beta * udot_rel[:, :, 0][:, :, None] ** 2) * np.eye(N_INT)


def _build(harmonics=HARMONICS):
    system = _CubicJoint()
    HarmonicBalanceMethod.update_dependencies(harmonics, system.sample_number)
    provider = NumericalFRF.from_modal(system.angular_eig_freq, system.eig_vec, system.zeta)
    return FBSProblem(system, provider, AFT())


def _coefficients(seed=11):
    """Random coefficients of physical size AMPLITUDE. Build AFTER the problem:
    Fourier's class tables must already be sized."""
    rng = np.random.default_rng(seed)
    shape = (Fourier.number_of_harmonics, N_INT, 1)
    scale = 0.5 * Fourier.number_of_time_samples * AMPLITUDE
    return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _point(coefficients, omega=OMEGA):
    """A FRESH point -- the caches live on the point."""
    return FourierOmegaPoint(Fourier(coefficients.copy()), omega)


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---------------------------------------------------------------------------
# Jacobian-vector product
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", [ForwardDifference, CentralDifference])
def test_jvp_coefficient_direction(scheme):
    problem = _build()
    x = _point(_coefficients())
    residual = problem.compute_residue_RI(x)
    J = problem.compute_jacobian_of_residue_RI(x)
    v = np.random.default_rng(1).standard_normal((len(residual), 1))

    jvp = FiniteDifferenceJVP(scheme=scheme())
    jvp.store_parameters(problem.compute_residue_RI, x, residual)
    assert _rel(jvp.evaluate_JVP(v), J @ v) < 1e-6


def test_jvp_with_omega():
    """A direction of length n+1 also perturbs omega, so dR/domega is included."""
    problem = _build()
    x = _point(_coefficients())
    residual = problem.compute_residue_RI(x)
    J = np.hstack((problem.compute_jacobian_of_residue_RI(x),
                   problem.compute_derivative_wrt_omega_RI(x)))
    n = len(residual)
    scale = np.vstack((np.full((n, 1), AMPLITUDE), [[OMEGA]]))
    v = scale * np.random.default_rng(2).standard_normal((n + 1, 1))

    jvp = FiniteDifferenceJVP()
    jvp.store_parameters(problem.compute_residue_RI, x, residual, scale)
    assert _rel(jvp.evaluate_JVP(v), J @ v) < 1e-6


def test_jvp_zero_direction():
    problem = _build()
    x = _point(_coefficients())
    residual = problem.compute_residue_RI(x)
    jvp = FiniteDifferenceJVP()
    jvp.store_parameters(problem.compute_residue_RI, x, residual)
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

@pytest.mark.parametrize("scaled", [False, True])
def test_newton_krylov_matches_newton_raphson(scaled):
    problem = _build()
    coefficients = 0.1 * _coefficients()
    n = problem.real_dimension
    column_scale = np.full((n, 1), 10.0) if scaled else None

    raphson = NewtonRaphson(problem.compute_residue_RI, problem.compute_jacobian_of_residue_RI,
                            30, 1e-9)
    krylov = NewtonKrylov(problem.compute_residue_RI, None, 30, 1e-9, column_scale=column_scale)
    x_r, _, success_r, _ = raphson.solve(_point(coefficients), return_jacobian=True)
    x_k, _, success_k, jacobian_k = krylov.solve(_point(coefficients), return_jacobian=True)

    assert success_r and success_k
    assert _rel(np.asarray(x_k.fourier), np.asarray(x_r.fourier)) < 1e-6
    assert jacobian_k is krylov.jvp                 # the linearized JVP object, not a matrix
    assert all(0 < k <= n for k in krylov.krylov_iter)


# ---------------------------------------------------------------------------
# Preconditioners
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scaled", [False, True])
def test_full_jacobian_preconditioner(scaled):
    """The finite-difference build matches the analytic Jacobian, and apply_inverse
    returns P^-1 w with P = J D."""
    problem = _build()
    x = _point(_coefficients())
    residual = problem.compute_residue_RI(x)
    J = problem.compute_jacobian_of_residue_RI(x)
    n = len(residual)
    scale = 10.0 ** np.random.default_rng(6).uniform(-1, 1, (n, 1)) * AMPLITUDE if scaled else None

    preconditioner = FullJacobianPreconditioner()
    preconditioner.update(problem.compute_residue_RI, x, residual, scale)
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
    coefficients = 0.1 * _coefficients()
    raphson = NewtonRaphson(problem.compute_residue_RI, problem.compute_jacobian_of_residue_RI,
                            30, 1e-9)
    preconditioner = FullJacobianPreconditioner(zeta=0.0)
    krylov = NewtonKrylov(problem.compute_residue_RI, None, 30, 1e-9, preconditioner=preconditioner)
    x_r, _, success_r = raphson.solve(_point(coefficients))
    x_k, _, success_k = krylov.solve(_point(coefficients))

    assert success_r and success_k
    assert _rel(np.asarray(x_k.fourier), np.asarray(x_r.fourier)) < 1e-6
    assert preconditioner.factorizations == len(krylov.krylov_iter)
    assert all(k <= 3 for k in krylov.krylov_iter)


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scaled", [False, True])
def test_krylov_tangent_matches_bordered(scaled):
    problem = _build()
    hbm = HarmonicBalanceMethod(HARMONICS, problem, corrector_solver=NewtonKrylov,
                                predictor=TangentPredictorKrylov)
    solution, _, success, jvp = hbm.solve_fixed_frequency(
        _point(0.1 * _coefficients()), maximum_iterations=30, absolute_tolerance=1e-10)
    assert success

    n = problem.real_dimension
    jacobian = np.hstack((problem.compute_jacobian_of_residue_RI(solution),
                          problem.compute_derivative_wrt_omega_RI(solution)))
    reference = np.zeros((n + 1, 1))
    reference[-1] = 1.0
    dscale = np.r_[np.full(n, 1e-3), 5.0] if scaled else None

    dense = TangentPredictorBordered.compute_predictor_vector(
        jacobian=jacobian, reference_direction=reference, dscale=dscale)
    krylov = TangentPredictorKrylov.compute_predictor_vector(
        jacobian=jvp, reference_direction=reference, dscale=dscale)
    assert _rel(krylov, dense) < 1e-5


def test_secant_predictor():
    rng = np.random.default_rng(5)
    n = 7
    reference = rng.standard_normal((n, 1))
    dscale = 10.0 ** rng.uniform(-3, 3, n)           # 1-D, as passed by core.py

    tangent = SecantPredictor.compute_predictor_vector(
        jacobian=None, reference_direction=reference, dscale=dscale)
    sigma = dscale.reshape(-1, 1)
    assert tangent.shape == (n, 1)
    assert np.isclose(np.linalg.norm(tangent / sigma), 1.0)
    alignment = (tangent.T @ reference).item()
    assert np.isclose(abs(alignment), np.linalg.norm(tangent) * np.linalg.norm(reference))   # parallel
    assert alignment > 0                                                                      # same orientation

    assert SecantPredictor.compute_predictor_vector(
        jacobian=None, reference_direction=np.zeros((n, 1))) is None
