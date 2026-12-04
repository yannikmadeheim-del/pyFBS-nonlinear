"""Finite-difference Jacobians: error order of the two schemes on a closed-form
function, and both Jacobian blocks of an AFT residual against the analytic ones.

Self-contained: random modal data through NumericalFRF and a diagonal cubic
spring-damper law, whose analytic Jacobians are the reference.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFTJoint, FBSProblem, HarmonicForce, Interface, NumericalFRF, Substructures, TimeDomainLaw,
)
from pyfbs.nonlinearFBS.solver.jacobian import (
    CentralDifference, FiniteDifference, FiniteDifferenceJacobian, ForwardDifference,
)

SAMPLE_NUMBER = 64
N_INT = 3
OMEGA = 150.0
AMPLITUDE = 1.0e-3            # physical amplitude scale of the random test points

# the forward scheme is first order, so it gets the looser tolerance
SCHEMES = [(ForwardDifference, 1e-4), (CentralDifference, 1e-6)]
HARMONIC_SETS = [np.array([1]), np.array([1, 3])]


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


def _build(harmonics, seed=0):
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


def _x(problem, zero=False, seed=11):
    """Real vector at OMEGA with random coefficients of physical size AMPLITUDE."""
    rng = np.random.default_rng(seed)
    shape = (problem.Nh, N_INT, 1)
    scale = 0.5 * SAMPLE_NUMBER * AMPLITUDE
    Q = np.zeros(shape, dtype=complex) if zero else scale * (rng.standard_normal(shape)
                                                              + 1j * rng.standard_normal(shape))
    return problem.pack(problem.state(OMEGA, Q_rel=Q))


# ---------------------------------------------------------------------------
# schemes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme, order", [(ForwardDifference(), 1), (CentralDifference(), 2)])
def test_scheme_error_order(scheme, order):
    """d/dx sin(x) at x = 1: the error drops by 10^order per decade of the step."""
    def evaluate(s):
        return np.sin(1.0 + s)

    errors = [abs(scheme.quotient(evaluate, step) - np.cos(1.0)) for step in (1e-1, 1e-2, 1e-3)]
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse / fine == pytest.approx(10.0 ** order, rel=0.2)


# ---------------------------------------------------------------------------
# Jacobian blocks against the analytic ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=["H1", "H1+3"])
@pytest.mark.parametrize("scheme_class, tolerance", SCHEMES, ids=["forward", "central"])
def test_unknowns_block_matches_analytic(harmonics, scheme_class, tolerance):
    problem = _build(harmonics)
    x = _x(problem)
    analytic = problem.jacobian(x)
    numeric = FiniteDifferenceJacobian(problem.residual, scheme_class()).wrt_unknowns(x)

    assert numeric.shape == analytic.shape == (problem.n_unknowns, problem.n_unknowns)
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=["H1", "H1+3"])
@pytest.mark.parametrize("scheme_class, tolerance", SCHEMES, ids=["forward", "central"])
def test_omega_column_matches_analytic(harmonics, scheme_class, tolerance):
    problem = _build(harmonics)
    x = _x(problem)
    analytic = problem.dR_domega(x)
    numeric = FiniteDifferenceJacobian(problem.residual, scheme_class()).wrt_omega(x)

    assert numeric.shape == analytic.shape == (problem.n_unknowns, 1)
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())


@pytest.mark.parametrize("scheme_class, tolerance", SCHEMES, ids=["forward", "central"])
def test_unknowns_block_at_zero_amplitude(scheme_class, tolerance):
    """The start of a branch: Q_rel = 0, so the step must not vanish."""
    problem = _build(np.array([1, 3]))
    x = _x(problem, zero=True)
    analytic = problem.jacobian(x)
    numeric = FiniteDifferenceJacobian(problem.residual, scheme_class()).wrt_unknowns(x)

    assert np.all(np.isfinite(numeric))
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())


def test_jacobian_choice_counts_residual_evaluations():
    """FiniteDifference spends 2n evaluations on dR/dX (central) and 2 on dR/domega."""
    problem = _build(np.array([1, 3]))
    x = _x(problem)
    choice = FiniteDifference(CentralDifference())
    before = problem.residual_evaluations
    choice.jacobian(problem, x)
    after_jacobian = problem.residual_evaluations
    choice.dR_domega(problem, x)

    # the base value R(x) is computed once and remembered by the problem
    assert after_jacobian - before == 2 * problem.n_unknowns + 1
    assert problem.residual_evaluations - after_jacobian == 2
