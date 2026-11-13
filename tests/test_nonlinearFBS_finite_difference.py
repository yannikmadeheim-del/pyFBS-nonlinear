"""Finite-difference Jacobians: error order of the two schemes on a closed-form
function, and both Jacobian blocks of an AFT residual against the analytic ones.

Self-contained: random modal data through NumericalFRF and a diagonal cubic
spring-damper law, whose analytic Jacobians are the reference.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFT, FBSProblem, FBS_System, Fourier, FourierOmegaPoint,
    HarmonicBalanceMethod, NumericalFRF,
)
from pyfbs.nonlinearFBS.finite_difference import (
    CentralDifference, FiniteDifferenceJacobian, ForwardDifference,
)

SAMPLE_NUMBER = 64
N_INT = 3
OMEGA = 150.0
AMPLITUDE = 1.0e-3            # physical amplitude scale of the random test points

# the forward scheme is first order, so it gets the looser tolerance
SCHEMES = [(ForwardDifference, 1e-4), (CentralDifference, 1e-6)]
HARMONIC_SETS = [np.array([1]), np.array([1, 3])]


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


def _build(harmonics):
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
def test_coefficient_block_matches_analytic(harmonics, scheme_class, tolerance):
    problem = _build(harmonics)
    coefficients = _coefficients()
    finite_difference = FiniteDifferenceJacobian(problem.compute_residue_RI, scheme_class())

    analytic = problem.compute_jacobian_of_residue_RI(_point(coefficients))
    numeric = finite_difference.wrt_coefficients(_point(coefficients))

    assert numeric.shape == analytic.shape == (problem.real_dimension, problem.real_dimension)
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=["H1", "H1+3"])
@pytest.mark.parametrize("scheme_class, tolerance", SCHEMES, ids=["forward", "central"])
def test_omega_column_matches_analytic(harmonics, scheme_class, tolerance):
    problem = _build(harmonics)
    coefficients = _coefficients()
    finite_difference = FiniteDifferenceJacobian(problem.compute_residue_RI, scheme_class())

    analytic = problem.compute_derivative_wrt_omega_RI(_point(coefficients))
    numeric = finite_difference.wrt_omega(_point(coefficients))

    assert numeric.shape == analytic.shape == (problem.real_dimension, 1)
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())


@pytest.mark.parametrize("scheme_class, tolerance", SCHEMES, ids=["forward", "central"])
def test_coefficient_block_at_zero_amplitude(scheme_class, tolerance):
    """The start of a branch: Q_rel = 0, so the step must not vanish."""
    problem = _build(np.array([1, 3]))
    coefficients = np.zeros((Fourier.number_of_harmonics, N_INT, 1), dtype=complex)
    finite_difference = FiniteDifferenceJacobian(problem.compute_residue_RI, scheme_class())

    analytic = problem.compute_jacobian_of_residue_RI(_point(coefficients))
    numeric = finite_difference.wrt_coefficients(_point(coefficients))

    assert np.all(np.isfinite(numeric))
    assert np.allclose(numeric, analytic, rtol=0.0, atol=tolerance * np.abs(analytic).max())
