"""DLFTJoint with friction and an AFT law: analytic Jacobians against finite differences,
plus the two degenerate reductions (n_F = 0 -> plain contact, n_N = n_F = 0 -> AFTJoint).

Self-contained: random modal data through NumericalFRF, whose dY/domega is analytic, so
the omega check tests the joint and not the FRF provider. The joints are evaluated
through the FBSProblem that holds them, so they see the coupled admittance they get in
a solve.
"""
import numpy as np
import pytest

from pyfbs.nonlinearFBS import (
    AFTJoint, DLFTJoint, FBSProblem, FrictionLaw, HarmonicForce, Interface, NumericalFRF,
    Substructures, TimeDomainLaw,
)
from pyfbs.nonlinearFBS.solver.fourier import Fourier

HARMONICS = np.array([1, 2, 3])
# harmonic 0 is the static-preload case, and the only one that exercises the DC
# halving of JacobianFourierReal
HARMONIC_SETS = [HARMONICS, np.array([0, 1, 2, 3])]
SAMPLE_NUMBER = 64            # >= 4H+1 = 13
N_INT = 4                     # DoF 0 normal, DoFs 1-2 friction, DoF 3 f^nl,A only
OMEGA = 150.0
EPSILON = 5.0e3
G_ZERO = 2.0e-4

L_N = np.eye(N_INT)[[0]]           # (1, 4)
L_F = np.eye(N_INT)[[1, 2]]        # (2, 4)
EMPTY = np.zeros((0, N_INT))


class _AFTLaw(TimeDomainLaw):
    """f^nl,A = gain (k q^3 + 0.1 k qdot^3) on all compliant pairs: G^A and Gdot^A both live."""

    def __init__(self, gain=1.0, k=1.0e3):
        self.gain, self.k = gain, k

    def force(self, q, qdot, tau):
        return self.gain * (self.k * q ** 3 + 0.1 * self.k * qdot ** 3)

    def jacobian_q(self, q, qdot, tau):
        return self.gain * 3.0 * self.k * q[:, :, 0][:, :, None] ** 2 * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return self.gain * 0.3 * self.k * qdot[:, :, 0][:, :, None] ** 2 * np.eye(q.shape[1])


class _Friction(FrictionLaw):
    """f^F = mu f^N tanh(alpha qdot^F) + k_t q^F, so G^F, Gdot^F and P = df^F/df^N are all
    non-trivial. The slip bound rides on the first normal DoF."""

    def __init__(self, mu=0.4, k_t=50.0, alpha=2.0e3):
        self.mu, self.k_t, self.alpha = mu, k_t, alpha

    def force(self, q, qdot, f_normal, tau):
        return self.mu * f_normal[:, :1, :] * np.tanh(self.alpha * qdot) + self.k_t * q

    def jacobian_q(self, q, qdot, f_normal, tau):
        return self.k_t * np.eye(q.shape[1]) * np.ones((len(tau), 1, 1))

    def jacobian_qdot(self, q, qdot, f_normal, tau):
        t = np.tanh(self.alpha * qdot[:, :, 0])
        slope = self.mu * f_normal[:, :1, 0] * self.alpha * (1.0 - t ** 2)
        return slope[:, :, None] * np.eye(q.shape[1])

    def jacobian_normal(self, q, qdot, f_normal, tau):
        J = np.zeros((len(tau), q.shape[1], f_normal.shape[1]))
        J[:, :, :1] = self.mu * np.tanh(self.alpha * qdot)
        return J                                               # (N_t, n_F, n_N)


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


def _coefficients(harmonics=HARMONICS, seed=11, scale=1.0e-3):
    rng = np.random.default_rng(seed)
    shape = (len(harmonics), N_INT, 1)
    return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _joint_point(problem, coefficients, omega=OMEGA):
    """The view the joint gets of the point (coefficients, omega)."""
    x = problem.pack(problem.state(omega, Q_rel=coefficients.copy()))
    return problem._joint_points(problem._point(x))[0]


def _evaluate(problem, coefficients, omega=OMEGA):
    """Joint force in RI form and the joint point (for its contact mask)."""
    point = _joint_point(problem, coefficients, omega)
    return Fourier.coefficients_to_RI(problem.joints[0].force(point)), point


def _contact(problem, point):
    return problem.joints[0].memo(point)["contact"]


def _combined_problem(harmonics=HARMONICS):
    return _build(DLFTJoint(L_N, L_F, friction_law=_Friction(), law=_AFTLaw(),
                            epsilon=EPSILON, gap=G_ZERO), harmonics=harmonics)


def test_contact_state_is_mixed_and_both_blocks_are_live():
    """The evaluation point must actually exercise the DLFT branch."""
    problem = _combined_problem()
    _, point = _evaluate(problem, _coefficients())
    contact = _contact(problem, point)
    assert contact.any() and not contact.all()
    assert np.abs(problem.joints[0].memo(point)["f_normal"]).max() > 0.0


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=["odd_even", "with_dc"])
def test_jacobian_matches_finite_differences(harmonics):
    problem = _combined_problem(harmonics)
    joint = problem.joints[0]
    coefficients = _coefficients(harmonics)
    point = _joint_point(problem, coefficients)
    J = joint.dforce_dQ_RI(point)
    contact = _contact(problem, point).copy()

    step = 1e-7 * np.abs(coefficients).max()
    rng = np.random.default_rng(3)
    for _ in range(3):
        direction = rng.standard_normal((2 * len(harmonics) * N_INT, 1))
        direction /= np.linalg.norm(direction)
        perturbation = Fourier.RI_to_coefficients(step * direction, N_INT)

        F_plus, point_plus = _evaluate(problem, coefficients + perturbation)
        assert np.array_equal(_contact(problem, point_plus), contact)
        F_minus, point_minus = _evaluate(problem, coefficients - perturbation)
        # the scheme is semismooth: a switching sample inside the probe would make the
        # comparison meaningless, so require the contact state to hold
        assert np.array_equal(_contact(problem, point_minus), contact)

        finite_difference = (F_plus - F_minus) / (2.0 * step)
        analytic = J @ direction
        assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=["odd_even", "with_dc"])
def test_domega_matches_finite_differences(harmonics):
    problem = _combined_problem(harmonics)
    coefficients = _coefficients(harmonics)
    point = _joint_point(problem, coefficients)
    analytic = problem.joints[0].dforce_domega_RI(point)
    contact = _contact(problem, point).copy()

    step = 1e-6 * OMEGA
    F_plus, point_plus = _evaluate(problem, coefficients, OMEGA + step)
    assert np.array_equal(_contact(problem, point_plus), contact)
    F_minus, point_minus = _evaluate(problem, coefficients, OMEGA - step)
    assert np.array_equal(_contact(problem, point_minus), contact)

    finite_difference = (F_plus - F_minus) / (2.0 * step)
    assert np.allclose(finite_difference, analytic, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())


def _assert_same_joint_outputs(problem, reference, coefficients, atol_floor=0.0):
    point, reference_point = _joint_point(problem, coefficients), _joint_point(reference, coefficients)
    for call in ("force", "dforce_dQ_RI", "dforce_domega_RI"):
        got = getattr(problem.joints[0], call)(point)
        want = getattr(reference.joints[0], call)(reference_point)
        assert np.allclose(got, want, rtol=1e-12, atol=1e-14 * max(np.abs(want).max(), atol_floor)), call


def test_zero_law_reproduces_plain_contact():
    """L_N = I, no friction DoFs, f^nl,A == 0  =>  contact without a law."""
    with_law = _build(DLFTJoint(np.eye(N_INT), EMPTY, law=_AFTLaw(gain=0.0), epsilon=EPSILON, gap=G_ZERO))
    reference = _build(DLFTJoint(np.eye(N_INT), epsilon=EPSILON, gap=G_ZERO))
    _assert_same_joint_outputs(with_law, reference, _coefficients())


def test_no_localised_dofs_reproduces_aft():
    """No normal and no friction DoFs  =>  AFTJoint with the same law."""
    dlft = _build(DLFTJoint(EMPTY, EMPTY, law=_AFTLaw(), epsilon=EPSILON, gap=G_ZERO))
    reference = _build(AFTJoint(_AFTLaw()))
    _assert_same_joint_outputs(dlft, reference, _coefficients(), atol_floor=1.0)


def test_overlapping_localisations_are_rejected():
    with pytest.raises(ValueError, match="must be zero"):
        DLFTJoint(np.eye(N_INT)[[0]], np.eye(N_INT)[[0, 1]], friction_law=_Friction())


def test_non_orthonormal_localisation_is_rejected():
    with pytest.raises(ValueError, match="orthonormal rows"):
        DLFTJoint(2.0 * np.eye(N_INT)[[0]], np.eye(N_INT)[[1]], friction_law=_Friction())


def test_friction_dofs_need_a_friction_law():
    with pytest.raises(ValueError, match="friction_law"):
        DLFTJoint(L_N, L_F)


def test_wrong_law_types_are_rejected():
    with pytest.raises(TypeError):
        DLFTJoint(L_N, L_F, friction_law=_AFTLaw())
    with pytest.raises(TypeError):
        DLFTJoint(L_N, law=_Friction())
    with pytest.raises(TypeError):
        AFTJoint(_Friction())


def test_dlft_must_be_the_only_joint():
    with pytest.raises(ValueError, match="only joint"):
        Interface(np.hstack([np.eye(N_INT), -np.eye(N_INT)]),
                  joints=[DLFTJoint(np.eye(N_INT)), AFTJoint(_AFTLaw())])


def test_localisation_columns_must_match_compliant_pairs():
    with pytest.raises(ValueError, match="compliant pairs"):
        _build(DLFTJoint(np.eye(N_INT - 1)))
