"""FBSProblem and the groups it couples.

Vector layout: pack/unpack of [Re Q^rel; Im Q^rel; Re Lambda^rig; Im Lambda^rig; a; omega],
the zero state and the storage of all blocks in a Branch.

Substructures: two random modal substructures, each with its own provider, against one
provider built from the block-stacked modal data.

FBSProblem: compliant pairs against a hand-assembled residual; analytic Jacobian and
dR/domega against central differences with rigid pairs (AFT and DLFT); linear coupling
against the closed-form LM-FBS solution; invalid topologies.

Joint lists: AFT and complex stiffness joints on disjoint and overlapping pair sets.

Amplitude-dependent substructures: a substructure with a grounded cubic spring (exact
first-harmonic admittance), rigidly coupled to a linear one, against a monolithic
first-harmonic solution; analytic Jacobian including the amplitude column and rows
against central differences.

ExperimentalAmplitudeFRF: a (omega, a) table sampled from that analytic admittance as
synthetic measured data; interpolation accuracy, domain rules and the solution in the
FBSProblem against the analytic provider.
"""
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.optimize import brentq

from pyfbs.nonlinearFBS import (
    AFTJoint, AmplitudeFRFProvider, Branch, ComplexStiffnessJoint, ComplexStiffnessLaw, DLFTJoint,
    ExperimentalAmplitudeFRF, FBSProblem, FRFProvider, HarmonicForce, Interface, NumericalFRF,
    Substructures, TimeDomainLaw,
)
from pyfbs.nonlinearFBS.solver.fourier import (
    Fourier, FourierReal, block_diag_stack_to_RI, time_series, velocity_time_series,
)

SAMPLE_NUMBER = 64
HARMONIC_SETS = [np.array([1]), np.array([1, 3])]
OMEGA = 180.0
ZETA = 0.02


class _CubicSpringDamper(TimeDomainLaw):
    """Diagonal law f = k q + alpha q^3 + c qdot."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = k, alpha, c

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3.0 * self.alpha * q[:, :, 0][:, :, None] ** 2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return self.c * np.ones_like(q) * np.eye(q.shape[1])


class _CubicStiffness(ComplexStiffnessLaw):
    """First-harmonic joint k*(a) = k + 3/4 alpha a^2 + i omega c."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = k, alpha, c

    def stiffness(self, omega, amplitude):
        return self.k + 0.75 * self.alpha * amplitude ** 2 + 1j * omega * self.c

    def derivative_amplitude(self, omega, amplitude):
        return 1.5 * self.alpha * amplitude + 0j

    def derivative_omega(self, omega, amplitude):
        return 1j * self.c * np.ones_like(amplitude)


class _TwoSubstructures:
    """Substructure A (4 DoFs) and B (3 DoFs) from random modal data, coupled at two DoF
    pairs (A1-B0, A3-B2); the excitation acts on A0 and B1."""

    def __init__(self, seed=0, alpha=1.0e9):
        rng = np.random.default_rng(seed)
        self.omega_A = np.sort(rng.uniform(40.0, 400.0, 5))
        self.phi_A = rng.standard_normal((4, 5))
        self.omega_B = np.sort(rng.uniform(60.0, 500.0, 4))
        self.phi_B = rng.standard_normal((3, 4))
        self.B = np.zeros((2, 7))
        self.B[0, 1], self.B[0, 4] = 1.0, -1.0
        self.B[1, 3], self.B[1, 6] = 1.0, -1.0
        self.F0 = np.zeros(7)
        self.F0[0], self.F0[5] = 1.0, -0.5
        self.k, self.alpha, self.c = 1.0e3, alpha, 0.5

    def law(self):
        return _CubicSpringDamper(self.k, self.alpha, self.c)

    def stiffness_law(self):
        return _CubicStiffness(self.k, self.alpha, self.c)

    def providers(self):
        return [NumericalFRF.from_modal(self.omega_A, self.phi_A, ZETA),
                NumericalFRF.from_modal(self.omega_B, self.phi_B, ZETA)]

    def stacked_provider(self):
        return NumericalFRF.from_modal(np.concatenate((self.omega_A, self.omega_B)),
                                       block_diag(self.phi_A, self.phi_B), ZETA)

    def substructures(self, stacked=False):
        providers = self.stacked_provider() if stacked else self.providers()
        return Substructures(providers, excitation=HarmonicForce([0, 5], self.F0[[0, 5]]))

    def problem(self, joints, rigid_pairs=(), harmonics=np.array([1]), stacked=False):
        problem = FBSProblem(self.substructures(stacked),
                             Interface(self.B, rigid_pairs=rigid_pairs, joints=joints))
        problem.setup(harmonics, SAMPLE_NUMBER)
        return problem


def _random_x(problem, seed=3, omega=OMEGA, a=None):
    """Random state as a real vector; displacements of physical size 1e-3, amplitudes in
    [0.5e-3, 2e-3] unless given."""
    rng = np.random.default_rng(seed)

    def coefficients(n, scale):
        shape = (problem.Nh, n, 1)
        return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    Q = coefficients(problem.n_J, 0.5 * SAMPLE_NUMBER * 1e-3)
    Lambda_rig = coefficients(problem.n_rig, 0.5 * SAMPLE_NUMBER)
    a = rng.uniform(0.5e-3, 2.0e-3, problem.n_a) if a is None else a
    return problem.pack(problem.state(omega, Q_rel=Q, Lambda_rig=Lambda_rig, a=a))


def _central_difference_jacobian(problem, x):
    """dR/dX and dR/domega by central differences on the real vector."""
    n = problem.n_unknowns
    columns = []
    for j in range(n + 1):
        step = 1e-6 * max(abs(x[j, 0]), 1e-3 if j < n else 1.0)
        direction = np.zeros_like(x)
        direction[j] = step
        columns.append((problem.residual(x + direction) - problem.residual(x - direction)) / (2 * step))
    return np.hstack(columns[:n]), columns[n]


def _assert_jacobians_match_central_differences(problem, x):
    numeric_X, numeric_omega = _central_difference_jacobian(problem, x)
    analytic_X, analytic_omega = problem.jacobian(x), problem.dR_domega(x)
    assert analytic_X.shape == (problem.n_unknowns, problem.n_unknowns)
    np.testing.assert_allclose(analytic_X, numeric_X, rtol=0, atol=1e-6 * np.abs(analytic_X).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


def _assert_same_problem_outputs(reference, problem, x, rtol=1e-12):
    for evaluate in ("residual", "jacobian", "dR_domega"):
        expected = getattr(reference, evaluate)(x)
        actual = getattr(problem, evaluate)(x)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.abs(expected).max(),
                                   err_msg=evaluate)


@pytest.fixture(params=HARMONIC_SETS, ids=lambda h: f"H{list(h)}")
def harmonics(request):
    return request.param


# ---------------------------------------------------------------------------
# vector layout
# ---------------------------------------------------------------------------

def test_vector_round_trip(harmonics):
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law())], rigid_pairs=[1], harmonics=harmonics)
    x = _random_x(problem)
    Nh = len(harmonics)
    assert x.shape == (2 * Nh * 1 + 2 * Nh * 1 + 1, 1)
    assert problem.n_unknowns == len(x) - 1

    state = problem.unpack(x)
    assert state.omega == OMEGA == x[-1, 0]
    assert state.Q_rel.shape == state.Lambda_rig.shape == (Nh, 1, 1)
    np.testing.assert_array_equal(problem.pack(state), x)


def test_vector_layout_is_harmonic_major():
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law())], harmonics=np.array([1, 3]))
    Q = np.arange(4).reshape(2, 2, 1) + 10j * np.arange(4).reshape(2, 2, 1)
    x = problem.pack(problem.state(OMEGA, Q_rel=Q))
    np.testing.assert_array_equal(x[:, 0], [0, 1, 2, 3, 0, 10, 20, 30, OMEGA])


def test_amplitudes_sit_before_omega():
    system = _DuffingCoupled()
    problem = system.problem([AFTJoint(system.law(), pairs=[0])], rigid_pairs=[1])
    x = _random_x(problem, a=[1.5e-3])
    assert x.shape == (2 + 2 + 1 + 1, 1)
    assert x[-2, 0] == 1.5e-3
    np.testing.assert_array_equal(problem.unpack(x).a, [1.5e-3])


def test_zero_state(harmonics):
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law())], rigid_pairs=[1], harmonics=harmonics)
    x = problem.pack(problem.zero_state(5.0))
    assert x.shape == (2 * len(harmonics) * 2 + 1, 1)
    assert not np.any(x[:-1])
    assert x[-1, 0] == 5.0


def test_branch_stores_all_blocks():
    system = _DuffingCoupled()
    problem = system.problem([AFTJoint(system.law(), pairs=[0])], rigid_pairs=[1])
    first, second = _random_x(problem, seed=1, omega=50.0), _random_x(problem, seed=2, omega=51.0)

    branch = Branch(problem)
    branch.append(first, iterations=3, step_length=0.1)
    branch.append(second, iterations=2, step_length=0.2)

    assert len(branch) == 2
    np.testing.assert_array_equal(branch.omega, [50.0, 51.0])
    assert branch.a.shape == (2, 1)
    np.testing.assert_array_equal(branch.a[:, 0], [first[-2, 0], second[-2, 0]])
    np.testing.assert_array_equal(branch.states[1].Lambda_rig, problem.unpack(second).Lambda_rig)
    assert branch.iterations == [3, 2] and branch.step_length == [0.1, 0.2]
    first[0, 0] += 1.0                                       # the branch keeps its own copy
    assert branch.x[0][0, 0] != first[0, 0]


# ---------------------------------------------------------------------------
# Substructures
# ---------------------------------------------------------------------------

def test_substructures_match_stacked_modal(harmonics):
    geometry = _TwoSubstructures()
    reference, composite = geometry.substructures(stacked=True), geometry.substructures()
    out_dofs, in_dofs = np.array([6, 0, 3, 4]), np.array([5, 1, 2])   # unsorted, both substructures

    for evaluate in ("frf", "dfrf_domega"):
        expected = getattr(reference, evaluate)(OMEGA, harmonics, out_dofs, in_dofs)
        actual = getattr(composite, evaluate)(OMEGA, harmonics, out_dofs, in_dofs)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())

    # A output, B input: uncoupled substructures
    assert not np.any(composite.frf(OMEGA, harmonics, [0], [5]))


def test_substructures_sizes():
    composite = _TwoSubstructures().substructures()
    assert composite.n_dofs_out == composite.n_dofs_in == 7
    assert composite.n_amplitudes == 0


def test_substructures_in_fbs_problem(harmonics):
    geometry = _TwoSubstructures()
    reference = geometry.problem([AFTJoint(geometry.law())], harmonics=harmonics, stacked=True)
    composite = geometry.problem([AFTJoint(geometry.law())], harmonics=harmonics)
    x = _random_x(reference, seed=7)
    _assert_same_problem_outputs(reference, composite, x, rtol=1e-10)


def test_substructures_reject_non_receptance():
    geometry = _TwoSubstructures()
    mobility = NumericalFRF.from_modal(geometry.omega_B, geometry.phi_B, ZETA)
    mobility.frf_type = "mobility"
    with pytest.raises(ValueError):
        Substructures([NumericalFRF.from_modal(geometry.omega_A, geometry.phi_A, ZETA), mobility])


# ---------------------------------------------------------------------------
# FBSProblem
# ---------------------------------------------------------------------------

def test_compliant_residual_matches_hand_assembly(harmonics):
    """R = Q + B Y B^T Lambda(Q) - B Y F^ext with Lambda = DFT[f(q, qdot)], assembled from
    the provider and the law directly."""
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law())], harmonics=harmonics)
    x = _random_x(problem)
    Q = problem.unpack(x).Q_rel

    Fourier_tau = Fourier.adimensional_time_samples
    f = geometry.law().force(time_series(Q), velocity_time_series(Q, OMEGA), Fourier_tau)
    Lambda = FourierReal.new_from_time_series(f).coefficients
    dofs = np.arange(7)
    Y = geometry.substructures().frf(OMEGA, harmonics, dofs, dofs)
    F_ext = problem.first_harmonic(geometry.F0.reshape(-1, 1))
    R = Q + geometry.B @ Y @ geometry.B.T @ Lambda - geometry.B @ Y @ F_ext

    np.testing.assert_allclose(problem.residual(x), Fourier.coefficients_to_RI(R),
                               rtol=1e-12, atol=1e-12 * np.abs(R).max())


def test_analytic_jacobian_matches_central_differences(harmonics):
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law(), pairs=[0])], rigid_pairs=[1], harmonics=harmonics)
    _assert_jacobians_match_central_differences(problem, _random_x(problem))


@pytest.mark.parametrize("rigid_pairs", [[1], [0, 1]], ids=["mixed", "all-rigid"])
def test_linear_coupling_matches_lm_fbs(harmonics, rigid_pairs):
    geometry = _TwoSubstructures(alpha=0.0)          # linear spring-damper on the compliant pairs
    joints = [AFTJoint(geometry.law())] if len(rigid_pairs) < 2 else []
    problem = geometry.problem(joints, rigid_pairs=rigid_pairs, harmonics=harmonics)
    n_J = problem.n_J

    state = problem.linear_state(OMEGA, stiffness=np.full(n_J, geometry.k), damping=np.full(n_J, geometry.c))
    F_adm = problem.free_relative_response(OMEGA)
    assert np.abs(problem.residual(problem.pack(state))).max() < 1e-9 * max(np.abs(F_adm).max(), 1.0)

    # closed form: Lambda = (B Y B^T + D)^-1 B Y F_ext, D = 1/(k + i n omega c) on compliant pairs, 0 on rigid
    dofs = np.arange(7)
    Y = geometry.substructures().frf(OMEGA, harmonics, dofs, dofs)
    F_ext = problem.first_harmonic(geometry.F0.reshape(-1, 1))
    D = np.zeros((len(harmonics), 2, 2), dtype=complex)
    for pair in problem.J:
        D[:, pair, pair] = 1.0 / (geometry.k + 1j * harmonics * OMEGA * geometry.c)
    Lambda_reference = np.linalg.solve(geometry.B @ Y @ geometry.B.T + D, geometry.B @ Y @ F_ext)
    Q_reference = Y @ (F_ext - geometry.B.T @ Lambda_reference)

    np.testing.assert_allclose(problem.interface_force(state), Lambda_reference, rtol=1e-9,
                               atol=1e-12 * np.abs(Lambda_reference).max())
    np.testing.assert_allclose(problem.full_response(state), Q_reference, rtol=1e-9,
                               atol=1e-12 * np.abs(Q_reference).max())


def test_rigid_coupling_converges_in_one_newton_step(harmonics):
    geometry = _TwoSubstructures()
    problem = geometry.problem([], rigid_pairs=[0, 1], harmonics=harmonics)
    x = problem.pack(problem.zero_state(OMEGA))
    x[:-1] -= np.linalg.solve(problem.jacobian(x), problem.residual(x))
    scale = np.abs(problem.free_relative_response(OMEGA)).max()
    assert np.abs(problem.residual(x)).max() < 1e-10 * scale


def test_coordinate_scale(harmonics):
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law(), pairs=[0])], rigid_pairs=[1], harmonics=harmonics)
    start = problem.pack(problem.zero_state(OMEGA))
    x = _random_x(problem)
    scale = problem.coordinate_scale(x, start, relative_state_step=0.02, frequency_scale=5.0)
    Nh = len(harmonics)
    assert scale.shape == (problem.n_unknowns + 1,)
    assert np.allclose(scale[:2 * Nh], 0.02 * np.linalg.norm(x[:2 * Nh]))
    assert np.allclose(scale[2 * Nh:4 * Nh], 0.02 * np.linalg.norm(x[2 * Nh:4 * Nh]))
    assert scale[-1] == 5.0


def test_invalid_topologies_are_rejected():
    geometry = _TwoSubstructures()
    law = geometry.law()
    for rigid_pairs in ([2], [-1], [0, 0]):
        with pytest.raises(ValueError):
            Interface(geometry.B, rigid_pairs=rigid_pairs, joints=[AFTJoint(law)])
    with pytest.raises(ValueError):                      # compliant pair without any joint
        Interface(geometry.B, rigid_pairs=[1])
    with pytest.raises(ValueError):                      # joints but every pair rigid
        Interface(geometry.B, rigid_pairs=[0, 1], joints=[AFTJoint(law)])
    for pairs in ([1], [0, 0], [5], "some"):
        with pytest.raises(ValueError):                  # rigid, repeated, out of range, unknown keyword
            Interface(geometry.B, rigid_pairs=[1], joints=[AFTJoint(law, pairs=pairs)])
    with pytest.raises(ValueError):                      # B_f with another pair count
        Interface(geometry.B, B_f=geometry.B[:1], joints=[AFTJoint(law)])
    with pytest.raises(ValueError):                      # B columns != substructure outputs
        FBSProblem(geometry.substructures(), Interface(geometry.B[:, :6], joints=[AFTJoint(law)]))


def test_setup_is_needed_before_states():
    geometry = _TwoSubstructures()
    problem = FBSProblem(geometry.substructures(), Interface(geometry.B, joints=[AFTJoint(geometry.law())]))
    with pytest.raises(RuntimeError, match="discretisation"):
        problem.zero_state(OMEGA)


@pytest.mark.parametrize("with_law", [False, True], ids=["contact", "contact+AFT"])
def test_dlft_with_rigid_pairs_matches_central_differences(harmonics, with_law):
    geometry = _TwoSubstructures()
    joint = DLFTJoint(np.eye(1), law=geometry.law() if with_law else None, epsilon=1.0e3)
    problem = geometry.problem([joint], rigid_pairs=[1], harmonics=harmonics)
    x = _random_x(problem)
    _assert_jacobians_match_central_differences(problem, x)

    # the rigid columns carry the DLFT term dLambda^J/dLambda^rig
    Nh = len(harmonics)
    rigid = slice(2 * Nh * problem.n_J, problem.n_unknowns)
    plain_rigid_block = block_diag_stack_to_RI(problem._Y_int_block(problem._point(x), problem.rig, problem.rig))
    assert not np.allclose(problem.jacobian(x)[rigid, rigid], plain_rigid_block)


# ---------------------------------------------------------------------------
# joint lists
# ---------------------------------------------------------------------------

def test_joint_list_mixed_pairs_matches_central_differences():
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law(), pairs=[0]),
                                ComplexStiffnessJoint(geometry.stiffness_law(), pairs=[1])])
    _assert_jacobians_match_central_differences(problem, _random_x(problem))


def test_joint_list_overlapping_pairs_add():
    """Both joints on both pairs: forces and tangents add, so
    Lambda_both = Lambda_AFT + Lambda_CS and J_both = J_AFT + J_CS - I."""
    geometry = _TwoSubstructures()
    aft_only = geometry.problem([AFTJoint(geometry.law())])
    stiffness_only = geometry.problem([ComplexStiffnessJoint(geometry.stiffness_law())])
    both = geometry.problem([AFTJoint(geometry.law()), ComplexStiffnessJoint(geometry.stiffness_law())])
    x = _random_x(both)
    state = both.unpack(x)

    np.testing.assert_allclose(both.interface_force(state),
                               aft_only.interface_force(state) + stiffness_only.interface_force(state),
                               rtol=1e-12)
    np.testing.assert_allclose(both.jacobian(x),
                               aft_only.jacobian(x) + stiffness_only.jacobian(x) - np.eye(both.n_unknowns),
                               rtol=1e-10, atol=1e-12 * np.abs(both.jacobian(x)).max())


def test_joint_order_does_not_matter():
    geometry = _TwoSubstructures()
    forward = geometry.problem([AFTJoint(geometry.law(), pairs=[0, 1]),
                                ComplexStiffnessJoint(geometry.stiffness_law(), pairs=[1])])
    backward = geometry.problem([ComplexStiffnessJoint(geometry.stiffness_law(), pairs=[1]),
                                 AFTJoint(geometry.law(), pairs=[0, 1])])
    _assert_same_problem_outputs(forward, backward, _random_x(forward))


def test_pair_without_joint_carries_no_force():
    geometry = _TwoSubstructures()
    problem = geometry.problem([AFTJoint(geometry.law(), pairs=[0])])
    Lambda = problem.interface_force(problem.unpack(_random_x(problem)))
    assert np.any(Lambda[:, 0]) and not np.any(Lambda[:, 1])


def test_joint_list_invalid_configurations_are_rejected():
    geometry = _TwoSubstructures()
    with pytest.raises(TypeError):                       # AFT needs a time-domain law
        AFTJoint(geometry.stiffness_law())
    with pytest.raises(ValueError):                      # complex stiffness needs harmonics = [1]
        geometry.problem([ComplexStiffnessJoint(geometry.stiffness_law())], harmonics=np.array([1, 3]))


# ---------------------------------------------------------------------------
# amplitude-dependent substructures
# ---------------------------------------------------------------------------

def _chain(n, m, k):
    """n masses m in a row joined by springs k; the first mass is grounded."""
    M = m * np.eye(n)
    K = k * (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    K[-1, -1] = k
    return M, K


class _CubicGroundFRF(AmplitudeFRFProvider):
    """(M, C, K) with a cubic spring f = alpha q_c^3 from the control DoF c to ground,
    Y = (K + 3/4 alpha a^2 e_c e_c^T - w^2 M + i w C)^-1."""

    def __init__(self, M, C, K, alpha, control_dof):
        self.M, self.C, self.K, self.alpha, self._control_dof = M, C, K, alpha, control_dof

    @property
    def n_dofs_out(self):
        return self.M.shape[0]

    @property
    def n_dofs_in(self):
        return self.M.shape[0]

    @property
    def control_dof(self):
        return self._control_dof

    def _Y(self, omega, amplitude):
        Z = self.K - omega ** 2 * self.M + 1j * omega * self.C
        Z[self._control_dof, self._control_dof] += 0.75 * self.alpha * amplitude ** 2
        return np.linalg.inv(Z)

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        self.check_first_harmonic(harmonics)
        return self._Y(omega, amplitude)[np.ix_(out_dofs, in_dofs)][None]

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        self.check_first_harmonic(harmonics)
        Y = self._Y(omega, amplitude)
        return (-Y @ (-2.0 * omega * self.M + 1j * self.C) @ Y)[np.ix_(out_dofs, in_dofs)][None]

    def dfrf_damplitude(self, omega, harmonics, out_dofs, in_dofs, amplitude):
        self.check_first_harmonic(harmonics)
        Y = self._Y(omega, amplitude)
        c = self._control_dof
        return (-1.5 * self.alpha * amplitude * Y[:, [c]] @ Y[[c], :])[np.ix_(out_dofs, in_dofs)][None]


class _MatrixFRF(FRFProvider):
    """Linear admittance (K - w^2 M + i w C)^-1 per harmonic."""

    def __init__(self, M, C, K):
        self.M, self.C, self.K = M, C, K

    @property
    def n_dofs_out(self):
        return self.M.shape[0]

    @property
    def n_dofs_in(self):
        return self.M.shape[0]

    def _Y(self, omega):
        return np.linalg.inv(self.K - omega ** 2 * self.M + 1j * omega * self.C)

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        return np.array([self._Y(n * omega)[np.ix_(out_dofs, in_dofs)] for n in harmonics])

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        blocks = []
        for n in harmonics:
            Y = self._Y(n * omega)
            dZ = -2.0 * n * omega * self.M + 1j * self.C                 # d/domega of Z(n omega), times n
            blocks.append((-n * Y @ dZ @ Y)[np.ix_(out_dofs, in_dofs)])
        return np.array(blocks)


class _DuffingCoupled:
    """A: 3 masses, cubic spring from A0 to ground (control DoF A0, excitation on A0).
    B: linear chain of 3 masses. Pairs A1-B0 and A2-B2; a diagonal cubic spring-damper
    law is available for compliant pairs."""

    def __init__(self, alpha=5.0e9, beta=2.0e-5):
        self.M_A, self.K_A = _chain(3, 1.0, 1.0e4)
        self.C_A = beta * self.K_A                    # stiffness-proportional damping
        self.M_B, self.K_B = _chain(3, 0.5, 2.0e4)
        self.C_B = beta * self.K_B
        self.alpha = alpha
        self.B = np.zeros((2, 6))
        self.B[0, 1], self.B[0, 3] = 1.0, -1.0
        self.B[1, 2], self.B[1, 5] = 1.0, -1.0
        self.F = np.zeros(6)
        self.F[0] = 1.0

    def law(self):
        return _CubicSpringDamper(1.0e3, 1.0e9, 0.5)

    def analytic_A(self, alpha=None):
        return _CubicGroundFRF(self.M_A, self.C_A, self.K_A, self.alpha if alpha is None else alpha,
                               control_dof=0)

    def linear_B(self):
        return _MatrixFRF(self.M_B, self.C_B, self.K_B)

    def substructures(self, provider_A=None):
        provider_A = self.analytic_A() if provider_A is None else provider_A
        return Substructures([provider_A, self.linear_B()], excitation=HarmonicForce([0], 1.0))

    def problem(self, joints, rigid_pairs=(0, 1), harmonics=np.array([1]), provider_A=None):
        problem = FBSProblem(self.substructures(provider_A),
                             Interface(self.B, rigid_pairs=rigid_pairs, joints=joints))
        problem.setup(harmonics, SAMPLE_NUMBER)
        return problem

    def monolithic_response(self, omega, amplitude):
        """First-harmonic response of the rigidly assembled system (A1 = B0, A2 = B2) at a
        given amplitude of the cubic spring, physical phasors of all 6 DoFs."""
        L = np.zeros((6, 4))
        for dof, assembled in enumerate([0, 1, 2, 1, 3, 2]):
            L[dof, assembled] = 1.0
        Z_A = self.K_A - omega ** 2 * self.M_A + 1j * omega * self.C_A
        Z_A[0, 0] += 0.75 * self.alpha * amplitude ** 2
        Z_B = self.K_B - omega ** 2 * self.M_B + 1j * omega * self.C_B
        Z = block_diag(Z_A, Z_B)
        return L @ np.linalg.solve(L.T @ Z @ L, L.T @ self.F)


def _newton(problem, x, iterations=30):
    """Plain Newton at fixed frequency on the real vector."""
    x = x.copy()
    for _ in range(iterations):
        residual = problem.residual(x)
        if np.abs(residual).max() < 1e-15 * SAMPLE_NUMBER:
            break
        x[:-1] -= np.linalg.solve(problem.jacobian(x), residual)
    return x


@pytest.mark.parametrize("variant", ["aft-rigid", "joint-list"])
def test_amplitude_jacobian_matches_central_differences(variant):
    system = _DuffingCoupled()
    if variant == "aft-rigid":
        problem = system.problem([AFTJoint(system.law(), pairs=[0])], rigid_pairs=[1])
    else:
        problem = system.problem([AFTJoint(system.law(), pairs=[0]),
                                  ComplexStiffnessJoint(_TwoSubstructures().stiffness_law(), pairs=[1])],
                                 rigid_pairs=())
    assert problem.n_a == 1
    _assert_jacobians_match_central_differences(problem, _random_x(problem))


def test_amplitude_layer_matches_monolithic_first_harmonic():
    system = _DuffingCoupled(alpha=1.0e12)
    problem = system.problem([])
    omega = 56.0                          # 0.8 x first resonance (69.8 rad/s): hardening lowers the amplitude

    linear_amplitude = abs(system.monolithic_response(omega, 0.0)[0])
    amplitude = brentq(lambda a: a - abs(system.monolithic_response(omega, a)[0]), 0.0, linear_amplitude,
                       xtol=1e-20, rtol=1e-15)
    reference = system.monolithic_response(omega, amplitude)
    assert amplitude < 0.95 * linear_amplitude          # the nonlinearity is not negligible

    solution = problem.unpack(_newton(problem, problem.pack(problem.linear_state(omega))))
    np.testing.assert_allclose(solution.a[0], amplitude, rtol=1e-9)
    np.testing.assert_allclose(2.0 / SAMPLE_NUMBER * problem.full_response(solution)[0, :, 0], reference,
                               rtol=1e-9, atol=1e-12 * np.abs(reference).max())


def test_linear_substructure_gives_trivial_amplitude_rows():
    system = _DuffingCoupled(alpha=0.0)
    problem = system.problem([])
    x = problem.pack(problem.linear_state(50.0))
    assert np.abs(problem.residual(x)).max() < 1e-10 * np.abs(problem.free_relative_response(50.0)).max()

    jacobian = problem.jacobian(_random_x(problem, omega=50.0))
    np.testing.assert_allclose(jacobian[-1:, -1:], 0.5 * SAMPLE_NUMBER * np.eye(1), rtol=1e-12)


def test_substructures_with_amplitudes():
    system = _DuffingCoupled()
    composite = system.substructures()
    A, B = system.analytic_A(), system.linear_B()
    assert composite.n_amplitudes == 1 and list(composite.control_dofs) == [0]
    assert list(composite.reference_amplitudes) == [0.0]

    out_dofs, in_dofs, omega, a = np.array([4, 0, 2]), np.array([1, 5, 0]), 55.0, np.array([1.5e-3])
    Y = composite.frf(omega, [1], out_dofs, in_dofs, amplitudes=a)
    np.testing.assert_allclose(Y[0, 1:, :][:, [0, 2]], A.frf(omega, [1], [0, 2], [1, 0], a[0])[0])
    np.testing.assert_allclose(Y[0, 0, 1], B.frf(omega, [1], [1], [2])[0, 0, 0])
    assert Y[0, 0, 0] == 0 and Y[0, 1, 1] == 0                # between A and B

    dY = composite.dfrf_domega(omega, [1], out_dofs, in_dofs, amplitudes=a)
    np.testing.assert_allclose(dY[0, 1:, :][:, [0, 2]], A.dfrf_domega(omega, [1], [0, 2], [1, 0], a[0])[0])
    dY_da = composite.dfrf_damplitude(omega, [1], out_dofs, in_dofs, a)
    assert dY_da.shape == (1, 1, 3, 3)
    np.testing.assert_allclose(dY_da[0, 0, 1:, :][:, [0, 2]],
                               A.dfrf_damplitude(omega, [1], [0, 2], [1, 0], a[0])[0])
    assert dY_da[0, 0, 0, 1] == 0                              # B block is independent of a

    with pytest.raises(ValueError):
        composite.frf(omega, [1], out_dofs, in_dofs)


def test_amplitude_layer_invalid_configurations_are_rejected():
    system = _DuffingCoupled()
    with pytest.raises(ValueError):                   # amplitude-dependent admittances: first harmonic only
        system.problem([], harmonics=np.array([1, 3]))
    with pytest.raises(ValueError):
        system.analytic_A().frf(50.0, [1, 3], [0], [0], 1.0e-3)
    with pytest.raises(ValueError):                   # the DLFT prediction would depend on a
        FBSProblem(system.substructures(), Interface(system.B, rigid_pairs=[1], joints=[DLFTJoint(np.eye(1))]))


# ---------------------------------------------------------------------------
# ExperimentalAmplitudeFRF
# ---------------------------------------------------------------------------

# better-damped substructure A: its own resonances must be resolvable by the table
TABLE_BETA, TABLE_ALPHA = 2.0e-3, 1.0e12
TABLE_OMEGA = np.linspace(40.0, 66.0, 53)
TABLE_AMPLITUDE = np.geomspace(5.0e-6, 1.5e-4, 31)


def _rct_runs(provider, omega_grid, amplitude_grid):
    """Synthetic response-controlled runs with control DoF 0 and a shaker at every DoF:
    the force that holds Q_0 = a (real), F (P, M, n), and the responses Q = Y F, (P, M, n, n)."""
    dofs = np.arange(provider.n_dofs_out)
    Y = np.array([[provider.frf(w, [1], dofs, dofs, a)[0] for a in amplitude_grid] for w in omega_grid])
    F = amplitude_grid[None, :, None] / Y[:, :, 0, :]
    return Y * F[:, :, None, :], F


def _table_setup(omega_grid=TABLE_OMEGA, amplitude_grid=TABLE_AMPLITUDE):
    """System, analytic provider of A and the table provider sampled from it."""
    system = _DuffingCoupled(alpha=TABLE_ALPHA, beta=TABLE_BETA)
    analytic = system.analytic_A()
    table = ExperimentalAmplitudeFRF(omega_grid, amplitude_grid,
                                     *_rct_runs(analytic, omega_grid, amplitude_grid), control_dof=0)
    return system, analytic, table


def test_experimental_amplitude_frf_interpolation_accuracy():
    _, analytic, table = _table_setup()
    dofs = np.arange(3)
    rng = np.random.default_rng(0)
    for _ in range(50):
        omega, amplitude = rng.uniform(41.0, 65.0), rng.uniform(1.0e-5, 1.4e-4)
        for method, tolerance in (("frf", 1e-3), ("dfrf_domega", 1e-2), ("dfrf_damplitude", 1e-2)):
            expected = getattr(analytic, method)(omega, [1], dofs, dofs, amplitude)
            actual = getattr(table, method)(omega, [1], dofs, dofs, amplitude)
            assert np.abs(actual - expected).max() < tolerance * np.abs(expected).max()


def test_experimental_amplitude_frf_domain_rules():
    omega_grid, amplitude_grid = np.linspace(50.0, 60.0, 5), np.linspace(2.0e-5, 1.0e-4, 5)
    _, _, table = _table_setup(omega_grid, amplitude_grid)
    dofs = np.arange(3)
    assert table.reference_amplitude == 2.0e-5

    with pytest.warns(UserWarning):                   # below the smallest level: value of that level held
        held = table.frf(55.0, [1], dofs, dofs, 1.0e-5)
    np.testing.assert_allclose(held, table.frf(55.0, [1], dofs, dofs, 2.0e-5))
    with pytest.warns(UserWarning):
        assert not np.any(table.dfrf_damplitude(55.0, [1], dofs, dofs, 1.0e-5))

    for omega, amplitude in ((55.0, 2.0e-4), (45.0, 5.0e-5), (65.0, 5.0e-5)):
        with pytest.raises(ValueError):               # above the largest level / outside the frequency grid
            table.frf(omega, [1], dofs, dofs, amplitude)
    with pytest.raises(ValueError):
        table.frf(55.0, [1, 3], dofs, dofs, 5.0e-5)

    Q, F = table.Q, table.F
    for arguments in ((omega_grid[::-1], amplitude_grid, Q[::-1], F[::-1]),  # not increasing
                      (omega_grid[:3], amplitude_grid, Q[:3], F[:3]),        # fewer than 4 samples
                      (omega_grid, amplitude_grid - 2.0e-5, Q, F),           # a level at zero
                      (omega_grid, amplitude_grid, Q[:, :, 0, 0], F),        # wrong response shape
                      (omega_grid, amplitude_grid, Q, F[:, :, :2])):         # wrong force shape
        with pytest.raises(ValueError):
            ExperimentalAmplitudeFRF(*arguments, control_dof=0)
    with pytest.raises(ValueError):
        ExperimentalAmplitudeFRF(omega_grid, amplitude_grid, Q, F, control_dof=3)
    Q_zero = Q.copy()
    Q_zero[0, 0, 0, 1] = 0.0                                  # control response vanishes
    with pytest.raises(ValueError):
        ExperimentalAmplitudeFRF(omega_grid, amplitude_grid, Q_zero, F, control_dof=0)


def test_experimental_amplitude_frf_independent_of_phase_reference():
    _, _, table = _table_setup()
    shift = np.exp(1j * np.random.default_rng(1).uniform(0.0, 2.0 * np.pi, table.F.shape))
    shifted = ExperimentalAmplitudeFRF(TABLE_OMEGA, TABLE_AMPLITUDE, table.Q * shift[:, :, None, :],
                                       table.F * shift, control_dof=0)
    dofs = np.arange(3)
    np.testing.assert_allclose(shifted.frf(56.0, [1], dofs, dofs, 1.0e-4),
                               table.frf(56.0, [1], dofs, dofs, 1.0e-4))


def test_experimental_amplitude_frf_jacobian_matches_central_differences():
    system, _, table = _table_setup()
    problem = system.problem([AFTJoint(system.law(), pairs=[0])], rigid_pairs=[1], provider_A=table)
    x = _random_x(problem, omega=56.0, a=[1.0e-4])            # amplitude inside the table
    _assert_jacobians_match_central_differences(problem, x)


def test_experimental_amplitude_frf_solution_matches_analytic_provider():
    system, _, table = _table_setup()
    from_table = system.problem([], provider_A=table)
    from_analytic = system.problem([])
    omega = 56.0

    solution_table = from_table.unpack(_newton(from_table, from_table.pack(from_table.linear_state(omega))))
    solution_analytic = from_analytic.unpack(
        _newton(from_analytic, from_analytic.pack(from_analytic.linear_state(omega))))
    assert solution_analytic.a[0] < 1.4e-4                    # inside the table
    np.testing.assert_allclose(solution_table.a, solution_analytic.a, rtol=1e-3)
    response_table = from_table.full_response(solution_table)
    response_analytic = from_analytic.full_response(solution_analytic)
    np.testing.assert_allclose(response_table, response_analytic, rtol=0,
                               atol=1e-3 * np.abs(response_analytic).max())


def test_experimental_amplitude_frf_reference_amplitude_starts_linear_state():
    omega_grid, amplitude_grid = np.linspace(50.0, 60.0, 5), np.linspace(2.0e-5, 1.0e-4, 5)
    system, _, table = _table_setup(omega_grid, amplitude_grid)
    problem = system.problem([], provider_A=table)
    assert list(problem.substructures.reference_amplitudes) == [2.0e-5]
    default_start = problem.linear_state(55.0)
    explicit_start = problem.linear_state(55.0, amplitudes=[2.0e-5])
    np.testing.assert_allclose(default_start.a, explicit_start.a)
    np.testing.assert_allclose(problem.pack(default_start), problem.pack(explicit_start))
