"""FBSProblem_inc_rigid and its building blocks.

ExtendedOmegaPoint: conversion between the point and the real solver vector
[Re Q^J; Im Q^J; Re Lambda^rig; Im Lambda^rig; a; omega], point arithmetic,
empty blocks and storage in a SolutionSet.

BlockDiagonalFRF: two random modal substructures, each with its own provider,
against one provider built from the block-stacked modal data.

FBSProblem_inc_rigid: without rigid pairs identical to FBSProblem; analytic
Jacobian and dR/domega against central differences; linear coupling against
the closed-form LM-FBS solution.
"""
import numpy as np
import pytest
from scipy.linalg import block_diag

from pyfbs.nonlinearFBS import (
    AFT, BlockDiagonalFRF, CombinedJointLaw, ComplexStiffness, DLFTContact, DLFTContactAFT, ExtendedOmegaPoint,
    FBSProblem, FBSProblem_inc_rigid, FBS_System, FBS_SystemComplexStiffness,
    Fourier, FourierOmegaPoint, HarmonicBalanceMethod, NumericalFRF, SolutionSet,
    block_diag_stack_to_RI,
)

SAMPLE_NUMBER = 64
HARMONIC_SETS = [np.array([1]), np.array([1, 3])]


def _random_fourier(rng, dimension):
    Nh = Fourier.number_of_harmonics
    return Fourier(rng.standard_normal((Nh, dimension, 1)) + 1j * rng.standard_normal((Nh, dimension, 1)))


def _random_point(rng, n_J=3, n_rig=2, n_a=2, omega=150.0):
    return ExtendedOmegaPoint(_random_fourier(rng, n_J), _random_fourier(rng, n_rig),
                              rng.uniform(0.1, 1.0, n_a), omega)


def _assert_points_equal(first, second):
    np.testing.assert_allclose(first.fourier.coefficients, second.fourier.coefficients)
    np.testing.assert_allclose(first.lambda_rig.coefficients, second.lambda_rig.coefficients)
    np.testing.assert_allclose(first.amplitudes, second.amplitudes)
    assert first.omega == pytest.approx(second.omega)


@pytest.fixture(params=HARMONIC_SETS, ids=lambda h: f"H{list(h)}")
def harmonics(request):
    Fourier.update_class_variables(request.param, SAMPLE_NUMBER)
    return request.param


def test_vector_round_trip(harmonics):
    rng = np.random.default_rng(0)
    point = _random_point(rng)
    vector = np.asarray(point)
    Nh = len(harmonics)
    assert vector.shape == (2 * Nh * 3 + 2 * Nh * 2 + 2 + 1, 1)
    assert vector[-1, 0] == point.omega
    np.testing.assert_allclose(vector[-3:-1, 0], point.amplitudes)
    _assert_points_equal(point.from_vector(vector), point)


def test_arithmetic_with_points_and_vectors(harmonics):
    rng = np.random.default_rng(1)
    point, other = _random_point(rng), _random_point(rng, omega=10.0)
    vector = np.asarray(other)

    _assert_points_equal(point + vector, point + other)
    _assert_points_equal(point - vector, point - other)
    np.testing.assert_allclose(np.asarray(point + other), np.asarray(point) + vector)
    np.testing.assert_allclose(np.asarray(point * 2.0), 2.0 * np.asarray(point))

    # a vector without the trailing omega entry leaves omega unchanged
    shifted = point + vector[:-1]
    assert shifted.omega == point.omega
    np.testing.assert_allclose(shifted.amplitudes, point.amplitudes + other.amplitudes)


def test_empty_blocks_match_plain_point(harmonics):
    rng = np.random.default_rng(2)
    fourier = _random_fourier(rng, 3)
    extended = ExtendedOmegaPoint(fourier, Fourier.zeros(0), np.zeros(0), 150.0)
    plain = FourierOmegaPoint(fourier, 150.0)
    np.testing.assert_allclose(np.asarray(extended), np.asarray(plain))
    _assert_points_equal(extended.from_vector(np.asarray(plain)), extended)


def test_zero_amplitude(harmonics):
    point = ExtendedOmegaPoint.zero_amplitude(n_J=3, n_rig=2, n_a=1, omega=5.0)
    vector = np.asarray(point)
    assert vector.shape == (2 * len(harmonics) * 5 + 1 + 1, 1)
    assert not np.any(vector[:-1])
    assert vector[-1, 0] == 5.0


def test_at_omega_keeps_all_blocks(harmonics):
    rng = np.random.default_rng(3)
    point = _random_point(rng)
    moved = point.at_omega(42.0)
    assert isinstance(moved, ExtendedOmegaPoint)
    assert moved.omega == 42.0
    np.testing.assert_allclose(moved.fourier.coefficients, point.fourier.coefficients)
    np.testing.assert_allclose(moved.lambda_rig.coefficients, point.lambda_rig.coefficients)
    np.testing.assert_allclose(moved.amplitudes, point.amplitudes)

    plain = FourierOmegaPoint(point.fourier, 150.0).at_omega(42.0)
    assert type(plain) is FourierOmegaPoint and plain.omega == 42.0


def test_with_coefficients_is_not_supported(harmonics):
    point = _random_point(np.random.default_rng(4))
    with pytest.raises(NotImplementedError):
        point.with_coefficients(point.fourier)


def test_solution_set_stores_extra_blocks(harmonics):
    rng = np.random.default_rng(5)
    extended = _random_point(rng)
    plain = FourierOmegaPoint(_random_fourier(rng, 3), 150.0)

    solutions = SolutionSet(extended, iterations=3, step_length=0.1)
    solutions.append(plain, iterations=2, step_length=0.1)

    assert solutions.lambda_rig[0] is extended.lambda_rig
    np.testing.assert_allclose(solutions.amplitudes[0], extended.amplitudes)
    assert solutions.lambda_rig[1] is None and solutions.amplitudes[1] is None


# ---------------------------------------------------------------------------
# BlockDiagonalFRF
# ---------------------------------------------------------------------------

ZETA = 0.02


class _TwoSubstructures(FBS_System):
    """Substructure A (4 DoFs) and B (3 DoFs) from random modal data, coupled
    at two DoF pairs (A1-B0, A3-B2) by a diagonal cubic spring-damper; the
    excitation acts on A0 and B1."""

    def __init__(self, seed=0, alpha=1.0e9):
        rng = np.random.default_rng(seed)
        self.omega_A = np.sort(rng.uniform(40.0, 400.0, 5))
        self.phi_A = rng.standard_normal((4, 5))
        self.omega_B = np.sort(rng.uniform(60.0, 500.0, 4))
        self.phi_B = rng.standard_normal((3, 4))
        self.B_coupling = np.zeros((2, 7))
        self.B_coupling[0, 1], self.B_coupling[0, 4] = 1.0, -1.0
        self.B_coupling[1, 3], self.B_coupling[1, 6] = 1.0, -1.0
        self.sample_number = SAMPLE_NUMBER
        self.omega_ref = self.omega_A[0]
        self.F0 = np.zeros(7)
        self.F0[0], self.F0[5] = 1.0, -0.5
        self.k, self.alpha, self.c = 1.0e3, alpha, 0.5

    def external_term(self, tau):
        return self.F0[None, :, None] * np.cos(tau)[:, None, None]

    def interface_force(self, u_rel, udot_rel, tau):
        return self.k * u_rel + self.alpha * u_rel ** 3 + self.c * udot_rel

    def jacobian_interface_force(self, u_rel, udot_rel, tau):
        return (self.k + 3.0 * self.alpha * u_rel[:, :, 0][:, :, None] ** 2) * np.eye(u_rel.shape[1])

    def jacobian_interface_force_qdot(self, u_rel, udot_rel, tau):
        return self.c * np.ones_like(u_rel) * np.eye(u_rel.shape[1])

    def stacked_provider(self):
        return NumericalFRF.from_modal(np.concatenate((self.omega_A, self.omega_B)),
                                       block_diag(self.phi_A, self.phi_B), ZETA)

    def block_diagonal_provider(self):
        return BlockDiagonalFRF([NumericalFRF.from_modal(self.omega_A, self.phi_A, ZETA),
                                 NumericalFRF.from_modal(self.omega_B, self.phi_B, ZETA)])


@pytest.fixture(params=HARMONIC_SETS, ids=lambda h: f"H{list(h)}")
def hbm_harmonics(request):
    HarmonicBalanceMethod.update_dependencies(request.param, SAMPLE_NUMBER)
    return request.param


def test_block_diagonal_frf_matches_stacked_modal(hbm_harmonics):
    system = _TwoSubstructures()
    reference, composite = system.stacked_provider(), system.block_diagonal_provider()
    out_dofs, in_dofs = np.array([6, 0, 3, 4]), np.array([5, 1, 2])   # unsorted, both substructures
    omega = 180.0

    Y_reference = reference.compute_FRF(omega, hbm_harmonics, out_dofs, in_dofs)
    Y_composite = composite.compute_FRF(omega, hbm_harmonics, out_dofs, in_dofs)
    np.testing.assert_allclose(Y_composite, Y_reference, rtol=1e-12, atol=1e-14 * np.abs(Y_reference).max())

    dY_reference = reference.compute_FRF_derivative(omega, hbm_harmonics, out_dofs, in_dofs, Y_reference)
    dY_composite = composite.compute_FRF_derivative(omega, hbm_harmonics, out_dofs, in_dofs, Y_composite)
    np.testing.assert_allclose(dY_composite, dY_reference, rtol=1e-12, atol=1e-14 * np.abs(dY_reference).max())

    # A output, B input: no coupling between uncoupled substructures
    assert not np.any(composite.compute_FRF(omega, hbm_harmonics, [0], [5]))


def test_block_diagonal_frf_sizes():
    composite = _TwoSubstructures().block_diagonal_provider()
    assert composite.n_dofs == composite.n_dofs_out == composite.n_dofs_in == 7


def test_block_diagonal_frf_in_fbs_problem(hbm_harmonics):
    system = _TwoSubstructures()
    reference = FBSProblem(system, system.stacked_provider(), AFT())
    composite = FBSProblem(system, system.block_diagonal_provider(), AFT())

    rng = np.random.default_rng(7)
    shape = (Fourier.number_of_harmonics, 2, 1)
    coefficients = 0.5 * SAMPLE_NUMBER * 1e-3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    def point():
        return FourierOmegaPoint(Fourier(coefficients.copy()), 180.0)

    for evaluate in ("compute_residue_RI", "compute_jacobian_of_residue_RI", "compute_derivative_wrt_omega_RI"):
        expected = getattr(reference, evaluate)(point())
        actual = getattr(composite, evaluate)(point())
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max())


def test_block_diagonal_frf_rejects_non_receptance():
    system = _TwoSubstructures()
    mobility = NumericalFRF.from_modal(system.omega_B, system.phi_B, ZETA)
    mobility.frf_type = "mobility"
    with pytest.raises(ValueError):
        BlockDiagonalFRF([NumericalFRF.from_modal(system.omega_A, system.phi_A, ZETA), mobility])


# ---------------------------------------------------------------------------
# FBSProblem_inc_rigid
# ---------------------------------------------------------------------------

OMEGA = 180.0


class _TwoSubstructuresStiffness(FBS_SystemComplexStiffness):
    """The substructures of _TwoSubstructures with a first-harmonic joint
    k*(a) = k + 3/4 alpha a^2 + i omega c on both pairs."""

    def __init__(self):
        super().__init__()
        geometry = _TwoSubstructures()
        self.B_coupling, self.F0 = geometry.B_coupling, geometry.F0
        self.sample_number, self.omega_ref = geometry.sample_number, geometry.omega_ref
        self.k, self.alpha, self.c = geometry.k, geometry.alpha, geometry.c

    def external_term(self, tau):
        return self.F0[None, :, None] * np.cos(tau)[:, None, None]

    def complex_stiffness(self, omega, amplitude):
        return self.k + 0.75 * self.alpha * amplitude ** 2 + 1j * omega * self.c

    def complex_stiffness_derivative_amplitude(self, omega, amplitude):
        return 1.5 * self.alpha * amplitude + 0j

    def complex_stiffness_derivative_omega(self, omega, amplitude):
        return 1j * self.c * np.ones_like(amplitude)


def _random_coefficients(rng, dimension, scale):
    shape = (Fourier.number_of_harmonics, dimension, 1)
    return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _state_scale():
    """Fourier-coefficient size of a physical displacement amplitude of 1e-3."""
    return 0.5 * SAMPLE_NUMBER * 1e-3


def _random_extended_point(problem, seed=3, omega=OMEGA):
    rng = np.random.default_rng(seed)
    return ExtendedOmegaPoint(Fourier(_random_coefficients(rng, problem.n_J, _state_scale())),
                              Fourier(_random_coefficients(rng, problem.n_rig, 0.5 * SAMPLE_NUMBER)),
                              np.zeros(problem.n_a), omega)


def _central_difference_jacobian(problem, point):
    """dR/d[state] and dR/domega by central differences on the real vector."""
    vector = np.asarray(point).copy()
    n = problem.real_dimension
    columns = []
    for j in range(n + 1):
        step = 1e-6 * max(abs(vector[j, 0]), 1e-3 if j < n else 1.0)
        direction = np.zeros_like(vector)
        direction[j] = step
        forward = problem.compute_residue_RI(point.from_vector(vector + direction))
        backward = problem.compute_residue_RI(point.from_vector(vector - direction))
        columns.append((forward - backward) / (2 * step))
    return np.hstack(columns[:n]), columns[n]


def _compare_with_fbs_problem(system, method_factory, harmonics):
    HarmonicBalanceMethod.update_dependencies(harmonics, SAMPLE_NUMBER)
    provider = _TwoSubstructures().block_diagonal_provider()
    reference = FBSProblem(system, provider, method_factory())
    problem = FBSProblem_inc_rigid(system, provider, method_factory())
    coefficients = _random_coefficients(np.random.default_rng(9), 2, _state_scale())

    def plain():
        return FourierOmegaPoint(Fourier(coefficients.copy()), OMEGA)

    def extended():
        return ExtendedOmegaPoint(Fourier(coefficients.copy()), Fourier.zeros(0), np.zeros(0), OMEGA)

    for evaluate in ("compute_residue_RI", "compute_jacobian_of_residue_RI", "compute_derivative_wrt_omega_RI"):
        expected = getattr(reference, evaluate)(plain())
        actual = getattr(problem, evaluate)(extended())
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=lambda h: f"H{list(h)}")
def test_without_rigid_pairs_matches_fbs_problem_aft(harmonics):
    _compare_with_fbs_problem(_TwoSubstructures(), AFT, harmonics)


def test_without_rigid_pairs_matches_fbs_problem_complex_stiffness():
    _compare_with_fbs_problem(_TwoSubstructuresStiffness(), ComplexStiffness, np.array([1]))


@pytest.mark.parametrize("harmonics", HARMONIC_SETS, ids=lambda h: f"H{list(h)}")
def test_without_rigid_pairs_matches_fbs_problem_dlft(harmonics):
    _compare_with_fbs_problem(_TwoSubstructures(), lambda: DLFTContact(epsilon=1.0e3), harmonics)


def test_analytic_jacobian_matches_central_differences(hbm_harmonics):
    system = _TwoSubstructures()
    problem = FBSProblem_inc_rigid(system, system.block_diagonal_provider(), AFT(), rigid_pairs=[1])
    point = _random_extended_point(problem)

    numeric_state, numeric_omega = _central_difference_jacobian(problem, point)
    analytic_state = problem.compute_jacobian_of_residue_RI(_random_extended_point(problem))
    analytic_omega = problem.compute_derivative_wrt_omega_RI(_random_extended_point(problem))

    assert analytic_state.shape == (problem.real_dimension, problem.real_dimension)
    np.testing.assert_allclose(analytic_state, numeric_state, rtol=0, atol=1e-6 * np.abs(analytic_state).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


@pytest.mark.parametrize("rigid_pairs", [[1], [0, 1]], ids=["mixed", "all-rigid"])
def test_linear_coupling_matches_lm_fbs(hbm_harmonics, rigid_pairs):
    system = _TwoSubstructures(alpha=0.0)          # linear spring-damper on the compliant pairs
    provider = system.block_diagonal_provider()
    method = AFT() if len(rigid_pairs) < 2 else None
    problem = FBSProblem_inc_rigid(system, provider, method, rigid_pairs=rigid_pairs)
    n_J = problem.n_J

    point = problem.linear_initialization(OMEGA, joint_stiffness=np.full(n_J, system.k),
                                          joint_damping=np.full(n_J, system.c))
    residue = problem.compute_residue_RI(point)
    assert np.abs(residue).max() < 1e-9 * max(np.abs(problem._get_Fadm(point)).max(), 1.0)

    # closed form: Lambda = (B Y B^T + D)^-1 B Y F_ext, D = 1/(k + i n omega c) on compliant pairs, 0 on rigid
    reference = problem.zero_initialization(OMEGA)
    harmonic_impedance = system.k + 1j * np.asarray(Fourier.harmonics) * OMEGA * system.c
    D = np.zeros((len(Fourier.harmonics), 2, 2), dtype=complex)
    for pair in problem.compliant_pairs:
        D[:, pair, pair] = 1.0 / harmonic_impedance
    Lambda_reference = np.linalg.solve(problem._get_Y_int(reference) + D, problem._get_Fadm(reference))
    Y_full = provider.compute_FRF(OMEGA, Fourier.harmonics, problem.all_dofs, problem.in_dofs)
    Q_reference = Y_full @ (problem.F_ext - problem.B_f.T @ Lambda_reference)

    Q_full, Lambda = problem.compute_full_response(point)
    np.testing.assert_allclose(Lambda.coefficients, Lambda_reference, rtol=1e-9,
                               atol=1e-12 * np.abs(Lambda_reference).max())
    np.testing.assert_allclose(Q_full.coefficients, Q_reference, rtol=1e-9,
                               atol=1e-12 * np.abs(Q_reference).max())


def test_rigid_coupling_converges_in_one_newton_step(hbm_harmonics):
    system = _TwoSubstructures()
    problem = FBSProblem_inc_rigid(system, system.block_diagonal_provider(), None, rigid_pairs=[0, 1])
    start = problem.zero_initialization(OMEGA)
    step = np.linalg.solve(problem.compute_jacobian_of_residue_RI(start), problem.compute_residue_RI(start))
    solution = start - step
    scale = np.abs(problem._get_Fadm(problem.zero_initialization(OMEGA))).max()
    assert np.abs(problem.compute_residue_RI(solution.at_omega(OMEGA))).max() < 1e-10 * scale


def test_zero_initialization_and_coordinate_scale(hbm_harmonics):
    system = _TwoSubstructures()
    problem = FBSProblem_inc_rigid(system, system.block_diagonal_provider(), AFT(), rigid_pairs=[1])
    start = problem.zero_initialization(OMEGA)
    assert np.asarray(start).shape == (problem.real_dimension + 1, 1)

    point = _random_extended_point(problem)
    scale = problem.coordinate_scale(point, start, relative_state_step=0.02, frequency_scale=5.0)
    Nh = len(hbm_harmonics)
    assert scale.shape == (problem.real_dimension + 1,)
    assert np.allclose(scale[:2 * Nh], 0.02 * np.linalg.norm(np.asarray(point.fourier)))
    assert np.allclose(scale[2 * Nh:4 * Nh], 0.02 * np.linalg.norm(np.asarray(point.lambda_rig)))
    assert scale[-1] == 5.0


def test_invalid_configurations_are_rejected(hbm_harmonics):
    system = _TwoSubstructures()
    provider = system.block_diagonal_provider()
    for rigid_pairs in ([2], [-1], [0, 0]):
        with pytest.raises(ValueError):
            FBSProblem_inc_rigid(system, provider, AFT(), rigid_pairs=rigid_pairs)
    with pytest.raises(ValueError):
        FBSProblem_inc_rigid(system, provider, None, rigid_pairs=[1])


class _TwoSubstructuresNoFriction(_TwoSubstructures):
    """_TwoSubstructures with an empty friction law, for DLFTContactAFT with L_F = []."""

    def friction_force(self, u_F_rel, u_F_rel_dot, f_normal, tau):
        return np.zeros((len(tau), 0, 1))

    def jacobian_friction_force(self, u_F_rel, u_F_rel_dot, f_normal, tau):
        return np.zeros((len(tau), 0, 0))

    def jacobian_friction_force_qdot(self, u_F_rel, u_F_rel_dot, f_normal, tau):
        return np.zeros((len(tau), 0, 0))

    def jacobian_friction_force_normal(self, u_F_rel, u_F_rel_dot, f_normal, tau):
        return np.zeros((len(tau), 0, f_normal.shape[1]))


@pytest.mark.parametrize("method_factory", [
    lambda: DLFTContact(epsilon=1.0e3),
    lambda: DLFTContactAFT(L_N=np.eye(1), L_F=np.zeros((0, 1)), epsilon=1.0e3),
], ids=["DLFTContact", "DLFTContactAFT"])
def test_dlft_with_rigid_pairs_matches_central_differences(hbm_harmonics, method_factory):
    system = _TwoSubstructuresNoFriction()
    problem = FBSProblem_inc_rigid(system, system.block_diagonal_provider(), method_factory(), rigid_pairs=[1])
    point = _random_extended_point(problem)

    numeric_state, numeric_omega = _central_difference_jacobian(problem, point)
    analytic_state = problem.compute_jacobian_of_residue_RI(_random_extended_point(problem))
    analytic_omega = problem.compute_derivative_wrt_omega_RI(_random_extended_point(problem))

    # the rigid columns carry the DLFT term dLambda^J/dLambda^rig
    rigid_columns = slice(2 * len(hbm_harmonics) * problem.n_J, problem.real_dimension)
    plain_rigid_block = block_diag_stack_to_RI(
        problem._get_Y_int_block(point, problem.rigid_pairs, problem.rigid_pairs))
    assert not np.allclose(analytic_state[2 * len(hbm_harmonics):, rigid_columns], plain_rigid_block)

    np.testing.assert_allclose(analytic_state, numeric_state, rtol=0, atol=1e-6 * np.abs(analytic_state).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


# ---------------------------------------------------------------------------
# CombinedJointLaw
# ---------------------------------------------------------------------------

def _assert_same_problem_outputs(reference, problem, make_point):
    for evaluate in ("compute_residue_RI", "compute_jacobian_of_residue_RI", "compute_derivative_wrt_omega_RI"):
        expected = getattr(reference, evaluate)(make_point())
        actual = getattr(problem, evaluate)(make_point())
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


def test_combined_law_without_stiffness_pairs_equals_aft(hbm_harmonics):
    system = _TwoSubstructures()
    provider = system.block_diagonal_provider()
    reference = FBSProblem_inc_rigid(system, provider, AFT(), rigid_pairs=[1])
    problem = FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.eye(1), aft_law=system),
                                   rigid_pairs=[1])
    _assert_same_problem_outputs(reference, problem, lambda: _random_extended_point(reference))


def test_combined_law_without_aft_pairs_equals_complex_stiffness():
    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)
    system = _TwoSubstructuresStiffness()
    provider = _TwoSubstructures().block_diagonal_provider()
    reference = FBSProblem_inc_rigid(system, provider, ComplexStiffness(), rigid_pairs=[1])
    problem = FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_K=np.eye(1), stiffness_law=system),
                                   rigid_pairs=[1])
    _assert_same_problem_outputs(reference, problem, lambda: _random_extended_point(reference))


def test_combined_law_mixed_pairs_matches_central_differences():
    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)
    system = _TwoSubstructures()
    method = CombinedJointLaw(L_A=np.array([[1.0, 0.0]]), aft_law=_TwoSubstructures(),
                              L_K=np.array([[0.0, 1.0]]), stiffness_law=_TwoSubstructuresStiffness())
    problem = FBSProblem_inc_rigid(system, system.block_diagonal_provider(), method)
    point = _random_extended_point(problem)

    numeric_state, numeric_omega = _central_difference_jacobian(problem, point)
    analytic_state = problem.compute_jacobian_of_residue_RI(_random_extended_point(problem))
    analytic_omega = problem.compute_derivative_wrt_omega_RI(_random_extended_point(problem))
    np.testing.assert_allclose(analytic_state, numeric_state, rtol=0, atol=1e-6 * np.abs(analytic_state).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


def test_combined_law_overlapping_sets_add_forces():
    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)
    system, stiffness = _TwoSubstructures(), _TwoSubstructuresStiffness()
    provider = system.block_diagonal_provider()
    aft_only = FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.eye(2), aft_law=system))
    stiffness_only = FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_K=np.eye(2), stiffness_law=stiffness))
    both = FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.eye(2), aft_law=system,
                                                                   L_K=np.eye(2), stiffness_law=stiffness))

    def force(problem):
        point = _random_extended_point(problem)
        return problem.method.compute_F_int(point, problem.ode)

    np.testing.assert_allclose(force(both), force(aft_only) + force(stiffness_only), rtol=1e-12)


def test_combined_law_invalid_configurations_are_rejected():
    system, stiffness = _TwoSubstructures(), _TwoSubstructuresStiffness()
    provider = system.block_diagonal_provider()
    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)
    with pytest.raises(ValueError):          # wrong column count
        FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.eye(3), aft_law=system))
    with pytest.raises(ValueError):          # rows not orthonormal
        FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.array([[2.0, 0.0]]), aft_law=system))
    with pytest.raises(TypeError):           # AFT pairs without a time-domain law
        FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_A=np.eye(2), aft_law=stiffness))

    HarmonicBalanceMethod.update_dependencies(np.array([1, 3]), SAMPLE_NUMBER)
    with pytest.raises(ValueError):          # stiffness map needs harmonics = [1]
        FBSProblem_inc_rigid(system, provider, CombinedJointLaw(L_K=np.eye(2), stiffness_law=stiffness))
