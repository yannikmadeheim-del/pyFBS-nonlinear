"""FBSProblem_inc_rigid and its building blocks.

ExtendedOmegaPoint: conversion between the point and the real solver vector
[Re Q^J; Im Q^J; Re Lambda^rig; Im Lambda^rig; a; omega], point arithmetic,
empty blocks and storage in a SolutionSet.

BlockDiagonalFRF: two random modal substructures, each with its own provider,
against one provider built from the block-stacked modal data.

FBSProblem_inc_rigid: without rigid pairs identical to FBSProblem; analytic
Jacobian and dR/domega against central differences; linear coupling against
the closed-form LM-FBS solution.

Amplitude-dependent substructures: a substructure with a grounded cubic spring
(exact first-harmonic admittance), rigidly coupled to a linear one, against a
monolithic first-harmonic solution; analytic Jacobian including the amplitude
column and rows against central differences.

ExperimentalAmplitudeFRF: a (omega, a) table sampled from that analytic
admittance as synthetic measured data; interpolation accuracy, domain rules
and the solution in FBSProblem_inc_rigid against the analytic provider.
"""
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.optimize import brentq

from pyfbs.nonlinearFBS import (
    AFT, AmplitudeFRFProvider, BlockDiagonalFRF, CombinedJointLaw, ExperimentalAmplitudeFRF, ComplexStiffness, DLFTContact, DLFTContactAFT, ExtendedOmegaPoint,
    FBSProblem, FBSProblem_inc_rigid, FBS_System, FBS_SystemComplexStiffness,
    FRFProvider, Fourier, FourierOmegaPoint, HarmonicBalanceMethod, NumericalFRF, SolutionSet,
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
    """Random state; amplitudes (if any) are drawn last, physical size 1e-3."""
    rng = np.random.default_rng(seed)
    fourier = Fourier(_random_coefficients(rng, problem.n_J, _state_scale()))
    lambda_rig = Fourier(_random_coefficients(rng, problem.n_rig, 0.5 * SAMPLE_NUMBER))
    return ExtendedOmegaPoint(fourier, lambda_rig, rng.uniform(0.5e-3, 2.0e-3, problem.n_a), omega)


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
    """Test helper: (M, C, K) with a cubic spring f = alpha q_c^3 from the
    control DoF c to ground, Y = (K + 3/4 alpha a^2 e_c e_c^T - w^2 M + i w C)^-1."""

    def __init__(self, M, C, K, alpha, control_dof):
        self.M, self.C, self.K, self.alpha, self._control_dof = M, C, K, alpha, control_dof

    @property
    def n_dofs(self):
        return self.M.shape[0]

    @property
    def control_dof(self):
        return self._control_dof

    def _Y(self, omega, amplitude):
        Z = self.K - omega ** 2 * self.M + 1j * omega * self.C
        Z[self._control_dof, self._control_dof] += 0.75 * self.alpha * amplitude ** 2
        return np.linalg.inv(Z)

    def compute_FRF(self, omega, amplitude, harmonics, out_dofs, in_dofs):
        self._check_first_harmonic(harmonics)
        return self._Y(omega, amplitude)[np.ix_(out_dofs, in_dofs)][None]

    def compute_FRF_derivative(self, omega, amplitude, harmonics, out_dofs, in_dofs, Y_cache):
        self._check_first_harmonic(harmonics)
        Y = self._Y(omega, amplitude)
        return (-Y @ (-2.0 * omega * self.M + 1j * self.C) @ Y)[np.ix_(out_dofs, in_dofs)][None]

    def compute_FRF_derivative_amplitude(self, omega, amplitude, harmonics, out_dofs, in_dofs):
        self._check_first_harmonic(harmonics)
        Y = self._Y(omega, amplitude)
        c = self._control_dof
        return (-1.5 * self.alpha * amplitude * Y[:, [c]] @ Y[[c], :])[np.ix_(out_dofs, in_dofs)][None]


class _MatrixFRF(FRFProvider):
    """Test helper: linear admittance (K - w^2 M + i w C)^-1 per harmonic."""

    def __init__(self, M, C, K):
        self.M, self.C, self.K = M, C, K
        self.frf_type = "receptance"

    @property
    def n_dofs(self):
        return self.M.shape[0]

    def _Y(self, omega):
        return np.linalg.inv(self.K - omega ** 2 * self.M + 1j * omega * self.C)

    def compute_FRF(self, omega, harmonics, out_dofs, in_dofs):
        return np.array([self._Y(n * omega)[np.ix_(out_dofs, in_dofs)] for n in harmonics])

    def compute_FRF_derivative(self, omega, harmonics, out_dofs, in_dofs, Y_cache):
        blocks = []
        for n in harmonics:
            Y = self._Y(n * omega)
            dZ = -2.0 * n * omega * self.M + 1j * self.C                 # d/domega of Z(n omega), times n
            blocks.append((-n * Y @ dZ @ Y)[np.ix_(out_dofs, in_dofs)])
        return np.array(blocks)


class _DuffingCoupled(FBS_System):
    """A: 3 masses, cubic spring from A0 to ground (control DoF A0, excitation
    on A0). B: linear chain of 3 masses. Pairs A1-B0 and A2-B2; a diagonal
    cubic spring-damper law is available for compliant pairs."""

    def __init__(self, alpha=5.0e9, beta=2.0e-5):
        self.M_A, self.K_A = _chain(3, 1.0, 1.0e4)
        self.C_A = beta * self.K_A                    # stiffness-proportional damping
        self.M_B, self.K_B = _chain(3, 0.5, 2.0e4)
        self.C_B = beta * self.K_B
        self.alpha = alpha
        self.B_coupling = np.zeros((2, 6))
        self.B_coupling[0, 1], self.B_coupling[0, 3] = 1.0, -1.0
        self.B_coupling[1, 2], self.B_coupling[1, 5] = 1.0, -1.0
        self.F = np.zeros(6)
        self.F[0] = 1.0
        self.sample_number = SAMPLE_NUMBER
        self.omega_ref = 60.0
        self.k, self.k3, self.c = 1.0e3, 1.0e9, 0.5

    def external_term(self, tau):
        return self.F[None, :, None] * np.cos(tau)[:, None, None]

    def interface_force(self, u_rel, udot_rel, tau):
        return self.k * u_rel + self.k3 * u_rel ** 3 + self.c * udot_rel

    def jacobian_interface_force(self, u_rel, udot_rel, tau):
        return (self.k + 3.0 * self.k3 * u_rel[:, :, 0][:, :, None] ** 2) * np.eye(u_rel.shape[1])

    def jacobian_interface_force_qdot(self, u_rel, udot_rel, tau):
        return self.c * np.ones_like(u_rel) * np.eye(u_rel.shape[1])

    def provider(self, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        return BlockDiagonalFRF([_CubicGroundFRF(self.M_A, self.C_A, self.K_A, alpha, control_dof=0),
                                 _MatrixFRF(self.M_B, self.C_B, self.K_B)])

    def monolithic_response(self, omega, amplitude):
        """First-harmonic response of the rigidly assembled system (A1 = B0, A2 = B2)
        at a given amplitude of the cubic spring, physical phasors of all 6 DoFs."""
        L = np.zeros((6, 4))
        for dof, assembled in enumerate([0, 1, 2, 1, 3, 2]):
            L[dof, assembled] = 1.0
        Z_A = self.K_A - omega ** 2 * self.M_A + 1j * omega * self.C_A
        Z_A[0, 0] += 0.75 * self.alpha * amplitude ** 2
        Z_B = self.K_B - omega ** 2 * self.M_B + 1j * omega * self.C_B
        Z = block_diag(Z_A, Z_B)
        return L @ np.linalg.solve(L.T @ Z @ L, L.T @ self.F)


@pytest.fixture
def first_harmonic():
    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)


def _newton(problem, point, iterations=30):
    for _ in range(iterations):
        residue = problem.compute_residue_RI(point)
        if np.abs(residue).max() < 1e-15 * SAMPLE_NUMBER:
            break
        step = np.linalg.solve(problem.compute_jacobian_of_residue_RI(point), residue)
        point = (point - step).at_omega(point.omega)
    return point


@pytest.mark.parametrize("variant", ["aft-rigid", "combined"])
def test_amplitude_jacobian_matches_central_differences(first_harmonic, variant):
    system = _DuffingCoupled()
    if variant == "aft-rigid":
        problem = FBSProblem_inc_rigid(system, system.provider(), AFT(), rigid_pairs=[1])
    else:
        method = CombinedJointLaw(L_A=np.array([[1.0, 0.0]]), aft_law=system,
                                  L_K=np.array([[0.0, 1.0]]), stiffness_law=_TwoSubstructuresStiffness())
        problem = FBSProblem_inc_rigid(system, system.provider(), method)
    assert problem.n_a == 1
    point = _random_extended_point(problem)

    numeric_state, numeric_omega = _central_difference_jacobian(problem, point)
    analytic_state = problem.compute_jacobian_of_residue_RI(_random_extended_point(problem))
    analytic_omega = problem.compute_derivative_wrt_omega_RI(_random_extended_point(problem))
    assert analytic_state.shape == (problem.real_dimension, problem.real_dimension)
    np.testing.assert_allclose(analytic_state, numeric_state, rtol=0, atol=1e-6 * np.abs(analytic_state).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


def test_amplitude_layer_matches_monolithic_first_harmonic(first_harmonic):
    system = _DuffingCoupled(alpha=1.0e12)
    problem = FBSProblem_inc_rigid(system, system.provider(), None, rigid_pairs=[0, 1])
    omega = 56.0                          # 0.8 x first resonance (69.8 rad/s): hardening lowers the amplitude

    linear_amplitude = abs(system.monolithic_response(omega, 0.0)[0])
    amplitude = brentq(lambda a: a - abs(system.monolithic_response(omega, a)[0]), 0.0, linear_amplitude,
                       xtol=1e-20, rtol=1e-15)
    reference = system.monolithic_response(omega, amplitude)
    assert amplitude < 0.95 * linear_amplitude          # the nonlinearity is not negligible

    solution = _newton(problem, problem.linear_initialization(omega))
    Q_full, _ = problem.compute_full_response(solution)
    np.testing.assert_allclose(solution.amplitudes[0], amplitude, rtol=1e-9)
    np.testing.assert_allclose(2.0 / SAMPLE_NUMBER * Q_full.coefficients[0, :, 0], reference,
                               rtol=1e-9, atol=1e-12 * np.abs(reference).max())


def test_linear_substructure_gives_trivial_amplitude_rows(first_harmonic):
    system = _DuffingCoupled(alpha=0.0)
    problem = FBSProblem_inc_rigid(system, system.provider(), None, rigid_pairs=[0, 1])
    point = problem.linear_initialization(50.0)
    residue = problem.compute_residue_RI(point)
    assert np.abs(residue).max() < 1e-10 * np.abs(problem._get_Fadm(point)).max()

    jacobian = problem.compute_jacobian_of_residue_RI(_random_extended_point(problem, omega=50.0))
    np.testing.assert_allclose(jacobian[-1:, -1:], 0.5 * SAMPLE_NUMBER * np.eye(1), rtol=1e-12)


def test_block_diagonal_frf_with_amplitudes(first_harmonic):
    system = _DuffingCoupled()
    composite = system.provider()
    A = _CubicGroundFRF(system.M_A, system.C_A, system.K_A, system.alpha, control_dof=0)
    B = _MatrixFRF(system.M_B, system.C_B, system.K_B)
    assert composite.n_amplitudes == 1 and list(composite.control_dofs) == [0]
    assert list(composite.reference_amplitudes) == [0.0]

    out_dofs, in_dofs, omega, a = np.array([4, 0, 2]), np.array([1, 5, 0]), 55.0, np.array([1.5e-3])
    Y = composite.compute_FRF(omega, [1], out_dofs, in_dofs, amplitudes=a)
    np.testing.assert_allclose(Y[0, 1:, :][:, [0, 2]], A.compute_FRF(omega, a[0], [1], [0, 2], [1, 0])[0])
    np.testing.assert_allclose(Y[0, 0, 1], B.compute_FRF(omega, [1], [1], [2])[0, 0, 0])
    assert Y[0, 0, 0] == 0 and Y[0, 1, 1] == 0                # between A and B

    dY = composite.compute_FRF_derivative(omega, [1], out_dofs, in_dofs, Y, amplitudes=a)
    np.testing.assert_allclose(dY[0, 1:, :][:, [0, 2]],
                               A.compute_FRF_derivative(omega, a[0], [1], [0, 2], [1, 0], None)[0])
    dY_da = composite.compute_FRF_derivative_amplitude(omega, [1], out_dofs, in_dofs, a)
    assert dY_da.shape == (1, 1, 3, 3)
    np.testing.assert_allclose(dY_da[0, 0, 1:, :][:, [0, 2]],
                               A.compute_FRF_derivative_amplitude(omega, a[0], [1], [0, 2], [1, 0])[0])
    assert dY_da[0, 0, 0, 1] == 0                              # B block is independent of a

    with pytest.raises(ValueError):
        composite.compute_FRF(omega, [1], out_dofs, in_dofs)


def test_amplitude_layer_invalid_configurations_are_rejected():
    system = _DuffingCoupled()
    HarmonicBalanceMethod.update_dependencies(np.array([1, 3]), SAMPLE_NUMBER)
    with pytest.raises(ValueError):                   # amplitude-dependent admittances: first harmonic only
        FBSProblem_inc_rigid(system, system.provider(), None, rigid_pairs=[0, 1])
    with pytest.raises(ValueError):
        system.provider().providers[0].compute_FRF(50.0, 1.0e-3, [1, 3], [0], [0])

    HarmonicBalanceMethod.update_dependencies(np.array([1]), SAMPLE_NUMBER)
    with pytest.raises(ValueError):                   # DLFT prediction would depend on a
        FBSProblem_inc_rigid(system, system.provider(), DLFTContact(), rigid_pairs=[1])



# ---------------------------------------------------------------------------
# ExperimentalAmplitudeFRF
# ---------------------------------------------------------------------------

# better-damped substructure A: its own resonances must be resolvable by the table
TABLE_BETA, TABLE_ALPHA = 2.0e-3, 1.0e12
TABLE_OMEGA = np.linspace(40.0, 66.0, 53)
TABLE_AMPLITUDE = np.linspace(0.0, 1.5e-4, 31)


def _amplitude_table(provider, omega_grid, amplitude_grid):
    """Synthetic measured data: Y(omega_p, a_q) of all DoFs, (P, M, n, n)."""
    dofs = np.arange(provider.n_dofs)
    return np.array([[provider.compute_FRF(w, a, [1], dofs, dofs)[0] for a in amplitude_grid]
                     for w in omega_grid])


def _table_setup(omega_grid=TABLE_OMEGA, amplitude_grid=TABLE_AMPLITUDE):
    """System, analytic provider of A and the table provider sampled from it."""
    system = _DuffingCoupled(alpha=TABLE_ALPHA, beta=TABLE_BETA)
    analytic = _CubicGroundFRF(system.M_A, system.C_A, system.K_A, system.alpha, control_dof=0)
    table = ExperimentalAmplitudeFRF(omega_grid, amplitude_grid,
                                     _amplitude_table(analytic, omega_grid, amplitude_grid), control_dof=0)
    return system, analytic, table


def _table_problem(system, table, method=None, rigid_pairs=(0, 1)):
    provider = BlockDiagonalFRF([table, _MatrixFRF(system.M_B, system.C_B, system.K_B)])
    return FBSProblem_inc_rigid(system, provider, method, rigid_pairs=list(rigid_pairs))


def test_experimental_amplitude_frf_interpolation_accuracy():
    _, analytic, table = _table_setup()
    dofs = np.arange(3)
    rng = np.random.default_rng(0)
    for _ in range(50):
        omega, amplitude = rng.uniform(41.0, 65.0), rng.uniform(1.0e-5, 1.4e-4)
        for evaluate, tolerance in ((lambda P: P.compute_FRF(omega, amplitude, [1], dofs, dofs), 1e-3),
                                    (lambda P: P.compute_FRF_derivative(omega, amplitude, [1], dofs, dofs, None), 1e-2),
                                    (lambda P: P.compute_FRF_derivative_amplitude(omega, amplitude, [1], dofs, dofs), 1e-2)):
            expected, actual = evaluate(analytic), evaluate(table)
            assert np.abs(actual - expected).max() < tolerance * np.abs(expected).max()


def test_experimental_amplitude_frf_domain_rules():
    omega_grid, amplitude_grid = np.linspace(50.0, 60.0, 5), np.linspace(2.0e-5, 1.0e-4, 5)
    _, _, table = _table_setup(omega_grid, amplitude_grid)
    dofs = np.arange(3)
    assert table.reference_amplitude == 2.0e-5

    with pytest.warns(UserWarning):                   # below the smallest level: value of that level held
        held = table.compute_FRF(55.0, 1.0e-5, [1], dofs, dofs)
    np.testing.assert_allclose(held, table.compute_FRF(55.0, 2.0e-5, [1], dofs, dofs))
    with pytest.warns(UserWarning):
        assert not np.any(table.compute_FRF_derivative_amplitude(55.0, 1.0e-5, [1], dofs, dofs))

    for omega, amplitude in ((55.0, 2.0e-4), (45.0, 5.0e-5), (65.0, 5.0e-5)):
        with pytest.raises(ValueError):               # above the largest level / outside the frequency grid
            table.compute_FRF(omega, amplitude, [1], dofs, dofs)
    with pytest.raises(ValueError):
        table.compute_FRF(55.0, 5.0e-5, [1, 3], dofs, dofs)

    Y = table.Y_table
    for arguments in ((omega_grid[::-1], amplitude_grid, Y[::-1]),          # not increasing
                      (omega_grid[:3], amplitude_grid, Y[:3]),              # fewer than 4 samples
                      (omega_grid, amplitude_grid, Y[:, :, 0, 0])):         # wrong table shape
        with pytest.raises(ValueError):
            ExperimentalAmplitudeFRF(*arguments, control_dof=0)
    with pytest.raises(ValueError):
        ExperimentalAmplitudeFRF(omega_grid, amplitude_grid, Y, control_dof=3)


def test_experimental_amplitude_frf_jacobian_matches_central_differences(first_harmonic):
    system, _, table = _table_setup()
    problem = _table_problem(system, table, AFT(), rigid_pairs=[1])
    random_point = _random_extended_point(problem, omega=56.0)

    def point():                                      # amplitude inside the table
        return ExtendedOmegaPoint(Fourier(random_point.fourier.coefficients.copy()),
                                  Fourier(random_point.lambda_rig.coefficients.copy()), [1.0e-4], 56.0)

    numeric_state, numeric_omega = _central_difference_jacobian(problem, point())
    analytic_state = problem.compute_jacobian_of_residue_RI(point())
    analytic_omega = problem.compute_derivative_wrt_omega_RI(point())
    np.testing.assert_allclose(analytic_state, numeric_state, rtol=0, atol=1e-6 * np.abs(analytic_state).max())
    np.testing.assert_allclose(analytic_omega, numeric_omega, rtol=0, atol=1e-6 * np.abs(analytic_omega).max())


def test_experimental_amplitude_frf_solution_matches_analytic_provider(first_harmonic):
    system, _, table = _table_setup()
    from_table = _table_problem(system, table)
    from_analytic = FBSProblem_inc_rigid(system, system.provider(), None, rigid_pairs=[0, 1])
    omega = 56.0

    solution_table = _newton(from_table, from_table.linear_initialization(omega))
    solution_analytic = _newton(from_analytic, from_analytic.linear_initialization(omega))
    assert solution_analytic.amplitudes[0] < 1.4e-4                  # inside the table
    np.testing.assert_allclose(solution_table.amplitudes, solution_analytic.amplitudes, rtol=1e-3)
    response_table, _ = from_table.compute_full_response(solution_table)
    response_analytic, _ = from_analytic.compute_full_response(solution_analytic)
    np.testing.assert_allclose(response_table.coefficients, response_analytic.coefficients,
                               rtol=0, atol=1e-3 * np.abs(response_analytic.coefficients).max())


def test_experimental_amplitude_frf_reference_amplitude_starts_linear_initialization(first_harmonic):
    omega_grid, amplitude_grid = np.linspace(50.0, 60.0, 5), np.linspace(2.0e-5, 1.0e-4, 5)
    system, _, table = _table_setup(omega_grid, amplitude_grid)
    problem = _table_problem(system, table)
    assert list(problem.frf_provider.reference_amplitudes) == [2.0e-5]
    default_start = problem.linear_initialization(55.0)
    explicit_start = problem.linear_initialization(55.0, amplitudes=[2.0e-5])
    np.testing.assert_allclose(default_start.amplitudes, explicit_start.amplitudes)
    np.testing.assert_allclose(np.asarray(default_start), np.asarray(explicit_start))
