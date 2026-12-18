"""
Craig-Bampton reduction, RBE2/RBE3 interface elements and the MonolithicProblem on a
small synthetic FE model (a truss lattice, no lab data):

- the reduction is exact in statics for any number of modes, and in dynamics when all
  fixed-interface modes are kept;
- RBE3 reproduces the VPT of the full model, T_u Y T_f;
- RBE2 moves the interface rigidly and reproduces the rigid constraint applied to the
  full model;
- the MonolithicProblem's analytic derivatives match finite differences, and with a
  linear joint (AFT or complex stiffness) the Solver returns the direct
  harmonic-by-harmonic solution.

Run with --noconftest: tests/conftest.py imports the legacy capitalized package and dies
at collection.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.sparse as sps

from pyfbs.interface import VPT
from pyfbs.mck import Model
from pyfbs.nonlinearFBS import (AFTJoint, ComplexStiffnessJoint, ComplexStiffnessLaw, HarmonicForce,
                                Interface, NewtonSettings, Solver, StepLengthControl, TimeDomainLaw)
from pyfbs.nonlinearFBS.interface.rbe import RBE2, RBE3
from pyfbs.nonlinearFBS.monolithic import MonolithicProblem
from pyfbs.nonlinearFBS.substructures.craig_bampton import CraigBampton

SPACING = 0.02
VP_GROUPING = 10
COLUMNS = ["Name", "Description", "Quantity", "Grouping", "Position_1", "Position_2",
           "Position_3", "Direction_1", "Direction_2", "Direction_3"]


# --- synthetic substructures --------------------------------------------------------------

def lattice(shape, offset, grounded):
    """Truss lattice on a grid: bars between all nodes closer than 1.8 spacing (edges, face
    and body diagonals) and lumped masses; springs tie the x = 0 face to the ground if
    grounded. A last node without any element gives empty FE equations."""
    index = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
    nodes = np.vstack((index * SPACING + offset, [[1.0, 1.0, 1.0]]))      # last: the empty node
    n_dof = 3 * len(nodes)
    k = np.zeros((n_dof, n_dof))
    for p in range(len(nodes) - 1):
        for q in range(p + 1, len(nodes) - 1):
            bar = nodes[q] - nodes[p]
            length = np.linalg.norm(bar)
            if length < 1.8 * SPACING:
                k_bar = 1e5 / length * np.outer(bar, bar) / length**2       # EA/L e e^T
                P, Q = slice(3 * p, 3 * p + 3), slice(3 * q, 3 * q + 3)
                k[P, P] += k_bar
                k[Q, Q] += k_bar
                k[P, Q] -= k_bar
                k[Q, P] -= k_bar
    if grounded:
        for p in np.flatnonzero(index[:, 0] == 0):
            k[3 * p:3 * p + 3, 3 * p:3 * p + 3] += 1e6 * np.eye(3)
    m = np.diag(np.r_[np.full(n_dof - 3, 0.01), np.zeros(3)])
    dof_ref = np.column_stack((np.repeat(np.arange(1, len(nodes) + 1), 3), np.tile([0, 1, 2], len(nodes))))
    import pyvista as pv
    return Model(nodes=nodes, mesh=pv.PolyData(nodes), dof_ref=dof_ref,
                 k=sps.csr_matrix(k), m=sps.csr_matrix(m))


def random_rotation(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q


def table(rows, quantity):
    """Workbook table from (grouping, position, direction) rows."""
    return pd.DataFrame([[f"R{i}", np.nan, quantity, g, *p, *d] for i, (g, p, d) in enumerate(rows)],
                        columns=COLUMNS)


def substructure(shape, offset, grounded, face, reference_grouping, seed):
    """Lattice with three triaxial interface sensors and oblique interface impacts on its
    x face `face` (0 or -1), one collocated channel/impact pair, a reference channel and
    a reference impact (the excitation)."""
    rng = np.random.default_rng(seed)
    model = lattice(shape, offset, grounded)
    grid = model.nodes[:-1].reshape(*shape, 3)
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    channels, impacts = [], []
    for j, l in [(0, 0), (2, 1), (1, 2)]:                                  # triaxial sensors
        for axis in random_rotation(rng):
            channels.append((VP_GROUPING, grid[face, j, l], axis))
    impacts.append((VP_GROUPING, grid[face, 0, 0], channels[0][2]))          # collocated with a channel
    for j, l in [(1, 0), (0, 2), (2, 2), (1, 1), (1, 1), (2, 0)]:
        impacts.append((VP_GROUPING, grid[face, j, l], unit(rng.normal(size=3))))
    channels.append((reference_grouping, grid[1, 1, 1], unit([1.0, 2.0, 0.5])))
    impacts.append((reference_grouping, grid[1, 2, 2], unit([0.3, -1.0, 2.0])))
    df_chn = model.update_locations_df(table(channels, "Acceleration"))
    df_imp = model.update_locations_df(table(impacts, "Force"))
    return model, df_chn, df_imp


def vp_tables(position):
    df_vp = pd.DataFrame([[VP_GROUPING, "Acceleration", f"VP_{d}", d, *position, 0, 0, 0]
                          for d in ["ux", "uy", "uz", "rx", "ry", "rz"]],
                         columns=["Grouping", "Quantity", "Name", "Description", "Position_1",
                                  "Position_2", "Position_3", "Direction_1", "Direction_2", "Direction_3"])
    df_vpref = df_vp.copy()
    df_vpref["Description"] = ["fx", "fy", "fz", "mx", "my", "mz"]
    df_vpref["Quantity"] = ["Force"] * 3 + ["Moment"] * 3
    return df_vp, df_vpref


VP_POSITION = np.array([3.5 * SPACING, 1.1 * SPACING, 0.9 * SPACING])
DF_VP, DF_VPREF = vp_tables(VP_POSITION)


@pytest.fixture(scope="module")
def grounded():
    """A: grounded lattice, interface on its x-max face."""
    return substructure((4, 3, 3), np.zeros(3), grounded=True, face=-1, reference_grouping=1, seed=1)


@pytest.fixture(scope="module")
def free():
    """B: free lattice, interface on its x-min face, next to A's."""
    return substructure((3, 3, 3), np.array([4 * SPACING, 0.0, 0.0]), grounded=False, face=0,
                        reference_grouping=100, seed=2)


# --- full-model references ----------------------------------------------------------------

def active_dofs(model):
    return np.flatnonzero(np.asarray(abs(model.k).sum(axis=1)).ravel() + np.asarray(abs(model.m).sum(axis=1)).ravel())


def row_matrix(model, df):
    """d^T u_j of every row on the full DoF vector, (n_rows, n_dof)."""
    D = np.zeros((len(df), model.k.shape[0]))
    nodes = model.find_nearest_locations(df[["Position_1", "Position_2", "Position_3"]].to_numpy(float))
    for r, node in enumerate(nodes):
        D[r, 3 * node:3 * node + 3] = df[["Direction_1", "Direction_2", "Direction_3"]].to_numpy(float)[r]
    return D


def full_frf(model, df_chn, df_imp, omega):
    """Undamped receptance at the rows, D_u (K - omega^2 M)^-1 D_f^T, on the active DoFs."""
    a = active_dofs(model)
    Z = (model.k - omega**2 * model.m).toarray()[np.ix_(a, a)]
    return row_matrix(model, df_chn)[:, a] @ np.linalg.solve(Z, row_matrix(model, df_imp)[:, a].T)


def relative_error(A, B):
    return np.abs(A - B).max() / np.abs(B).max()


# --- Craig-Bampton ------------------------------------------------------------------------

def test_statics_exact_for_any_number_of_modes(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    reduced = cb.G_u @ np.linalg.solve(cb.K, cb.G_f.T)
    assert relative_error(reduced, full_frf(model, df_chn, df_imp, 0.0)) < 1e-9


def test_dynamics_exact_with_all_modes(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=10_000)       # all interior modes
    a = active_dofs(model)
    full = scipy.linalg.eigh(model.k.toarray()[np.ix_(a, a)], model.m.toarray()[np.ix_(a, a)],
                             eigvals_only=True)
    assert relative_error(scipy.linalg.eigh(cb.K, cb.M, eigvals_only=True), full) < 1e-9
    omega = 0.5 * np.sqrt(full[0])                                        # half the first natural frequency
    reduced = cb.G_u @ np.linalg.solve(cb.K - omega**2 * cb.M, cb.G_f.T)
    assert relative_error(reduced, full_frf(model, df_chn, df_imp, omega)) < 1e-8


def test_interface_rows_read_only_interface_coordinates(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    for G, df in ((cb.G_u, df_chn), (cb.G_f, df_imp)):
        interface = (df["Grouping"] == VP_GROUPING).to_numpy()
        assert np.abs(G[interface][:, cb.n_interface:]).max() < 1e-12


def test_free_substructure_keeps_six_rigid_body_modes(free):
    model, df_chn, df_imp = free
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=6)
    eigenvalues = scipy.linalg.eigh(cb.K, cb.M, eigvals_only=True)
    assert np.count_nonzero(eigenvalues < 1e-6 * eigenvalues.max()) == 6
    for element in (RBE3(df_chn, df_imp, DF_VP, DF_VPREF), RBE2(df_chn, df_imp, DF_VP, DF_VPREF)):
        stiffness = np.diag(element.apply(cb).K)
        assert np.count_nonzero(stiffness < 1e-6 * stiffness.max()) == 6


# --- RBE3 and RBE2 ------------------------------------------------------------------------

def vp_rows(element):
    return (np.flatnonzero(element.vpt.df_chn["Grouping"] == VP_GROUPING),
            np.flatnonzero(element.vpt.df_imp["Grouping"] == VP_GROUPING))


@pytest.mark.parametrize("n_modes, omega_factor", [(4, 0.0), (10_000, 0.5)])
def test_rbe3_reproduces_the_vpt(grounded, n_modes, omega_factor):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=n_modes)
    rbe3 = RBE3(df_chn, df_imp, DF_VP, DF_VPREF)
    sub = rbe3.apply(cb)
    omega = omega_factor * np.sqrt(sub.K[0, 0])                           # K = diag(Omega^2), ascending
    reduced = sub.outputs @ np.linalg.solve(sub.K - omega**2 * sub.M, sub.inputs)
    vpt = VPT(df_chn, df_imp, DF_VP, DF_VPREF)
    assert relative_error(reduced, vpt.tu @ full_frf(model, df_chn, df_imp, omega) @ vpt.tf) < 1e-8


def test_rbe2_moves_the_interface_rigidly(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    q_vp = np.random.default_rng(0).normal(size=6)
    a = RBE2(df_chn, df_imp, DF_VP, DF_VPREF).transformation(cb)[:cb.n_interface, :6] @ q_vp
    rigid = [C_if @ (q_vp[:3] + np.cross(q_vp[3:], position - VP_POSITION))    # u + theta x r
             for position, C_if in cb.interface_nodes]
    assert np.abs(a - np.concatenate(rigid)).max() < 1e-12


def test_rbe2_vp_dofs_are_model_coordinates(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    rbe2 = RBE2(df_chn, df_imp, DF_VP, DF_VPREF)
    T = rbe2.transformation(cb)
    out, inp = vp_rows(rbe2)
    identity = np.eye(6, T.shape[1])
    assert np.abs((rbe2.vpt.tu @ cb.G_u @ T)[out] - identity).max() < 1e-10
    assert np.abs((T.T @ cb.G_f.T @ rbe2.vpt.tf)[:, inp] - identity.T).max() < 1e-10


def test_rbe2_matches_the_rigid_constraint_on_the_full_model(grounded):
    """Static VP compliance: RBE2 on the reduced model against the full model with the
    constraint C_j u_j = C_j L_j q_VP enforced by Lagrange multipliers."""
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    rbe2 = RBE2(df_chn, df_imp, DF_VP, DF_VPREF)
    sub = rbe2.apply(cb)
    out, inp = vp_rows(rbe2)
    reduced = sub.outputs[out] @ np.linalg.solve(sub.K, sub.inputs[:, inp])

    a = active_dofs(model)
    K = model.k.toarray()[np.ix_(a, a)]
    nodes = model.find_nearest_locations(np.array([p for p, _ in cb.interface_nodes]))
    A = np.vstack([np.eye(model.k.shape[0])[3 * n:3 * n + 3][:, a] for n in nodes])
    A = scipy.linalg.block_diag(*[C for _, C in cb.interface_nodes]) @ A
    G = rbe2.transformation(cb)[:cb.n_interface, :6]
    n_u, n_c = len(a), len(G)
    system = np.block([[K, np.zeros((n_u, 6)), A.T],
                       [np.zeros((6, n_u + 6)), -G.T],
                       [A, -G, np.zeros((n_c, n_c))]])
    loads = np.vstack((np.zeros((n_u, 6)), np.eye(6), np.zeros((n_c, 6))))
    # regular but badly scaled (cond ~ 1e15): lstsq's rank cutoff would drop part of it
    full = np.linalg.solve(system, loads)[n_u:n_u + 6]
    assert relative_error(reduced, full) < 1e-9


def test_element_and_model_need_the_same_tables(grounded):
    model, df_chn, df_imp = grounded
    cb = CraigBampton(model, df_chn, df_imp, DF_VP, n_modes=4)
    with pytest.raises(ValueError, match="same channel and impact tables"):
        RBE3(df_chn.iloc[:-1], df_imp, DF_VP, DF_VPREF).apply(cb)


# --- MonolithicProblem --------------------------------------------------------------------

class PolynomialLaw(TimeDomainLaw):
    """f = k q + c qdot + alpha q^3 on every pair."""

    def __init__(self, k, c, alpha):
        self.k, self.c, self.alpha = (np.asarray(v, float).reshape(-1, 1) for v in (k, c, alpha))

    def force(self, q, qdot, tau):
        return self.k * q + self.c * qdot + self.alpha * q**3

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3 * self.alpha * q**2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return self.c * np.ones_like(q) * np.eye(q.shape[1])


K_JOINT = np.array([1e5, 1e5, 1e5, 50.0, 50.0, 50.0])
C_JOINT = np.array([2.0, 2.0, 2.0, 1e-3, 1e-3, 1e-3])


class LinearComplexStiffness(ComplexStiffnessLaw):
    """k* = k + i omega c: the first harmonic of f = k q + c qdot."""

    def stiffness(self, omega, amplitude):
        return K_JOINT + 1j * omega * C_JOINT

    def derivative_amplitude(self, omega, amplitude):
        return 0.0

    def derivative_omega(self, omega, amplitude):
        return 1j * C_JOINT


def coupled(grounded, free, joint, n_modes=6):
    """A with RBE3, B with RBE2, joint on the 6 VP pairs, force on B's reference impact."""
    subs, elements = [], []
    for (model, df_chn, df_imp), Element in ((grounded, RBE3), (free, RBE2)):
        element = Element(df_chn, df_imp, DF_VP, DF_VPREF)
        subs.append(element.apply(CraigBampton(model, df_chn, df_imp, DF_VP, n_modes), modal_damping=0.01))
        elements.append(element)
    (outA, inA), (outB, inB) = vp_rows(elements[0]), vp_rows(elements[1])
    n_outA, n_inA = subs[0].outputs.shape[0], subs[0].inputs.shape[1]
    B = np.zeros((6, n_outA + subs[1].outputs.shape[0]))
    B[np.arange(6), outA] = 1.0
    B[np.arange(6), n_outA + outB] = -1.0
    B_f = np.zeros((6, n_inA + subs[1].inputs.shape[1]))
    B_f[np.arange(6), inA] = 1.0
    B_f[np.arange(6), n_inA + inB] = -1.0
    excited = n_inA + np.flatnonzero(elements[1].vpt.df_imp["Grouping"] == 100)[0]
    return MonolithicProblem(subs, Interface(B, B_f, joints=[joint]),
                             excitation=HarmonicForce(dofs=[excited], amplitude=1.0))


def central_differences(function, x, columns, step=1e-6):
    columns_out = []
    for j in columns:
        h = step * max(1.0, abs(x[j, 0]))
        plus, minus = x.copy(), x.copy()
        plus[j] += h
        minus[j] -= h
        columns_out.append((function(plus) - function(minus)) / (2 * h))
    return np.hstack(columns_out)


def test_monolithic_derivatives_match_finite_differences(grounded, free):
    problem = coupled(grounded, free, AFTJoint(PolynomialLaw(K_JOINT, C_JOINT, np.full(6, 1e12))))
    problem.setup([0, 1, 3], 16)
    rng = np.random.default_rng(3)
    x = np.vstack((1e-4 * rng.normal(size=(problem.n_unknowns, 1)), [[400.0]]))
    J = problem.jacobian(x)
    # small step: the strong cubic term makes the O(h^2) truncation error visible at 1e-6
    J_fd = central_differences(problem.residual, x, range(problem.n_unknowns), step=1e-8)
    assert relative_error(J, J_fd) < 1e-6
    dR = problem.dR_domega(x)
    # R is quadratic in omega for this law, so central differences are exact for any step;
    # a large one keeps the round-off of the large residual small
    dR_fd = central_differences(problem.residual, x, [problem.n_unknowns], step=1e-2)
    assert relative_error(dR, dR_fd) < 1e-6


def direct_linear_solution(problem, omega):
    """(Z(n omega) + B_load (k + i n omega c) B_c) Q_n = F_n, harmonic by harmonic."""
    Q = []
    for n, F_n in zip(problem.harmonics, problem.F):
        joint = problem.B_load @ np.diag(K_JOINT + 1j * n * omega * C_JOINT) @ problem.B_c
        Z = problem.K - (n * omega)**2 * problem.M + 1j * n * omega * problem.C
        Q.append(np.linalg.solve(Z + joint, F_n))
    return np.array(Q)


def sweep_against_direct_solution(problem, harmonics):
    """Continuation from 300 down to 100 rad/s; every point must be the direct solution."""
    solver = Solver(harmonics=harmonics, n_time_samples=16,
                    newton=NewtonSettings(maximum_iterations=20, tolerance=1e-10),
                    step=StepLengthControl(initial=1.0, minimum=1e-3, maximum=20.0))
    branch = solver.continuation(problem, omega_range=(100.0, 300.0), start="zero",
                                 direction=-1, maximum_points=200, verbose=False)
    assert len(branch) > 2 and branch.omega.min() <= 100.0
    for x in branch.x:
        state = problem.unpack(x)
        assert relative_error(state.Q, direct_linear_solution(problem, state.omega)) < 1e-6
    return branch


def test_monolithic_linear_joint_matches_the_direct_solution(grounded, free):
    problem = coupled(grounded, free, AFTJoint(PolynomialLaw(K_JOINT, C_JOINT, np.zeros(6))))
    branch = sweep_against_direct_solution(problem, [1, 3])
    # Branch works on the new problem as on FBSProblem
    assert branch.Q_rel().shape == (len(branch), 6)
    assert branch.response().shape == (len(branch), problem.n_dofs_out)


def test_monolithic_complex_stiffness_matches_the_direct_solution(grounded, free):
    problem = coupled(grounded, free, ComplexStiffnessJoint(LinearComplexStiffness()))
    sweep_against_direct_solution(problem, [1])
