r"""Craig-Bampton reduction of a finite element substructure, with the rows of a VPT
workbook (channels and impacts) as boundary.

Every workbook row reads or loads one displacement component d^T u_j of an FE node j.
Craig-Bampton needs such components as coordinates, so every node a boundary row
touches gets its own orthonormal basis, a rotation of its three DoFs:

    Q_j = [C_j^if; C_j^ex; N_j],    z_j = Q_j u_j,    u_j = Q_j^T z_j

- C_j^if spans the interface directions at the node (rows grouped to the virtual point),
- C_j^ex the other impact directions (the excitation), orthogonal to the interface span,
- N_j the remaining directions.

The C^if and C^ex coordinates form the boundary; the N coordinates and all DoFs of
untouched nodes form the interior. The rotation is orthogonal, so it changes neither the
energy nor the eigenfrequencies: it only lets the boundary hold exactly the named
directions while the other directions of the same node stay free.
"""
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse as sps
from scipy.sparse.linalg import eigsh, splu

from ...mck.mck import _active_static_dofs

POSITION = ["Position_1", "Position_2", "Position_3"]
DIRECTION = ["Direction_1", "Direction_2", "Direction_3"]
RANK_TOLERANCE = 1e-8        # singular values of unit direction vectors below this count as zero


@dataclass
class ReducedModel:
    r"""Linear model of one reduced substructure,

        M q'' + C q' + K q = I f,    u = O q,

    with the forces f on its input DoFs and the response u at its output DoFs.

    :param M: mass matrix, (n, n)
    :param C: damping matrix, (n, n)
    :param K: stiffness matrix, (n, n)
    :param outputs: output map O, (n_dofs_out, n)
    :param inputs: input map I, (n, n_dofs_in)
    """
    M: np.ndarray
    C: np.ndarray
    K: np.ndarray
    outputs: np.ndarray
    inputs: np.ndarray


@dataclass
class _Rows:
    """The rows of one channel or impact table, resolved to FE nodes."""
    node: np.ndarray           # FE node index of every row, (n_rows,)
    dofs: np.ndarray           # x, y, z DoF indices of that node, (n_rows, 3)
    position: np.ndarray       # (n_rows, 3)
    direction: np.ndarray      # (n_rows, 3)
    interface: np.ndarray      # True for rows grouped to the virtual point, (n_rows,)


def _resolve_rows(model, df, vp_grouping) -> _Rows:
    if "Quantity" in df and np.any(df["Quantity"] == "Angular Acceleration"):
        raise ValueError("Craig-Bampton rows must be translational: solid FE nodes have no rotations")
    position = df[POSITION].to_numpy(float)
    node = model.find_nearest_locations(position)
    # loc_definition counts nodes from 1 and returns the x, y, z DoFs of each node in turn
    dofs = model.loc_definition(node + 1).reshape(-1, 3)
    return _Rows(node, dofs, position, df[DIRECTION].to_numpy(float),
                 (df["Grouping"] == vp_grouping).to_numpy())


def _row_space(directions) -> np.ndarray:
    """Orthonormal basis of the span of the rows of directions, (rank, 3)."""
    if len(directions) == 0:
        return np.zeros((0, 3))
    _, singular_values, Vt = np.linalg.svd(directions)
    return Vt[:np.count_nonzero(singular_values > RANK_TOLERANCE)]


def _node_basis(interface_directions, extra_directions):
    """Rotation Q_j = [C^if; C^ex; N] of one node, returned as its three parts."""
    C_if = _row_space(interface_directions)
    # keep only what the extra directions add to the interface span
    C_ex = _row_space(extra_directions - extra_directions @ C_if.T @ C_if)
    N = scipy.linalg.null_space(np.vstack([C_if, C_ex])).T
    return C_if, C_ex, N


def _fixed_interface_modes(K_ii, M_ii, n_modes):
    """Lowest n_modes eigenpairs of K_ii phi = lambda M_ii phi, mass-normalized."""
    n_interior = K_ii.shape[0]
    if n_modes >= n_interior - 1:
        # eigsh needs fewer modes than unknowns; a model this small is solved densely
        eigenvalues, Phi = scipy.linalg.eigh(K_ii.toarray(), M_ii.toarray())
        eigenvalues, Phi = eigenvalues[:n_modes], Phi[:, :n_modes]
    else:
        # a fixed start vector makes the result reproducible
        eigenvalues, Phi = eigsh(K_ii, k=n_modes, M=M_ii, sigma=0, v0=np.ones(n_interior))
        order = np.argsort(eigenvalues)
        eigenvalues, Phi = eigenvalues[order], Phi[:, order]
    # diag(Phi^T M_ii Phi), column by column, without forming the full product
    modal_masses = np.einsum("ij,ij->j", Phi, M_ii @ Phi)
    return eigenvalues, Phi / np.sqrt(modal_masses)


class CraigBampton:
    r"""
    Craig-Bampton reduction with the workbook rows as boundary.

    The boundary holds the interface directions (channel and impact rows whose Grouping
    is the virtual point's in df_vp) and the directions of all other impacts, so every
    force the coupled problem applies is represented exactly in statics. The remaining
    channels are outputs only; their response is recovered from the reduction basis.

    With the boundary b and the interior i of the rotated model:

        u_i = Psi u_b + Phi eta,    Psi = -K_ii^-1 K_ib,    K_ii Phi = M_ii Phi Lambda,
        M_r = V^T M V,    K_r = V^T K V,    V = [[I, 0], [Psi, Phi]]

    The reduced coordinates are q = [a; e; eta]: a the interface coordinates (the first
    n_interface), e the other boundary coordinates, eta the fixed-interface modal
    coordinates. Empty FE equations (no stiffness and no mass) are left out.

    Attributes:

    - ``M``, ``K``: reduced matrices, (n, n)
    - ``G_u``: amplitude of every channel row in terms of q, (n_chn, n), rows as in df_chn
    - ``G_f``: amplitude of every impact row, (n_imp, n), rows as in df_imp; the load map
      of the impacts is G_f^T
    - ``n_interface``: number of interface coordinates a
    - ``interface_nodes``: (position, C^if) of every interface node, in the order of a
    - ``fixed_interface_frequencies``: of the kept modes [Hz]

    :param model: :class:`~pyfbs.mck.Model` with the sparse stiffness ``k`` and mass ``m``,
        its mesh and DoF references (as ``Model.from_ansys`` gives it)
    :param df_chn: channels, positions snapped to FE nodes with ``model.update_locations_df``
    :param df_imp: impacts, snapped the same way
    :param df_vp: virtual point channels (VP_Channels); its Grouping marks the interface rows
    :param n_modes: number of fixed-interface modes kept
    """

    def __init__(self, model, df_chn, df_imp, df_vp, n_modes: int):
        groupings = np.unique(df_vp["Grouping"])
        if len(groupings) != 1:
            raise ValueError(f"CraigBampton supports one virtual point per substructure, "
                             f"got the groupings {list(groupings)}")
        self.channels = _resolve_rows(model, df_chn, groupings[0])
        self.impacts = _resolve_rows(model, df_imp, groupings[0])
        chn, imp = self.channels, self.impacts

        # --- one rotation per boundary node -------------------------------------------
        dofs_of, position_of = {}, {}
        for rows in (chn, imp):
            for node, dofs, position in zip(rows.node, rows.dofs, rows.position):
                dofs_of.setdefault(node, dofs)
                position_of.setdefault(node, position)       # snapped: the node's position
        boundary_nodes = np.unique(np.concatenate((chn.node[chn.interface], imp.node)))
        bases = {}
        for node in boundary_nodes:
            interface_directions = np.vstack((chn.direction[(chn.node == node) & chn.interface],
                                              imp.direction[(imp.node == node) & imp.interface]))
            extra_directions = imp.direction[(imp.node == node) & ~imp.interface]
            bases[node] = _node_basis(interface_directions, extra_directions)

        # u = T z: T holds Q_j^T on the three DoFs of every boundary node, I elsewhere
        T = sps.lil_matrix(sps.identity(model.k.shape[0]))
        for node, parts in bases.items():
            dofs = dofs_of[node]
            T[dofs[:, None], dofs] = np.vstack(parts).T
        T = T.tocsr()
        K = sps.csr_matrix(T.T @ sps.csr_matrix(model.k) @ T)
        M = sps.csr_matrix(T.T @ sps.csr_matrix(model.m) @ T)

        # --- boundary b = [a; e] and interior i ---------------------------------------
        # the rotated coordinates of node j sit on its own DoF indices, in the order C^if, C^ex, N
        a = [dofs_of[n][:len(bases[n][0])] for n in boundary_nodes]
        e = [dofs_of[n][len(bases[n][0]):len(bases[n][0]) + len(bases[n][1])] for n in boundary_nodes]
        boundary = np.concatenate(a + e)
        active = _active_static_dofs(model.k, model.m)
        if not np.all(np.isin(boundary, active)):
            raise ValueError("A workbook row lies on an FE node without stiffness and mass")
        interior = np.setdiff1d(active, boundary)
        n_b = len(boundary)

        # --- Craig-Bampton ------------------------------------------------------------
        K_ii = K[interior][:, interior].tocsc()
        M_ii = M[interior][:, interior].tocsc()
        Psi = -splu(K_ii).solve(K[interior][:, boundary].toarray())       # static constraint modes
        eigenvalues, Phi = _fixed_interface_modes(K_ii, M_ii, n_modes)
        V = np.block([[np.eye(n_b), np.zeros((n_b, Phi.shape[1]))],
                      [Psi, Phi]])
        order = np.concatenate((boundary, interior))                      # the rows of V
        K_o, M_o = K[order][:, order], M[order][:, order]
        self.K = V.T @ (K_o @ V)
        self.M = V.T @ (M_o @ V)
        self.K = 0.5 * (self.K + self.K.T)                                # symmetric up to round-off
        self.M = 0.5 * (self.M + self.M.T)

        # --- row maps: amplitude d^T u_j of every row in terms of q ------------------------
        row_of = np.full(model.k.shape[0], -1)                            # DoF index -> row of V
        row_of[order] = np.arange(len(order))

        def amplitude_map(rows):
            G = np.empty((len(rows.node), V.shape[1]))
            for r, (node, dofs, direction) in enumerate(zip(rows.node, rows.dofs, rows.direction)):
                if np.any(row_of[dofs] < 0):
                    raise ValueError("A workbook row lies on an FE node without stiffness and mass")
                Q = np.vstack(bases[node]) if node in bases else np.eye(3)
                G[r] = direction @ Q.T @ V[row_of[dofs]]                  # d^T u_j = d^T Q_j^T z_j
            return G

        self.G_u = amplitude_map(chn)
        self.G_f = amplitude_map(imp)
        self.n_interface = sum(len(part) for part in a)
        self.interface_nodes = [(position_of[n], bases[n][0]) for n in boundary_nodes
                                if len(bases[n][0]) > 0]
        self.fixed_interface_frequencies = np.sqrt(np.abs(eigenvalues)) / (2 * np.pi)
