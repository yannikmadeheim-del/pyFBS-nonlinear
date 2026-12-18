r"""Averaging (RBE3) and rigid (RBE2) interface elements on a Craig-Bampton model, built
on the virtual point transformation (VPT).

Both connect the virtual point (VP) DoFs to the interface rows of the workbook and return
a :class:`~..substructures.craig_bampton.ReducedModel` whose outputs and inputs are in the
order of the VPT (``vpt.df_chn``, ``vpt.df_imp``): the VP DoFs and the rows that do not
belong to the VP. The B and B_f of the FBS pipeline therefore apply unchanged.

- RBE3 keeps the model and reads and loads the VP through the VPT,

      O = T_u G_u,    I = G_f^T T_f,

  so the interface keeps its flexibility.
- RBE2 first ties the interface coordinates rigidly to the VP, a = G q_VP, and then
  applies the same two maps to the constrained model. On the interface rows they reduce
  to the identity (T_u R_u = I and R_f^T T_f = I), so the VP DoFs are model coordinates.
"""
import numpy as np
import scipy.linalg

from ...interface.vpt import VPT
from ...mck.mck import Model
from ..substructures.craig_bampton import ReducedModel, POSITION, DIRECTION


def _modal_form(M, K, outputs, inputs, modal_damping):
    r"""The model in its own modes: K V = M V Omega^2 with V^T M V = I, so that M = I,
    K = Omega^2 and C = diag(2 zeta Omega), as in the modal FRF providers."""
    eigenvalues, V = scipy.linalg.eigh(K, M)
    # rigid-body modes come out as round-off around zero
    angular_frequencies = np.sqrt(np.clip(eigenvalues, 0.0, None))
    rates = Model._modal_damping_rates(angular_frequencies, modal_damping)
    return ReducedModel(M=np.eye(len(eigenvalues)), C=np.diag(rates),
                        K=np.diag(angular_frequencies**2),
                        outputs=outputs @ V, inputs=V.T @ inputs)


class RBE3:
    r"""
    Averaging interface element: the VP motion is the weighted least-squares fit of the
    interface channels, the VP load is distributed over the interface impacts, exactly as
    in the VPT. The interface keeps its flexibility; the model is not changed.

    :param df_chn: channels, the same table the :class:`CraigBampton` model was built from
    :param df_imp: impacts, likewise
    :param df_vp: virtual point channels (VP_Channels)
    :param df_vpref: virtual point loads (VP_RefChannels)
    :param wu: response weighting of the VPT
    :param wf: force weighting of the VPT
    """

    def __init__(self, df_chn, df_imp, df_vp, df_vpref, wu=None, wf=None):
        self.vpt = VPT(df_chn, df_imp, df_vp, df_vpref, wu=wu, wf=wf)
        self.df_chn, self.df_imp, self.df_vp = df_chn, df_imp, df_vp

    def transformation(self, cb) -> np.ndarray:
        """T in q = T q' from the coordinates q' of the element's model to the coordinates q
        of the Craig-Bampton model; the identity for RBE3."""
        return np.eye(cb.K.shape[0])

    def apply(self, cb, modal_damping=None) -> ReducedModel:
        """The coupled-ready substructure: the Craig-Bampton model with this element, in
        modal form, outputs and inputs in the order of the VPT.

        :param cb: :class:`~..substructures.craig_bampton.CraigBampton`
        :param modal_damping: modal damping ratio(s) zeta of the resulting modes, or None
        """
        for df, rows in ((self.df_chn, cb.channels), (self.df_imp, cb.impacts)):
            if (len(df) != len(rows.node)
                    or not np.allclose(df[POSITION].to_numpy(float), rows.position)
                    or not np.allclose(df[DIRECTION].to_numpy(float), rows.direction)):
                raise ValueError("The element and the CraigBampton model must be built from the "
                                 "same channel and impact tables")
        T = self.transformation(cb)
        return _modal_form(M=T.T @ cb.M @ T, K=T.T @ cb.K @ T,
                           outputs=self.vpt.tu @ cb.G_u @ T,
                           inputs=T.T @ cb.G_f.T @ self.vpt.tf,
                           modal_damping=modal_damping)


class RBE2(RBE3):
    r"""
    Rigid interface element: every interface coordinate of the Craig-Bampton model follows
    the VP as a rigid body. For interface node j at position r_j,

        a_j = C_j^if L_j q_VP,    L_j = VPT.r_matrix_u(r_j - r_VP),

    so only the interface directions C_j^if of the node are tied; its other directions stay
    free. Stacked over the nodes, a = G q_VP, and with the other coordinates p unchanged:

        [a; p] = T [q_VP; p],    T = [[G, 0], [0, I]].

    The VPT weighting has no effect on a rigid interface, so there is none to give.

    :param df_chn: channels, the same table the :class:`CraigBampton` model was built from
    :param df_imp: impacts, likewise
    :param df_vp: virtual point channels (VP_Channels)
    :param df_vpref: virtual point loads (VP_RefChannels)
    """

    def __init__(self, df_chn, df_imp, df_vp, df_vpref):
        super().__init__(df_chn, df_imp, df_vp, df_vpref)

    def transformation(self, cb) -> np.ndarray:
        vp_position = self.df_vp[POSITION].to_numpy(float)[0]
        description = self.df_vp["Description"].to_list()
        G = np.vstack([C_if @ VPT.r_matrix_u(position - vp_position, description)
                       for position, C_if in cb.interface_nodes])
        n, n_a, n_vp = cb.K.shape[0], cb.n_interface, G.shape[1]
        T = np.zeros((n, n_vp + n - n_a))
        T[:n_a, :n_vp] = G
        T[n_a:, n_vp:] = np.eye(n - n_a)
        return T
