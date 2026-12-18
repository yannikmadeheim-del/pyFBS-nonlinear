"""
pyFBS lab testbench A + B, coupled on the 6-DoF virtual-point gap q_rel = VP_A - VP_B by
one cubic spring on all six DoFs, in three formulations of the same assembly:

1. CB + RBE2: Craig-Bampton models whose interface rows move rigidly with the virtual point
2. CB + RBE3: Craig-Bampton models observed and loaded through the VPT (T_u, T_f)
3. VPT + NumericalFRF: modal FRFs of the free substructures, transformed by the VPT

1 and 2 are solved in primal form (MonolithicProblem), 3 in dual form (FBSProblem). All
three number their output and input DoFs like the VPT (rows of T_u, columns of T_f), so
B, B_f, the excitation and the output DoF are the same for all of them.

Joint law, diagonal on [ux, uy, uz, rx, ry, rz]:

    f = k q_rel + alpha q_rel^3 + c qdot_rel      (AFT)
    k* = k + 3/4 alpha a^2 + i omega c             (complex stiffness, its first harmonic)

Units: m, N, rad, s.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

import pyfbs
from pyfbs.nonlinearFBS import (
    CraigBampton, RBE2, RBE3, NumericalFRF, TimeDomainLaw, ComplexStiffnessLaw,
)

# --- Data ---------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3] / "examples" / "lab_testbench"   # shared with the pyFBS notebooks

cwd = os.getcwd()
os.chdir(LAB.parent)                    # download_lab_testbench writes to the cwd
try:
    pyfbs.io.download_lab_testbench()   # skips files that are already there
finally:
    os.chdir(cwd)

fem = LAB / "FEM"
# DoE 1 of the thesis: the interface impacts sit at the sensor channels (same points and
# directions), so T_f = T_u^T at the virtual point; the reference rows and VP sheets are
# those of coupling_example.xlsx
xlsx = HERE / "collocated_sensor_coupling_example.xlsx"

# --- Substructures ------------------------------------------------------------
N_IF = 6                 # [ux, uy, uz, rx, ry, rz]
VP_GROUPING = 10         # Grouping of the interface rows and of the virtual point
no_modes = 100           # free modes of the modal FRFs (3), fixed-interface modes of CB (1, 2)
modal_damping = 0.005

MK_A = pyfbs.mck.Model.from_ansys(str(fem / "A.rst"), str(fem / "A.full"), no_modes=no_modes,
                                  allow_pickle=True, recalculate=False, mesh_scale=1)
MK_B = pyfbs.mck.Model.from_ansys(str(fem / "B.rst"), str(fem / "B.full"), no_modes=no_modes,
                                  allow_pickle=True, recalculate=False, mesh_scale=1)

df_chn_A = MK_A.update_locations_df(pd.read_excel(xlsx, sheet_name="Channels_A"), scale=1)
df_imp_A = MK_A.update_locations_df(pd.read_excel(xlsx, sheet_name="Impacts_A"), scale=1)
df_chn_B = MK_B.update_locations_df(pd.read_excel(xlsx, sheet_name="Channels_B"), scale=1)
df_imp_B = MK_B.update_locations_df(pd.read_excel(xlsx, sheet_name="Impacts_B"), scale=1)
df_vp    = pd.read_excel(xlsx, sheet_name="VP_Channels")
df_vpref = pd.read_excel(xlsx, sheet_name="VP_RefChannels")

# --- Formulations 1 and 2: Craig-Bampton models with RBE2 / RBE3 -----------------
# boundary: the interface rows and all impacts; the reference channels are outputs only
cb_A = CraigBampton(MK_A, df_chn_A, df_imp_A, df_vp, n_modes=no_modes)
cb_B = CraigBampton(MK_B, df_chn_B, df_imp_B, df_vp, n_modes=no_modes)

reduced_models = {
    "CB + RBE2": [RBE2(df_chn_A, df_imp_A, df_vp, df_vpref).apply(cb_A, modal_damping=modal_damping),
                  RBE2(df_chn_B, df_imp_B, df_vp, df_vpref).apply(cb_B, modal_damping=modal_damping)],
    "CB + RBE3": [RBE3(df_chn_A, df_imp_A, df_vp, df_vpref).apply(cb_A, modal_damping=modal_damping),
                  RBE3(df_chn_B, df_imp_B, df_vp, df_vpref).apply(cb_B, modal_damping=modal_damping)],
}

# --- Formulation 3: modal FRFs of the free substructures, transformed by the VPT ----
vpt_A = pyfbs.interface.VPT(df_chn_A, df_imp_A, df_vp, df_vpref)
vpt_B = pyfbs.interface.VPT(df_chn_B, df_imp_B, df_vp, df_vpref)

provider = NumericalFRF.from_substructures(
    [(MK_A, vpt_A, df_chn_A, df_imp_A),
     (MK_B, vpt_B, df_chn_B, df_imp_B)],
    modal_damping=modal_damping)

# --- Coupling -----------------------------------------------------------------
# The VPT sorts its rows by Grouping (1 < 10 < 100): [A ref | A VP | B VP | B ref].
# B picks the VP rows of the outputs, B_f those of the inputs; A minus B.
n_out_A, n_in_A = vpt_A.tu.shape[0], vpt_A.tf.shape[1]
n_out, n_in = n_out_A + vpt_B.tu.shape[0], n_in_A + vpt_B.tf.shape[1]

B = np.zeros((N_IF, n_out))
B[np.arange(N_IF), np.flatnonzero(vpt_A.df_chn["Grouping"] == VP_GROUPING)] = 1.0
B[np.arange(N_IF), n_out_A + np.flatnonzero(vpt_B.df_chn["Grouping"] == VP_GROUPING)] = -1.0

B_f = np.zeros((N_IF, n_in))
B_f[np.arange(N_IF), np.flatnonzero(vpt_A.df_imp["Grouping"] == VP_GROUPING)] = 1.0
B_f[np.arange(N_IF), n_in_A + np.flatnonzero(vpt_B.df_imp["Grouping"] == VP_GROUPING)] = -1.0

out = np.flatnonzero(vpt_A.df_chn["Grouping"] != VP_GROUPING)[0]            # first A reference channel
inp = n_in_A + np.flatnonzero(vpt_B.df_imp["Grouping"] != VP_GROUPING)[0]   # first B reference impact


# --- Joint laws ---------------------------------------------------------------
class CubicSpring(TimeDomainLaw):
    """f = k q + alpha q^3 + c qdot, diagonal on all six VP DoFs (AFT)."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = k, alpha, c

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3 * self.alpha * q ** 2) * np.eye(N_IF)

    def jacobian_qdot(self, q, qdot, tau):
        return self.c * np.eye(N_IF) * np.ones((len(tau), 1, 1))    # (Nt, 6, 6)


class CubicSpringComplexStiffness(ComplexStiffnessLaw):
    """First harmonic of CubicSpring: k* = k + 3/4 alpha a^2 + i omega c."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = k, alpha, c

    def stiffness(self, omega, amplitude):
        return self.k + 3 / 4 * self.alpha * amplitude ** 2 + 1j * omega * self.c

    def derivative_amplitude(self, omega, amplitude):
        return 3 / 2 * self.alpha * amplitude

    def derivative_omega(self, omega, amplitude):
        return 1j * self.c
