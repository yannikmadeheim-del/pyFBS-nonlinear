"""
pyFBS lab testbench A + B, coupled on the 6-DoF virtual-point gap

    q_rel = Bc u = VP_A - VP_B

by one polynomial joint law on all six DoFs:

    f = k q_rel + alpha q_rel^3 + c qdot_rel + beta qdot_rel^3

evaluated by AFT. (A DLFT joint with this law and without normal and friction DoFs is
the same joint: its force is then the AFT part alone.)
Units: m, N, rad, s.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

import pyfbs
from pyfbs.nonlinearFBS import TimeDomainLaw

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
xlsx = LAB / "Measurements" / "coupling_example.xlsx"

# --- Substructures ------------------------------------------------------------
N_IF = 6                 # [ux, uy, uz, rx, ry, rz]
no_modes = 100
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

# --- Virtual points -----------------------------------------------------------
# Tu/Tf are built in the constructor; the modal provider needs nothing else.
vpt_A = pyfbs.interface.VPT(df_chn_A, df_imp_A, df_vp, df_vpref)
vpt_B = pyfbs.interface.VPT(df_chn_B, df_imp_B, df_vp, df_vpref)

nA, nB = vpt_A.tu.shape[0], vpt_B.tu.shape[0]
N = nA + nB

# --- Experimental FRF (optional) ----------------------------------------------
# The spline is evaluated at h*omega, so the grid must reach max(harmonics)*f_hi;
# np.arange excludes the end point, hence + f_resolution.
# f_resolution = 0.1
# f_end = 7 * 500.0 * 1.02 + f_resolution
# MK_A.frf_synth(df_chn_A, df_imp_A, f_start=0, f_end=f_end,
#                f_resolution=f_resolution, modal_damping=modal_damping)
# MK_B.frf_synth(df_chn_B, df_imp_B, f_start=0, f_end=f_end,
#                f_resolution=f_resolution, modal_damping=modal_damping)
# vpt_A.apply_vpt(MK_A.freq, MK_A.frf)
# vpt_B.apply_vpt(MK_B.freq, MK_B.frf)
#
# omega = 2 * np.pi * MK_A.freq
# Y = np.zeros((len(omega), N, N), dtype=complex)
# Y[:, :nA, :nA] = vpt_A.frf
# Y[:, nA:, nA:] = vpt_B.frf

# --- Coupling -----------------------------------------------------------------
# VP DoFs are sorted by grouping (1 < 10 < 100):
# [A ref | A interface (6) | B interface (6) | B ref]
Bc = np.zeros((N_IF, N))
Bc[np.arange(N_IF), np.arange(nA - N_IF, nA)] = 1.0
Bc[np.arange(N_IF), np.arange(nA, nA + N_IF)] = -1.0

out_full = 0                 # first A reference DoF
inp_full = nA + N_IF         # first B reference DoF


class TestbenchLaw(TimeDomainLaw):
    """f = k q + alpha q^3 + c qdot + beta qdot^3, diagonal on all six VP DoFs."""

    def __init__(self, k, alpha, c, beta):
        self.k, self.alpha, self.c, self.beta = k, alpha, c, beta

    def force(self, q, qdot, tau):
        return (self.k * q + self.alpha * q ** 3
                + self.c * qdot + self.beta * qdot ** 3)

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3 * self.alpha * q ** 2) * np.eye(N_IF)

    def jacobian_qdot(self, q, qdot, tau):
        return (self.c + 3 * self.beta * qdot ** 2) * np.eye(N_IF)
