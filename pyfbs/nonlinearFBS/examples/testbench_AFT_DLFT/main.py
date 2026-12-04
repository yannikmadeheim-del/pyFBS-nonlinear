"""
Nonlinear FBS of the lab testbench A + B with a polynomial joint law (AFT).

Excitation at the first B reference DoF. The result is |H1| of the interface gap
q_rel, rebuilt from the recovered physical DoFs.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    NumericalFRF, Substructures, HarmonicForce, Interface, AFTJoint, FBSProblem,
    Solver, NewtonSettings, StepLengthControl,
)
# from pyfbs.nonlinearFBS import ExperimentalFRF

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 1.0, 500.0      # continuation window [Hz]
HARMONICS = [1, 3, 5, 7]
N_T = 256                    # time samples per period

K, ALPHA = 1.0e6, 1.0e8      # N/m, N/m^3
C, BETA = 0.5, 0.0           # N*s/m, N*s^3/m^3
F0 = 200.0                   # N

# --- Substructures ------------------------------------------------------------
provider = NumericalFRF.from_substructures(
    [(ds.MK_A, ds.vpt_A, ds.df_chn_A, ds.df_imp_A),
     (ds.MK_B, ds.vpt_B, ds.df_chn_B, ds.df_imp_B)],
    modal_damping=ds.modal_damping)
# provider = ExperimentalFRF(ds.omega, ds.Y)
substructures = Substructures(provider, excitation=HarmonicForce(dofs=[ds.inp_full], amplitude=F0))

# --- Interface: the joint law on all six VP DoFs ---------------------------------
interface = Interface(ds.Bc, joints=[AFTJoint(ds.TestbenchLaw(K, ALPHA, C, BETA))])

# --- Problem and solver -------------------------------------------------------
# R_n = Q_n^rel + B Y(n omega) B^T Lambda_n(Q^rel) - B Y(n omega) F_n^ext = 0
problem = FBSProblem(substructures, interface)
solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=5.0, target_iterations=3))

# downward sweep: zero start at w_hi
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI
branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=-1,
                             maximum_points=50000)
print(branch.summary())

# --- Physical DoFs ------------------------------------------------------------
f_sol = branch.omega / (2 * np.pi)
q_rel = branch.response(harmonic=1) @ ds.Bc.T            # physical H1 of the gap, (points, 6)

# --- Plot ---------------------------------------------------------------------
fig, (ax_t, ax_r) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
for j, name in enumerate(["ux", "uy", "uz"]):
    ax_t.semilogy(f_sol, np.abs(q_rel[:, j]), label=name)
for j, name in enumerate(["rx", "ry", "rz"], start=3):
    ax_r.semilogy(f_sol, np.abs(q_rel[:, j]), label=name)
ax_t.set_ylabel(r"$|Q^{\mathrm{rel}}_{1,j}|$ [m]")
ax_r.set_ylabel(r"$|Q^{\mathrm{rel}}_{1,j}|$ [rad]")
ax_r.set_xlabel("f [Hz]")
ax_r.set_xlim(F_LO, F_HI)
for ax in (ax_t, ax_r):
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
fig.tight_layout()
plt.show()
