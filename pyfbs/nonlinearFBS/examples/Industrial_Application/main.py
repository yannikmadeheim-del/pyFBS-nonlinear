"""
Nonlinear FBS: Subframe + ControlArm, coupled by two rubber bushings.

Both substructures come from Ansys (.full). Each bushing is condensed to one virtual
point with 6 DoF (VPT), so the bushing law acts on 12 interface DoFs:

    f = k u + c v + alpha u^3 + beta v^3        (diagonal, per DoF)

Excitation: force on the ControlArm virtual point (group 10) along F_DIR, response at the
sensor on the Subframe (group 20). Result: first-harmonic accelerance for the sensor channels x, y, z.
Units as in the FE model: mm, N.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    ExperimentalFRF, Substructures, HarmonicForce, Interface, AFTJoint, FBSProblem,
    Solver, NewtonSettings, StepLengthControl,
)

# --- Parameters ------------------------------------------------------------------
F_LO, F_HI = 5.0, 1000.0             # continuation window [Hz]
HARMONICS = [1, 3, 5, 7, 9]
N_T = 37                             # time samples per period

# bushing parameters in SI; ds.bushing_parameters_from_si converts them to mm
K_TRANS, K_ROT = 2e5, 1e2                # N/m, N*m/rad
C_TRANS, C_ROT = 4e2, 2e-1               # N*s/m, N*m*s/rad
ALPHA_TRANS, ALPHA_ROT = -5e9, -5e2      # N/m^3, N*m/rad^3
BETA_TRANS, BETA_ROT = 1e3, 1e-3         # N*s^3/m^3, N*m*s^3/rad^3

F0 = 1000.0                          # excitation amplitude [N]
F_DIR = (-0.05350373458516386, -0.9486340478194893, 0.3118185268758923)   # VP force direction, global axes (old impact)
OUT_CH = {"x": 12, "y": 13, "z": 14}     # output sensor channels (Subframe, group 20)

# --- Substructures, interface, solver --------------------------------------------
bushing = ds.bushing_parameters_from_si(K_TRANS, K_ROT, C_TRANS, C_ROT,
                                        ALPHA_TRANS, ALPHA_ROT, BETA_TRANS, BETA_ROT)
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI

substructures = Substructures(ExperimentalFRF(ds.omega, ds.Y),
                              excitation=HarmonicForce(dofs=ds.inp_vp + np.arange(3),
                                                       amplitude=F0 * np.asarray(F_DIR, float)))
interface = Interface(ds.Bc, B_f=ds.Bf, joints=[AFTJoint(ds.BushingLaw(**bushing))])
problem = FBSProblem(substructures, interface)
solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=10, target_iterations=3, growth=3))

# downward sweep: zero start at w_hi
branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=-1,
                             maximum_points=10000)

# --- Output sensor ---------------------------------------------------------------
# the response recovers all channels from the interface gap (Newton unknown)
omega = branch.omega
u1 = branch.response(dofs=list(OUT_CH.values()), harmonic=1)              # 1st harmonic [mm]
accelerance = omega[:, None] ** 2 * u1 * 1e-3 / F0                         # [m/s^2/N]

# --- Plot ------------------------------------------------------------------------
# continuation order, not sorted: a nonlinear response can fold over
fig, ax = plt.subplots(figsize=(8, 5))
for j, name in enumerate(OUT_CH):
    ax.semilogy(omega / (2 * np.pi), np.abs(accelerance[:, j]), label=name)
ax.set_title("Accelerance: excitation ControlArm -> sensor Subframe")
ax.set_xlabel("f [Hz]")
ax.set_ylabel(r"$|\omega^2 Q_{1}\, /\, F_0|$  [m s$^{-2}$ N$^{-1}$]")
ax.set_xlim(F_LO, F_HI)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
