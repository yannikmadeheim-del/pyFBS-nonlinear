"""
Nonlinear FBS: Subframe + ControlArm, coupled by two rubber bushings with a tabulated
stiffness map.

Both substructures come from Ansys (.full). Each bushing is condensed to one virtual
point with 6 DoF (VPT); the complex dynamic stiffness k*_j(f, a_j) of the rubber mount
acts on the 12 interface DoFs as a diagonal, amplitude-dependent first-harmonic law:

    F_j = k*_j(omega, a_j) Q_rel,j

interpolated by ComplexStiffnessTable and solved with a ComplexStiffnessJoint.

Excitation along F_DIR at the virtual point of the ControlArm tip (group 10), solved for several
force levels. The linear sheets 'Constant linear' and 'Frequency dependent' of the table are
solved once each: a linear joint gives the same scaled response at every force.
Result: first-harmonic amplitude scaled by the force, one figure per entry of PLOTS.
Units as in the FE model: mm, N, rad.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import FBSProblem, Substructures, Solver, NewtonSettings, StepLengthControl

# --- Bushing stiffness maps ---------------------------------------------------
# Workbook of each bushing, in the layout of ds.MOUNT_XLSX. For another layout, build the
# dicts BUSHING_1 and BUSHING_2 yourself:
# DoF order [ux, uy, uz, rx, ry, rz] in the VP frame; both bushings share freq and
# the number of amplitude levels M.
#   freq       (P,)        table frequencies [Hz]
#   amplitude  (M, 6)      amplitude levels per DoF [mm or rad]
#   K          (P, M, 6)   complex dynamic stiffness k' + i k'' [N/mm or N*mm/rad]
TABLE_1 = TABLE_2 = ds.MOUNT_XLSX                # both bushings use the same mount
BUSHING_1, BUSHING_2 = ds.rubber_mount_map(TABLE_1), ds.rubber_mount_map(TABLE_2)
LINEAR_MAPS = list(ds.LINEAR_SHEETS)             # linear sheets to solve, [] for none

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 1.2, 196.0              # continuation window [Hz]
HARMONICS = [1]                      # the complex stiffness is a first-harmonic law
N_T = 37                             # time samples per period
FORCE_LEVELS = [0.1, 0.2, 0.5, 1.0, 2.0]   # excitation amplitudes F0 [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length

PLOTS = {f"Sensor {sensor}": [f"Subframe Sensor {sensor} {axis}" for axis in "xyz"]
         for sensor in ("left", "middle", "right")}

LINEAR_STYLES = {"Constant linear": dict(color="k", ls="--", lw=1.2),
                 "Frequency dependent": dict(color="0.45", ls=":", lw=1.2)}

# --- Stiffness table ----------------------------------------------------------
table = ds.stiffness_map(BUSHING_1, BUSHING_2)
omega_grid, amplitude_grid, _ = table
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI

# the last continuation point lies just outside the window, so the table needs a margin
if not (omega_grid[0] <= 0.98 * w_lo and 1.02 * w_hi <= omega_grid[-1]):
    raise ValueError(f"the window [{F_LO}, {F_HI}] Hz plus a 2 % margin must lie inside the "
                     f"table range [{omega_grid[0] / (2 * np.pi):.4g}, "
                     f"{omega_grid[-1] / (2 * np.pi):.4g}] Hz")

# --- Problem and solver -------------------------------------------------------
solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=0.5, target_iterations=3))


def solve(stiffness_table, F0):
    """Upward sweep from w_lo to w_hi at one excitation amplitude F0 [N].

    :param stiffness_table: omega_grid, amplitude_grid, K_table of the joint
    :param F0: excitation amplitude [N]
    :return: Branch
    """
    problem = FBSProblem(Substructures(ds.provider, excitation=ds.excitation(F0, F_DIR)),
                         ds.interface(stiffness_table))
    return solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=+1,
                               maximum_points=50000, verbose=False)


curves = {}                          # label -> (f [Hz], scaled response)
print("F0 [N]   largest amplitude / largest tabulated level   DoF   f [Hz]")
for F0 in FORCE_LEVELS:
    branch = solve(table, F0)

    # --- Interface amplitudes -------------------------------------------------
    # amplitudes above the largest tabulated level stop the continuation
    a = np.abs(branch.Q_rel(harmonic=1))
    ratio = a / amplitude_grid[-1]
    i_point, j_dof = np.unravel_index(np.argmax(ratio), ratio.shape)
    f = branch.omega / (2 * np.pi)
    print(f"{F0:6.2f}   {ratio[i_point, j_dof]:43.3f}   {j_dof:3d}   {f[i_point]:6.1f}")

    # complex first-harmonic response U / F0 of all channels, recovered from the interface gap
    curves[f"{F0:g} N"] = (f, branch.response(harmonic=1) / F0)

# --- Linear maps --------------------------------------------------------------
for sheet in LINEAR_MAPS:
    freq_table = BUSHING_1["freq"]
    K_linear = ds.linear_stiffness(sheet, freq_table, TABLE_1, TABLE_2)
    branch = solve(ds.flat_table(K_linear, freq_table), 1.0)
    curves[sheet] = (branch.omega / (2 * np.pi), branch.response(harmonic=1))

# --- Plot ---------------------------------------------------------------------
row = {str(name): i for i, name in enumerate(ds.channel_names)}

# continuation order, not sorted: a nonlinear response can fold over
for figure, names in PLOTS.items():
    fig, axes = plt.subplots(len(names), 1, sharex=True, figsize=(8, 8), num=figure, squeeze=False)
    axes = axes[:, 0]
    for ax, name in zip(axes, names):
        for label, (f, U) in curves.items():
            ax.semilogy(f, np.abs(U[:, row[name]]), label=label, **LINEAR_STYLES.get(label, {}))
        ax.set_title(name, fontsize="medium")
        ax.set_ylabel(r"$|U|\, /\, F_0$  [mm/N]")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(ncol=4, fontsize="small")
    axes[-1].set_xlabel("f [Hz]")
    axes[-1].set_xlim(F_LO, F_HI)
    fig.tight_layout()
plt.show()
