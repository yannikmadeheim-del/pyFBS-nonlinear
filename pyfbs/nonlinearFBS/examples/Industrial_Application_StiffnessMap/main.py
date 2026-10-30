"""
Nonlinear FBS: Subframe + ControlArm, coupled by two rubber bushings with a tabulated
stiffness map.

Both substructures come from Ansys (.full). Each bushing is condensed to one virtual
point with 6 DoF (VPT); the complex dynamic stiffness k*_j(f, a_j) of the rubber mount
acts on the 12 interface DoFs as a diagonal, amplitude-dependent first-harmonic law:

    F_j = k*_j(omega, a_j) Q_rel,j

interpolated by FBS_SystemComplexStiffnessExperimental and solved with ComplexStiffness.

Excitation along F_DIR at the virtual point of the ControlArm tip (group 10), solved for several
force levels. The linear sheets 'Constant linear' and 'Frequency dependent' of the table are
solved once each: a linear joint gives the same scaled response at every force.
Result: first-harmonic amplitude scaled by the force, one figure per entry of PLOTS.
Units as in the FE model: mm, N, rad.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    Fourier, FourierOmegaPoint, FBSProblem, ComplexStiffness,
    HarmonicBalanceMethod, ArcLengthParameterization, TangentPredictorBordered,
)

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
HARMONICS = [1]                      # ComplexStiffness is a first-harmonic law
SAMPLE_NUMBER = 37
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

# --- System and solver --------------------------------------------------------
HarmonicBalanceMethod.update_dependencies(HARMONICS, SAMPLE_NUMBER)   # before FBSProblem


def solve(stiffness_table, F0):
    """Upward sweep from w_lo to w_hi at one excitation amplitude F0 [N].

    :param stiffness_table: omega_grid, amplitude_grid, K_table of the joint
    :param F0: excitation amplitude [N]
    :return: FBSProblem, solution set
    """
    system = ds.Subframe_ControlArmStiffnessMap(*stiffness_table, F0=F0, F_dir=F_DIR,
                                                sample_number=SAMPLE_NUMBER)
    problem = FBSProblem(system, ds.provider, ComplexStiffness())
    solver = HarmonicBalanceMethod(harmonics=HARMONICS, freq_domain_ode=problem,
                                   corrector_parameterization=ArcLengthParameterization,
                                   predictor=TangentPredictorBordered)

    # reference direction omega = +1: sweep upward
    ig = FourierOmegaPoint.zero_amplitude(dimension=ds.N_IF, omega=w_lo)
    rd = FourierOmegaPoint.new_from_first_harmonic(np.zeros((ds.N_IF, 1), complex), omega=1.0)

    ss = solver.solve_and_continue(
        initial_guess=ig, initial_reference_direction=rd,
        maximum_number_of_solutions=50000,
        angular_frequency_range=[w_lo, w_hi],
        solver_kwargs={"maximum_iterations": 200, "absolute_tolerance": 1e-8},
        step_length_adaptation_kwargs={"base": 2.0, "initial_step_length": 0.01,
                                       "maximum_step_length": 0.5,
                                       "minimum_step_length": 1e-6,
                                       "goal_number_of_iterations": 3},
        jacobian_update_frequency=1, verbose=False)
    return problem, ss


Nt = Fourier.number_of_time_samples


def scaled_response(problem, ss, F0):
    """Complex first-harmonic response U / F0 of all channels, shape (points, N_out).

    compute_full_response recovers all channels from the interface gap (Newton unknown).
    """
    u1 = np.array([problem.compute_full_response(four, w).coefficients[0, :, 0]
                   for four, w in zip(ss.fourier, ss.omega)]) * 2.0 / Nt     # 1st harmonic [mm]
    return u1 / F0


curves = {}                          # label -> (f [Hz], scaled response)
print("F0 [N]   largest amplitude / largest tabulated level   DoF   f [Hz]")
for F0 in FORCE_LEVELS:
    problem, ss = solve(table, F0)

    # --- Interface amplitudes -------------------------------------------------
    # amplitudes above the largest tabulated level stop the continuation
    a = np.array([2.0 / Nt * np.abs(four.coefficients[0, :, 0]) for four in ss.fourier])
    ratio = a / amplitude_grid[-1]
    i_point, j_dof = np.unravel_index(np.argmax(ratio), ratio.shape)
    f = np.asarray(ss.omega) / (2 * np.pi)
    print(f"{F0:6.2f}   {ratio[i_point, j_dof]:43.3f}   {j_dof:3d}   {f[i_point]:6.1f}")

    curves[f"{F0:g} N"] = (f, scaled_response(problem, ss, F0))

# --- Linear maps --------------------------------------------------------------
for sheet in LINEAR_MAPS:
    freq_table = BUSHING_1["freq"]
    K_linear = ds.linear_stiffness(sheet, freq_table, TABLE_1, TABLE_2)
    problem, ss = solve(ds.flat_table(K_linear, freq_table), 1.0)
    curves[sheet] = (np.asarray(ss.omega) / (2 * np.pi), scaled_response(problem, ss, 1.0))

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
