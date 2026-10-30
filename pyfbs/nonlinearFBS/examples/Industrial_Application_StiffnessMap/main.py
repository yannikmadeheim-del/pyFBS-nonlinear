"""
Nonlinear FBS: Subframe + ControlArm, coupled by two rubber bushings with a tabulated
stiffness map.

Both substructures come from Ansys (.full). Each bushing is condensed to one virtual
point with 6 DoF (VPT); the complex dynamic stiffness k*_j(f, a_j) of the rubber mount
acts on the 12 interface DoFs as a diagonal, amplitude-dependent first-harmonic law:

    F_j = k*_j(omega, a_j) Q_rel,j

interpolated by FBS_SystemComplexStiffnessExperimental and solved with ComplexStiffness.

Excitation in y at the virtual point of the ControlArm tip (group 10), solved for several
force levels. Result: first-harmonic amplitude scaled by the force at the three output
sensors on the Subframe (group 20), one figure per sensor with the channels x, y, z.
The linear sheets 'Constant linear' and 'Frequency dependent' of the table are solved once
each and added as one curve: a linear joint gives the same scaled amplitude at every force.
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
# DoF order [ux, uy, uz, rx, ry, rz] in the VP frame; both bushings share freq and
# the number of amplitude levels M.
#   freq       (P,)        table frequencies [Hz]
#   amplitude  (M, 6)      amplitude levels per DoF [mm or rad]
#   K          (P, M, 6)   complex dynamic stiffness k' + i k'' [N/mm or N*mm/rad]
BUSHING_1 = BUSHING_2 = ds.rubber_mount_map()    # both bushings use the same mount

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 1.2, 196.0              # continuation window [Hz]: the full table, 1-200 Hz
HARMONICS = [1]                      # ComplexStiffness is a first-harmonic law
SAMPLE_NUMBER = 37

# excitation amplitudes [N]: above 2 N the torsion of both bushings (rx) leaves the table;
# the table starts at zero amplitude, and 0.09 N reaches its first non-zero level
FORCE_LEVELS = [0.1, 0.2, 0.5, 1.0, 2.0]

LINEAR_STYLES = {"Constant linear": dict(color="k", ls="--"),
                 "Frequency dependent": dict(color="0.45", ls=":")}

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
    system = ds.Subframe_ControlArmStiffnessMap(*stiffness_table, F0=F0,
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
channels = np.concatenate(list(ds.out_full.values()))


def scaled_channel_amplitudes(problem, ss, F0):
    """Channel amplitudes |U| / F0 [mm/N] per continuation point, keyed by channel.

    compute_full_response recovers all channels from the interface gap (Newton unknown).
    """
    u1 = np.array([problem.compute_full_response(four, w).coefficients[0, channels, 0]
                   for four, w in zip(ss.fourier, ss.omega)]) * 2.0 / Nt     # 1st harmonic [mm]
    return dict(zip(channels, np.abs(u1).T / F0))


results = {}                         # F0 -> (f [Hz], scaled channel amplitudes [mm/N])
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

    results[F0] = (f, scaled_channel_amplitudes(problem, ss, F0))

# --- Linear maps --------------------------------------------------------------
linear = {}                          # sheet -> (f [Hz], scaled channel amplitudes [mm/N])
for sheet in ds.LINEAR_SHEETS:
    freq_table = BUSHING_1["freq"]
    problem, ss = solve(ds.flat_table(ds.linear_stiffness(sheet, freq_table), freq_table), 1.0)
    linear[sheet] = (np.asarray(ss.omega) / (2 * np.pi), scaled_channel_amplitudes(problem, ss, 1.0))

# --- Plot ---------------------------------------------------------------------
# continuation order, not sorted: a nonlinear response can fold over
for sensor, channels in ds.out_full.items():
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8), num=f"Sensor {sensor}")
    for ax, channel, name in zip(axes, channels, "xyz"):
        for F0, (f, amplitude) in results.items():
            ax.semilogy(f, amplitude[channel], label=f"{F0:g} N")
        for sheet, (f, amplitude) in linear.items():
            ax.semilogy(f, amplitude[channel], lw=1.2, label=sheet, **LINEAR_STYLES[sheet])
        ax.set_ylabel(fr"$|U_{{{name}}}|\, /\, F_0$  [mm/N]")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_title(f"Output: Sensor {sensor} (Subframe)")
    axes[0].legend(ncol=4, fontsize="small")
    axes[-1].set_xlabel("f [Hz]")
    axes[-1].set_xlim(F_LO, F_HI)
    fig.tight_layout()
plt.show()
