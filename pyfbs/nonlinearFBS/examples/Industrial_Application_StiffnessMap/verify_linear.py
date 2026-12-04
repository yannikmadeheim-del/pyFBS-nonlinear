"""
Linear verification of the stiffness-map example against a direct solve.

The sheets 'Constant linear' (k*_j) and 'Frequency dependent' (k*_j(f)) of the rubber
mount table are written into a table that is flat in amplitude, so the joint is linear.
The same system then has an exact reference at every frequency, without continuation
or Newton iterations:

    Q_rel = (I + Bc Y Bf^T K*)^-1 Bc Y F
    U     = Y (F - Bf^T K* Q_rel)

Both solutions must agree at the output sensor channels, and |U| / F0 must not depend
on the force. Excitation, sensors and window as in main.py. Units: mm, N, rad.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

import dynamical_system as ds
from pyfbs.nonlinearFBS import FBSProblem, Substructures, Solver, NewtonSettings, StepLengthControl

F_LO, F_HI = 1.2, 196.0              # continuation window [Hz]
HARMONICS = [1]                      # the complex stiffness is a first-harmonic law
N_T = 37                             # time samples per period
FORCE_LEVELS = [1.0, 100.0]          # excitation amplitudes [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length

freq_table = ds.rubber_mount_map()["freq"]
omega_table = 2 * np.pi * freq_table
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI

channels = np.concatenate(list(ds.out_full.values()))
channel_names = ds.vpt_SF.df_chn.Name.iloc[channels].tolist()

solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=1.0, target_iterations=3))


def continuation(F0, K):
    """Downward sweep on a table flat in amplitude.

    :param F0: excitation amplitude [N]
    :param K: complex stiffness, shape (P, 12)
    :return: omega (N,) [rad/s], first-harmonic channel response (N, 9) [mm]
    """
    problem = FBSProblem(Substructures(ds.provider, excitation=ds.excitation(F0, F_DIR)),
                         ds.interface(ds.flat_table(K, freq_table)))
    branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=-1,
                                 maximum_points=50000, verbose=False)
    return branch.omega, branch.response(dofs=channels, harmonic=1)


def direct_solve(omega, F0, K):
    """Exact linear solution at the given frequencies.

    :param omega: frequencies (N,) [rad/s]
    :param F0: excitation amplitude [N]
    :param K: complex stiffness, shape (P, 12)
    :return: first-harmonic channel response (N, 9) [mm]
    """
    K_spline = CubicSpline(omega_table, K, axis=0)
    F = np.zeros((ds.N_in, 1))
    F[ds.inp_vp:ds.inp_vp + 3, 0] = F0 * np.asarray(F_DIR)
    u1 = np.empty((len(omega), len(channels)), dtype=complex)
    out_dofs, in_dofs = np.arange(ds.N_out), np.arange(ds.N_in)
    for i, w in enumerate(omega):
        Y = ds.provider.frf(w, [1], out_dofs, in_dofs)[0]
        K_star = np.diag(K_spline(w))
        Q = np.linalg.solve(np.eye(ds.N_IF) + ds.Bc @ Y @ ds.Bf.T @ K_star, ds.Bc @ Y @ F)
        u1[i] = (Y @ (F - ds.Bf.T @ K_star @ Q))[channels, 0]
    return u1


fig, axes = plt.subplots(len(ds.LINEAR_SHEETS), 1, sharex=True, figsize=(8, 7),
                         num="Linear verification")
i_plot = channel_names.index("Sensor middle y")

for ax, sheet in zip(axes, ds.LINEAR_SHEETS):
    K = ds.linear_stiffness(sheet, freq_table)
    print(f"\n{sheet}")
    for F0 in FORCE_LEVELS:
        omega, u1 = continuation(F0, K)
        reference = direct_solve(omega, F0, K)
        error = np.abs(u1 - reference) / np.abs(reference)    # includes the phase
        print(f"  F0 = {F0:g} N, {len(omega)} points, largest relative error per channel:")
        for name, e in zip(channel_names, error.max(axis=0)):
            print(f"    {name:17s} {e:.2e}")
        print(f"    median over all channels {np.median(error):.2e}")

        if F0 == FORCE_LEVELS[0]:
            f = omega / (2 * np.pi)
            ax.semilogy(f, np.abs(reference[:, i_plot]) / F0, "k", lw=3, alpha=0.3, label="direct solve")
            ax.semilogy(f, np.abs(u1[:, i_plot]) / F0, "C3--", lw=1, label="continuation")
    ax.set_title(f"{sheet}: Sensor middle y")
    ax.set_ylabel(r"$|U_{1}|\, /\, F_0$  [mm/N]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("f [Hz]")
axes[-1].set_xlim(F_LO, F_HI)
fig.tight_layout()
plt.show()
