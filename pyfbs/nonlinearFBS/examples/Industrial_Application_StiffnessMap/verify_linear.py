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
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    Fourier, FourierOmegaPoint, FBSProblem, ExperimentalFRF, ComplexStiffness,
    HarmonicBalanceMethod, ArcLengthParameterization, TangentPredictorBordered,
)

F_LO, F_HI = 1.2, 196.0              # continuation window [Hz]
HARMONICS = [1]                      # ComplexStiffness is a first-harmonic law
SAMPLE_NUMBER = 37
FORCE_LEVELS = [1.0, 100.0]          # excitation amplitudes [N]

N_LEVELS = 4                         # fewest amplitude levels the table accepts
A_MAX = 1e3                          # largest level [mm or rad]: never reached

freq_table = ds.rubber_mount_map()["freq"]
omega_table = 2 * np.pi * freq_table
amplitude_table = np.tile(np.linspace(0.0, A_MAX, N_LEVELS)[:, None], (1, ds.N_IF))
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI

channels = np.concatenate(list(ds.out_full.values()))
channel_names = ds.vpt_SF.df_chn.Name.iloc[channels].tolist()

provider = ExperimentalFRF(ds.omega, ds.Y)
Y_spline = CubicSpline(ds.omega, ds.Y, axis=0)       # the reference interpolates Y on its own
HarmonicBalanceMethod.update_dependencies(HARMONICS, SAMPLE_NUMBER)   # before FBSProblem


def linear_stiffness(sheet, header):
    """Stiffness of a linear sheet on the frequency grid of the table.

    :param sheet: sheet name in the rubber mount workbook
    :param header: row of the column names
    :return: complex stiffness in VP order for both bushings, shape (P, 12)
    """
    df = pd.read_excel(ds.MOUNT_XLSX, sheet_name=sheet, header=header)
    K = []
    for dof in ds.MOUNT_DOFS:
        rows = df[df["Direction"] == dof]
        scale = ds.M_TO_MM if dof.startswith("r") else 1.0
        K.append((rows["Storage stiffness K'"] + 1j * rows["Loss stiffness K''"]).to_numpy() * scale)
    K = np.broadcast_to(np.array(K).T, (len(freq_table), len(ds.MOUNT_DOFS)))
    return np.hstack((K, K))


def continuation(F0, K):
    """Downward sweep through the same path as main.py, on a table flat in amplitude.

    :param F0: excitation amplitude [N]
    :param K: complex stiffness, shape (P, 12)
    :return: omega (N,) [rad/s], first-harmonic channel response (N, 9) [mm]
    """
    K_table = np.repeat(K[:, None, :], N_LEVELS, axis=1)
    system = ds.Subframe_ControlArmStiffnessMap(omega_table, amplitude_table, K_table,
                                                F0=F0, sample_number=SAMPLE_NUMBER)
    problem = FBSProblem(system, provider, ComplexStiffness())
    solver = HarmonicBalanceMethod(harmonics=HARMONICS, freq_domain_ode=problem,
                                   corrector_parameterization=ArcLengthParameterization,
                                   predictor=TangentPredictorBordered)

    ig = FourierOmegaPoint.zero_amplitude(dimension=ds.N_IF, omega=w_hi)
    rd = FourierOmegaPoint.new_from_first_harmonic(np.zeros((ds.N_IF, 1), complex), omega=-1.0)
    ss = solver.solve_and_continue(
        initial_guess=ig, initial_reference_direction=rd,
        maximum_number_of_solutions=50000,
        angular_frequency_range=[w_lo, w_hi],
        solver_kwargs={"maximum_iterations": 200, "absolute_tolerance": 1e-8},
        step_length_adaptation_kwargs={"base": 2.0, "initial_step_length": 0.01,
                                       "maximum_step_length": 1.0,
                                       "minimum_step_length": 1e-6,
                                       "goal_number_of_iterations": 3},
        jacobian_update_frequency=1, verbose=False)

    Nt = Fourier.number_of_time_samples
    u1 = np.array([problem.compute_full_response(four, w).coefficients[0, channels, 0]
                   for four, w in zip(ss.fourier, ss.omega)]) * 2.0 / Nt
    return np.asarray(ss.omega), u1


def direct_solve(omega, F0, K):
    """Exact linear solution at the given frequencies.

    :param omega: frequencies (N,) [rad/s]
    :param F0: excitation amplitude [N]
    :param K: complex stiffness, shape (P, 12)
    :return: first-harmonic channel response (N, 9) [mm]
    """
    K_spline = CubicSpline(omega_table, K, axis=0)
    F = np.zeros((ds.N_in, 1))
    F[ds.inp_full, 0] = F0
    u1 = np.empty((len(omega), len(channels)), dtype=complex)
    for i, w in enumerate(omega):
        Y = Y_spline(w)
        K_star = np.diag(K_spline(w))
        Q = np.linalg.solve(np.eye(ds.N_IF) + ds.Bc @ Y @ ds.Bf.T @ K_star, ds.Bc @ Y @ F)
        u1[i] = (Y @ (F - ds.Bf.T @ K_star @ Q))[channels, 0]
    return u1


SHEETS = {"Constant linear": 7, "Frequency dependent": 6}
fig, axes = plt.subplots(len(SHEETS), 1, sharex=True, figsize=(8, 7), num="Linear verification")
i_plot = channel_names.index("Sensor middle y")

for ax, (sheet, header) in zip(axes, SHEETS.items()):
    K = linear_stiffness(sheet, header)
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
