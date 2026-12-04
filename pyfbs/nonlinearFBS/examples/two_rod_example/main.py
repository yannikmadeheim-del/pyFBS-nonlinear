"""
Two rods under unilateral contact (sketch: system.png).

Two identical clamped-free FE rods face each other across an initial gap g0. Rod A is
driven harmonically at its tip, rod B is passive and only moves through contact. The
rigid unilateral contact on the relative approach x_r = u_A + u_B is solved with a DLFT
joint without friction DoFs.

Plot: forced response max_t |x_r(t)| together with the linear response without contact.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    FBSProblem, Solver, NewtonSettings, StepLengthControl, FixedScaling,
)

# --- Parameters ------------------------------------------------------------------
PARAMS = ds.RodParams(n_elem=20, F0=25e3)
GAP = 0.2e-3                         # initial gap g0 [m]
EPSILON_REL = 15.0                   # DLFT penalty factor eps / k_rod
HARMONICS = list(range(0, 31))
N_T = 1000                           # time samples per period
OMEGA_LOW_REL, OMEGA_HIGH_REL = 0.8, 1.2     # window as fraction of the first mode omega_1

# --- Substructures, interface, solver --------------------------------------------
setup = ds.TwoRodVibroImpact(PARAMS)
problem = FBSProblem(setup.substructures(), setup.interface(gap=GAP, epsilon=EPSILON_REL * setup.k_rod))
solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=300, tolerance=1e-6, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.001, minimum=1e-10, maximum=0.001, target_iterations=3,
                                       growth=3.0),
                scaling=FixedScaling(frequency_scale=setup.omega_ref))

w_lo, w_hi = OMEGA_LOW_REL * setup.omega_ref, OMEGA_HIGH_REL * setup.omega_ref


def linear_relative(omega):
    """Complex amplitude of x_r without contact, from the modal data."""
    Om, Phi, z = setup.angular_eig_freq, setup.eig_vec, setup.zeta
    Y = Phi @ np.diag(1.0 / (Om ** 2 - omega ** 2 + 2j * z * Om * omega)) @ Phi.T
    return (setup.B @ Y[:, setup.tipA_idx])[0] * setup.F0


# upward sweep from w_lo; the initial guess is the linear response at w_hi
solver.setup(problem)
start = problem.state(w_lo, Q_rel=problem.first_harmonic([[linear_relative(w_hi)]]))
branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start=start, direction=+1,
                             maximum_points=10000)

# --- Relative approach -----------------------------------------------------------
# x_r is the Newton unknown itself
xr_max = [np.abs(problem.time_series(state.Q_rel)[:, 0, 0]).max() for state in branch.states]

omega_lin = np.linspace(w_lo, w_hi, 600)
xr_lin = np.abs([linear_relative(w) for w in omega_lin])

# --- Plot ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(omega_lin, xr_lin, "-.", color="0.45", label="linear, no contact")
ax.plot(branch.omega, xr_max, "k", label="DLFT")
ax.set_xlim(w_lo, w_hi)
ax.set_ylim(0.0, 1.1 * max(xr_lin.max(), max(xr_max)))
ax.axhspan(GAP, ax.get_ylim()[1], color="red", alpha=0.12, label=r"contact regime $x_r \geq g_0$")
ax.set_title("Forced response")
ax.set_xlabel(r"$\omega$ [rad/s]")
ax.set_ylabel(r"$\max_t |x_r(t)|$ [m]")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
