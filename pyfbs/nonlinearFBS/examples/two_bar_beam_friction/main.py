"""
Two bar+beam elements with normal contact and dry friction (sketch: system.png).

Each cantilever bar+beam element is one substructure. They are coupled at their tips
by rigid unilateral normal contact (DLFT) and regularized Coulomb friction (AFT),
solved together by one DLFT joint. The static clamping force P5 keeps the contact
closed over the whole period.

Plot: (a) minimum gap min_t h(t) and (b) tangential sliding max_t |x_T(t)| over the
excitation frequency; (c) normal force and (d) friction force over one period at the
resonance.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import FBSProblem, Solver, NewtonSettings, StepLengthControl

# --- Parameters ------------------------------------------------------------------
PARAMS = ds.BarBeamParams(P1=0.02, P2=0.02, P5=0.05)
EPSILON = 5.0                        # DLFT penalty factor
HARMONICS = list(range(0, 26))       # harmonic 0 required: the contact force has a mean
N_T = 1000                           # time samples per period
W_LO, W_HI = 0.5, 2.0                # continuation window [rad/s]

# --- Substructures, interface, solver --------------------------------------------
setup = ds.BarBeamDLFT(PARAMS)
problem = FBSProblem(setup.substructures(), setup.interface(epsilon=EPSILON))
solver = Solver(harmonics=HARMONICS, n_time_samples=N_T,
                newton=NewtonSettings(maximum_iterations=300, tolerance=1e-8, jacobian_update_frequency=1),
                step=StepLengthControl(initial=0.01, minimum=1e-9, maximum=0.05, target_iterations=4))

# initial guess: contact-free response at W_LO, clipped at the gap
solver.setup(problem)
x_free = problem.time_series(problem.free_relative_response(W_LO))
x_free[:, 0, 0] = np.minimum(x_free[:, 0, 0], PARAMS.eps)
start = problem.state(W_LO, Q_rel=problem.coefficients(x_free))

# upward sweep
branch = solver.continuation(problem, omega_range=(W_LO, W_HI), start=start, direction=+1,
                             maximum_points=50000)

# --- Time signals ----------------------------------------------------------------
omega = branch.omega
h_min, slide_max, q1_max = [], [], []
for state in branch.states:
    x_rel = problem.time_series(state.Q_rel)                # [x_N, x_T] = [q5 - q2, q1 - q4]
    q1 = problem.time_series(problem.full_response(state, dofs=[ds.Q1]))
    h_min.append(PARAMS.eps - x_rel[:, 0, 0].max())        # gap function h = eps - x_N
    slide_max.append(np.abs(x_rel[:, 1, 0]).max())
    q1_max.append(np.abs(q1).max())

# contact forces at the resonance (peak of the axial tip response q1), as converged by DLFT
i_star = int(np.argmax(q1_max))
forces = problem.time_series(problem.interface_force(branch.states[i_star]))
f_N, f_T = forces[:, 0, 0], forces[:, 1, 0]
t = np.arange(N_T) / N_T

# --- Plot ------------------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(7, 9))
for ax, y, title, ylabel in [(axes[0], h_min, "(a) Gap function", r"$\min_t h(t)$"),
                             (axes[1], slide_max, "(b) Tangential sliding",
                              r"$\max_t |x_T(t)|$")]:
    ax.plot(omega, y, "k")
    ax.plot(omega[i_star], y[i_star], "ko", markersize=4)
    ax.axvline(omega[i_star], color="0.45", linestyle="--", linewidth=1.0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\omega$ [rad/s]")
    ax.set_xlim(W_LO, W_HI)

for ax, y, title, ylabel in [(axes[2], f_N, rf"(c) Normal force at $\omega$ = {omega[i_star]:.4f}",
                              r"$f^N(t)$"),
                             (axes[3], f_T, "(d) Friction force", r"$f^F(t)$")]:
    ax.plot(t, y, "k")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$t / T$")
    ax.set_xlim(0.0, 1.0)

for ax in axes:
    ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
