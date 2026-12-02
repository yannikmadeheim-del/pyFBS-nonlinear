"""
Nonlinear substructure rigidly coupled to a linear one (see dynamical_system.py).

FBSProblem_inc_rigid with an amplitude-dependent substructure: the amplitude a
at the control DoF A0 is an unknown of the continuation, next to the rigid
Lagrange multipliers. Both interface pairs are rigid, so no interface method
is needed.

Plot: amplitude at A0 over omega, nonlinear and linear (alpha = 0).
"""
import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    FBSProblem_inc_rigid, HarmonicBalanceMethod, ArcLengthParameterization, TangentPredictorBordered,
)

HARMONICS = [1]

system = ds.RigidDuffingCoupling()
HarmonicBalanceMethod.update_dependencies(HARMONICS, system.sample_number)   # before the problems
problem = FBSProblem_inc_rigid(system, system.provider(), method=None, rigid_pairs=[0, 1])
linear = FBSProblem_inc_rigid(system, system.provider(alpha=0.0), method=None, rigid_pairs=[0, 1])

# linear response: one linear solve per frequency; it also locates the first resonance of the
# coupled system, which lies well above omega_ref (first eigenfrequency of A alone)
omega_grid = np.linspace(0.2, 6.0, 4000) * system.omega_ref
a_linear = np.array([linear.linear_initialization(w).amplitudes[0] for w in omega_grid])
w_peak = omega_grid[np.argmax(a_linear)]
w_lo, w_hi = 0.7 * w_peak, 1.6 * w_peak

solver = HarmonicBalanceMethod(harmonics=HARMONICS, freq_domain_ode=problem,
                               corrector_parameterization=ArcLengthParameterization,
                               predictor=TangentPredictorBordered)
ss = solver.solve_and_continue(
    initial_guess=problem.linear_initialization(w_lo),
    maximum_number_of_solutions=3000,
    angular_frequency_range=[w_lo, w_hi],
    solver_kwargs={"maximum_iterations": 30, "absolute_tolerance": 1e-9},
    step_length_adaptation_kwargs={"base": 2.0, "initial_step_length": 0.2,
                                   "maximum_step_length": 0.5, "minimum_step_length": 1e-6,
                                   "goal_number_of_iterations": 4},
    continuation_coordinate_scaling="auto", verbose=True)

fig, ax = plt.subplots(figsize=(8, 4.5))
window = (omega_grid >= w_lo) & (omega_grid <= w_hi)
ax.plot(omega_grid[window], a_linear[window], "-.", color="0.45", label=r"linear ($\alpha = 0$)")
ax.plot(ss.omega, [amplitudes[0] for amplitudes in ss.amplitudes], "k", label="amplitude-dependent A")
ax.set_xlabel(r"$\omega$ [rad/s]")
ax.set_ylabel(r"amplitude at A0, $a$ [m]")
ax.set_title("Duffing substructure rigidly coupled to a linear substructure")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
