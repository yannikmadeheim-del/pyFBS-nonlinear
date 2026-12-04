"""
Nonlinear substructure rigidly coupled to a linear one (see dynamical_system.py).

An amplitude-dependent substructure: the amplitude a at the control DoF A0 is an
unknown of the continuation, next to the rigid Lagrange multipliers. Both interface
pairs are rigid, so the interface has no joint.

Plot: amplitude at A0 over omega, nonlinear and linear (alpha = 0).
"""
import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    FBSProblem, Solver, NewtonSettings, StepLengthControl, AutomaticScaling,
)

setup = ds.RigidDuffingCoupling()
problem = FBSProblem(setup.substructures(), setup.interface())
linear = FBSProblem(setup.substructures(alpha=0.0), setup.interface())

solver = Solver(harmonics=[1], n_time_samples=64,
                newton=NewtonSettings(maximum_iterations=30, tolerance=1e-9),
                step=StepLengthControl(initial=0.2, minimum=1e-6, maximum=0.5, target_iterations=4),
                scaling=AutomaticScaling())

# linear response: one linear solve per frequency; it also locates the first resonance of the
# coupled system, which lies well above omega_ref (first eigenfrequency of A alone)
solver.setup(linear)
omega_grid = np.linspace(0.2, 6.0, 4000) * setup.omega_ref
a_linear = np.array([linear.linear_state(w).a[0] for w in omega_grid])
w_peak = omega_grid[np.argmax(a_linear)]
w_lo, w_hi = 0.7 * w_peak, 1.6 * w_peak

solver.setup(problem)                                   # the start state needs the discretisation
branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start=problem.linear_state(w_lo),
                             maximum_points=3000)

fig, ax = plt.subplots(figsize=(8, 4.5))
window = (omega_grid >= w_lo) & (omega_grid <= w_hi)
ax.plot(omega_grid[window], a_linear[window], "-.", color="0.45", label=r"linear ($\alpha = 0$)")
ax.plot(branch.omega, branch.a[:, 0], "k", label="amplitude-dependent A")
ax.set_xlabel(r"$\omega$ [rad/s]")
ax.set_ylabel(r"amplitude at A0, $a$ [m]")
ax.set_title("Duffing substructure rigidly coupled to a linear substructure")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
