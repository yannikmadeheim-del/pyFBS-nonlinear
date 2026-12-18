"""
Lab testbench A + B with a cubic spring on all six virtual-point DoFs, in three
formulations: CB + RBE2 and CB + RBE3 (MonolithicProblem), VPT + NumericalFRF
(FBSProblem). Two windows, one per joint method:

- AFT with the harmonics 1, 3, 5, 7
- complex stiffness (first harmonic only)

Excitation at B's first reference impact; plotted is the physical first harmonic at A's
first reference channel.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    Substructures, HarmonicForce, Interface, AFTJoint, ComplexStiffnessJoint,
    FBSProblem, MonolithicProblem, Solver, NewtonSettings, StepLengthControl,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 1.0, 500.0      # continuation window [Hz]
N_T = 256                    # time samples per period

K, ALPHA = 1.0e6, 1.0e8      # N/m, N/m^3
C = 0.5                      # N*s/m
F0 = 200.0                   # N

FORMULATIONS = ["CB + RBE2", "CB + RBE3", "VPT + NumericalFRF"]
HARMONICS = {"AFT": [1, 3, 5, 7], "Complex stiffness": [1]}


def joint(method):
    """A new joint of the cubic spring on all six VP pairs."""
    if method == "AFT":
        return AFTJoint(ds.CubicSpring(K, ALPHA, C))
    return ComplexStiffnessJoint(ds.CubicSpringComplexStiffness(K, ALPHA, C))


# --- Problem and solver -------------------------------------------------------
def run(formulation, method):
    """Downward continuation over [F_LO, F_HI]; returns f [Hz] and the physical first
    harmonic at the output channel."""
    excitation = HarmonicForce(dofs=[ds.inp], amplitude=F0)
    interface = Interface(ds.B, ds.B_f, joints=[joint(method)])
    if formulation == "VPT + NumericalFRF":
        # R_n = Q_n^rel + B Y(n omega) B_f^T Lambda_n - B Y(n omega) F_n^ext
        problem = FBSProblem(Substructures(ds.provider, excitation=excitation), interface)
    else:
        # R_n = Z(n omega) Q_n + B_load Lambda_n(B_c Q) - F_n
        problem = MonolithicProblem(ds.reduced_models[formulation], interface, excitation=excitation)
    solver = Solver(harmonics=HARMONICS[method], n_time_samples=N_T,
                    newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                    step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=5.0, target_iterations=3))

    # downward sweep: zero start at w_hi
    w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI
    branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=-1,
                                 maximum_points=50000)
    print(f"--- {method}, {formulation}")
    print(branch.summary())
    return branch.omega / (2 * np.pi), branch.response(dofs=[ds.out], harmonic=1)[:, 0]


results = {(method, formulation): run(formulation, method)
           for method in HARMONICS for formulation in FORMULATIONS}

# --- Plot: one window per joint method ----------------------------------------
styles = {"CB + RBE2": "-", "CB + RBE3": "-", "VPT + NumericalFRF": "--"}
for method, harmonics in HARMONICS.items():
    fig, ax = plt.subplots(figsize=(8, 4.5), num=f"{method}, H = {harmonics}")
    for formulation in FORMULATIONS:
        f, response = results[method, formulation]
        ax.semilogy(f, np.abs(response), styles[formulation], label=formulation)
    ax.set_title(f"{method}, H = {', '.join(map(str, harmonics))}")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$|U_1|$ at A's first reference channel [m]")
    ax.set_xlim(F_LO, F_HI)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
plt.show()
