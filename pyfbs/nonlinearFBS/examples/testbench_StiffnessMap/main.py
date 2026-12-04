"""
Extension A on the lab testbench: complex stiffness against AFT with the same Duffing law;
first-harmonic equivalence, plus the error of the first-harmonic approximation against AFT
with more harmonics. The same law as a table (ComplexStiffnessTable) and sampled FRFs
(ExperimentalFRF) check the tabulated stiffness and the FRF-provider independence.
"""

import numpy as np
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    NumericalFRF, ExperimentalFRF, Substructures, HarmonicForce,
    Interface, AFTJoint, ComplexStiffnessJoint, ComplexStiffnessTable,
    FBSProblem, Solver, NewtonSettings, StepLengthControl,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 1.0, 300.0      # continuation window [Hz]
N_T = 256                    # time samples per period

k = 1.0e6                    # N/m
alpha = 1.0e8                # N/m^3
c = 0.5                      # N*s/m
F0 = 200.0                   # N
A_MAX = 1.0                  # largest tabulated amplitude [m or rad]; the splines reproduce
                             # the quadratic law exactly, so it only has to enclose the response


# --- Problem and solver -------------------------------------------------------
def run(joint, harmonics, provider):
    """Downward continuation over [F_LO, F_HI] for one joint, harmonic set and FRF provider;
    returns f [Hz] and the physical first harmonic at the output channel."""
    substructures = Substructures(provider, excitation=HarmonicForce(dofs=[ds.inp_full], amplitude=F0))
    problem = FBSProblem(substructures, Interface(ds.Bc, joints=[joint]))
    solver = Solver(harmonics=harmonics, n_time_samples=N_T,
                    newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                    step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=1.0, target_iterations=3))

    # downward sweep: zero start at w_hi
    w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI
    branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=-1,
                                 maximum_points=50000)
    print(branch.summary())
    return branch.omega / (2 * np.pi), branch.response(dofs=[ds.out_full], harmonic=1)[:, 0]


# --- FRF provider -------------------------------------------------------------
provider_num = NumericalFRF.from_substructures(
    [(ds.MK_A, ds.vpt_A, ds.df_chn_A, ds.df_imp_A),
     (ds.MK_B, ds.vpt_B, ds.df_chn_B, ds.df_imp_B)],
    modal_damping=ds.modal_damping)
provider_exp = ExperimentalFRF(ds.omega, ds.Y)

# --- Runs ---------------------------------------------------------------------
omega_grid = np.linspace(0.0, 2 * np.pi * 1.02 * F_HI, 400)    # margin beyond the window
amplitude_grid = np.linspace(0.0, A_MAX, 30)[:, None] * np.ones(ds.N_IF)
K_table = ds.duffing_table(k, alpha, c, omega_grid, amplitude_grid)

f_cs,  q_cs  = run(ComplexStiffnessJoint(ds.DuffingComplexStiffness(k, alpha, c)), [1], provider_num)
f_aft, q_aft = run(AFTJoint(ds.DuffingLaw(k, alpha, c)),                           [1], provider_num)
f_h7,  q_h7  = run(AFTJoint(ds.DuffingLaw(k, alpha, c)),                           [1, 3, 5, 7], provider_num)
f_cs_exp, q_cs_exp = run(ComplexStiffnessJoint(ds.DuffingComplexStiffness(k, alpha, c)), [1], provider_exp)
f_tab,    q_tab    = run(ComplexStiffnessJoint(ComplexStiffnessTable(omega_grid, amplitude_grid, K_table)),
                         [1], provider_num)

# --- Plot ---------------------------------------------------------------------
# First-harmonic magnitude at the output channel (first A reference DoF) for the
# excitation F0 cos(omega t) at the input channel (first B reference DoF).
# Complex stiffness and AFT [1] must coincide; AFT [1, 3, 5, 7] shows the error of
# the first-harmonic approximation; the complex stiffness with the sampled (experimental)
# FRFs shows the provider independence. Line styles separate the curves where they overlap.
# The tabulated law is drawn as markers: they must sit on the violet complex-stiffness line.
curves = [
    (f_cs,     q_cs,     "ComplexStiffnessJoint, H = [1], NumericalFRF",      dict(color="#6250d6", linestyle="-",  linewidth=3)),
    (f_aft,    q_aft,    "AFTJoint, H = [1], NumericalFRF",                   dict(color="#eb6834", linestyle="--", linewidth=2)),
    (f_h7,     q_h7,     "AFTJoint, H = [1, 3, 5, 7], NumericalFRF",          dict(color="#1baf7a", linestyle=":",  linewidth=2)),
    (f_cs_exp, q_cs_exp, "ComplexStiffnessJoint, H = [1], ExperimentalFRF",   dict(color="#0b0b0b", linestyle="-.", linewidth=1.5)),
    (f_tab,    q_tab,    "ComplexStiffnessJoint, H = [1], NumericalFRF, table", dict(color="#6250d6", linestyle="none",
                                                                                 marker="o", fillstyle="none",
                                                                                 markersize=6, markevery=0.03)),
]

fig, ax = plt.subplots(figsize=(8, 4.5))
for f, q, label, style in curves:
    ax.semilogy(f, np.abs(q), label=label, **style)
ax.set_xlabel("f [Hz]")
ax.set_ylabel(r"$|Q_{\mathrm{out},1}|$ [m]")
ax.set_xlim(F_LO, F_HI)
ax.grid(True, which="both", color="0.9", linewidth=0.6)
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
