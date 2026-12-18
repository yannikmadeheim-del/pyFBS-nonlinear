"""
RCT substructures on discrete mass systems (setup: RCT_verification.ipynb).

Every test case is solved by first-harmonic continuation twice: with the RCT
substructure(s) (ExperimentalAmplitudeFRF) and with the reference of single masses and
AFT joints. One figure per case: FRF |Q_end / F0| from the excitation to the free end of
the second substructure.
"""
import matplotlib.pyplot as plt

import dynamical_system as ds
from pyfbs.nonlinearFBS import AutomaticScaling, NewtonSettings, Solver, StepLengthControl

# compliant coupling: each case with AFT and with complex stiffness
COMPLIANT = {
    "C1": False,     # L - NL,    alpha_nl = 0,  alpha_c = 0
    "C2": False,     # L - NL,    alpha_nl = 0,  alpha_c != 0
    "C3": False,     # L - NL,    alpha_nl != 0, alpha_c = 0
    "C4": False,     # L - NL,    alpha_nl != 0, alpha_c != 0
    "C5": True,     # NL_A - NL, alpha_nl != 0, alpha_c != 0
}
# rigid coupling
RIGID = {
    "R1": False,     # L - NL,    alpha_nl = 0
    "R2": False,     # L - NL,    alpha_nl != 0
    "R3": False,     # NL_A - NL, alpha_nl != 0
}

solver = Solver(harmonics=[1], n_time_samples=32,
                newton=NewtonSettings(maximum_iterations=30, tolerance=1e-10),
                step=StepLengthControl(initial=0.01, minimum=1e-7, maximum=0.05, target_iterations=4),
                scaling=AutomaticScaling())

for name, run in {**COMPLIANT, **RIGID}.items():
    if not run:
        continue
    case = ds.Case(**ds.CASES[name])
    reference = case.reference()
    reference_branch = solver.continuation(reference, ds.OMEGA, verbose=False)
    print(f"{name} reference: {reference_branch.summary()}")
    reference_end = reference.substructures.n_dofs_out - 1      # the last reference mass

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(reference_branch.omega, reference_branch.amplitude([reference_end])[:, 0] / ds.F0,
            color="k", lw=1.0, zorder=1, label="reference: single masses, AFT")
    for law, color, line in zip(case.laws, ("C0", "C3"), ("--", ":")):
        problem = case.problem(law)
        solver.setup(problem)                          # the start state needs the discretisation
        branch = solver.continuation(problem, ds.OMEGA, start=case.start(problem), verbose=False)
        print(f"{name} RCT, {law}: {branch.summary()}")
        ax.plot(branch.omega, branch.amplitude([case.free_end])[:, 0] / ds.F0, color=color, ls=line,
                lw=1.7, label=f"RCT, {law}")
    ax.set(xlabel=r"$\omega$ [rad/s]", ylabel=r"$|Q_\mathrm{end} \,/\, F_0|$", yscale="log",
           title=f"{name}: {case.title}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
plt.show()
