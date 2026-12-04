"""
Finite-difference Jacobians against the analytic ones: Subframe + ControlArm, coupled by
two bushings with a cubic spring-damper law on the 12 interface DoFs:

    f = k u + c v + alpha u^3        (diagonal, per DoF)

Two formulations of this joint, each solved with three Jacobians (analytic, forward
differences, central differences):

    complex stiffness   first harmonic only; closed-form first-harmonic stiffness of the law,
                        k* = k + 3/4 alpha a^2 + i omega c, solved with a ComplexStiffnessJoint
    AFT                 harmonics 1, 3, 5, 7; the law is evaluated in the time domain

Result: scaled first-harmonic response at one sensor channel, one figure per formulation,
and a table of solution points, Newton iterations, residual evaluations and run time
per pipeline.
Units as in the FE model: mm, N, rad.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# structure, virtual points and coupling matrices are those of the stiffness-map example
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Industrial_Application_StiffnessMap"))
import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    NumericalFRF, Substructures, Interface, AFTJoint, ComplexStiffnessJoint, TimeDomainLaw,
    ComplexStiffnessLaw, FBSProblem, Solver, NewtonSettings, StepLengthControl,
    Analytic, FiniteDifference, ForwardDifference, CentralDifference,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 5.0, 200.0              # continuation window [Hz]
N_T = 37                             # time samples per period
MODAL_DAMPING = 0.01
F0 = 10.0                            # excitation amplitude [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length
OUT_CHANNEL = "Subframe Sensor middle y"

HARMONICS = {"Complex stiffness": [1], "AFT": [1, 3, 5, 7]}
JACOBIANS = {"analytic": Analytic(), "forward differences": FiniteDifference(ForwardDifference()),
             "central differences": FiniteDifference(CentralDifference())}
STYLES = {"analytic": dict(color="k", lw=2.0),
          "forward differences": dict(color="C0", ls="--"),
          "central differences": dict(color="C1", ls=":")}


def per_dof(trans, rot):
    """Translational and rotational value of one bushing -> all 12 interface DoFs."""
    return np.array(([trans] * 3 + [rot] * 3) * 2, dtype=float)


K = per_dof(200.0, 1e5)              # N/mm, N*mm/rad
C = per_dof(0.4, 200.0)              # N*s/mm, N*mm*s/rad
ALPHA = per_dof(-5.0, -5e5)          # N/mm^3, N*mm/rad^3
w_lo, w_hi = 2 * np.pi * F_LO, 2 * np.pi * F_HI


class CubicBushing(TimeDomainLaw):
    """Time-domain law f = k u + c v + alpha u^3."""

    def force(self, q, qdot, tau):
        return K[:, None] * q + C[:, None] * qdot + ALPHA[:, None] * q ** 3

    def jacobian_q(self, q, qdot, tau):
        return (K + 3 * ALPHA * q[:, :, 0] ** 2)[:, :, None] * np.eye(ds.N_IF)

    def jacobian_qdot(self, q, qdot, tau):
        return np.broadcast_to(np.diag(C), (len(tau), ds.N_IF, ds.N_IF))


class CubicBushingFirstHarmonic(ComplexStiffnessLaw):
    """First-harmonic stiffness of the same law: k* = k + 3/4 alpha a^2 + i omega c."""

    def stiffness(self, omega, amplitude):
        return K + 0.75 * ALPHA * amplitude ** 2 + 1j * omega * C

    def derivative_amplitude(self, omega, amplitude):
        return 1.5 * ALPHA * amplitude + 0j

    def derivative_omega(self, omega, amplitude):
        return 1j * C


# --- Substructures and solver ---------------------------------------------------
provider = NumericalFRF.from_substructures([(ds.MK_SF, ds.vpt_SF, ds.chn_SF, ds.imp_SF),
                                            (ds.MK_CA, ds.vpt_CA, ds.chn_CA, ds.imp_CA)],
                                           modal_damping=MODAL_DAMPING)
substructures = Substructures(provider, excitation=ds.excitation(F0, F_DIR))
row = list(ds.channel_names).index(OUT_CHANNEL)


def solve(formulation, jacobian):
    """Upward sweep from w_lo to w_hi.

    :param formulation: key of HARMONICS
    :param jacobian: Jacobian choice of the solver
    :return: f [Hz], scaled first-harmonic response |U| / F0 at OUT_CHANNEL, branch
    """
    if formulation == "Complex stiffness":
        joint = ComplexStiffnessJoint(CubicBushingFirstHarmonic())
    else:
        joint = AFTJoint(CubicBushing())
    problem = FBSProblem(substructures, Interface(ds.Bc, B_f=ds.Bf, joints=[joint]))
    solver = Solver(harmonics=HARMONICS[formulation], n_time_samples=N_T, jacobian=jacobian,
                    newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                    step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=5.0, target_iterations=3))
    branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=+1,
                                 maximum_points=50000)
    U = branch.response(dofs=[row], harmonic=1)[:, 0]
    return branch.omega / (2 * np.pi), np.abs(U) / F0, branch


curves, statistics = {}, []
for formulation in HARMONICS:
    for jacobian, choice in JACOBIANS.items():
        print(f"\n--- {formulation}, harmonics {HARMONICS[formulation]}, {jacobian} Jacobian ---")
        f, U, branch = solve(formulation, choice)
        statistics.append((formulation, jacobian, len(branch), sum(branch.iterations),
                           sum(branch.residual_evaluations), branch.time))
        curves[formulation, jacobian] = (f, U)

print(f"\n{'formulation':<19}{'Jacobian':<22}{'points':>8}{'iterations':>12}{'residuals':>11}{'time [s]':>10}")
for formulation, jacobian, points, iterations, residuals, seconds in statistics:
    print(f"{formulation:<19}{jacobian:<22}{points:>8d}{iterations:>12d}{residuals:>11d}{seconds:>10.1f}")

# --- Plot ---------------------------------------------------------------------
# continuation order, not sorted: a nonlinear response can fold over
for formulation, harmonics in HARMONICS.items():
    fig, ax = plt.subplots(figsize=(8, 5), num=formulation)
    for jacobian in JACOBIANS:
        ax.semilogy(*curves[formulation, jacobian], label=jacobian, **STYLES[jacobian])
    ax.set_title(f"{formulation}, harmonics {harmonics}: {OUT_CHANNEL}")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$|U|\, /\, F_0$  [mm/N]")
    ax.set_xlim(F_LO, F_HI)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
plt.show()
