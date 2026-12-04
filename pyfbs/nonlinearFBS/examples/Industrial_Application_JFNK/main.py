"""
Jacobian-free Newton-Krylov against Newton-Raphson with analytic Jacobians: Subframe +
ControlArm, coupled by two bushings with a cubic spring-damper law on the 12 interface DoFs:

    f = k u + c v + alpha u^3        (diagonal, per DoF)

AFT with harmonics 1, 3, 5, 7. The same branch is traced with four solver pipelines:

    analytic    Analytic Jacobian: dense LU solves in the corrector and the tangent predictor
    JFNK        JacobianFree: GMRES, J*v by forward differences of the residual, no
                preconditioner; the tangent predictor solves its bordered system by GMRES too
    JFNK DFP    as JFNK, with GMRES right-preconditioned by the full Jacobian (finite
                differences of the residual, LU). The preconditioner is reused along the
                branch and rebuilt when GMRES needs more than zeta = 3 times the iterations
                of the first solve after the last build (delayed frequency preconditioner)
    JFNK secant corrector as JFNK; the SecantPredictor steps along the secant through the
                last two solution points

Result: scaled first-harmonic response at one sensor channel, and a table of solution
points, Newton iterations, Krylov iterations (JFNK corrector only), residual evaluations and
run time per pipeline. Units as in the FE model: mm, N, rad.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# structure, virtual points and coupling matrices are those of the stiffness-map example
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Industrial_Application_StiffnessMap"))
import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    NumericalFRF, Substructures, Interface, AFTJoint, TimeDomainLaw, FBSProblem,
    Solver, NewtonSettings, StepLengthControl, TangentPredictor, SecantPredictor,
    Analytic, JacobianFree, FiniteDifferenceJVP, IdentityPreconditioner, FullJacobianPreconditioner,
    ScipyGMRES,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 5.0, 200.0              # continuation window [Hz]
N_T = 37                             # time samples per period
MODAL_DAMPING = 0.01
F0 = 10.0                            # excitation amplitude [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length
OUT_CHANNEL = "Subframe Sensor middle y"
HARMONICS = [1,3,5,7]


def jacobian_free(preconditioner):
    return JacobianFree(FiniteDifferenceJVP(), preconditioner, ScipyGMRES(relative_tolerance=1e-6))


# Jacobian choice and predictor of each pipeline
PIPELINES = {
    "analytic": dict(jacobian=Analytic(), predictor=TangentPredictor()),
    "JFNK": dict(jacobian=jacobian_free(IdentityPreconditioner()), predictor=TangentPredictor()),
    "JFNK DFP": dict(jacobian=jacobian_free(FullJacobianPreconditioner(zeta=3.0)), predictor=TangentPredictor()),
    "JFNK secant": dict(jacobian=jacobian_free(IdentityPreconditioner()), predictor=SecantPredictor()),
}
STYLES = {"analytic": dict(color="k", lw=2.0), "JFNK": dict(color="C3", ls="--"),
          "JFNK DFP": dict(color="C2", ls="-."), "JFNK secant": dict(color="C0", ls=":")}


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


# --- Problem ------------------------------------------------------------------
provider = NumericalFRF.from_substructures([(ds.MK_SF, ds.vpt_SF, ds.chn_SF, ds.imp_SF),
                                            (ds.MK_CA, ds.vpt_CA, ds.chn_CA, ds.imp_CA)],
                                           modal_damping=MODAL_DAMPING)
problem = FBSProblem(Substructures(provider, excitation=ds.excitation(F0, F_DIR)),
                     Interface(ds.Bc, B_f=ds.Bf, joints=[AFTJoint(CubicBushing())]))
row = list(ds.channel_names).index(OUT_CHANNEL)


def solve(pipeline):
    """Upward sweep from w_lo to w_hi.

    :param pipeline: key of PIPELINES
    :return: f [Hz], scaled first-harmonic response |U| / F0 at OUT_CHANNEL, branch
    """
    solver = Solver(harmonics=HARMONICS, n_time_samples=N_T, **PIPELINES[pipeline],
                    newton=NewtonSettings(maximum_iterations=200, tolerance=1e-8, jacobian_update_frequency=1),
                    step=StepLengthControl(initial=0.01, minimum=1e-6, maximum=5.0, target_iterations=3))
    branch = solver.continuation(problem, omega_range=(w_lo, w_hi), start="zero", direction=+1,
                                 maximum_points=50000)
    U = branch.response(dofs=[row], harmonic=1)[:, 0]
    return branch.omega / (2 * np.pi), np.abs(U) / F0, branch


curves, statistics = {}, []
for pipeline in PIPELINES:
    print(f"\n--- AFT, harmonics {HARMONICS}, {pipeline} ---")
    f, U, branch = solve(pipeline)
    krylov = [k for k in branch.krylov_iterations if k is not None]
    statistics.append((pipeline, len(branch), sum(branch.iterations), sum(krylov) if krylov else None,
                       sum(branch.residual_evaluations), branch.time))
    curves[pipeline] = (f, U)

print(f"\n{'pipeline':<12}{'points':>8}{'Newton it.':>12}{'Krylov it.':>12}{'residuals':>11}{'time [s]':>10}")
for pipeline, points, newton, krylov, residuals, seconds in statistics:
    krylov = "-" if krylov is None else f"{krylov:d}"
    print(f"{pipeline:<12}{points:>8d}{newton:>12d}{krylov:>12}{residuals:>11d}{seconds:>10.1f}")

# --- Plot ---------------------------------------------------------------------
# continuation order, not sorted: a nonlinear response can fold over
fig, ax = plt.subplots(figsize=(8, 5))
for pipeline in PIPELINES:
    ax.semilogy(*curves[pipeline], label=pipeline, **STYLES[pipeline])
ax.set_title(f"AFT, harmonics {HARMONICS}: {OUT_CHANNEL}")
ax.set_xlabel("f [Hz]")
ax.set_ylabel(r"$|U|\, /\, F_0$  [mm/N]")
ax.set_xlim(F_LO, F_HI)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
