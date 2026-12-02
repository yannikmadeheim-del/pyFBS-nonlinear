"""
Jacobian-free Newton-Krylov against Newton-Raphson with analytic Jacobians: Subframe +
ControlArm, coupled by two bushings with a cubic spring-damper law on the 12 interface DoFs:

    f = k u + c v + alpha u^3        (diagonal, per DoF)

AFT with harmonics 1, 3, 5, 7. The same branch is traced with four solver pipelines:

    analytic    NewtonRaphson + TangentPredictorBordered; dense analytic Jacobian, LU solve
    JFNK        NewtonKrylov + TangentPredictorKrylov; GMRES, J*v by forward differences
                of the residual, no preconditioner
    JFNK DFP    as JFNK, with GMRES right-preconditioned by the full Jacobian (finite
                differences of the residual, LU). The preconditioner is reused along the
                branch and rebuilt when GMRES needs more than zeta = 4 times the iterations
                of the first solve after the last build (delayed frequency preconditioner)
    JFNK secant NewtonKrylov + SecantPredictor; corrector as JFNK, the predictor steps along
                the secant through the last two solution points

Result: scaled first-harmonic response at one sensor channel, and a table of solution
points, Newton iterations, Krylov iterations (JFNK corrector only) and run time per pipeline.
Units as in the FE model: mm, N, rad.
"""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

# structure, virtual points and coupling matrices are those of the stiffness-map example
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Industrial_Application_StiffnessMap"))
import dynamical_system as ds
from pyfbs.nonlinearFBS import (
    Fourier, FourierOmegaPoint, FBSProblem, FBS_System, ModalVPFRF, AFT,
    HarmonicBalanceMethod, ArcLengthParameterization,
    NewtonRaphson, TangentPredictorBordered,
    NewtonKrylov, TangentPredictorKrylov, SecantPredictor,
    FiniteDifferenceJVP, IdentityPreconditioner, FullJacobianPreconditioner, ScipyGMRES,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 5.0, 200.0              # continuation window [Hz]
SAMPLE_NUMBER = 37
MODAL_DAMPING = 0.01
F0 = 10.0                            # excitation amplitude [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length
OUT_CHANNEL = "Subframe Sensor middle y"
HARMONICS = [1,3,5,7]

# corrector, predictor and extra corrector settings of each pipeline
JFNK_KWARGS = {"jacobian_vector_product": FiniteDifferenceJVP(),
               "preconditioner": IdentityPreconditioner(),
               "krylov_solver": ScipyGMRES(relative_tolerance=1e-6)}
PIPELINES = {
    "analytic": dict(corrector=NewtonRaphson, predictor=TangentPredictorBordered, solver_kwargs={}),
    "JFNK": dict(corrector=NewtonKrylov, predictor=TangentPredictorKrylov, solver_kwargs=JFNK_KWARGS),
    "JFNK DFP": dict(corrector=NewtonKrylov, predictor=TangentPredictorKrylov,
                     solver_kwargs={"jacobian_vector_product": FiniteDifferenceJVP(),
                                    "preconditioner": FullJacobianPreconditioner(zeta=3.0),
                                    "krylov_solver": ScipyGMRES(relative_tolerance=1e-6)}),
    "JFNK secant": dict(corrector=NewtonKrylov, predictor=SecantPredictor, solver_kwargs=JFNK_KWARGS),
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


class CubicBushing(FBS_System):
    """Time-domain law f = k u + c v + alpha u^3 on the interface of ds."""

    def __init__(self):
        self.B_coupling = ds.Bc
        self.B_coupling_f = ds.Bf
        self.sample_number = SAMPLE_NUMBER
        self.omega_ref = 1.0

    def external_term(self, tau):
        f = np.zeros((len(tau), ds.N_in, 1))
        f[:, ds.inp_vp:ds.inp_vp + 3, 0] = F0 * np.asarray(F_DIR) * np.cos(tau)[:, None]
        return f

    def interface_force(self, u_rel, u_rel_dot, tau):
        return K[:, None] * u_rel + C[:, None] * u_rel_dot + ALPHA[:, None] * u_rel ** 3

    def jacobian_interface_force(self, u_rel, u_rel_dot, tau):
        return (K + 3 * ALPHA * u_rel[:, :, 0] ** 2)[:, :, None] * np.eye(ds.N_IF)

    def jacobian_interface_force_qdot(self, u_rel, u_rel_dot, tau):
        return np.broadcast_to(np.diag(C), (len(tau), ds.N_IF, ds.N_IF))


# --- System and solver --------------------------------------------------------
provider = ModalVPFRF.from_substructures([(ds.MK_SF, ds.vpt_SF, ds.chn_SF, ds.imp_SF),
                                          (ds.MK_CA, ds.vpt_CA, ds.chn_CA, ds.imp_CA)],
                                         modal_damping=MODAL_DAMPING)
row = list(ds.channel_names).index(OUT_CHANNEL)


def solve(pipeline):
    """Upward sweep from w_lo to w_hi.

    :param pipeline: key of PIPELINES
    :return: f [Hz], scaled first-harmonic response |U| / F0 at OUT_CHANNEL, solution set
    """
    settings = PIPELINES[pipeline]
    HarmonicBalanceMethod.update_dependencies(HARMONICS, SAMPLE_NUMBER)   # before FBSProblem
    problem = FBSProblem(CubicBushing(), provider, AFT())
    solver = HarmonicBalanceMethod(harmonics=HARMONICS, freq_domain_ode=problem,
                                   corrector_solver=settings["corrector"],
                                   corrector_parameterization=ArcLengthParameterization,
                                   predictor=settings["predictor"])

    # reference direction omega = +1: sweep upward
    ig = FourierOmegaPoint.zero_amplitude(dimension=ds.N_IF, omega=w_lo)
    rd = FourierOmegaPoint.new_from_first_harmonic(np.zeros((ds.N_IF, 1), complex), omega=1.0)

    ss = solver.solve_and_continue(
        initial_guess=ig, initial_reference_direction=rd,
        maximum_number_of_solutions=50000,
        angular_frequency_range=[w_lo, w_hi],
        solver_kwargs={"maximum_iterations": 200, "absolute_tolerance": 1e-8,
                       **settings["solver_kwargs"]},
        step_length_adaptation_kwargs={"base": 2.0, "initial_step_length": 0.01,
                                       "maximum_step_length": 5.0,
                                       "minimum_step_length": 1e-6,
                                       "goal_number_of_iterations": 3},
        jacobian_update_frequency=1)

    # compute_full_response recovers all channels from the interface gap (Newton unknown)
    i_h1 = [int(h) for h in Fourier.harmonics].index(1)
    u1 = np.array([problem.compute_full_response(four, w).coefficients[i_h1, row, 0]
                   for four, w in zip(ss.fourier, ss.omega)]) * 2.0 / Fourier.number_of_time_samples
    return np.asarray(ss.omega) / (2 * np.pi), np.abs(u1) / F0, ss


curves, statistics = {}, []
for pipeline in PIPELINES:
    print(f"\n--- AFT, harmonics {HARMONICS}, {pipeline} ---")
    start = perf_counter()
    f, U, ss = solve(pipeline)
    krylov = [k for k in ss.krylov_iterations if k is not None]
    statistics.append((pipeline, len(ss), sum(ss.iterations), sum(krylov) if krylov else None,
                       perf_counter() - start))
    curves[pipeline] = (f, U)

print(f"\n{'pipeline':<12}{'points':>8}{'Newton it.':>12}{'Krylov it.':>12}{'time [s]':>10}")
for pipeline, points, newton, krylov, seconds in statistics:
    krylov = "-" if krylov is None else f"{krylov:d}"
    print(f"{pipeline:<12}{points:>8d}{newton:>12d}{krylov:>12}{seconds:>10.1f}")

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
