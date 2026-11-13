"""
Finite-difference Jacobians against the analytic ones: Subframe + ControlArm, coupled by
two bushings with a cubic spring-damper law on the 12 interface DoFs:

    f = k u + c v + alpha u^3        (diagonal, per DoF)

Two formulations of this joint, each solved with three Jacobians (analytic, forward
differences, central differences):

    complex stiffness   first harmonic only; closed-form first-harmonic stiffness of the law,
                        k* = k + 3/4 alpha a^2 + i omega c, solved with ComplexStiffness
    AFT                 harmonics 1, 3, 5, 7; the law is evaluated in the time domain

Result: scaled first-harmonic response at one sensor channel, one figure per formulation,
and a table of solution points, Newton iterations and run time per pipeline.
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
    Fourier, FourierOmegaPoint, FBSProblem, FBS_System, FBS_SystemComplexStiffness,
    ModalVPFRF, AFT, ComplexStiffness,
    HarmonicBalanceMethod, ArcLengthParameterization, TangentPredictorBordered,
    ForwardDifference, CentralDifference,
)

# --- Parameters ---------------------------------------------------------------
F_LO, F_HI = 5.0, 200.0              # continuation window [Hz]
SAMPLE_NUMBER = 37
MODAL_DAMPING = 0.01
F0 = 10.0                            # excitation amplitude [N]
F_DIR = (0.0, 1.0, 0.0)              # VP force direction, global axes, unit length
OUT_CHANNEL = "Subframe Sensor middle y"

HARMONICS = {"Complex stiffness": [1], "AFT": [1, 3, 5, 7]}
JACOBIANS = {"analytic": None, "forward differences": ForwardDifference(),
             "central differences": CentralDifference()}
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


class BushingSetup:
    """Coupling and excitation on the interface of ds, shared by both formulations."""

    def __init__(self):
        self.B_coupling = ds.Bc
        self.B_coupling_f = ds.Bf
        self.sample_number = SAMPLE_NUMBER
        self.omega_ref = 1.0

    def external_term(self, tau):
        f = np.zeros((len(tau), ds.N_in, 1))
        f[:, ds.inp_vp:ds.inp_vp + 3, 0] = F0 * np.asarray(F_DIR) * np.cos(tau)[:, None]
        return f


class CubicBushing(BushingSetup, FBS_System):
    """Time-domain law f = k u + c v + alpha u^3."""

    def interface_force(self, u_rel, u_rel_dot, tau):
        return K[:, None] * u_rel + C[:, None] * u_rel_dot + ALPHA[:, None] * u_rel ** 3

    def jacobian_interface_force(self, u_rel, u_rel_dot, tau):
        return (K + 3 * ALPHA * u_rel[:, :, 0] ** 2)[:, :, None] * np.eye(ds.N_IF)

    def jacobian_interface_force_qdot(self, u_rel, u_rel_dot, tau):
        return np.broadcast_to(np.diag(C), (len(tau), ds.N_IF, ds.N_IF))


class CubicBushingFirstHarmonic(BushingSetup, FBS_SystemComplexStiffness):
    """First-harmonic stiffness of the same law: k* = k + 3/4 alpha a^2 + i omega c."""

    def complex_stiffness(self, omega, amplitude):
        return K + 0.75 * ALPHA * amplitude ** 2 + 1j * omega * C

    def complex_stiffness_derivative_amplitude(self, omega, amplitude):
        return 1.5 * ALPHA * amplitude + 0j

    def complex_stiffness_derivative_omega(self, omega, amplitude):
        return 1j * C


# --- System and solver --------------------------------------------------------
provider = ModalVPFRF.from_substructures([(ds.MK_SF, ds.vpt_SF, ds.chn_SF, ds.imp_SF),
                                          (ds.MK_CA, ds.vpt_CA, ds.chn_CA, ds.imp_CA)],
                                         modal_damping=MODAL_DAMPING)
row = list(ds.channel_names).index(OUT_CHANNEL)


def solve(formulation, finite_difference):
    """Upward sweep from w_lo to w_hi.

    :param formulation: key of HARMONICS
    :param finite_difference: scheme for the Jacobians, None for the analytic ones
    :return: f [Hz], scaled first-harmonic response |U| / F0 at OUT_CHANNEL, solution set
    """
    harmonics = HARMONICS[formulation]
    HarmonicBalanceMethod.update_dependencies(harmonics, SAMPLE_NUMBER)   # before FBSProblem
    if formulation == "Complex stiffness":
        system, method = CubicBushingFirstHarmonic(), ComplexStiffness()
    else:
        system, method = CubicBushing(), AFT()
    problem = FBSProblem(system, provider, method, finite_difference=finite_difference)
    solver = HarmonicBalanceMethod(harmonics=harmonics, freq_domain_ode=problem,
                                   corrector_parameterization=ArcLengthParameterization,
                                   predictor=TangentPredictorBordered)

    # reference direction omega = +1: sweep upward
    ig = FourierOmegaPoint.zero_amplitude(dimension=ds.N_IF, omega=w_lo)
    rd = FourierOmegaPoint.new_from_first_harmonic(np.zeros((ds.N_IF, 1), complex), omega=1.0)

    ss = solver.solve_and_continue(
        initial_guess=ig, initial_reference_direction=rd,
        maximum_number_of_solutions=50000,
        angular_frequency_range=[w_lo, w_hi],
        solver_kwargs={"maximum_iterations": 200, "absolute_tolerance": 1e-8},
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
for formulation in HARMONICS:
    for jacobian, scheme in JACOBIANS.items():
        print(f"\n--- {formulation}, harmonics {HARMONICS[formulation]}, {jacobian} Jacobian ---")
        start = perf_counter()
        f, U, ss = solve(formulation, scheme)
        statistics.append((formulation, jacobian, len(ss), sum(ss.iterations), perf_counter() - start))
        curves[formulation, jacobian] = (f, U)

print(f"\n{'formulation':<19}{'Jacobian':<22}{'points':>8}{'iterations':>12}{'time [s]':>10}")
for formulation, jacobian, points, iterations, seconds in statistics:
    print(f"{formulation:<19}{jacobian:<22}{points:>8d}{iterations:>12d}{seconds:>10.1f}")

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
