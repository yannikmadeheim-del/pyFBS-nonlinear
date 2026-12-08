"""
RCT substructures on discrete mass systems: test cases and reference (see
RCT_verification.ipynb).

Test system: two substructures of two masses each, in a chain m1 - m2 = m3 - m4, coupled
between the second mass of the first and the first mass of the second.

- L: masses joined by k_l q + c_l q'. NumericalFRF from its modes (numerical, linear).
- NL: masses joined by k_nl d + alpha_nl d^3 + c_nl d'. ExperimentalAmplitudeFRF from
  synthetic first-harmonic RCT runs (experimental, amplitude-dependent).
- NL_A: replaces L in the NL-NL cases; same law as NL, other parameters.
- Coupling: k_c q + alpha_c q^3 + c_c q' by AFT or by complex stiffness, or rigid.

Every NL substructure is loaded at one mass only, the mass the RCT shaker drove; its other,
free, mass is the control DoF. The stretch of its spring is then fixed by the control
amplitude a alone, so the table is the exact first-harmonic admittance in the coupled
system too.

Reference: every mass a substructure of its own and every spring an AFT joint, so the
nonlinearity of NL is an interface force law. Rigidly coupled masses are one mass.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from pyfbs.nonlinearFBS import (
    AFTJoint, ComplexStiffnessJoint, ComplexStiffnessLaw, ExperimentalAmplitudeFRF, FBSProblem,
    HarmonicForce, Interface, NumericalFRF, Substructures, TimeDomainLaw,
)

# alpha: the value used when a test case switches the nonlinearity on
L = dict(m1=1.0, m2=0.5, k=1.0, alpha=0.0, c=0.02)              # linear
NL = dict(m1=0.8, m2=0.6, k=1.5, alpha=50.0, c=0.02)
NL_A = dict(m1=1.0, m2=0.4, k=1.2, alpha=200.0, c=0.02)
COUPLING = dict(k=2.0, alpha=30.0, c=0.02)
F0 = 0.01                                   # excitation F0 cos(omega t)
OMEGA = (0.6, 3.6)                          # continuation range [rad/s]

# RCT runs: frequency lines (beyond OMEGA: the continuation ends one point outside it)
# and held amplitudes (spacing in ln a sets the interpolation error)
RCT_OMEGA = np.linspace(0.4, 4.0, 91)
RCT_AMPLITUDE = np.geomspace(1e-6, 1.0, 80)

# switches of the test cases, see main.py
CASES = {
    "C1": dict(nonlinear=False, nonlinear_coupling=False),
    "C2": dict(nonlinear=False, nonlinear_coupling=True),
    "C3": dict(nonlinear=True, nonlinear_coupling=False),
    "C4": dict(nonlinear=True, nonlinear_coupling=True),
    "C5": dict(nonlinear=True, nonlinear_coupling=True, nl_nl=True),
    "R1": dict(nonlinear=False, rigid=True),
    "R2": dict(nonlinear=True, rigid=True),
    "R3": dict(nonlinear=True, rigid=True, nl_nl=True),
}


class CubicSpringDamper(TimeDomainLaw):
    """f = k q + alpha q^3 + c qdot on every pair; k, alpha, c scalars or one value per pair."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = (np.reshape(value, (-1, 1)) for value in (k, alpha, c))

    def force(self, q, qdot, tau):
        return self.k * q + self.alpha * q ** 3 + self.c * qdot

    def jacobian_q(self, q, qdot, tau):
        return (self.k + 3.0 * self.alpha * q ** 2) * np.eye(q.shape[1])

    def jacobian_qdot(self, q, qdot, tau):
        return self.c * np.ones_like(qdot) * np.eye(q.shape[1])


class CubicComplexStiffness(ComplexStiffnessLaw):
    """First harmonic of k q + alpha q^3 + c qdot at the amplitude a:
    k* = k + 3/4 alpha a^2 + i omega c."""

    def __init__(self, k, alpha, c):
        self.k, self.alpha, self.c = k, alpha, c

    def stiffness(self, omega, amplitude):
        return self.k + 0.75 * self.alpha * amplitude ** 2 + 1j * omega * self.c

    def derivative_amplitude(self, omega, amplitude):
        return 1.5 * self.alpha * amplitude

    def derivative_omega(self, omega, amplitude):
        return 1j * self.c


def two_mass_frf(m1, m2, k, c):
    """NumericalFRF of two free masses joined by k q + c qdot, both masses in and out.
    C = (c/k) K, so the damping is Rayleigh damping with beta = c/k."""
    eigenvalues, modes = eigh(k * np.array([[1.0, -1.0], [-1.0, 1.0]]), np.diag([m1, m2]))
    return NumericalFRF.from_modal(np.sqrt(np.clip(eigenvalues, 0.0, None)), modes,
                                   rayleigh_damping=(0.0, c / k))


def rct_table(m1, m2, k, alpha, c, driven):
    """
    Synthetic RCT runs of two masses joined by k d + alpha d^3 + c d', first-harmonic
    balance. The shaker drives mass `driven` (0 or 1); on every frequency line and level the
    controller holds the amplitude a of the other, free, mass (control DoF).

    With Q_free = a as phase reference and D = Q_driven - a, the free mass gives

        -omega^2 m_free a = (k + 3/4 alpha |D|^2 + i omega c) D,

    whose magnitude is one equation for |D|; its left side grows with |D| for alpha >= 0,
    so the solution is unique. The shaker force is the total inertia force
    F = -omega^2 (m_driven Q_driven + m_free a).
    """
    free = 1 - driven
    m_driven, m_free = (m1, m2)[driven], (m1, m2)[free]
    Q = np.zeros((len(RCT_OMEGA), len(RCT_AMPLITUDE), 2, 1), dtype=complex)
    F = np.zeros((len(RCT_OMEGA), len(RCT_AMPLITUDE), 1), dtype=complex)
    for p, omega in enumerate(RCT_OMEGA):
        for j, a in enumerate(RCT_AMPLITUDE):
            inertia = omega ** 2 * m_free * a
            stretch = brentq(lambda d: d * abs(k + 0.75 * alpha * d ** 2 + 1j * omega * c) - inertia,
                             0.0, 2.0 * inertia / abs(k + 1j * omega * c), xtol=1e-15, rtol=1e-14)
            D = -inertia / (k + 0.75 * alpha * stretch ** 2 + 1j * omega * c)
            Q[p, j, driven, 0], Q[p, j, free, 0] = a + D, a
            F[p, j, 0] = -omega ** 2 * (m_driven * (a + D) + m_free * a)
    return ExperimentalAmplitudeFRF(RCT_OMEGA, RCT_AMPLITUDE, Q, F, control_dof=free)


class Case:
    """
    One test case. The first substructure is L (NL_A for NL-NL), the second NL.

    :param nonlinear: alpha of NL (and NL_A) as in the parameters (True) or 0 (False)
    :param nonlinear_coupling: alpha of the coupling as in COUPLING (True) or 0 (False)
    :param rigid: rigid coupling instead of the coupling law
    :param nl_nl: NL_A instead of L
    """

    def __init__(self, nonlinear, nonlinear_coupling=False, rigid=False, nl_nl=False):
        def law(parameters, on):
            return dict(parameters, alpha=parameters["alpha"] if on else 0.0)

        self.second = law(NL, nonlinear)
        self.coupling = law(COUPLING, nonlinear_coupling)
        self.rigid = rigid
        if nl_nl:
            self.first = law(NL_A, nonlinear)
            first = rct_table(**self.first, driven=1)              # driven at the interface
            self.excited_mass = 1                                  # the interface mass of NL_A
        else:
            self.first = L
            first = two_mass_frf(L["m1"], L["m2"], L["k"], L["c"])
            self.excited_mass = 0                                  # the outer mass of L
        self.providers = [first, rct_table(**self.second, driven=0)]
        self.laws = ["rigid"] if rigid else ["AFT", "complex stiffness"]
        self.free_end = 3                                          # test output DoF of the free mass of NL
        coupling = "rigid coupling" if rigid else f"α_c {'≠' if nonlinear_coupling else '='} 0"
        self.title = f"{'NL_A – NL' if nl_nl else 'L – NL'}, α_nl {'≠' if nonlinear else '='} 0, {coupling}"

    def problem(self, law):
        """Test problem with the coupling law 'AFT', 'complex stiffness' or 'rigid'."""
        n_in = self.providers[0].n_dofs_in                         # the interface input of the first is its last
        B = np.array([[0.0, 1.0, -1.0, 0.0]])                      # chain mass 2 - mass 3
        B_f = np.zeros((1, n_in + 1))
        B_f[0, n_in - 1], B_f[0, n_in] = 1.0, -1.0
        if law == "rigid":
            interface = Interface(B, B_f, rigid_pairs=[0])
        elif law == "AFT":
            interface = Interface(B, B_f, joints=AFTJoint(CubicSpringDamper(**self.coupling)))
        else:
            interface = Interface(B, B_f, joints=ComplexStiffnessJoint(CubicComplexStiffness(**self.coupling)))
        return FBSProblem(Substructures(self.providers, HarmonicForce(dofs=[0], amplitude=F0)), interface)

    def start(self, problem):
        """Linear solution at the lower end of OMEGA, with the linear part of the coupling law."""
        if self.rigid:
            return problem.linear_state(OMEGA[0])
        return problem.linear_state(OMEGA[0], [self.coupling["k"]], [self.coupling["c"]])

    def reference(self):
        """Every mass a NumericalFRF of its own, every spring an AFT joint between neighbours."""
        first, second = self.first, self.second
        if self.rigid:
            masses = [first["m1"], first["m2"] + second["m1"], second["m2"]]
            springs = [first, second]
        else:
            masses = [first["m1"], first["m2"], second["m1"], second["m2"]]
            springs = [first, self.coupling, second]
        providers = [NumericalFRF.from_modal([0.0], [[1.0 / np.sqrt(m)]]) for m in masses]
        n = len(masses)
        B = np.eye(n - 1, n) - np.eye(n - 1, n, k=1)                 # spring i: mass i - mass i+1
        law = CubicSpringDamper(*([spring[key] for spring in springs] for key in ("k", "alpha", "c")))
        return FBSProblem(Substructures(providers, HarmonicForce(dofs=[self.excited_mass], amplitude=F0)),
                          Interface(B, joints=AFTJoint(law)))
