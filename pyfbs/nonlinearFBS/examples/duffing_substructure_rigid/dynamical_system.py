"""
Amplitude-dependent substructure A rigidly coupled to a linear substructure B.

A: three masses in a chain with a cubic spring f = alpha q^3 from mass A0 to
ground. Its first-harmonic admittance is supplied by DuffingFRF, an
AmplitudeFRFProvider with A0 as control DoF. B: linear chain of three masses,
from its modal data. A1-B0 and A2-B2 are coupled rigidly; the excitation
acts on A0.
"""
import numpy as np
from scipy.linalg import eigh

from pyfbs.nonlinearFBS import AmplitudeFRFProvider, HarmonicForce, Interface, NumericalFRF, Substructures


class DuffingFRF(AmplitudeFRFProvider):
    """
    First-harmonic admittance of a linear substructure (M, C, K) with a cubic
    spring f = alpha q_c^3 from the control DoF c to ground:

        Y(omega, a) = (K + 3/4 alpha a^2 e_c e_c^T - omega^2 M + i omega C)^-1

    3/4 alpha a^2 is the first-harmonic equivalent stiffness of the cubic spring
    at amplitude a, so this Y is exact for the first-harmonic balance of that
    system. Small models only (dense inverse).
    """

    def __init__(self, M, C, K, alpha, control_dof):
        self.M, self.C, self.K = (np.atleast_2d(np.asarray(matrix, dtype=float)) for matrix in (M, C, K))
        if not (self.M.shape == self.C.shape == self.K.shape and self.M.shape[0] == self.M.shape[1]):
            raise ValueError("M, C and K must be square and of equal size")
        self.alpha = float(alpha)
        self._control_dof = int(control_dof)
        if not 0 <= self._control_dof < self.n_dofs:
            raise ValueError(f"control_dof must lie in [0, {self.n_dofs})")

    @property
    def n_dofs(self) -> int:
        return self.M.shape[0]

    @property
    def n_dofs_out(self) -> int:
        return self.n_dofs

    @property
    def n_dofs_in(self) -> int:
        return self.n_dofs

    @property
    def control_dof(self) -> int:
        return self._control_dof

    def _admittance(self, omega, amplitude):
        Z = self.K - omega ** 2 * self.M + 1j * omega * self.C
        Z[self._control_dof, self._control_dof] += 0.75 * self.alpha * amplitude ** 2
        return np.linalg.inv(Z)

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        self.check_first_harmonic(harmonics)
        return self._admittance(omega, amplitude)[np.ix_(out_dofs, in_dofs)][None]

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitude=None):
        self.check_first_harmonic(harmonics)
        Y = self._admittance(omega, amplitude)
        dZ = -2.0 * omega * self.M + 1j * self.C                        # dY/domega = -Y dZ/domega Y
        return (-Y @ dZ @ Y)[np.ix_(out_dofs, in_dofs)][None]

    def dfrf_damplitude(self, omega, harmonics, out_dofs, in_dofs, amplitude):
        self.check_first_harmonic(harmonics)
        Y = self._admittance(omega, amplitude)
        column, row = Y[:, [self._control_dof]], Y[[self._control_dof], :]
        return (-1.5 * self.alpha * amplitude * column @ row)[np.ix_(out_dofs, in_dofs)][None]


def chain(n, m, k):
    """Mass and stiffness matrix of n masses m in a row, joined by springs k;
    the first mass is attached to ground, the last end is free."""
    M = m * np.eye(n)
    K = k * (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    K[-1, -1] = k
    return M, K


class RigidDuffingCoupling:
    """Parameters, substructures and interface of the example."""

    def __init__(self, m=1.0, k=1.0e4, alpha=5.0e8, beta=2.0e-5, zeta_B=0.02, F0=1.0):
        self.M_A, self.K_A = chain(3, m, k)
        self.C_A = beta * self.K_A                                   # stiffness-proportional damping
        M_B, K_B = chain(3, 0.5 * m, 2.0 * k)
        eigenvalues, self.phi_B = eigh(K_B, M_B)                     # mass-normalized modes
        self.omega_B = np.sqrt(eigenvalues)
        self.alpha, self.zeta_B, self.F0 = alpha, zeta_B, F0

        self.B = np.zeros((2, 6))                                    # DoFs: A0 A1 A2 | B0 B1 B2
        self.B[0, 1], self.B[0, 3] = 1.0, -1.0                       # A1 - B0
        self.B[1, 2], self.B[1, 5] = 1.0, -1.0                       # A2 - B2
        self.omega_ref = float(np.sqrt(eigh(self.K_A, self.M_A, eigvals_only=True)[0]))

    def substructures(self, alpha=None):
        """A as amplitude-dependent DuffingFRF (control DoF A0), B linear, excitation on A0;
        alpha=0 gives the linear system."""
        return Substructures(
            [DuffingFRF(self.M_A, self.C_A, self.K_A, self.alpha if alpha is None else alpha, control_dof=0),
             NumericalFRF.from_modal(self.omega_B, self.phi_B, self.zeta_B)],
            excitation=HarmonicForce(dofs=[0], amplitude=self.F0))

    def interface(self):
        """Both pairs rigid: no joint law."""
        return Interface(self.B, rigid_pairs=[0, 1])
