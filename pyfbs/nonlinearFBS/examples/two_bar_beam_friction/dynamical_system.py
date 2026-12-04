"""
Two bar+beam elements connected by normal contact and dry friction (sketch: system.png).

Two identical cantilever bar+beam elements (Martins, case study 6.4), each one
substructure with three tip DoFs:

    element 1 tip:  q1 (axial), q2 (transverse), q3 (slope)
    element 2 tip:  q4 (axial), q5 (transverse), q6 (slope)

They are uncoupled in the linear system and coupled only at the tips:

    x_N = q5 - q2      normal, contact when x_N > eps  (gap function h = eps - x_N)
    x_T = q1 - q4      tangential, dry friction

Normal contact is rigid (DLFT); friction is f_T = mu f_N tanh(alpha1 d/dt x_T).
Damping C = beta K. Forcing f_ext = [P1 cos, -P2 sin - P5, 0, 0, P5, 0]^T with the
static clamping force P5.
"""

from dataclasses import dataclass

import numpy as np
from numpy import zeros, sin, cos, tanh
from scipy.linalg import eigh

from pyfbs.nonlinearFBS import (DLFTJoint, ForceTimeSeries, FrictionLaw, Interface, NumericalFRF,
                                Substructures)

Q1, Q2, Q3, Q4, Q5, Q6 = range(6)

# interface ordering [normal ; tangential]
N_IF = 2
L_N = np.array([[1.0, 0.0]])
L_F = np.array([[0.0, 1.0]])


@dataclass
class BarBeamParams:
    l:      float = 1.0       # element length
    EA:     float = 1.0 / 3   # axial rigidity
    EI:     float = 1.0 / 3   # bending rigidity
    lam:    float = 1.0       # mass per unit length
    beta:   float = 0.05      # stiffness-proportional damping C = beta K
    eps:    float = 0.01      # initial normal gap h0
    alpha1: float = 150.0     # friction regularization
    mu:     float = 0.1       # friction coefficient
    P1:     float = 0.02      # axial excitation amplitude (q1)
    P2:     float = 0.02      # transverse excitation amplitude (q2)
    P5:     float = 0.05      # static clamping force


def element_matrices(p):
    """Tip block of one cantilever, DoFs [axial, transverse, slope]."""
    l, EA, EI, lam = p.l, p.EA, p.EI, p.lam
    Ke = np.array([
        [EA / l,        0.0,             0.0          ],
        [0.0,      12.0 * EI / l**3, -6.0 * EI / l**2 ],
        [0.0,      -6.0 * EI / l**2,  4.0 * EI / l    ],
    ])
    Me = (lam * l / 210.0) * np.array([
        [70.0,   0.0,        0.0       ],
        [0.0,   78.0,      -11.0 * l   ],
        [0.0,  -11.0 * l,    2.0 * l**2],
    ])
    return Ke, Me


def assemble(p):
    """Block-diagonal M, C, K of both substructures."""
    Ke, Me = element_matrices(p)
    M = zeros((6, 6)); K = zeros((6, 6))
    M[:3, :3] = Me; M[3:, 3:] = Me
    K[:3, :3] = Ke; K[3:, 3:] = Ke
    return M, p.beta * K, K


def modal_model(p):
    """Mass-normalized modes (complete basis), eigenfrequencies and zeta_r = beta Omega_r / 2."""
    M, _, K = assemble(p)
    eigenvalues, Phi = eigh(K, M)
    Omega = np.sqrt(np.clip(eigenvalues, 0.0, None))
    return Omega, Phi, 0.5 * p.beta * Omega


def coupling_matrix():
    """x_rel = B q, ordered [normal ; tangential]."""
    B = zeros((N_IF, 6))
    B[0, Q5] = +1.0; B[0, Q2] = -1.0            # x_N = q5 - q2
    B[1, Q1] = +1.0; B[1, Q4] = -1.0            # x_T = q1 - q4
    return B


class RegularizedCoulomb(FrictionLaw):
    """f_T = mu f_N tanh(alpha1 v_T), driven by the DLFT normal force f_N."""

    def __init__(self, mu, alpha1):
        self.mu, self.alpha1 = mu, alpha1

    def force(self, q, qdot, f_normal, tau):
        return self.mu * f_normal * tanh(self.alpha1 * qdot)

    def jacobian_q(self, q, qdot, f_normal, tau):
        return zeros((len(tau), 1, 1))

    def jacobian_qdot(self, q, qdot, f_normal, tau):
        th = tanh(self.alpha1 * qdot[:, :, 0])
        return (self.mu * f_normal[:, :, 0] * self.alpha1 * (1.0 - th * th))[:, :, None]

    def jacobian_normal(self, q, qdot, f_normal, tau):
        return self.mu * tanh(self.alpha1 * qdot)


class BarBeamDLFT:
    """Two bar+beam elements with rigid DLFT normal contact and regularized friction."""

    def __init__(self, params=None):
        self.p = params or BarBeamParams()
        self.B = coupling_matrix()
        self.mass_matrix, self.damping_matrix, self.stiffness_matrix = assemble(self.p)
        self.angular_eig_freq, self.eig_vec, self.zeta = modal_model(self.p)

    def external_force(self, tau):
        f = zeros((len(tau), 6, 1))
        f[:, Q1, 0] = self.p.P1 * cos(tau)                    # axial -> sliding
        f[:, Q2, 0] = -self.p.P2 * sin(tau) - self.p.P5       # transverse + clamping
        f[:, Q5, 0] = self.p.P5                               # clamping
        return f

    def substructures(self):
        """Both elements from their modal data, with the harmonic forcing and the static clamping."""
        return Substructures(NumericalFRF.from_modal(self.angular_eig_freq, self.eig_vec, self.zeta),
                             excitation=ForceTimeSeries(self.external_force))

    def interface(self, epsilon):
        """DLFT normal contact on x_N with the initial gap eps, friction on x_T."""
        return Interface(self.B, joints=[DLFTJoint(L_N, L_F, friction_law=RegularizedCoulomb(self.p.mu, self.p.alpha1),
                                                   epsilon=epsilon, gap=self.p.eps)])
