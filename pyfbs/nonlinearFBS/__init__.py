# Ported into pyFBS from pyhbm (branch vandcard_DLFT, commit 462a081).
"""Nonlinear FBS: multi-harmonic balance with numerical continuation for substructures
coupled through nonlinear joints, in three groups:

- substructures: FRF providers and the external force
- interface: topology (B, B_f, rigid pairs) and joints (AFT, DLFT, complex stiffness)
- solver: harmonics, N_t, Jacobian choice, predictor, corrector and step control

FBSProblem couples the first two; the Solver returns a Branch.
"""

from .substructures import (
    FRFProvider, AmplitudeFRFProvider, NumericalFRF, ExperimentalFRF, ExperimentalAmplitudeFRF,
    Substructures, Excitation, HarmonicForce, ForceTimeSeries,
    CraigBampton, ReducedModel,
)
from .interface import (
    TimeDomainLaw, FrictionLaw, ComplexStiffnessLaw, ComplexStiffnessTable,
    Joint, JointPoint, CompliantCoupling, AFTJoint, DLFTJoint, ComplexStiffnessJoint, Interface,
    RBE2, RBE3,
)
from .monolithic import MonolithicProblem, MonolithicState
from .problem import FBSProblem, State
from .solver import (
    Fourier, FourierReal, set_discretisation, physical_amplitude,
    Analytic, FiniteDifference, ForwardDifference, CentralDifference, JacobianFree,
    FiniteDifferenceJVP, NitsolStep, IdentityPreconditioner, FullJacobianPreconditioner, ScipyGMRES,
    NewtonSettings, TangentPredictor, SecantPredictor, ArcLengthConstraint, OrthogonalConstraint,
    StepLengthControl, FixedScaling, AutomaticScaling, Solver,
)
from .results import Branch

__all__ = [
    "FRFProvider", "AmplitudeFRFProvider", "NumericalFRF", "ExperimentalFRF", "ExperimentalAmplitudeFRF",
    "Substructures", "Excitation", "HarmonicForce", "ForceTimeSeries",
    "TimeDomainLaw", "FrictionLaw", "ComplexStiffnessLaw", "ComplexStiffnessTable",
    "Joint", "JointPoint", "CompliantCoupling", "AFTJoint", "DLFTJoint", "ComplexStiffnessJoint", "Interface",
    "FBSProblem", "State",
    "Fourier", "FourierReal", "set_discretisation", "physical_amplitude",
    "Analytic", "FiniteDifference", "ForwardDifference", "CentralDifference", "JacobianFree",
    "FiniteDifferenceJVP", "NitsolStep", "IdentityPreconditioner", "FullJacobianPreconditioner", "ScipyGMRES",
    "NewtonSettings", "TangentPredictor", "SecantPredictor", "ArcLengthConstraint", "OrthogonalConstraint",
    "StepLengthControl", "FixedScaling", "AutomaticScaling", "Solver",
    "Branch",
    "CraigBampton", "ReducedModel", "RBE2", "RBE3", "MonolithicProblem", "MonolithicState",
]
