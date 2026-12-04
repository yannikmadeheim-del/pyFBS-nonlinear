"""Solver: how an FBSProblem is solved (discretisation, Jacobian choice, predictor and
corrector, step control)."""

from .fourier import Fourier, FourierReal, set_discretisation, physical_amplitude
from .jacobian import (
    Analytic, FiniteDifference, ForwardDifference, CentralDifference, JacobianFree,
    FiniteDifferenceJVP, NitsolStep, IdentityPreconditioner, FullJacobianPreconditioner, ScipyGMRES,
)
from .newton import NewtonSettings, NewtonRaphson, NewtonKrylov
from .predictor import TangentPredictor, SecantPredictor
from .constraint import ArcLengthConstraint, OrthogonalConstraint
from .step_control import StepLengthControl, FixedScaling, AutomaticScaling
from .solver import Solver

__all__ = [
    "Fourier", "FourierReal", "set_discretisation", "physical_amplitude",
    "Analytic", "FiniteDifference", "ForwardDifference", "CentralDifference", "JacobianFree",
    "FiniteDifferenceJVP", "NitsolStep", "IdentityPreconditioner", "FullJacobianPreconditioner", "ScipyGMRES",
    "NewtonSettings", "NewtonRaphson", "NewtonKrylov",
    "TangentPredictor", "SecantPredictor",
    "ArcLengthConstraint", "OrthogonalConstraint",
    "StepLengthControl", "FixedScaling", "AutomaticScaling",
    "Solver",
]
