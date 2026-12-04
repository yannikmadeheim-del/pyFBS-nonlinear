"""Jacobian choices of the Solver: Analytic, FiniteDifference, JacobianFree."""

from .analytic import Analytic
from .finite_difference import FiniteDifference, ForwardDifference, CentralDifference, FiniteDifferenceJacobian
from .jacobian_free import JacobianFree
from .jfnk import (
    EpsilonParameter, NitsolStep, JacobianVectorProduct, FiniteDifferenceJVP,
    Preconditioner, IdentityPreconditioner, DelayedPreconditioner, FullJacobianPreconditioner,
    KrylovSolver, ScipyGMRES,
)

__all__ = [
    "Analytic", "FiniteDifference", "ForwardDifference", "CentralDifference", "FiniteDifferenceJacobian",
    "JacobianFree",
    "EpsilonParameter", "NitsolStep", "JacobianVectorProduct", "FiniteDifferenceJVP",
    "Preconditioner", "IdentityPreconditioner", "DelayedPreconditioner", "FullJacobianPreconditioner",
    "KrylovSolver", "ScipyGMRES",
]
