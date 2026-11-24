"""Building blocks of the Jacobian-free Newton-Krylov corrector: Jacobian-vector
products, preconditioners and Krylov solvers, each exchangeable on its own."""

from .directional_derivative import (
    EpsilonParameter,
    NitsolStep,
    JacobianVectorProduct,
    FiniteDifferenceJVP,
)

from .preconditioner import (
    Preconditioner,
    IdentityPreconditioner,
)

from .krylov_solver import (
    KrylovSolver,
    ScipyGMRES,
)

__all__ = [
    "EpsilonParameter",
    "NitsolStep",
    "JacobianVectorProduct",
    "FiniteDifferenceJVP",
    "Preconditioner",
    "IdentityPreconditioner",
    "KrylovSolver",
    "ScipyGMRES",
]
