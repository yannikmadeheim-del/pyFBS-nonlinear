"""Jacobian-free Newton-Krylov: the Jacobian is only applied to vectors."""
from .jfnk.directional_derivative import FiniteDifferenceJVP, JacobianVectorProduct
from .jfnk.preconditioner import IdentityPreconditioner, Preconditioner
from .jfnk.krylov_solver import ScipyGMRES, KrylovSolver


class JacobianFree:
    """
    Jacobian choice of the :class:`~..solver.Solver`: the corrector solves every Newton
    step with a Krylov method, and the tangent predictor solves its bordered system the
    same way. The Jacobian enters only as products J v, by default from finite
    differences of the residual. All three parts are exchangeable on their own.

    :param jacobian_vector_product: J v; FiniteDifferenceJVP() by default
    :param preconditioner: right preconditioner of the Newton steps; IdentityPreconditioner() by default
    :param krylov_solver: Krylov solver of the Newton steps; ScipyGMRES() by default
    """
    jacobian_free = True

    def __init__(self, jacobian_vector_product: JacobianVectorProduct = None,
                 preconditioner: Preconditioner = None, krylov_solver: KrylovSolver = None):
        self.jvp = FiniteDifferenceJVP() if jacobian_vector_product is None else jacobian_vector_product
        self.preconditioner = IdentityPreconditioner() if preconditioner is None else preconditioner
        self.krylov_solver = ScipyGMRES() if krylov_solver is None else krylov_solver
