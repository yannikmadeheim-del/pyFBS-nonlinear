"""Analytic Jacobians of the FBSProblem."""


class Analytic:
    """
    Jacobian choice of the :class:`~..solver.Solver`: dR/dX and dR/domega from the
    closed-form derivatives of the problem (substructure FRF derivatives and joint
    tangents).
    """
    jacobian_free = False

    def jacobian(self, problem, x):
        """dR/dX at x, (n, n)."""
        return problem.jacobian(x)

    def dR_domega(self, problem, x):
        """dR/domega at x, (n, 1)."""
        return problem.dR_domega(x)
