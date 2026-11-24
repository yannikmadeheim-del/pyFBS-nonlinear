from abc import ABC, abstractmethod

class Preconditioner(ABC):

    @abstractmethod
    def update(self, function, x, residual, scale=None):
        "Updates the preconditioner-matrix"
        pass

    @abstractmethod
    def apply_inverse(self,w):
        "solves the linear system P*deltaX = w"
        pass


class IdentityPreconditioner(Preconditioner):

    def update(self, function, x, residual, scale=None):
        pass

    def apply_inverse(self, w):
        return w





