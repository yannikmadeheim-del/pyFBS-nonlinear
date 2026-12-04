"""Interface: how the substructures are connected (topology B, B_f, rigid pairs) and by
which force laws (joints)."""

from .laws import TimeDomainLaw, FrictionLaw, ComplexStiffnessLaw, ComplexStiffnessTable
from .joint import Joint, JointPoint, CompliantCoupling
from .aft import AFTJoint
from .dlft import DLFTJoint
from .complex_stiffness import ComplexStiffnessJoint
from .interface import Interface

__all__ = [
    "TimeDomainLaw", "FrictionLaw", "ComplexStiffnessLaw", "ComplexStiffnessTable",
    "Joint", "JointPoint", "CompliantCoupling",
    "AFTJoint", "DLFTJoint", "ComplexStiffnessJoint", "Interface",
]
