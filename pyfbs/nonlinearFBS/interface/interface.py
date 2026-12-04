"""The interface: which DoFs are coupled (topology) and by which laws (joints)."""
import numpy as np

from .joint import Joint


class Interface:
    """
    Topology and joints of the interface.

    Row i of B is interface pair i: Q^rel_i = (B q)_i is its relative displacement, and
    B_f^T distributes its interface force onto the substructure inputs. Every pair is
    compliant (relaxed compatibility, force from a joint law) unless it is listed in
    rigid_pairs; a rigid pair has zero relative displacement and its Lagrange multiplier
    becomes an unknown.

    Joints:

    - :class:`~.aft.AFTJoint` and :class:`~.complex_stiffness.ComplexStiffnessJoint` act on
      chosen compliant pairs. Their pair sets may overlap; the forces then add. A compliant
      pair without a joint carries no force.
    - A :class:`~.dlft.DLFTJoint` acts on all compliant pairs and is the only joint.

    :param B: compatibility matrix on the substructure outputs, (n_int, n_dofs_out)
    :param B_f: equilibrium matrix on the substructure inputs, (n_int, n_dofs_in);
        None uses B (collocated outputs and inputs)
    :param rigid_pairs: row indices of B that are coupled rigidly
    :param joints: list of joints on the compliant pairs
    """

    def __init__(self, B, B_f=None, rigid_pairs=(), joints=()):
        self.B = np.asarray(B, dtype=float)
        self.B_f = self.B if B_f is None else np.asarray(B_f, dtype=float)
        if self.B.ndim != 2 or self.B_f.ndim != 2 or self.B_f.shape[0] != self.B.shape[0]:
            raise ValueError(f"B and B_f must be 2D with the same number of rows (pairs), "
                             f"got {self.B.shape} and {self.B_f.shape}")
        self.n_int = self.B.shape[0]

        requested = np.asarray(rigid_pairs, dtype=int).reshape(-1)
        self.rigid_pairs = np.unique(requested)
        if (len(self.rigid_pairs) != len(requested) or np.any(self.rigid_pairs < 0)
                or np.any(self.rigid_pairs >= self.n_int)):
            raise ValueError(f"rigid_pairs must be distinct row indices of B in [0, {self.n_int})")
        self.compliant_pairs = np.setdiff1d(np.arange(self.n_int), self.rigid_pairs)
        self.n_J, self.n_rig = len(self.compliant_pairs), len(self.rigid_pairs)

        if isinstance(joints, Joint):
            joints = [joints]
        self.joints = list(joints)
        if self.n_J > 0 and not self.joints:
            raise ValueError("Compliant pairs need at least one joint; list rigidly coupled pairs "
                             "in rigid_pairs")
        if self.n_J == 0 and self.joints:
            raise ValueError("Joints need compliant pairs, but every pair is rigid")
        if any(joint.needs_coupling for joint in self.joints) and len(self.joints) > 1:
            raise ValueError("A DLFT joint acts on all compliant pairs and must be the only joint")
        # position of every joint's pairs within the compliant pairs
        self.joint_positions = [self._positions(joint.pairs) for joint in self.joints]

    def _positions(self, pairs):
        if isinstance(pairs, str):
            if pairs != "all":
                raise ValueError(f"pairs must be 'all' or row indices of B, got '{pairs}'")
            return np.arange(self.n_J)
        pairs = np.asarray(pairs, dtype=int).reshape(-1)
        if len(np.unique(pairs)) != len(pairs) or np.any(pairs < 0) or np.any(pairs >= self.n_int):
            raise ValueError(f"Joint pairs must be distinct row indices of B in [0, {self.n_int})")
        if np.any(np.isin(pairs, self.rigid_pairs)):
            raise ValueError("A joint cannot act on a rigid pair")
        return np.searchsorted(self.compliant_pairs, pairs)
