"""The uncoupled substructures: block-diagonal admittance Y = blkdiag(Y^1, ..., Y^Ns)
plus the external force F^ext on their input DoFs."""
import numpy as np

from .providers import FRFProvider
from .excitation import Excitation


class Substructures:
    """
    Uncoupled substructures, each supplied by its own FRF provider, and their excitation.

    Substructure s owns a contiguous range of output DoFs and of input DoFs, in the order
    of the providers list; the global DoF numbering (columns of B and B_f) follows that
    order. Output and input ranges are separate, so rectangular (non-collocated)
    providers are allowed. Entries between different substructures are zero. A single
    provider that already holds several substructures is a list of one.

    Amplitude-dependent providers add one unknown each, the physical first-harmonic
    amplitude a^s at their control DoF, in the order of the providers list.

    :param providers: FRF providers, or a single provider
    :param excitation: :class:`~.excitation.Excitation` on the global input DoFs; None for
        no external force
    """

    def __init__(self, providers, excitation: Excitation = None):
        if isinstance(providers, FRFProvider):
            providers = [providers]
        self.providers = list(providers)
        if not self.providers:
            raise ValueError("Substructures needs at least one provider")
        for provider in self.providers:
            frf_type = getattr(provider, "frf_type", "receptance")
            if frf_type != "receptance":
                raise ValueError(f"All providers must synthesize receptance, got '{frf_type}'")
        self.excitation = excitation
        n_out = [provider.n_dofs_out for provider in self.providers]
        n_in = [provider.n_dofs_in for provider in self.providers]
        self._out_offsets = np.concatenate(([0], np.cumsum(n_out)))   # (Ns + 1,)
        self._in_offsets = np.concatenate(([0], np.cumsum(n_in)))
        # amplitude-dependent substructures: their position in the amplitude vector a
        # and their global control DoFs
        self._amplitude_index = {}
        control_dofs = []
        for s, provider in enumerate(self.providers):
            if getattr(provider, "amplitude_dependent", False):
                self._amplitude_index[s] = len(control_dofs)
                control_dofs.append(self._out_offsets[s] + provider.control_dof)
        self.control_dofs = np.asarray(control_dofs, dtype=int)
        self.n_amplitudes = len(control_dofs)

    @property
    def n_dofs_out(self) -> int:
        return int(self._out_offsets[-1])

    @property
    def n_dofs_in(self) -> int:
        return int(self._in_offsets[-1])

    @property
    def reference_amplitudes(self) -> np.ndarray:
        """Small-amplitude limits of the amplitude-dependent substructures, shape (N_a,)."""
        return np.array([self.providers[s].reference_amplitude for s in self._amplitude_index])

    def external_force(self, tau) -> np.ndarray:
        """f^ext(tau) on all input DoFs, shape (N_t, n_dofs_in, 1)."""
        if self.excitation is None:
            return np.zeros((len(tau), self.n_dofs_in, 1))
        return self.excitation.time_series(tau, self.n_dofs_in)

    def _amplitude(self, amplitudes, s):
        if amplitudes is None:
            raise ValueError("Amplitude-dependent substructures need amplitudes")
        return float(np.asarray(amplitudes)[self._amplitude_index[s]])

    def _blocks(self, out_dofs, in_dofs):
        """Per substructure: its index, its provider, the positions within the requested
        out/in lists and the corresponding local DoF indices."""
        out_dofs, in_dofs = np.atleast_1d(out_dofs), np.atleast_1d(in_dofs)
        for s, provider in enumerate(self.providers):
            out_mask = (out_dofs >= self._out_offsets[s]) & (out_dofs < self._out_offsets[s + 1])
            in_mask = (in_dofs >= self._in_offsets[s]) & (in_dofs < self._in_offsets[s + 1])
            if np.any(out_mask) and np.any(in_mask):
                yield (s, provider, np.flatnonzero(out_mask), np.flatnonzero(in_mask),
                       out_dofs[out_mask] - self._out_offsets[s],
                       in_dofs[in_mask] - self._in_offsets[s])

    def _assemble(self, method, omega, harmonics, out_dofs, in_dofs, amplitudes):
        result = np.zeros((len(harmonics), np.size(out_dofs), np.size(in_dofs)), dtype=complex)
        for s, provider, out_positions, in_positions, local_out, local_in in self._blocks(out_dofs, in_dofs):
            amplitude = self._amplitude(amplitudes, s) if s in self._amplitude_index else None
            block = getattr(provider, method)(omega, harmonics, local_out, local_in, amplitude)
            result[:, out_positions[:, None], in_positions[None, :]] = block
        return result

    def frf(self, omega, harmonics, out_dofs, in_dofs, amplitudes=None) -> np.ndarray:
        """Y(n omega)[out_dofs, in_dofs], shape (Nh, |out|, |in|)."""
        return self._assemble("frf", omega, harmonics, out_dofs, in_dofs, amplitudes)

    def dfrf_domega(self, omega, harmonics, out_dofs, in_dofs, amplitudes=None) -> np.ndarray:
        """dY/domega; amplitude-dependent blocks at fixed amplitude."""
        return self._assemble("dfrf_domega", omega, harmonics, out_dofs, in_dofs, amplitudes)

    def dfrf_damplitude(self, omega, harmonics, out_dofs, in_dofs, amplitudes) -> np.ndarray:
        """dY/da^s at fixed omega for every amplitude, shape (N_a, Nh, |out|, |in|);
        entry s is nonzero only in the block of substructure s."""
        result = np.zeros((self.n_amplitudes, len(harmonics), np.size(out_dofs), np.size(in_dofs)),
                          dtype=complex)
        for s, provider, out_positions, in_positions, local_out, local_in in self._blocks(out_dofs, in_dofs):
            if s in self._amplitude_index:
                result[self._amplitude_index[s]][:, out_positions[:, None], in_positions[None, :]] = \
                    provider.dfrf_damplitude(omega, harmonics, local_out, local_in,
                                             self._amplitude(amplitudes, s))
        return result
