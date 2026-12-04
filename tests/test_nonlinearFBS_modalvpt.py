"""NumericalFRF with VP-projected mode shapes against the runtime VPT T_u Y T_f of the
physical receptance."""
import numpy as np

from pyfbs.nonlinearFBS import NumericalFRF


def _setup(seed, n_modes, n_chn, n_imp, N_vp, zeta=0.02):
    rng = np.random.default_rng(seed)
    Omega = np.sort(rng.uniform(50.0, 500.0, n_modes))
    Phi_c = rng.standard_normal((n_chn, n_modes))     # physical channel modes
    Phi_i = rng.standard_normal((n_imp, n_modes))     # physical impact modes
    Tu = rng.standard_normal((N_vp, n_chn))           # VPT response matrix
    Tf = rng.standard_normal((n_imp, N_vp))           # VPT load matrix
    # physical provider over stacked [channels; impacts]
    physical = NumericalFRF.from_modal(Omega, np.vstack([Phi_c, Phi_i]), modal_damping=zeta)
    chn, imp = np.arange(n_chn), n_chn + np.arange(n_imp)
    # the same substructure synthesized directly in VP space
    folded = NumericalFRF(Omega, Tu @ Phi_c, Tf.T @ Phi_i, modal_damping=zeta)
    return physical, folded, Tu, Tf, chn, imp, N_vp


def test_fold_matches_runtime_vpt():
    """NumericalFRF(Psi_out, Psi_in) == T_u Y_phys T_f (the operation of VPT.apply_vpt)."""
    physical, folded, Tu, Tf, chn, imp, N_vp = _setup(0, 8, 6, 5, 3)
    harmonics, omega = np.array([0, 1, 2, 3]), 123.4
    vp = np.arange(N_vp)

    Y_reference = Tu @ physical.frf(omega, harmonics, chn, imp) @ Tf
    Y_folded = folded.frf(omega, harmonics, vp, vp)

    assert Y_folded.shape == (len(harmonics), N_vp, N_vp)
    assert np.allclose(Y_folded, Y_reference, rtol=1e-10, atol=1e-12)


def test_fold_derivative_matches_runtime_vpt():
    """d/domega of the fold == T_u dY_phys/domega T_f (T_u, T_f constant in omega)."""
    physical, folded, Tu, Tf, chn, imp, N_vp = _setup(1, 6, 4, 4, 2)
    harmonics, omega = np.array([1, 2]), 80.0
    vp = np.arange(N_vp)

    dY_reference = Tu @ physical.dfrf_domega(omega, harmonics, chn, imp) @ Tf
    dY_folded = folded.dfrf_domega(omega, harmonics, vp, vp)
    assert np.allclose(dY_folded, dY_reference, rtol=1e-10, atol=1e-12)


def test_dof_counts_are_Nvp():
    _, folded, _, _, _, _, N_vp = _setup(2, 5, 4, 3, 2)
    assert folded.n_dofs_out == folded.n_dofs_in == N_vp      # = columns of B and B_f
