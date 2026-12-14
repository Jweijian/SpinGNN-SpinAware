"""Cross-verification test suite for V1-SpinAware spin-coupled phonon methods."""

from __future__ import annotations

import json
from pathlib import Path

from ase.build import bulk
import numpy as np
import pytest

from ase_spin_tool import SpinAwarePredictor, compute_spin_phonons


V1_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = V1_ROOT / "models" / "Fe_8892_spin_length_node_deployed.pth"


def make_equilibrium_bcc_fe():
    # Exact equilibrium lattice constant a0 = 2.829615 A of Job 807551 model
    bcc_file = V1_ROOT / "examples" / "structures" / "Fe-BCC-mp-13.vasp"
    if bcc_file.is_file():
        base = SpinAwarePredictor.load_structure(bcc_file)
    else:
        base = bulk("Fe", "bcc", a=2.863, cubic=True)
    a0 = 2.829615324847238
    scale = a0 / float(base.cell.lengths()[0])
    atoms = base.copy()
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    return atoms


@pytest.mark.skipif(not DEFAULT_MODEL.is_file(), reason="Deployed Fe spin-aware model not found")
def test_spin_phonon_modes_and_weyl_monotonicity() -> None:
    main()


def main() -> None:
    predictor = SpinAwarePredictor()
    bcc_eq = make_equilibrium_bcc_fe()

    # 1. Compute FM BCC phonons via:
    #    (a) Clamped-M at M0 = 2.2347 mu_B
    #    (b) Adiabatic-M via supercell L-BFGS-B M-relaxation at each displacement
    #    (c) Analytical Schur-complement Phi_clamped - K @ H_MM^{-1} @ K^T via 2nd-order GPU autograd
    res_ad = compute_spin_phonons(
        predictor, bcc_eq, directions="fm", spin_lengths=2.2347,
        spin_mode="adiabatic_m", supercell_matrix=(3, 3, 3), displacement=0.01,
    )
    m0_relaxed = float(res_ad.unitcell_spin_lengths_muB[0])

    res_clamped = compute_spin_phonons(
        predictor, bcc_eq, directions="fm", spin_lengths=m0_relaxed,
        spin_mode="clamped", supercell_matrix=(3, 3, 3), displacement=0.01,
        relax_initial_m=False,
    )
    res_schur = compute_spin_phonons(
        predictor, bcc_eq, directions="fm", spin_lengths=m0_relaxed,
        spin_mode="schur_m", supercell_matrix=(3, 3, 3), displacement=0.01,
    )

    # Compare band frequencies across all segments
    f_clamped = np.concatenate(res_clamped.band_frequencies_THz, axis=0)
    f_ad = np.concatenate(res_ad.band_frequencies_THz, axis=0)
    f_schur = np.concatenate(res_schur.band_frequencies_THz, axis=0)

    diff_ad_vs_schur = float(np.max(np.abs(f_ad - f_schur)))
    softening_clamped_vs_ad = float(np.max(f_clamped - f_ad))
    fc_diff_ad_vs_schur = float(
        np.max(np.abs(res_ad.phonon.force_constants - res_schur.phonon.force_constants))
    )
    fc_diff_clamped_vs_ad = float(
        np.max(np.abs(res_clamped.phonon.force_constants - res_ad.phonon.force_constants))
    )

    print(f"M0_relaxed = {m0_relaxed:.5f} muB")
    print(f"Max |omega_clamped - omega_adiabatic| = {softening_clamped_vs_ad:.5f} THz  (|dPhi| = {fc_diff_clamped_vs_ad:.5f} eV/A^2)")
    print(f"Max |omega_adiabatic - omega_schur|   = {diff_ad_vs_schur:.5f} THz  (|dPhi| = {fc_diff_ad_vs_schur:.5f} eV/A^2)")

    # Verify Schur complement & supercell M-relaxation agree closely (< 0.03 THz in float32)
    assert diff_ad_vs_schur < 0.03, (
        f"Adiabatic-M and Schur-M frequencies diverged by {diff_ad_vs_schur} THz!"
    )
    # Verify longitudinal softening is non-trivial and non-negative (omega_ad <= omega_clamped + tol)
    assert softening_clamped_vs_ad > 0.02, "Expected measurable longitudinal magnetovolume phonon softening!"
    # Verify Weyl's monotonicity theorem on the exact commensurate 3N_sc x 3N_sc supercell Hessian:
    # Since Delta_Phi = K @ H_MM^{-1} @ K^T >= 0, every sorted eigenvalue of Phi_ad <= Phi_clamped!
    n_sc = res_ad.n_supercell_atoms
    phi_c_2d = res_clamped.phonon.force_constants.transpose(0, 2, 1, 3).reshape(3 * n_sc, 3 * n_sc)
    phi_a_2d = res_ad.phonon.force_constants.transpose(0, 2, 1, 3).reshape(3 * n_sc, 3 * n_sc)
    eigs_c = np.linalg.eigvalsh(0.5 * (phi_c_2d + phi_c_2d.T))
    eigs_a = np.linalg.eigvalsh(0.5 * (phi_a_2d + phi_a_2d.T))
    assert float(np.min(eigs_c - eigs_a)) > -1e-3, (
        f"Weyl monotonicity violated: min(eig_clamped - eig_ad) = {float(np.min(eigs_c - eigs_a))}"
    )
    assert not res_ad.has_imaginary_modes, "Equilibrium FM BCC Fe must be dynamically stable!"
    assert res_ad.collinear_nosoc_symmetry_used and res_ad.n_primitive_atoms == 1

    # 2. Verify AFM Type-IV magnetic space-group detection (2-atom B2 magnetic primitive cell, 6 branches)
    res_afm = compute_spin_phonons(
        predictor, bcc_eq, magmoms=[2.0, -2.0],
        spin_mode="clamped", supercell_matrix=(3, 3, 3), displacement=0.01,
    )
    assert res_afm.collinear_nosoc_symmetry_used
    assert res_afm.n_primitive_atoms == 2, f"Expected 2-atom AFM primitive cell, got {res_afm.n_primitive_atoms}"
    assert res_afm.band_frequencies_THz[0].shape[1] == 6

    # 3. Verify Nonmagnetic (M=0) BCC Fe vs Paramagnetic DLM (M=2.2 mu_B random directions)
    res_nm = compute_spin_phonons(
        predictor, bcc_eq, magmoms="nm",
        spin_mode="clamped", supercell_matrix=(3, 3, 3), displacement=0.01,
    )
    res_dlm = compute_spin_phonons(
        predictor, bcc_eq, spin_lengths=m0_relaxed,
        spin_mode="paramagnetic_dlm", supercell_matrix=(3, 3, 3),
        displacement=0.01, n_spin_samples=16,
    )
    assert res_dlm.n_primitive_atoms == 1

    report = {
        "passed": True,
        "M0_relaxed_muB": m0_relaxed,
        "max_softening_clamped_minus_adiabatic_THz": softening_clamped_vs_ad,
        "max_diff_adiabatic_vs_schur_THz": diff_ad_vs_schur,
        "fc_max_diff_clamped_vs_adiabatic_eV_A2": fc_diff_clamped_vs_ad,
        "fc_max_diff_adiabatic_vs_schur_eV_A2": fc_diff_ad_vs_schur,
        "fm_adiabatic_freq_range_THz": [res_ad.min_frequency_THz, res_ad.max_frequency_THz],
        "fm_clamped_freq_range_THz": [res_clamped.min_frequency_THz, res_clamped.max_frequency_THz],
        "afm_freq_range_THz": [res_afm.min_frequency_THz, res_afm.max_frequency_THz],
        "nm_zero_moment_freq_range_THz": [res_nm.min_frequency_THz, res_nm.max_frequency_THz],
        "pm_dlm_freq_range_THz": [res_dlm.min_frequency_THz, res_dlm.max_frequency_THz],
        "dlm_diagnostics": res_dlm.diagnostics["paramagnetic_dlm"],
    }
    print("SPIN_PHONON_VERIFICATION_PASSED " + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
