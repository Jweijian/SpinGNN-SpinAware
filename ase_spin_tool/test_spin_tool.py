"""Comprehensive verification tests for V1-SpinAware installation and ASE spin toolkit."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from ase.build import bulk
import numpy as np
import torch

from ase_spin_tool import (
    SpinAwarePredictor,
    deploy_spin_aware_model,
    prepare_magmoms,
    set_atoms_magmoms,
)


V1_ROOT = Path(__file__).resolve().parents[1]


def test_magmom_parsing() -> None:
    # 1. Collinear signed scalars -> unit +z/-z and non-negative spin_lengths
    dirs, lens = prepare_magmoms(2, [2.2, -1.8])
    np.testing.assert_allclose(dirs, [[0, 0, 1], [0, 0, -1]])
    np.testing.assert_allclose(lens, [2.2, 1.8])

    # 2. Scalar FM along custom axis [1, 1, 0]
    dirs, lens = prepare_magmoms(2, -2.0, axis=(1.0, 1.0, 0.0))
    s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(dirs, [[-s2, -s2, 0.0], [-s2, -s2, 0.0]])
    np.testing.assert_allclose(lens, [2.0, 2.0])

    # 3. 3D Cartesian vectors including a zero-moment site
    dirs, lens = prepare_magmoms(2, [[0.0, 3.0, 4.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(dirs, [[0.0, 0.6, 0.8], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(lens, [5.0, 0.0])

    # 4. 3-atom ambiguity guard
    try:
        prepare_magmoms(3, [1.0, 2.0, 3.0], mode="auto")
        raise AssertionError("Expected ValueError for ambiguous length-3 1D input on 3 atoms")
    except ValueError:
        pass
    dirs_col, lens_col = prepare_magmoms(3, [1.0, -2.0, 0.0], mode="collinear")
    np.testing.assert_allclose(dirs_col[:, 2], [1.0, -1.0, 0.0])
    np.testing.assert_allclose(lens_col, [1.0, 2.0, 0.0])

    # 5. Decoupled preset + spin_lengths, and negative spin_length rejection
    dirs_afm, lens_afm = prepare_magmoms(2, directions="afm", spin_lengths=2.35)
    np.testing.assert_allclose(dirs_afm, [[0, 0, 1], [0, 0, -1]])
    np.testing.assert_allclose(lens_afm, [2.35, 2.35])
    try:
        prepare_magmoms(2, directions="fm", spin_lengths=-1.0)
        raise AssertionError("Expected ValueError for negative spin_lengths")
    except ValueError:
        pass


def test_end_to_end_physics_and_deploy() -> None:
    bcc_path = V1_ROOT / "examples" / "structures" / "Fe-BCC-mp-13.vasp"
    if bcc_path.is_file():
        bcc = SpinAwarePredictor.load_structure(bcc_path)
    else:
        bcc = bulk("Fe", "bcc", a=2.863, cubic=True)

    fcc = bulk("Fe", "fcc", a=3.58, cubic=True)

    predictor = SpinAwarePredictor(
        config_path=V1_ROOT / "config.yaml",
        allow_untrained_config=True,
        reference_atoms=bcc,
    )
    assert predictor.spin_length_as_node is True

    # 1. FCC low-spin vs high-spin at IDENTICAL structure and FM spin directions MUST differ
    res_low = predictor.predict(fcc, directions="fm", spin_lengths=0.70, compute_longitudinal_grad=True)
    res_high = predictor.predict(fcc, directions="fm", spin_lengths=2.50, compute_longitudinal_grad=True)
    assert abs(res_low.energy_eV - res_high.energy_eV) > 1e-5, (
        f"Expected FCC energy to respond to spin_length; got {res_low.energy_eV} vs {res_high.energy_eV}"
    )

    # 2. Time-reversal invariance: E(+M) == E(-M)
    res_up = predictor.predict(bcc, magmoms=[2.2, 2.2])
    res_dn = predictor.predict(bcc, magmoms=[-2.2, -2.2])
    np.testing.assert_allclose(res_up.energy_eV, res_dn.energy_eV, rtol=1e-5, atol=1e-5)

    # 3. NoSOC global spin-rotation invariance: FM along +z vs FM along [1, 1, 1]
    res_diag = predictor.predict(bcc, directions=[1.0, 1.0, 1.0], spin_lengths=2.2)
    np.testing.assert_allclose(res_up.energy_eV, res_diag.energy_eV, rtol=1e-5, atol=1e-5)

    # 4. Direct ASE cache invalidation when ONLY `spin_length` changes
    atoms_ase = predictor.attach(bcc, directions="fm", spin_lengths=1.2)
    e1 = float(atoms_ase.get_potential_energy())
    atoms_ase.set_array("spin_length", np.full(len(atoms_ase), 2.4))
    e2 = float(atoms_ase.get_potential_energy())
    assert abs(e1 - e2) > 1e-5, "ASE calculator failed to invalidate cache when spin_length changed!"

    # 5. Longitudinal derivative dE/dM vs central finite difference (eps=1e-2 avoids float32 ULP cancellation)
    eps = 1e-2
    e_plus = predictor.predict(bcc, directions="fm", spin_lengths=2.2 + eps).energy_eV
    e_minus = predictor.predict(bcc, directions="fm", spin_lengths=2.2 - eps).energy_eV
    fd_total_grad = (e_plus - e_minus) / (2.0 * eps)
    res_grad = predictor.predict(bcc, directions="fm", spin_lengths=2.2, compute_longitudinal_grad=True)
    assert res_grad.dE_dspin_length_eV_per_muB is not None
    auto_total_grad = float(np.sum(res_grad.dE_dspin_length_eV_per_muB))
    np.testing.assert_allclose(auto_total_grad, fd_total_grad, rtol=1e-2, atol=2e-3)

    # 6. Save raw state_dict -> load via raw checkpoint (+ config with avg_num_neighbors='auto')
    #    -> deploy TorchScript .pth -> verify exact agreement across all three!
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_ckpt = tmp / "best_model.pth"
        deployed_pth = tmp / "deployed_spin_aware.pth"
        torch.save(predictor.calculator.model.state_dict(), raw_ckpt)

        pred_from_ckpt = SpinAwarePredictor(
            model_path=raw_ckpt,
            config_path=V1_ROOT / "config.yaml",
            device=predictor.device,
        )
        deploy_spin_aware_model(
            deployed_pth,
            checkpoint_path=raw_ckpt,
            config_path=V1_ROOT / "config.yaml",
        )
        pred_from_deployed = SpinAwarePredictor(
            model_path=deployed_pth,
            device=predictor.device,
        )
        assert pred_from_deployed.spin_length_as_node is True

        bcc_disp = bcc.copy()
        bcc_disp.positions[0, 0] += 0.08
        noncollinear = [[1.6, 0.8, 1.2], [-0.9, 1.4, 1.1]]
        r0 = predictor.predict(bcc_disp, magmoms=noncollinear, compute_longitudinal_grad=True)
        r1 = pred_from_ckpt.predict(bcc_disp, magmoms=noncollinear, compute_longitudinal_grad=True)
        r2 = pred_from_deployed.predict(bcc_disp, magmoms=noncollinear, compute_longitudinal_grad=True)

        np.testing.assert_allclose(r0.energy_eV, r1.energy_eV, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(r0.energy_eV, r2.energy_eV, rtol=1e-5, atol=5e-5)
        np.testing.assert_allclose(r0.forces_eV_A, r2.forces_eV_A, rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(r0.stress_GPa, r2.stress_GPa, rtol=1e-4, atol=5e-4)
        np.testing.assert_allclose(
            r0.dE_dspin_length_eV_per_muB,
            r2.dE_dspin_length_eV_per_muB,
            rtol=2e-2,
            atol=1e-3,
        )

    # 7. Batch scan & compare_states helpers
    scan_df = predictor.scan_spin_lengths(bcc, [0.0, 1.0, 2.2], directions="fm")
    assert len(scan_df) == 3
    cmp_df = predictor.compare_states(
        bcc,
        {
            "FM_2.2": [2.2, 2.2],
            "FM_1.0": [1.0, 1.0],
            "AFM_2.2": [2.2, -2.2],
            "NM_0.0": "nm",
        },
        reference_state="FM_2.2",
    )
    assert len(cmp_df) == 4
    assert abs(float(cmp_df.loc[cmp_df["state"] == "FM_2.2", "delta_E_meV_per_atom"].iloc[0])) < 1e-9

    summary = {
        "passed": True,
        "device": predictor.device,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "fcc_low_vs_high_spin_dE_meV_atom": (res_low.energy_per_atom_eV - res_high.energy_per_atom_eV) * 1000.0,
        "dE_dM_autograd_total": auto_total_grad,
        "dE_dM_finitediff_total": fd_total_grad,
    }
    print("ALL_SPIN_AWARE_ASE_TESTS_PASSED " + json.dumps(summary))


if __name__ == "__main__":
    test_magmom_parsing()
    test_end_to_end_physics_and_deploy()
