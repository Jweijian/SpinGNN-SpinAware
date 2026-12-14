"""Rigorous analytical & GPU verification tests for `ase_spin_tool.spin_free_energy`."""

from __future__ import annotations

import math
from pathlib import Path

from ase.build import bulk
import numpy as np
import pytest
from scipy.integrate import quad

from ase_spin_tool import (
    AnharmonicFreeEnergyConfig,
    BatchedAllegroSkinEvaluator,
    PhaseFreeEnergySurface,
    PhaseSpec,
    SpinAwarePredictor,
    VariationalPhononSampler,
    build_fe_8phase_specs,
    compare_phase_surfaces,
    compute_quantum_spin_mean_field_delta_f,
    compute_sommerfeld_electronic_free_energy,
    compute_state_point_anharmonic_free_energy,
    decompose_phase_transition,
    evaluate_bz_quantum_harmonic_phonopy,
    load_phase_surfaces,
    minimize_free_energy_over_volume,
    plot_jung_single_phase_decomposition,
    plot_jung_thermodynamic_properties,
    plot_phase_transition_attribution,
    set_atoms_magmoms,
)
from ase_spin_tool.free_energy_decomposition import (
    GPA_TO_EV_A3,
    _LinearEulerianEOSProjector,
    _compute_ladder_thermodynamics,
)
from ase_spin_tool.spin_free_energy import (
    ASE_OMEGA_TO_THZ,
    HBAR_ASE,
    KB_EV_PER_K,
    _zwanzig_and_cumulant_upsampling,
)


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.pth"


def test_quantum_and_classical_wigner_covariance_identities() -> None:
    """Verify CoM projection, antithetic cancellation, and exact QM/classical normal-mode variances."""
    sc = bulk("Fe", "fcc", a=3.55, cubic=True) * (2, 1, 1)  # 8 atoms -> 21 non-translational modes
    N = len(sc)
    masses = sc.get_masses()
    sampler = VariationalPhononSampler(masses, floor_freq_THz=0.5)

    # Construct a positive-definite spring network FC2 satisfying acoustic sum rule
    rng = np.random.default_rng(42)
    A = rng.normal(0.0, 1.0, size=(3 * N, 3 * N))
    K = sampler.P_perp @ (A.T @ A + 2.0 * np.eye(3 * N)) @ sampler.P_perp
    fc2 = K.reshape(N, 3, N, 3).transpose(0, 2, 1, 3)

    fc_psd, w2_nz, vecs_nz, raw_min, eff_min = sampler.decompose_and_project_psd(fc2)
    assert raw_min > 0.5 and abs(raw_min - eff_min) < 1e-8

    T = 400.0
    u_cl = sampler.sample_antithetic_displacements(w2_nz, vecs_nz, T, n_pairs=2500, rng=rng, quantum=False)
    # 1. Exact center-of-mass invariance
    com = np.einsum("a,bai->bi", masses, u_cl)
    assert np.max(np.abs(com)) < 1e-11
    # 2. Exact antithetic pairing (+u, -u)
    assert np.allclose(u_cl[:2500], -u_cl[2500:], atol=1e-14)
    # 3. Classical equipartition: <0.5 u^T Phi u> == 0.5 * (3N - 3) * k_B * T
    fc_flat = fc_psd.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
    u_cl_flat = u_cl.reshape(len(u_cl), 3 * N)
    e_cl_mean = float(np.mean(0.5 * np.einsum("bi,ij,bj->b", u_cl_flat, fc_flat, u_cl_flat)))
    e_cl_exact = 0.5 * (3 * N - 3) * KB_EV_PER_K * T
    assert abs(e_cl_mean - e_cl_exact) / e_cl_exact < 0.015

    # 4. Quantum Wigner zero-point + Bose-Einstein identity at low T = 120 K (< Theta_D)
    T_qm = 120.0
    u_qm = sampler.sample_antithetic_displacements(w2_nz, vecs_nz, T_qm, n_pairs=2500, rng=rng, quantum=True)
    u_qm_flat = u_qm.reshape(len(u_qm), 3 * N)
    e_qm_mean = float(np.mean(0.5 * np.einsum("bi,ij,bj->b", u_qm_flat, fc_flat, u_qm_flat)))
    w_s = np.sqrt(w2_nz)
    hw = HBAR_ASE * w_s
    n_be = 1.0 / np.expm1(hw / (KB_EV_PER_K * T_qm))
    e_qm_exact = float(0.5 * np.sum(hw * (0.5 + n_be)))
    assert abs(e_qm_mean - e_qm_exact) / e_qm_exact < 0.015


def test_analytical_double_well_sscha_and_direct_upsampling() -> None:
    """Verify SSCHA + Direct Upsampling against exact 1D numerical quadrature on an unstable double well!

    Consider `M = 24` decoupled 1D quartic double-well oscillators (`m = 1`):
        `v(x) = -0.5 * k2 * x^2 + 0.25 * k4 * x^4`   (`k2 > 0`, so 0 K harmonic omega_0 = i * sqrt(k2) is IMAGINARY!)
    QHA cannot evaluate this system at all, whereas variational SSCHA finds `k_eff = -k2 + 3 * k4 * <x^2> > 0`
    and Direct Upsampling recovers the exact classical partition function `f_exact = -k_B T ln int dx exp(-beta v(x))`.
    """
    k2 = 1.20  # eV / A^2 (negative curvature at x=0!)
    k4 = 28.0  # eV / A^4
    T = 900.0
    kbt = KB_EV_PER_K * T
    beta = 1.0 / kbt

    # 1. Exact 1D classical free energy relative to a reference harmonic spring k_eff:
    #    F(v) - F_0(k_eff) = -k_B T ln [ int dx exp(-beta v(x)) / int dx exp(-0.5 beta k_eff x^2) ]
    # Analytical SSCHA fixed point in classical limit: k_eff = -k2 + 3 * k4 * (k_B T / k_eff)
    # -> k_eff^2 + k2 * k_eff - 3 * k4 * k_B * T = 0
    k_eff_analytic = 0.5 * (-k2 + math.sqrt(k2 * k2 + 12.0 * k4 * kbt))
    assert k_eff_analytic > 0.0

    z_true, _ = quad(lambda x: math.exp(-beta * (-0.5 * k2 * x * x + 0.25 * k4 * (x**4))), -2.0, 2.0)
    z_har = math.sqrt(2.0 * math.pi * kbt / k_eff_analytic)
    df_exact_per_dof = -kbt * math.log(z_true / z_har)

    # 2. Simulate self-consistent force-fit iteration starting from a negative-curvature guess
    rng = np.random.default_rng(2026)
    n_dof = 24
    k_trial = 0.8  # positive initial trial floor
    for _ in range(6):
        sigma = math.sqrt(kbt / k_trial)
        x_pos = rng.normal(0.0, sigma, size=(400, n_dof))
        x_all = np.concatenate([x_pos, -x_pos], axis=0)
        forces = k2 * x_all - k4 * (x_all**3)  # -dv/dx
        # Least-squares TDEP/Stein slope fit: k_fit = - <F * x> / <x^2>
        k_fit = -float(np.sum(forces * x_all) / np.sum(x_all * x_all))
        k_trial = max(0.6 * k_trial, 0.5 * k_fit + 0.5 * k_trial)

    assert abs(k_trial - k_eff_analytic) / k_eff_analytic < 0.03

    # 3. Direct Upsampling from converged `k_trial` to exact `v(x)`
    sigma = math.sqrt(kbt / k_trial)
    x_pos = rng.normal(0.0, sigma, size=(600, n_dof))
    x_all = np.concatenate([x_pos, -x_pos], axis=0)
    v_true = np.sum(-0.5 * k2 * (x_all**2) + 0.25 * k4 * (x_all**4), axis=1)
    v_har = np.sum(0.5 * k_trial * (x_all**2), axis=1)
    up = _zwanzig_and_cumulant_upsampling(v_true - v_har, n_dof, T, rng)

    # Compare per-DOF upsampled free-energy difference against exact numerical quadrature!
    # Also adjust for any tiny 1% difference between k_trial and k_eff_analytic in F_0(k_trial)
    f0_diff = 0.5 * kbt * math.log(k_trial / k_eff_analytic)
    err_mev = abs((f0_diff + up["df_fep_eV_atom"]) - df_exact_per_dof) * 1000.0
    assert err_mev < 1.2, f"Double-well Direct Upsampling error {err_mev:.3f} meV/dof >= 1.2 meV"


def test_quantum_spin_mean_field_limits_and_double_well_spline() -> None:
    """Verify Nernst Third Law at T->0, C^1 continuity into PM entropy above T_C, and double-well V min."""
    de_ex = 0.195  # eV/atom
    m_star = 2.235
    temps = np.array([0.0, 10.0, 500.0, 2500.0, 3500.0])
    df, m_red = compute_quantum_spin_mean_field_delta_f(temps, de_ex, m_star)

    assert abs(df[0]) < 1e-12 and abs(m_red[0] - 1.0) < 1e-12
    assert abs(df[1]) < 1e-4 and m_red[1] > 0.99
    # Above T_C (~2000 K in bare mean field), m_red == 0 and df == de_ex - k_B T ln(m_star + 1)
    assert m_red[-1] == 0.0
    pm_limit = de_ex - KB_EV_PER_K * temps[-1] * math.log(m_star + 1.0)
    assert abs(df[-1] - pm_limit) < 1e-10

    # Double-well F(V) minimization (simulating Low-Spin vs High-Spin FCC-FM crossover)
    vols = np.linspace(10.0, 12.4, 7)
    f_double = 0.08 * ((vols - 10.4) ** 2) * ((vols - 11.9) ** 2) - 0.008 * (vols - 10.4)
    g_min, v_eq, _ = minimize_free_energy_over_volume(vols, f_double)
    assert 11.75 < v_eq < 12.10  # Finds the lower High-Spin well rather than averaging to the 11.15 barrier!


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Trained V1-SpinAware model checkpoint not found")
def test_gpu_batched_evaluator_and_state_point_smoke() -> None:
    """Verify BatchedAllegroSkinEvaluator matches single-frame ASE to float32 precision + 1 state-point run."""
    pred = SpinAwarePredictor(MODEL_PATH, device="cuda")
    specs = build_fe_8phase_specs()
    assert set(specs.keys()) == {
        "BCC-FM", "BCC-AFM", "BCC-NM", "BCC-PM",
        "FCC-FM", "FCC-AFM", "FCC-NM", "FCC-PM",
    }

    _, sc, sc_dirs, _ = specs["FCC-AFM"].build_unitcell_and_supercell(11.05)
    ev = BatchedAllegroSkinEvaluator(pred, sc)
    rng = np.random.default_rng(77)
    u_b = rng.normal(0.0, 0.06, size=(3, len(sc), 3))
    m_b = rng.uniform(1.4, 2.1, size=(3, len(sc)))

    e_bat, f_bat, gm_bat, p_bat = ev.evaluate_batch(
        u_b, sc_dirs, m_b, need_forces=True, need_spin_grad=True, need_pressure=True
    )
    assert f_bat is not None and gm_bat is not None and p_bat is not None
    for idx in range(3):
        at = sc.copy()
        at.positions = sc.positions + u_b[idx]
        ref = pred.predict(at, directions=sc_dirs, spin_lengths=m_b[idx], compute_longitudinal_grad=True)
        assert abs(e_bat[idx] - ref.energy_eV) < 2.5e-4
        assert np.max(np.abs(f_bat[idx] - ref.forces_eV_A)) < 1.5e-4
        assert np.max(np.abs(gm_bat[idx] - ref.dE_dspin_length_eV_per_muB)) < 1.5e-4
        assert abs(p_bat[idx] - ref.pressure_GPa) < 5.0e-4

    # Quick smoke solve at 1 state point on FCC-PM (exercises DLM + LSF + matched-spin control variate + symfc + Phonopy)
    pt = compute_state_point_anharmonic_free_energy(
        pred,
        specs["FCC-PM"],
        volume_A3_per_atom=11.20,
        temperature_K=1200.0,
        n_sscha_iter=2,
        n_sscha_pairs=4,
        n_upsample_pairs=6,
        n_pm_ref_spins=8,
    )
    assert np.isfinite(pt.f_constrained_upsampled_eV_atom)
    assert pt.eff_min_freq_THz >= 0.50
    assert 1.0 < pt.mean_moment_muB < 2.5
    assert pt.se_upsampled_eV_atom < 0.015
    assert pt.s0_bz_qm_kB_atom > 3.5  # Exact Bose-Einstein vibrational entropy at 1200 K (~4-6 k_B/atom)


def test_config_custom_phase_spec_and_checkpoint_helpers(tmp_path: Path) -> None:
    """Verify AnharmonicFreeEnergyConfig parameter table, custom PhaseSpec, Phonopy R_gas units, and JSON I/O."""
    cfg_prod = AnharmonicFreeEnergyConfig.production()
    cfg_demo = AnharmonicFreeEnergyConfig.fast_demo(n_cold_sscha_iter=2)
    df_params = cfg_prod.to_parameter_table()
    assert len(df_params) == 30
    assert cfg_demo.n_cold_sscha_iter == 2

    # Custom unitcell PhaseSpec (e.g. HCP Fe 2-atom cell scaled to target volume)
    hcp_uc = bulk("Fe", "hcp", a=2.46, c=3.95)
    custom_spec = PhaseSpec(
        name="HCP-NM",
        crystal="CUSTOM",
        magnetic_class="nm",
        supercell_matrix=(2, 2, 2),
        volumes_A3_per_atom=[10.2, 10.6],
        initial_moment_muB=0.0,
        m_bounds=(0.0, 0.0),
        custom_unitcell=hcp_uc,
    )
    uc_scaled, sc_scaled, sc_dirs, sym_nums = custom_spec.build_unitcell_and_supercell(10.5)
    assert abs(uc_scaled.get_volume() / len(uc_scaled) - 10.5) < 1e-10
    assert len(sc_scaled) == 16
    assert np.all(sc_dirs == 0.0)
    assert np.all(sym_nums == 26)

    # Verify Phonopy high-temperature Dulong-Petit limit Cv_0(T -> high) -> 3.0 k_B / atom
    bcc_uc = bulk("Fe", "bcc", a=2.83, cubic=True)
    set_atoms_magmoms(bcc_uc, directions="nm", spin_lengths=0.0)
    sc_bcc = bcc_uc * (2, 2, 2)
    n_sc = len(sc_bcc)
    sampler = VariationalPhononSampler(sc_bcc.get_masses(), floor_freq_THz=2.0)
    fc_eye = (sampler.P_perp * 6.0).reshape(n_sc, 3, n_sc, 3).transpose(0, 2, 1, 3)
    _, s0_kb, cv0_kb, _, _ = evaluate_bz_quantum_harmonic_phonopy(
        bcc_uc, (2, 2, 2), fc_eye, [300.0, 4000.0], magnetic_class="nm", mesh=(8, 8, 8)
    )
    assert s0_kb[0] > 0.5
    assert 2.80 < cv0_kb[1] <= 3.02

    # Round-trip save/load and multi-phase comparison on existing 8-phase checkpoints if present
    ckpt_dir = Path(__file__).resolve().parents[1] / "results_8phase_free_energy" / "checkpoints"
    if ckpt_dir.is_dir():
        surfs = load_phase_surfaces(ckpt_dir, phases=["BCC-FM", "FCC-PM"])
        if len(surfs) == 2:
            rt_path = tmp_path / "BCC-FM.json"
            surfs["BCC-FM"].save_json(rt_path)
            reloaded = PhaseFreeEnergySurface.load_json(rt_path)
            assert abs(reloaded.at_temperature(300.0)["V_eq_A3_atom"] - surfs["BCC-FM"].at_temperature(300.0)["V_eq_A3_atom"]) < 1e-12
            df_cmp, summary = compare_phase_surfaces(surfs, reference_phase="BCC-FM")
            assert len(df_cmp) == 142
            assert len(summary["phase_crossings_K"]["BCC-FM_vs_FCC-PM_constrained_K"]) >= 1


def test_v11_jung_decomposition_closure_thermodynamics_and_attribution(tmp_path: Path) -> None:
    """Verify linear EOS additive closure, analytical B_T/C_P/alpha_L/B_S thermodynamics, & transition attribution."""
    import matplotlib
    matplotlib.use("Agg")

    # 1. Exact IEEE-754 additive closure of _LinearEulerianEOSProjector
    vols = np.linspace(10.6, 12.6, 6)
    proj = _LinearEulerianEOSProjector(vols, allow_double_well=False)
    c1 = -8.25 + 0.09 * ((vols - 11.4) ** 2)
    c2 = -0.18 - 0.015 * (vols - 11.4)
    c3 = -0.04 + 0.003 * ((vols - 11.4) ** 3)
    c_tot = c1 + c2 + c3
    g_tot, v_eq, bt_gpa = proj.minimize_and_curvature(c_tot)
    g_sum = float(proj.evaluate_at(c1, v_eq) + proj.evaluate_at(c2, v_eq) + proj.evaluate_at(c3, v_eq))
    assert abs(g_tot - g_sum) < 1e-13

    # 2. Analytical quadratic EOS + Gruneisen thermal pressure check on B_T, C_P, C_V, alpha_L, B_S:
    #    F(V, T) = 0.5 * K * (V - V0)^2 - gamma_th * T * (V - V0) - 1.5 * k_B * T^2 / T0
    #    -> V_eq(T) = V0 + (gamma_th / K) * T
    #    -> B_T(T) = V_eq(T) * K / GPa
    #    -> G(T) = -0.5 * (gamma_th^2 / K) * T^2 - 1.5 * k_B * T^2 / T0
    #    -> C_V(T) = -T * (d^2F/dT^2)_V / k_B = 3.0 * T / T0
    #    -> C_P(T) = -T * (d^2G/dT^2) / k_B = 3.0 * T / T0 + T * gamma_th^2 / (K * k_B)
    v0 = 11.50
    K_stiff = 1.05  # eV / A^6 -> B_T(11.5) ~ 11.5 * 1.05 / 0.0062415 ~ 193.5 GPa
    gamma_th = 4.5e-4  # eV / (A^3 * K)
    T0 = 400.0
    t_fine = np.arange(5.0, 1205.0, 5.0)
    t_out = np.array([200.0, 600.0, 1000.0])
    dv = vols[None, :] - v0
    F_analytic = (
        0.5 * K_stiff * (dv ** 2)
        - gamma_th * t_fine[:, None] * dv
        - 1.5 * KB_EV_PER_K * (t_fine[:, None] ** 2) / T0
    )
    th = _compute_ladder_thermodynamics(vols, t_fine, F_analytic, t_out, allow_double_well=False)
    # Check at T = 600 K (index 1)
    T_chk = 600.0
    veq_exact = v0 + (gamma_th / K_stiff) * T_chk
    bt_exact = veq_exact * K_stiff / GPA_TO_EV_A3
    alpha_v_exact = (gamma_th / K_stiff) / veq_exact
    cv_exact = 3.0 * T_chk / T0
    cp_exact = cv_exact + T_chk * (gamma_th ** 2) / (K_stiff * KB_EV_PER_K)
    bs_exact = bt_exact * (cp_exact / cv_exact)

    assert abs(th["V_eq_A3_atom"][1] - veq_exact) < 5e-3
    assert abs(th["B_T_GPa"][1] - bt_exact) / bt_exact < 0.03
    assert abs(th["alpha_linear_1e5_K"][1] - (alpha_v_exact / 3.0) * 1e5) / ((alpha_v_exact / 3.0) * 1e5) < 0.03
    assert abs(th["Cp_kB_atom"][1] - cp_exact) / cp_exact < 0.02
    assert abs(th["Cv_kB_atom"][1] - cv_exact) / cv_exact < 0.02
    assert abs(th["B_S_GPa"][1] - bs_exact) / bs_exact < 0.03

    # 3. Sommerfeld electronic free energy check: F_el = -(pi^2 / 6) * N(E_F) * (k_B T)^2
    f_el = compute_sommerfeld_electronic_free_energy([11.4], [1000.0], dos_ef_per_eV_atom=1.8, v_ref_A3=11.4)
    expected_el = -(math.pi ** 2 / 6.0) * 1.8 * ((KB_EV_PER_K * 1000.0) ** 2)
    assert abs(float(f_el[0, 0]) - expected_el) < 1e-12

    # 4. End-to-end check on upgraded V1.1 8-phase checkpoints if present
    ckpt_dir = Path(__file__).resolve().parents[1] / "results_8phase_free_energy" / "checkpoints"
    if ckpt_dir.is_dir():
        surfs = load_phase_surfaces(ckpt_dir, phases=["BCC-FM", "FCC-PM"])
        if len(surfs) == 2 and surfs["BCC-FM"].has_decomposition and surfs["FCC-PM"].has_decomposition:
            tr = decompose_phase_transition(surfs["BCC-FM"], surfs["FCC-PM"])
            assert tr.has_transition
            assert 950.0 < tr.eval_temperature_K < 1250.0
            assert abs(tr.at_eval_meV_atom["closure_residual_meV_atom"]) < 1e-7
            assert tr.thermal_driver_shares_pct["thermal_magnetic"] > 40.0
            assert tr.thermal_driver_shares_pct["quasiharmonic_phonon"] + tr.thermal_driver_shares_pct["explicit_anharmonic"] > 20.0

            p1 = tmp_path / "jung_fig5.png"
            p2 = tmp_path / "jung_fig6.png"
            p3 = tmp_path / "attr.png"
            plot_jung_single_phase_decomposition(surfs["BCC-FM"], out_path=p1, close_fig=True)
            plot_jung_thermodynamic_properties(surfs["BCC-FM"], out_path=p2, close_fig=True)
            plot_phase_transition_attribution(tr, out_path=p3, close_fig=True)
            assert p1.is_file() and p2.is_file() and p3.is_file()
