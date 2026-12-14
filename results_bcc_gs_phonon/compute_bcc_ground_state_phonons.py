"""BCC Fe ground-state phonon calculation via per-structure optimal 3D magnetic configurations + symfc."""

from __future__ import annotations

import json
from pathlib import Path
import time
import warnings

from ase import Atoms
from ase.io import write as ase_write
from ase.neighborlist import neighbor_list
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from scipy.optimize import minimize_scalar

from ase_spin_tool import (
    SpinAwarePredictor,
    compute_optimal_mag_ensemble_phonons,
    compute_spin_phonons,
    relax_supercell_full_magnetic_config,
    set_atoms_magmoms,
)


V1_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


def make_bcc_at_lattice_a(base_bcc: Atoms, a_lat: float) -> Atoms:
    atoms = base_bcc.copy()
    scale = float(a_lat) / float(atoms.cell.lengths()[0])
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    return atoms


def format_ticks(res) -> tuple[list[float], list[str]]:
    ticks = [float(res.band_distances[0][0])]
    for d in res.band_distances:
        ticks.append(float(d[-1]))
    raw = list(res.band_labels)
    conns = list(res.band_path_connections)
    n_seg = len(res.band_distances)
    if len(raw) == len(ticks):
        return ticks, raw
    labels = [raw[0]]
    k = 1
    for s in range(n_seg):
        if s < n_seg - 1 and not conns[s] and k + 1 < len(raw):
            labels.append(f"{raw[k]}|{raw[k + 1]}")
            k += 2
        elif k < len(raw):
            labels.append(raw[k])
            k += 1
    return ticks, labels


def first_nn_mean_distance(atoms: Atoms, a0: float) -> np.ndarray:
    """Compute each atom's mean 1st-nearest-neighbor distance (8 neighbors in BCC at sqrt(3)/2 * a0 ~ 2.45 A)."""
    cutoff = 0.5 * (np.sqrt(3.0) / 2.0 + 1.0) * a0  # midpoint between 1NN (0.866 a) and 2NN (1.000 a)
    i_idx, d_ij = neighbor_list("id", atoms, cutoff=float(cutoff))
    n = len(atoms)
    sums = np.bincount(i_idx, weights=d_ij, minlength=n)
    cnts = np.maximum(np.bincount(i_idx, minlength=n), 1)
    return sums / cnts


def search_bcc_global_ground_state(predictor: SpinAwarePredictor, base_bcc: Atoms) -> dict:
    """Compare candidate 3D magnetic configurations on BCC Fe (relaxed over both lattice a and 3D spins)."""
    rng = np.random.default_rng(20261213)
    candidates = {}

    # 1. FM candidate: optimize (a, M)
    def fm_e_of_a(a_val: float) -> float:
        at = make_bcc_at_lattice_a(base_bcc, a_val)
        set_atoms_magmoms(at, [2.23, 2.23])
        _, _, e_tot, _ = relax_supercell_full_magnetic_config(predictor, at)
        return e_tot / len(at)

    opt_a_fm = minimize_scalar(fm_e_of_a, bounds=(2.75, 2.92), method="bounded", options={"xatol": 2e-4})
    a0_fm = float(opt_a_fm.x)
    at_fm = make_bcc_at_lattice_a(base_bcc, a0_fm)
    set_atoms_magmoms(at_fm, [2.23, 2.23])
    dirs_fm, m_fm, e_fm, _ = relax_supercell_full_magnetic_config(predictor, at_fm)
    res_fm = predictor.predict(at_fm, directions=dirs_fm, spin_lengths=m_fm, compute_longitudinal_grad=True)
    candidates["FM_collinear"] = {
        "a0_A": a0_fm,
        "V0_A3_per_atom": float(at_fm.get_volume() / len(at_fm)),
        "M_opt_muB": float(np.mean(m_fm)),
        "E_eV_per_atom": res_fm.energy_per_atom_eV,
        "P_GPa": res_fm.pressure_GPa,
    }

    # 2. Random noncollinear 3D spins on 2x2x2 (16-atom) BCC cell at a0_fm -> test where 3D relaxation lands!
    sc16 = at_fm * (2, 2, 2)
    rand_vecs = rng.standard_normal((len(sc16), 3))
    rand_vecs /= np.linalg.norm(rand_vecs, axis=1, keepdims=True)
    set_atoms_magmoms(sc16, rand_vecs * 1.9, mode="vector")
    dirs_r, m_r, e_r, r_info = relax_supercell_full_magnetic_config(predictor, sc16, max_dir_iter=120)
    mean_dir = np.mean(dirs_r, axis=0)
    net_align = float(np.linalg.norm(mean_dir))
    candidates["Random3D_16atom_relaxed"] = {
        "final_alignment_norm_0to1": net_align,
        "M_opt_mean_muB": float(np.mean(m_r)),
        "E_eV_per_atom": e_r / len(sc16),
        "dir_iters": r_info["dir_iters"],
        "max_residual_torque_eV": r_info["max_torque_eV"],
    }

    # 3. B2-AFM candidate: optimize (a, M)
    def afm_e_of_a(a_val: float) -> float:
        at = make_bcc_at_lattice_a(base_bcc, a_val)
        set_atoms_magmoms(at, [1.8, -1.8])
        _, _, e_tot, _ = relax_supercell_full_magnetic_config(predictor, at)
        return e_tot / len(at)

    opt_a_afm = minimize_scalar(afm_e_of_a, bounds=(2.70, 2.92), method="bounded", options={"xatol": 5e-4})
    at_afm = make_bcc_at_lattice_a(base_bcc, float(opt_a_afm.x))
    set_atoms_magmoms(at_afm, [1.8, -1.8])
    _, m_afm, e_afm, _ = relax_supercell_full_magnetic_config(predictor, at_afm)
    candidates["B2_AFM"] = {
        "a_opt_A": float(opt_a_afm.x),
        "M_opt_muB": float(np.mean(m_afm)),
        "E_eV_per_atom": e_afm / len(at_afm),
        "dE_above_FM_meV_per_atom": (e_afm / len(at_afm) - res_fm.energy_per_atom_eV) * 1000.0,
    }

    # 4. Nonmagnetic (M = 0) candidate: optimize a
    opt_a_nm = minimize_scalar(
        lambda a_val: predictor.predict(make_bcc_at_lattice_a(base_bcc, a_val), magmoms="nm").energy_per_atom_eV,
        bounds=(2.60, 2.85),
        method="bounded",
        options={"xatol": 5e-4},
    )
    e_nm = float(opt_a_nm.fun)
    candidates["NonMagnetic_M0"] = {
        "a_opt_A": float(opt_a_nm.x),
        "M_opt_muB": 0.0,
        "E_eV_per_atom": e_nm,
        "dE_above_FM_meV_per_atom": (e_nm - res_fm.energy_per_atom_eV) * 1000.0,
    }
    return candidates


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_bcc = SpinAwarePredictor.load_structure(V1_DIR / "examples" / "structures" / "Fe-BCC-mp-13.vasp")
    predictor = SpinAwarePredictor()

    print("Step 1: Confirming global magnetic-structural ground state of BCC Fe...", flush=True)
    gs_search = search_bcc_global_ground_state(predictor, base_bcc)
    print("GROUND_STATE_SEARCH:", json.dumps(gs_search, indent=2), flush=True)

    a0 = gs_search["FM_collinear"]["a0_A"]
    m0 = gs_search["FM_collinear"]["M_opt_muB"]
    bcc_gs = make_bcc_at_lattice_a(base_bcc, a0)

    print("Step 2: Sampling 16 random-displacement 4x4x4 (128-atom) structures & finding optimal 3D magnetism per structure...", flush=True)
    res_ens, collected_frames = compute_optimal_mag_ensemble_phonons(
        predictor,
        bcc_gs,
        directions="fm",
        spin_lengths=m0,
        supercell_matrix=(4, 4, 4),
        n_snapshots=16,
        displacement=0.018,
        random_seed=20261213,
        perturb_initial_spin_deg=0.0,  # Warm-start from reference FM ground-state basin!
        optimize_directions=True,
    )
    extxyz_path = OUT_DIR / "bcc_16samples_optimal_mag.extxyz"
    ase_write(str(extxyz_path), collected_frames, format="extxyz")
    print(f"Saved 16 collected optimal-magnetism structures (2048 atoms) to: {extxyz_path}", flush=True)

    # Control comparison on the EXACT SAME 16 displaced structures using ONE fixed magnetic configuration M0!
    print("Step 3: Evaluating control comparison (all 16 sampled structures forced to share ONE fixed M0)...", flush=True)
    pa_unit = PhonopyAtoms(
        symbols=bcc_gs.get_chemical_symbols(),
        cell=bcc_gs.cell.array,
        scaled_positions=bcc_gs.get_scaled_positions(wrap=False),
        magnetic_moments=[m0, m0],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph_fixed_ens = phonopy.Phonopy(pa_unit, supercell_matrix=[4, 4, 4], primitive_matrix="auto")
    ph_fixed_ens.generate_displacements(
        distance=0.5 * 0.018,
        max_distance=1.5 * 0.018,
        number_of_snapshots=16,
        random_seed=20261213,
        distance_sampling="atom",
    )
    fixed_forces = []
    for frame_opt in collected_frames:
        f_fixed = frame_opt.copy()
        set_atoms_magmoms(f_fixed, directions="fm", spin_lengths=m0)
        f_fixed.calc = predictor.calculator
        fixed_forces.append(np.array(f_fixed.get_forces(), dtype=np.float64, copy=True))
    ph_fixed_ens.forces = fixed_forces
    ph_fixed_ens.produce_force_constants(fc_calculator="symfc")
    ph_fixed_ens.symmetrize_force_constants()
    ph_fixed_ens.auto_band_structure()
    ph_fixed_ens.run_mesh([24, 24, 24])
    ph_fixed_ens.run_total_dos()

    # Also compute single-displacement reference `adiabatic_m` to verify multi-sample symfc convergence
    res_single_ad = compute_spin_phonons(
        predictor, bcc_gs, directions="fm", spin_lengths=m0,
        spin_mode="adiabatic_m", supercell_matrix=(4, 4, 4), displacement=0.01,
    )

    # Compute harmonic thermal properties from collected optimal-magnetism ground-state phonons
    res_ens.phonon.run_thermal_properties(t_min=0, t_max=1000, t_step=20)
    tp = res_ens.phonon.thermal_properties
    temps_K = np.array(tp.temperatures, dtype=np.float64)
    cv_J_molK = np.array(tp.heat_capacity, dtype=np.float64)  # per 1-atom primitive cell = per mol-Fe
    fe_kJ_mol = np.array(tp.free_energy, dtype=np.float64)

    # Extract high-symmetry point frequencies (Gamma, H, P, N) and compare with 300 K INS experiment
    q_special = np.array([
        [0.0, 0.0, 0.0],       # Gamma
        [-0.5, 0.5, 0.5],      # H (conventional [0, 0, 1])
        [0.25, 0.25, 0.25],    # P (conventional [1/2, 1/2, 1/2])
        [0.0, 0.0, 0.5],       # N (conventional [1/2, 1/2, 0])
    ])
    res_ens.phonon.run_qpoints(q_special)
    f_special_ens = np.sort(np.array(res_ens.phonon.qpoints.frequencies, dtype=np.float64), axis=1)
    ph_fixed_ens.run_qpoints(q_special)
    f_special_fix = np.sort(np.array(ph_fixed_ens.qpoints.frequencies, dtype=np.float64), axis=1)

    # Analyze microscopic correlation between optimal M_k^{*(s)} and local 1NN bond length across all 2048 atoms
    r1_eq = float(np.sqrt(3.0) / 2.0 * a0)
    delta_r1_list = []
    opt_m_list = []
    for frame_opt in collected_frames:
        r1_mean = first_nn_mean_distance(frame_opt, a0)
        delta_r1_list.append(r1_mean - r1_eq)
        opt_m_list.append(frame_opt.arrays["spin_length"].copy())
    delta_r1_all = np.concatenate(delta_r1_list)
    opt_m_all = np.concatenate(opt_m_list)
    slope_m_r1, intercept_m_r1 = np.polyfit(delta_r1_all, opt_m_all, 1)
    corr_m_r1 = float(np.corrcoef(delta_r1_all, opt_m_all)[0, 1])

    f_ens_all = np.concatenate(res_ens.band_frequencies_THz, axis=0)
    f_single_all = np.concatenate(res_single_ad.band_frequencies_THz, axis=0)
    f_fix_all = np.concatenate([np.array(f) for f in ph_fixed_ens.band_structure.frequencies], axis=0)

    summary = {
        "ground_state_search": gs_search,
        "ensemble_optimal_mag_diagnostics": res_ens.diagnostics,
        "microscopic_M_vs_1NN_bond": {
            "r1_equilibrium_A": r1_eq,
            "dM_dr1_muB_per_A": float(slope_m_r1),
            "pearson_r": corr_m_r1,
            "total_sampled_atomic_sites": int(len(opt_m_all)),
        },
        "high_symmetry_frequencies_THz": {
            "H_point_optimal_mag": f_special_ens[1].tolist(),
            "H_point_exp_INS_300K": [8.56, 8.56, 8.56],
            "P_point_optimal_mag": f_special_ens[2].tolist(),
            "P_point_exp_INS_300K": [6.88, 6.88, 6.88],
            "N_point_T1_T2_L_optimal_mag": f_special_ens[3].tolist(),
            "N_point_T1_T2_L_fixed_mag": f_special_fix[3].tolist(),
            "N_point_T1_T2_L_exp_INS_300K": [4.35, 6.40, 9.25],
        },
        "max_diff_16sample_symfc_vs_single_adiabatic_THz": float(np.max(np.abs(f_ens_all - f_single_all))),
        "max_error_of_using_one_fixed_mag_THz": float(np.max(np.abs(f_fix_all - f_ens_all))),
        "room_temp_300K_Cv_J_molK": float(np.interp(300.0, temps_K, cv_J_molK)),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "bcc_gs_phonon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("BCC_GS_PHONON_SUMMARY:", json.dumps(summary, indent=2), flush=True)

    # --- Plot 3-panel figure ---
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(15.4, 5.3), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.35, 1.15, 1.55], wspace=0.25)
    ax_band = fig.add_subplot(gs[0, 0])
    ax_dos = fig.add_subplot(gs[0, 1])
    ax_micro = fig.add_subplot(gs[0, 2])

    ticks, labels = format_ticks(res_ens)

    # Panel (a): Band structure
    for s_idx, (d, f_fix) in enumerate(zip(ph_fixed_ens.band_structure.distances, ph_fixed_ens.band_structure.frequencies)):
        f_arr = np.asarray(f_fix)
        for b in range(f_arr.shape[1]):
            lbl = f"所有采样共用固定磁构型 ($M\\equiv{m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)" if (s_idx == 0 and b == 0) else None
            ax_band.plot(d, f_arr[:, b], "--", color="#8e8e8e", lw=1.6, label=lbl, zorder=2)

    for s_idx, (d, f_opt) in enumerate(zip(res_ens.band_distances, res_ens.band_frequencies_THz)):
        for b in range(f_opt.shape[1]):
            lbl = "逐结构寻优磁构型 + symfc (16 个 128 原子超胞)" if (s_idx == 0 and b == 0) else None
            ax_band.plot(d, f_opt[:, b], "-", color="#d32f2f", lw=2.25, label=lbl, zorder=4)

    for s_idx, (d, f_sad) in enumerate(zip(res_single_ad.band_distances, res_single_ad.band_frequencies_THz)):
        for b in range(f_sad.shape[1]):
            lbl = "对称单一位移绝热弛豫基准 (Adiabatic-$M$)" if (s_idx == 0 and b == 0) else None
            ax_band.plot(d, f_sad[:, b], ":", color="#1565c0", lw=1.9, label=lbl, zorder=5)

    # Overlay experimental 300 K INS high-symmetry markers (Minkiewicz et al., Phys. Rev. 162, 528)
    # Ticks order: [0:Gamma, 1:H, 2:N, 3:Gamma, 4:P, 5:H|P, 6:N]
    exp_pts_x = [ticks[1], ticks[2], ticks[2], ticks[2], ticks[4]]
    exp_pts_y = [8.56, 4.35, 6.40, 9.25, 6.88]
    ax_band.scatter(
        exp_pts_x, exp_pts_y,
        marker="D", s=46, facecolors="#ffeb3b", edgecolors="black", linewidths=1.0, zorder=8,
        label="实验非弹性中子散射 (300 K $\\alpha$-Fe, H/N/P 点)",
    )

    for tp_x in ticks[1:-1]:
        ax_band.axvline(tp_x, color="#9e9e9e", lw=0.75, ls="--", alpha=0.6)
    ax_band.axhline(0.0, color="#b71c1c", lw=0.9, ls=":")
    ax_band.set_xticks(ticks)
    ax_band.set_xticklabels(labels, fontsize=9.5)
    ax_band.set_xlim(ticks[0], ticks[-1])
    ax_band.set_ylim(-0.6, 10.4)
    ax_band.set_ylabel("声子频率 $\\omega / 2\\pi$ (THz)")
    ax_band.set_title(f"(a) BCC Fe 基态声子谱 ($a_0={a0:.3f}\\,\\mathrm{{\\AA}}$, $\\langle M^*\\rangle={m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)", fontsize=10.5)
    ax_band.grid(True, axis="y", alpha=0.26)
    ax_band.legend(fontsize=7.6, loc="lower right", framealpha=0.93)

    # Panel (b): Total DOS
    tdos_fix = ph_fixed_ens.total_dos
    ax_dos.plot(tdos_fix.dos, tdos_fix.frequency_points, "--", color="#8e8e8e", lw=1.5, label="共用固定磁构型")
    ax_dos.plot(res_ens.dos_values, res_ens.dos_frequencies_THz, "-", color="#d32f2f", lw=2.1, label="逐结构最优磁构型")
    ax_dos.fill_betweenx(res_ens.dos_frequencies_THz, 0.0, res_ens.dos_values, color="#d32f2f", alpha=0.16)
    ax_dos.axhline(0.0, color="#b71c1c", lw=0.9, ls=":")
    ax_dos.set_ylim(-0.6, 10.4)
    ax_dos.set_xlim(left=0.0)
    ax_dos.set_xlabel("声子态密度 DOS (states / THz / atom)")
    ax_dos.set_ylabel("声子频率 (THz)")
    ax_dos.set_title(f"(b) 基态态密度 ($C_V^{{300\\mathrm{{K}}}}={summary['room_temp_300K_Cv_J_molK']:.1f}$ J/mol$\\cdot$K)", fontsize=10.5)
    ax_dos.grid(True, alpha=0.26)
    ax_dos.legend(fontsize=7.8, loc="lower right", framealpha=0.93)

    # Panel (c): Microscopic distribution of per-atom optimal M_k^{*(s)} across the 16 sampled structures
    ax_micro.scatter(
        delta_r1_all * 1000.0,
        opt_m_all,
        s=11,
        alpha=0.35,
        color="#1976d2",
        edgecolors="none",
        label=f"16 个采样超胞各原子最优 $M_k^*$ ($N={len(opt_m_all)}$)",
    )
    x_line = np.linspace(float(delta_r1_all.min()), float(delta_r1_all.max()), 100)
    ax_micro.plot(
        x_line * 1000.0,
        slope_m_r1 * x_line + intercept_m_r1,
        "-",
        color="#d32f2f",
        lw=2.1,
        label=f"线性拟合: $dM^*/d\\bar{{r}}_{{1\\mathrm{{NN}}}}={slope_m_r1:.2f}\\,\\mu_{{\\mathrm{{B}}}}/\\mathrm{{\\AA}}$ ($r={corr_m_r1:.2f}$)",
    )
    ax_micro.axhline(
        m0, color="#424242", ls="--", lw=1.3,
        label=f"未位移平衡磁矩 $M_0={m0:.3f}\\,\\mu_{{\\mathrm{{B}}}}$",
    )
    ax_micro.set_xlabel(r"局域第一近邻平均键长变化 $\Delta \bar{r}_{1\mathrm{NN}, k}$ ($10^{-3}\,\mathrm{\AA}$)")
    ax_micro.set_ylabel(r"单原子最优自洽磁矩 $M_k^{*(s)}$ ($\mu_{\mathrm{B}}$)")
    ax_micro.set_title("(c) 采样结构内逐原子最优磁矩与局域键长耦合", fontsize=10.5)
    ax_micro.grid(True, alpha=0.28)
    ax_micro.legend(fontsize=7.6, loc="upper left", framealpha=0.93)

    fig.suptitle(
        "BCC Fe 基态声子谱：逐采样结构三维磁构型寻优收集 (`symfc`) vs 共用单一固定磁构型",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    out_png = OUT_DIR / "bcc_ground_state_phonon_optimal_mag.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {out_png}", flush=True)


if __name__ == "__main__":
    main()
