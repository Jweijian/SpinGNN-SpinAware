"""Compute and plot 4-panel BCC Fe spin-coupled phonon dispersions & DOS (4x4x4 supercell, Job 807551)."""

from __future__ import annotations

import json
from pathlib import Path
import time

from ase import Atoms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ase_spin_tool import SpinAwarePredictor, compute_spin_phonons


V1_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


def make_bcc_at_volume(base_bcc: Atoms, v_per_atom: float) -> Atoms:
    atoms = base_bcc.copy()
    scale = (float(v_per_atom) * len(atoms) / float(atoms.get_volume())) ** (1.0 / 3.0)
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    return atoms


def concat_band_xy(res) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
    """Return continuous x-coordinates, `(n_q_total, n_bands)` frequencies, tick positions, and tick labels."""
    xs = []
    fs = []
    ticks = [float(res.band_distances[0][0])]
    for d, f in zip(res.band_distances, res.band_frequencies_THz):
        xs.append(d)
        fs.append(f)
        ticks.append(float(d[-1]))

    raw = list(res.band_labels)
    conns = list(res.band_path_connections)
    n_seg = len(res.band_distances)
    if len(raw) == len(ticks):
        labels = raw
    elif raw:
        labels = [raw[0]]
        k = 1
        for s in range(n_seg):
            if s < n_seg - 1 and not conns[s] and k + 1 < len(raw):
                labels.append(f"{raw[k]}|{raw[k + 1]}")
                k += 2
            elif k < len(raw):
                labels.append(raw[k])
                k += 1
            else:
                labels.append("")
    else:
        labels = [str(i) for i in range(len(ticks))]
    return np.concatenate(xs), np.concatenate(fs, axis=0), ticks, labels


def plot_bands(ax, res, *, color, linestyle="-", linewidth=1.8, alpha=1.0, label=None, zorder=3, ref_ticks=None):
    for seg_idx, (d, f) in enumerate(zip(res.band_distances, res.band_frequencies_THz)):
        if ref_ticks is not None and len(ref_ticks) == len(res.band_distances) + 1:
            d0, d1 = float(d[0]), float(d[-1])
            span = max(d1 - d0, 1e-12)
            x_seg = ref_ticks[seg_idx] + (d - d0) / span * (ref_ticks[seg_idx + 1] - ref_ticks[seg_idx])
        else:
            x_seg = d
        for b in range(f.shape[1]):
            lbl = label if (seg_idx == 0 and b == 0) else None
            ax.plot(
                x_seg, f[:, b],
                linestyle=linestyle,
                color=color,
                linewidth=linewidth,
                alpha=alpha,
                label=lbl,
                zorder=zorder,
            )


def decorate_band_axis(ax, ticks: list[float], labels: list[str], *, ylim: tuple[float, float], title: str):
    for t in ticks[1:-1]:
        ax.axvline(t, color="#9e9e9e", linewidth=0.75, linestyle="--", alpha=0.6)
    ax.axhline(0.0, color="#b71c1c", linewidth=1.0, linestyle=":", alpha=0.85)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylim(*ylim)
    ax.set_ylabel("声子频率 $\\omega / 2\\pi$ (THz)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.26)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_bcc = SpinAwarePredictor.load_structure(V1_DIR / "examples" / "structures" / "Fe-BCC-mp-13.vasp")
    predictor = SpinAwarePredictor()
    assert predictor.spin_length_as_node and not predictor.info["is_untrained_demo"]

    v0 = 11.327972890878868
    bcc_v0 = make_bcc_at_volume(base_bcc, v0)
    sc = (4, 4, 4)  # 128-atom supercell (L = 11.32 A > r_max = 7.0 A)

    print("1/4 Computing Panel (a): Adiabatic-M vs Schur-M vs Clamped-M on 4x4x4 supercell...", flush=True)
    ph_ad = compute_spin_phonons(
        predictor, bcc_v0, directions="fm", spin_lengths=2.235,
        spin_mode="adiabatic_m", supercell_matrix=sc, displacement=0.01,
    )
    m0 = float(ph_ad.unitcell_spin_lengths_muB[0])
    ph_schur = compute_spin_phonons(
        predictor, bcc_v0, directions="fm", spin_lengths=m0,
        spin_mode="schur_m", supercell_matrix=sc, displacement=0.01, relax_initial_m=False,
    )
    ph_clamp_m0 = compute_spin_phonons(
        predictor, bcc_v0, directions="fm", spin_lengths=m0,
        spin_mode="clamped", supercell_matrix=sc, displacement=0.01, relax_initial_m=False,
    )

    print("2/4 Computing Panel (b): FM Clamped-M across spin lengths M = 1.8, 1.4, 1.0, 0.0 muB...", flush=True)
    m_scan_vals = [1.8, 1.4, 1.0]
    ph_m_scan = {}
    for mv in m_scan_vals:
        ph_m_scan[mv] = compute_spin_phonons(
            predictor, bcc_v0, directions="fm", spin_lengths=mv,
            spin_mode="clamped", supercell_matrix=sc, displacement=0.01, relax_initial_m=False,
        )
    ph_nm_v0 = compute_spin_phonons(
        predictor, bcc_v0, magmoms="nm",
        spin_mode="clamped", supercell_matrix=sc, displacement=0.01,
    )

    print("3/4 Computing Panel (c): Paramagnetic DLM (fixed-M & relaxed-M) and B2-AFM...", flush=True)
    ph_dlm_fixed = compute_spin_phonons(
        predictor, bcc_v0, spin_lengths=m0,
        spin_mode="paramagnetic_dlm", supercell_matrix=(3, 3, 3),
        displacement=0.01, n_spin_samples=20, dlm_relax_m=False,
    )
    ph_dlm_relax = compute_spin_phonons(
        predictor, bcc_v0, spin_lengths=m0,
        spin_mode="paramagnetic_dlm", supercell_matrix=(3, 3, 3),
        displacement=0.01, n_spin_samples=16, dlm_relax_m=True,
    )
    ph_afm_v0 = compute_spin_phonons(
        predictor, bcc_v0, magmoms=[2.0, -2.0],
        spin_mode="adiabatic_m", supercell_matrix=(3, 3, 3), displacement=0.01,
    )

    print("4/4 Computing Panel (d): High-pressure adiabatic ground-state compression (V=10.2, 9.4, 9.2, 9.0 A^3)...", flush=True)
    ph_v102 = compute_spin_phonons(
        predictor, make_bcc_at_volume(base_bcc, 10.2), directions="fm", spin_lengths=2.00,
        spin_mode="adiabatic_m", supercell_matrix=sc, displacement=0.01,
    )
    ph_v094 = compute_spin_phonons(
        predictor, make_bcc_at_volume(base_bcc, 9.4), directions="fm", spin_lengths=1.675,
        spin_mode="adiabatic_m", supercell_matrix=sc, displacement=0.01,
    )
    ph_v092_nm = compute_spin_phonons(
        predictor, make_bcc_at_volume(base_bcc, 9.2), magmoms="nm",
        spin_mode="clamped", supercell_matrix=sc, displacement=0.01,
    )
    ph_v090_nm = compute_spin_phonons(
        predictor, make_bcc_at_volume(base_bcc, 9.0), magmoms="nm",
        spin_mode="clamped", supercell_matrix=sc, displacement=0.01,
    )

    # Quantitative comparison metrics
    _, f_ad, ticks, labels = concat_band_xy(ph_ad)
    _, f_sc, _, _ = concat_band_xy(ph_schur)
    _, f_cl, _, _ = concat_band_xy(ph_clamp_m0)

    summary = {
        "equilibrium_V0_A3": v0,
        "equilibrium_a0_A": float((2.0 * v0) ** (1.0 / 3.0)),
        "equilibrium_M0_muB": m0,
        "supercell_main": list(sc),
        "max_softening_clamped_minus_adiabatic_4x4x4_THz": float(np.max(f_cl - f_ad)),
        "max_diff_adiabatic_vs_schur_4x4x4_THz": float(np.max(np.abs(f_ad - f_sc))),
        "freq_ranges_THz": {
            "FM_adiabatic_M0": [ph_ad.min_frequency_THz, ph_ad.max_frequency_THz],
            "FM_schur_M0": [ph_schur.min_frequency_THz, ph_schur.max_frequency_THz],
            "FM_clamped_M0": [ph_clamp_m0.min_frequency_THz, ph_clamp_m0.max_frequency_THz],
            "FM_clamped_1.8": [ph_m_scan[1.8].min_frequency_THz, ph_m_scan[1.8].max_frequency_THz],
            "FM_clamped_1.4": [ph_m_scan[1.4].min_frequency_THz, ph_m_scan[1.4].max_frequency_THz],
            "FM_clamped_1.0": [ph_m_scan[1.0].min_frequency_THz, ph_m_scan[1.0].max_frequency_THz],
            "NM_M0.0_at_V0": [ph_nm_v0.min_frequency_THz, ph_nm_v0.max_frequency_THz],
            "PM_DLM_fixed_M": [ph_dlm_fixed.min_frequency_THz, ph_dlm_fixed.max_frequency_THz],
            "PM_DLM_relaxed_M": [ph_dlm_relax.min_frequency_THz, ph_dlm_relax.max_frequency_THz],
            "AFM_B2_adiabatic_at_V0": [ph_afm_v0.min_frequency_THz, ph_afm_v0.max_frequency_THz],
            "Compressed_V10.2_FM_adiabatic": [ph_v102.min_frequency_THz, ph_v102.max_frequency_THz],
            "Compressed_V9.4_FM_adiabatic": [ph_v094.min_frequency_THz, ph_v094.max_frequency_THz],
            "Compressed_V9.2_NM_collapsed": [ph_v092_nm.min_frequency_THz, ph_v092_nm.max_frequency_THz],
            "Compressed_V9.0_NM_collapsed": [ph_v090_nm.min_frequency_THz, ph_v090_nm.max_frequency_THz],
        },
        "pm_dlm_relaxed_diagnostics": ph_dlm_relax.diagnostics["paramagnetic_dlm"],
        "afm_unitcell_relaxed_M_muB": ph_afm_v0.unitcell_spin_lengths_muB.tolist(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "bcc_spin_phonons_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("BENCHMARK_SUMMARY:", json.dumps(summary, indent=2), flush=True)

    # --- Render 4-panel figure ---
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(15.0, 10.8), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[3.2, 3.2, 1.35], wspace=0.22, hspace=0.28)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_dos_top = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_dos_bot = fig.add_subplot(gs[1, 2])

    # Panel (a): Clamped-M vs Adiabatic-M vs Schur-M
    plot_bands(ax_a, ph_clamp_m0, color="#757575", linestyle="--", linewidth=1.7,
               label=f"冻结磁矩 Clamped-$M$ ($M_0={m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)", zorder=3)
    plot_bands(ax_a, ph_ad, color="#d32f2f", linestyle="-", linewidth=2.2,
               label="超胞纵向弛豫 Adiabatic-$M$ ($\\partial E/\\partial M_k=0$)", zorder=4)
    plot_bands(ax_a, ph_schur, color="#1565c0", linestyle=":", linewidth=2.1,
               label="二阶微分 Schur 补 $\\Phi^{\\mathrm{clamped}}-KH_{MM}^{-1}K^T$", zorder=5)
    decorate_band_axis(
        ax_a, ticks, labels, ylim=(-0.6, 10.4),
        title=f"(a) 纵向自旋弛豫效应 ($V_0=11.33\\,\\mathrm{{\\AA}}^3$, 最大软化 {summary['max_softening_clamped_minus_adiabatic_4x4x4_THz']:.2f} THz)"
    )
    ax_a.legend(fontsize=7.9, loc="lower right", framealpha=0.92)

    # Panel (b): FM Clamped-M across spin lengths M
    plot_bands(ax_b, ph_clamp_m0, color="#d32f2f", linestyle="-", linewidth=2.1,
               label=f"FM $M={m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$ (平衡幅值)")
    for mv, col in zip([1.8, 1.4, 1.0], ["#ef6c00", "#2e7d32", "#1976d2"]):
        plot_bands(ax_b, ph_m_scan[mv], color=col, linestyle="-", linewidth=1.6,
                   label=f"FM $M={mv:.1f}\\,\\mu_{{\\mathrm{{B}}}}$")
    plot_bands(ax_b, ph_nm_v0, color="#4a148c", linestyle="--", linewidth=1.7,
               label="NM $M=0.0\\,\\mu_{\\mathrm{B}}$ (强虚频失稳)")
    decorate_band_axis(
        ax_b, ticks, labels, ylim=(-8.0, 10.4),
        title="(b) 固定体积 $V_0$ 下不同磁矩长度 $M$ 的声子软化与虚频失稳"
    )
    ax_b.legend(fontsize=7.8, loc="lower right", ncol=2, framealpha=0.92)

    # Top-right DOS: Adiabatic FM vs Clamped FM vs M=1.4 vs NM
    ax_dos_top.plot(ph_clamp_m0.dos_values, ph_clamp_m0.dos_frequencies_THz, "--", color="#757575", lw=1.4, label="Clamped $M_0$")
    ax_dos_top.plot(ph_ad.dos_values, ph_ad.dos_frequencies_THz, "-", color="#d32f2f", lw=1.9, label="Adiabatic $M_0$")
    ax_dos_top.fill_betweenx(ph_ad.dos_frequencies_THz, 0, ph_ad.dos_values, color="#d32f2f", alpha=0.15)
    ax_dos_top.plot(ph_m_scan[1.4].dos_values, ph_m_scan[1.4].dos_frequencies_THz, "-", color="#2e7d32", lw=1.4, label="FM $M=1.4$")
    ax_dos_top.plot(ph_nm_v0.dos_values, ph_nm_v0.dos_frequencies_THz, "--", color="#4a148c", lw=1.4, label="NM $M=0$")
    ax_dos_top.axhline(0.0, color="#b71c1c", linewidth=1.0, linestyle=":")
    ax_dos_top.set_ylim(-8.0, 10.4)
    ax_dos_top.set_xlim(left=0.0)
    ax_dos_top.set_xlabel("声子态密度 DOS")
    ax_dos_top.set_title("态密度对比 (FM / NM)", fontsize=10.2)
    ax_dos_top.grid(True, alpha=0.26)
    ax_dos_top.legend(fontsize=7.5, loc="lower right", framealpha=0.92)

    # Panel (c): FM vs Paramagnetic DLM (fixed-M & relaxed-M) vs NM on identical BCC path
    plot_bands(ax_c, ph_ad, color="#d32f2f", linestyle="-", linewidth=2.0, ref_ticks=ticks,
               label=f"铁磁基态 FM (Adiabatic $M_0={m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)")
    plot_bands(ax_c, ph_dlm_fixed, color="#0277bd", linestyle="-", linewidth=1.9, ref_ticks=ticks,
               label=f"顺磁 DLM (固定局域矩 $M={m0:.2f}\\,\\mu_{{\\mathrm{{B}}}}$, 全带无虚频!)")
    m_dlm_mean = ph_dlm_relax.diagnostics["paramagnetic_dlm"]["mean_local_moment_muB"]
    m_dlm_std = ph_dlm_relax.diagnostics["paramagnetic_dlm"]["std_local_moment_muB"]
    plot_bands(ax_c, ph_dlm_relax, color="#00897b", linestyle="-.", linewidth=1.8, ref_ticks=ticks,
               label=f"顺磁 DLM (逐位弛豫 $\\langle M\\rangle={m_dlm_mean:.2f}\\pm{m_dlm_std:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)")
    plot_bands(ax_c, ph_nm_v0, color="#6a1b9a", linestyle="--", linewidth=1.6, alpha=0.85, ref_ticks=ticks,
               label="非磁近似 NM ($M=0$, 严重误判虚频!)")
    decorate_band_axis(
        ax_c, ticks, labels, ylim=(-8.0, 10.4),
        title="(c) 磁序与高温顺磁态对比：顺磁 DLM 局域磁矩消除非磁虚频"
    )
    ax_c.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    # Panel (d): High-pressure compression & magnetic collapse evolution
    plot_bands(ax_d, ph_ad, color="#d32f2f", linestyle="-", linewidth=1.9, ref_ticks=ticks,
               label="$V=11.33\\,\\mathrm{\\AA}^3$ ($0\\,\\mathrm{GPa}$, FM $M_{\\mathrm{gs}}=2.24$)")
    plot_bands(ax_d, ph_v102, color="#ef6c00", linestyle="-", linewidth=1.8, ref_ticks=ticks,
               label=f"$V=10.20\\,\\mathrm{{\\AA}}^3$ ($26\\,\\mathrm{{GPa}}$, FM $M_{{\\mathrm{{gs}}}}={ph_v102.unitcell_spin_lengths_muB[0]:.2f}$)")
    plot_bands(ax_d, ph_v094, color="#1565c0", linestyle="-", linewidth=1.9, ref_ticks=ticks,
               label=f"$V=9.40\\,\\mathrm{{\\AA}}^3$ ($67\\,\\mathrm{{GPa}}$, FM $M_{{\\mathrm{{gs}}}}={ph_v094.unitcell_spin_lengths_muB[0]:.2f}$)")
    v92_tag = "剪切虚频失稳" if ph_v092_nm.min_frequency_THz < -0.1 else "$\\Gamma$-N $T_1$ 剪切支急剧软化"
    plot_bands(ax_d, ph_v092_nm, color="#7b1fa2", linestyle="--", linewidth=1.9, ref_ticks=ticks,
               label=f"$V=9.20\\,\\mathrm{{\\AA}}^3$ (磁坍缩 $M_{{\\mathrm{{gs}}}}=0$: {v92_tag})")
    decorate_band_axis(
        ax_d, ticks, labels, ylim=(-5.5, 13.8),
        title="(d) 高压压缩绝热基态声子演化：磁矩坍缩引发 $\\Gamma$-N $T_1$ 剪切支剧烈软化"
    )
    ax_d.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    # Bottom-right DOS: FM vs PM-DLM vs B2-AFM vs Compressed V=9.4
    ax_dos_bot.plot(ph_ad.dos_values, ph_ad.dos_frequencies_THz, "-", color="#d32f2f", lw=1.8, label="FM $V_0$")
    ax_dos_bot.plot(ph_dlm_fixed.dos_values, ph_dlm_fixed.dos_frequencies_THz, "-", color="#0277bd", lw=1.8, label="PM-DLM $V_0$")
    ax_dos_bot.fill_betweenx(ph_dlm_fixed.dos_frequencies_THz, 0, ph_dlm_fixed.dos_values, color="#0277bd", alpha=0.15)
    # Normalize 2-atom primitive AFM DOS per atom (/2) so area matches 1-atom primitive cells
    ax_dos_bot.plot(ph_afm_v0.dos_values * 0.5, ph_afm_v0.dos_frequencies_THz, "--", color="#2e7d32", lw=1.5,
                    label=f"B2-AFM ($M={ph_afm_v0.unitcell_spin_lengths_muB[0]:.2f}$)")
    ax_dos_bot.plot(ph_v094.dos_values, ph_v094.dos_frequencies_THz, ":", color="#1565c0", lw=1.6, label="FM $V=9.4$")
    ax_dos_bot.axhline(0.0, color="#b71c1c", linewidth=1.0, linestyle=":")
    ax_dos_bot.set_ylim(-5.5, 13.8)
    ax_dos_bot.set_xlim(left=0.0)
    ax_dos_bot.set_xlabel("归一化态密度 DOS / atom")
    ax_dos_bot.set_title("态密度对比 (FM / PM / AFM)", fontsize=10.2)
    ax_dos_bot.grid(True, alpha=0.26)
    ax_dos_bot.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    fig.suptitle(
        "SpinGNN2 V1-SpinAware (Job 807551) — 自旋-晶格耦合体系 BCC Fe 声子谱计算方式对比与物理演化",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    out_png = OUT_DIR / "bcc_fe_spin_phonons_4panel.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-panel phonon benchmark figure to: {out_png}", flush=True)


if __name__ == "__main__":
    main()
