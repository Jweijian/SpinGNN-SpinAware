"""Compute and plot BCC Fe FM E-V curves across spin_length (M) using trained V1-SpinAware (job 807551)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from ase import Atoms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ase_spin_tool import SpinAwarePredictor


V1_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


def make_bcc_at_volume(base_bcc: Atoms, v_per_atom: float) -> Atoms:
    atoms = base_bcc.copy()
    n_atoms = len(atoms)
    target_total_vol = float(v_per_atom) * n_atoms
    current_vol = float(atoms.get_volume())
    scale = (target_total_vol / current_vol) ** (1.0 / 3.0)
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    return atoms


def fit_birch_murnaghan_3rd(volumes: np.ndarray, energies: np.ndarray) -> dict:
    """3rd-order Birch-Murnaghan EOS fit near the minimum (V in A^3/atom, E in eV/atom)."""
    from scipy.optimize import curve_fit
    from ase.units import GPa

    idx_min = int(np.argmin(energies))
    lo = max(0, idx_min - 6)
    hi = min(len(volumes), idx_min + 7)
    v_fit = volumes[lo:hi]
    e_fit = energies[lo:hi]

    def bm3(v, e0, v0, b0, bp):
        v_ratio_23 = (v0 / v) ** (2.0 / 3.0)
        eta = v_ratio_23 - 1.0
        return e0 + (9.0 * v0 * b0 / 16.0) * ((eta ** 3) * bp + (eta ** 2) * (6.0 - 4.0 * v_ratio_23))

    p0 = [float(e_fit.min()), float(volumes[idx_min]), 180.0 * GPa, 4.5]
    popt, _ = curve_fit(bm3, v_fit, e_fit, p0=p0, maxfev=10000)
    e0, v0, b0_eva3, bp = popt
    return {
        "E0_eV_per_atom": float(e0),
        "V0_A3_per_atom": float(v0),
        "a0_A": float((2.0 * v0) ** (1.0 / 3.0)),
        "B0_GPa": float(b0_eva3 / GPa),
        "B0_prime": float(bp),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_bcc = SpinAwarePredictor.load_structure(V1_DIR / "examples" / "structures" / "Fe-BCC-mp-13.vasp")
    predictor = SpinAwarePredictor()
    assert predictor.spin_length_as_node is True
    assert not predictor.info["is_untrained_demo"], "Expected real trained 807551 model!"

    print("Loaded trained model:", predictor.info, flush=True)

    volumes = np.linspace(8.0, 14.2, 32)
    m_pos_grid = np.round(np.arange(0.05, 3.101, 0.05), 4)
    reuse_csv = "--from-csv" in sys.argv[1:] and (OUT_DIR / "bcc_fm_ev_grid.csv").is_file() and (OUT_DIR / "bcc_fm_ev_ground_state.csv").is_file()

    if reuse_csv:
        print("Reusing cached bcc_fm_ev_grid.csv and bcc_fm_ev_ground_state.csv...", flush=True)
        df_grid = pd.read_csv(OUT_DIR / "bcc_fm_ev_grid.csv")
        df_gs = pd.read_csv(OUT_DIR / "bcc_fm_ev_ground_state.csv")
    else:
        grid_rows = []
        gs_rows = []

        for iv, vol in enumerate(volumes):
            atoms_v = make_bcc_at_volume(base_bcc, float(vol))
            a_lat = float((2.0 * vol) ** (1.0 / 3.0))

            # Evaluate M = 0 (strictly nonmagnetic [0,0,0])
            res_nm = predictor.predict(atoms_v, directions="nm", spin_lengths=0.0, compute_longitudinal_grad=True)
            grid_rows.append(
                {
                    "volume_A3_per_atom": float(vol),
                    "lattice_a_A": a_lat,
                    "spin_length_muB": 0.0,
                    "state_kind": "NM",
                    "energy_per_atom_eV": res_nm.energy_per_atom_eV,
                    "pressure_GPa": res_nm.pressure_GPa,
                    "dE_dM_eV_per_muB": float(np.mean(res_nm.dE_dspin_length_eV_per_muB)),
                }
            )

            # Evaluate FM positive grid M in [0.05, 3.10]
            e_pos = np.empty(len(m_pos_grid), dtype=np.float64)
            for im, m_val in enumerate(m_pos_grid):
                res_m = predictor.predict(
                    atoms_v, directions="fm", spin_lengths=float(m_val), compute_longitudinal_grad=True
                )
                e_pos[im] = res_m.energy_per_atom_eV
                grid_rows.append(
                    {
                        "volume_A3_per_atom": float(vol),
                        "lattice_a_A": a_lat,
                        "spin_length_muB": float(m_val),
                        "state_kind": "FM",
                        "energy_per_atom_eV": res_m.energy_per_atom_eV,
                        "pressure_GPa": res_m.pressure_GPa,
                        "dE_dM_eV_per_muB": float(np.mean(res_m.dE_dspin_length_eV_per_muB)),
                    }
                )

            # Refine exact continuous FM minimum M_fm_opt(V) around the best grid bracket
            best_idx = int(np.argmin(e_pos))
            m_lo = float(m_pos_grid[max(0, best_idx - 2)])
            m_hi = float(m_pos_grid[min(len(m_pos_grid) - 1, best_idx + 2)])

            def obj_m(m_scalar: float) -> float:
                return predictor.predict(atoms_v, directions="fm", spin_lengths=float(m_scalar)).energy_per_atom_eV

            opt = minimize_scalar(obj_m, bounds=(max(0.01, m_lo), m_hi), method="bounded", options={"xatol": 1e-3})
            m_fm_opt = float(opt.x)
            res_fm_opt = predictor.predict(atoms_v, directions="fm", spin_lengths=m_fm_opt, compute_longitudinal_grad=True)

            # Compare continuous FM optimum vs strict M = 0 nonmagnetic state
            if res_nm.energy_per_atom_eV < res_fm_opt.energy_per_atom_eV:
                m_gs = 0.0
                e_gs = res_nm.energy_per_atom_eV
                p_gs = res_nm.pressure_GPa
                gs_kind = "NM (M=0)"
            else:
                m_gs = m_fm_opt
                e_gs = res_fm_opt.energy_per_atom_eV
                p_gs = res_fm_opt.pressure_GPa
                gs_kind = "FM"

            gs_rows.append(
                {
                    "volume_A3_per_atom": float(vol),
                    "lattice_a_A": a_lat,
                    "M_gs_muB": m_gs,
                    "E_gs_eV_per_atom": e_gs,
                    "P_gs_GPa": p_gs,
                    "gs_phase": gs_kind,
                    "M_fm_branch_opt_muB": m_fm_opt,
                    "E_fm_branch_opt_eV_per_atom": res_fm_opt.energy_per_atom_eV,
                    "E_nm_zero_eV_per_atom": res_nm.energy_per_atom_eV,
                }
            )
            if (iv + 1) % 8 == 0 or iv == len(volumes) - 1:
                print(f"Scanned volume {iv + 1}/{len(volumes)}: V={vol:.2f} A^3/atom -> M_gs={m_gs:.3f} muB, E_gs={e_gs:.6f} eV/atom", flush=True)

        df_grid = pd.DataFrame(grid_rows)
        df_gs = pd.DataFrame(gs_rows)

    # 2. Global adiabatic ground-state minimum (V0, M0, E0)
    idx_v0 = int(df_gs["E_gs_eV_per_atom"].idxmin())
    v_bracket_lo = float(df_gs.loc[max(0, idx_v0 - 2), "volume_A3_per_atom"])
    v_bracket_hi = float(df_gs.loc[min(len(df_gs) - 1, idx_v0 + 2), "volume_A3_per_atom"])

    def adiabatic_e_of_v(vol_val: float) -> float:
        at = make_bcc_at_volume(base_bcc, vol_val)
        opt_m = minimize_scalar(
            lambda m: predictor.predict(at, directions="fm", spin_lengths=float(m)).energy_per_atom_eV,
            bounds=(1.2, 3.0),
            method="bounded",
            options={"xatol": 1e-3},
        )
        e_nm = predictor.predict(at, directions="nm", spin_lengths=0.0).energy_per_atom_eV
        return min(float(opt_m.fun), float(e_nm))

    opt_v = minimize_scalar(adiabatic_e_of_v, bounds=(v_bracket_lo, v_bracket_hi), method="bounded", options={"xatol": 1e-3})
    v0_exact = float(opt_v.x)
    at_v0 = make_bcc_at_volume(base_bcc, v0_exact)
    opt_m_at_v0 = minimize_scalar(
        lambda m: predictor.predict(at_v0, directions="fm", spin_lengths=float(m)).energy_per_atom_eV,
        bounds=(1.2, 3.0),
        method="bounded",
        options={"xatol": 5e-4},
    )
    m0_exact = float(opt_m_at_v0.x)
    res_v0 = predictor.predict(at_v0, directions="fm", spin_lengths=m0_exact, compute_longitudinal_grad=True)
    e0_exact = res_v0.energy_per_atom_eV
    a0_exact = float((2.0 * v0_exact) ** (1.0 / 3.0))

    # EOS fits: adiabatic E_gs(V) vs fixed-moment E(V; M = M0)
    eos_adiabatic = fit_birch_murnaghan_3rd(
        df_gs["volume_A3_per_atom"].to_numpy(),
        df_gs["E_gs_eV_per_atom"].to_numpy(),
    )
    e_fixed_m0 = np.array(
        [
            predictor.predict(make_bcc_at_volume(base_bcc, float(v)), directions="fm", spin_lengths=m0_exact).energy_per_atom_eV
            for v in volumes
        ]
    )
    eos_fixed_m0 = fit_birch_murnaghan_3rd(volumes, e_fixed_m0)

    # Add relative energies to DataFrames
    df_gs["dE_gs_meV_per_atom"] = (df_gs["E_gs_eV_per_atom"] - e0_exact) * 1000.0
    gs_map = dict(zip(df_gs["volume_A3_per_atom"], df_gs["E_gs_eV_per_atom"]))
    df_grid["dE_rel_global_meV_per_atom"] = (df_grid["energy_per_atom_eV"] - e0_exact) * 1000.0
    df_grid["dE_above_local_gs_meV_per_atom"] = (
        df_grid["energy_per_atom_eV"] - df_grid["volume_A3_per_atom"].map(gs_map)
    ) * 1000.0

    df_grid.to_csv(OUT_DIR / "bcc_fm_ev_grid.csv", index=False)
    df_gs.to_csv(OUT_DIR / "bcc_fm_ev_ground_state.csv", index=False)

    summary = {
        "equilibrium_exact": {
            "V0_A3_per_atom": v0_exact,
            "a0_A": a0_exact,
            "M0_muB": m0_exact,
            "E0_eV_per_atom": e0_exact,
            "P_at_V0_GPa": res_v0.pressure_GPa,
            "dE_dM_at_V0_eV_per_muB": float(np.mean(res_v0.dE_dspin_length_eV_per_muB)),
        },
        "birch_murnaghan_adiabatic_gs": eos_adiabatic,
        "birch_murnaghan_fixed_M0": eos_fixed_m0,
        "grid_points": int(len(df_grid)),
    }
    (OUT_DIR / "bcc_fm_ev_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)

    # 3. Render 4-panel figure
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), dpi=200)
    ax_full, ax_zoom = axes[0, 0], axes[0, 1]
    ax_heat, ax_slice = axes[1, 0], axes[1, 1]

    norm_m = mcolors.Normalize(vmin=0.0, vmax=3.1)
    cmap_m = plt.get_cmap("turbo")

    # --- Panel (a): Full E-V scatter of all non-ground-state points + iso-M curves + Ground-State Envelope ---
    df_pos = df_grid[df_grid["spin_length_muB"] > 0.0]
    sc = ax_full.scatter(
        df_pos["volume_A3_per_atom"],
        df_pos["dE_rel_global_meV_per_atom"],
        c=df_pos["spin_length_muB"],
        cmap=cmap_m,
        norm=norm_m,
        s=11,
        alpha=0.42,
        edgecolors="none",
        rasterized=False,
        label="FM 非基态采样点 $(V, M)$",
    )

    iso_m_full = [0.5, 1.0, 1.5, 1.8, 2.2, 2.6, 3.0]
    for m_val in iso_m_full:
        sub = df_grid[np.isclose(df_grid["spin_length_muB"], m_val)]
        ax_full.plot(
            sub["volume_A3_per_atom"],
            sub["dE_rel_global_meV_per_atom"],
            color=cmap_m(norm_m(m_val)),
            linewidth=1.25,
            alpha=0.88,
            label=f"FM $M={m_val:.1f}\\,\\mu_{{\\mathrm{{B}}}}$",
        )

    sub_nm = df_grid[df_grid["spin_length_muB"] == 0.0]
    ax_full.plot(
        sub_nm["volume_A3_per_atom"],
        sub_nm["dE_rel_global_meV_per_atom"],
        "--",
        color="#555555",
        linewidth=1.7,
        label="NM $M=0.0\\,\\mu_{\\mathrm{B}}$ ($\\mathbf{s}=0$)",
    )

    ax_full.plot(
        df_gs["volume_A3_per_atom"],
        df_gs["dE_gs_meV_per_atom"],
        color="black",
        linewidth=2.8,
        zorder=8,
        label="基态下包络线 $E_{\\mathrm{gs}}(V) = \\min_M E(V,M)$",
    )
    ax_full.scatter(
        [v0_exact],
        [0.0],
        marker="*",
        s=210,
        color="#ff2d55",
        edgecolors="black",
        linewidths=0.9,
        zorder=10,
        label=f"平衡基态 ($V_0={v0_exact:.2f}\\,\\mathrm{{\\AA}}^3$, $M_0={m0_exact:.2f}\\,\\mu_{{\\mathrm{{B}}}}$)",
    )
    cbar_a = fig.colorbar(sc, ax=ax_full, pad=0.015)
    cbar_a.set_label(r"磁矩长度 $M$ ($\mu_{\mathrm{B}}$/atom)")
    ax_full.set_xlabel(r"原子体积 $V$ ($\mathrm{\AA}^3$/atom)")
    ax_full.set_ylabel(r"相对能量 $E - E_0$ (meV/atom)")
    ax_full.set_title("(a) BCC Fe 铁磁态全范围 $E$-$V$ 曲线簇与基态包络线")
    ax_full.grid(True, alpha=0.28)
    ax_full.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.92)

    # Top secondary axis for lattice constant a
    ax_full_top = ax_full.twiny()
    ax_full_top.set_xlim(ax_full.get_xlim())
    a_ticks = np.array([2.55, 2.65, 2.75, 2.83, 2.95, 3.04])
    ax_full_top.set_xticks(0.5 * (a_ticks ** 3))
    ax_full_top.set_xticklabels([f"{a:.2f}" for a in a_ticks], fontsize=8)
    ax_full_top.set_xlabel(r"BCC 晶格常数 $a$ ($\mathrm{\AA}$)", fontsize=8.5)

    # --- Panel (b): Zoomed view around equilibrium ---
    iso_m_zoom = [0.0, 1.0, 1.4, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
    ax_zoom.scatter(
        df_pos["volume_A3_per_atom"],
        df_pos["dE_rel_global_meV_per_atom"],
        c=df_pos["spin_length_muB"],
        cmap=cmap_m,
        norm=norm_m,
        s=14,
        alpha=0.30,
        edgecolors="none",
    )
    for m_val in iso_m_zoom:
        sub = df_grid[np.isclose(df_grid["spin_length_muB"], m_val)]
        if m_val == 0.0:
            ax_zoom.plot(
                sub["volume_A3_per_atom"],
                sub["dE_rel_global_meV_per_atom"],
                "--",
                color="#555555",
                linewidth=1.6,
                label="NM $M=0.0$",
            )
        else:
            lw = 2.0 if np.isclose(m_val, 2.2) else 1.35
            ax_zoom.plot(
                sub["volume_A3_per_atom"],
                sub["dE_rel_global_meV_per_atom"],
                color=cmap_m(norm_m(m_val)),
                linewidth=lw,
                label=f"$M={m_val:.1f}\\,\\mu_{{\\mathrm{{B}}}}$",
            )
    ax_zoom.plot(
        df_gs["volume_A3_per_atom"],
        df_gs["dE_gs_meV_per_atom"],
        color="black",
        linewidth=2.8,
        zorder=8,
        label="绝热基态 $E_{\\mathrm{gs}}(V)$",
    )
    ax_zoom.scatter(
        [v0_exact],
        [0.0],
        marker="*",
        s=210,
        color="#ff2d55",
        edgecolors="black",
        linewidths=0.9,
        zorder=10,
    )
    ax_zoom.set_xlim(9.2, 14.0)
    ax_zoom.set_ylim(-15.0, 420.0)
    ax_zoom.set_xlabel(r"原子体积 $V$ ($\mathrm{\AA}^3$/atom)")
    ax_zoom.set_ylabel(r"相对能量 $E - E_0$ (meV/atom)")
    ax_zoom.set_title(
        f"(b) 平衡态附近放大：$a_0={a0_exact:.3f}\\,\\mathrm{{\\AA}}$, "
        f"$B_0^{{\\mathrm{{gs}}}}={eos_adiabatic['B0_GPa']:.1f}\\,\\mathrm{{GPa}}$ "
        f"(固定 $M_0$: {eos_fixed_m0['B0_GPa']:.1f} GPa)"
    )
    ax_zoom.grid(True, alpha=0.28)
    ax_zoom.legend(fontsize=7.8, loc="upper right", ncol=2, framealpha=0.92)

    # --- Panel (c): 2D Excitation map E(V, M) - E_gs(V) & M_gs(V) trajectory ---
    piv = df_pos.pivot(
        index="spin_length_muB",
        columns="volume_A3_per_atom",
        values="dE_above_local_gs_meV_per_atom",
    )
    v_mesh, m_mesh = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
    z_exc = np.clip(piv.to_numpy(), 0.0, 600.0)

    pcm = ax_heat.pcolormesh(
        v_mesh,
        m_mesh,
        z_exc,
        cmap="magma_r",
        shading="gouraud",
        vmin=0.0,
        vmax=500.0,
    )
    cs = ax_heat.contour(
        v_mesh,
        m_mesh,
        piv.to_numpy(),
        levels=[10, 30, 80, 150, 300],
        colors="black",
        linewidths=0.75,
        alpha=0.55,
    )
    ax_heat.clabel(cs, fmt="%d", fontsize=7.5)

    ax_heat.plot(
        df_gs["volume_A3_per_atom"],
        df_gs["M_fm_branch_opt_muB"],
        "--",
        color="#00bcd4",
        linewidth=1.8,
        label="FM 分支局域极小 $M_{\\mathrm{FM}}^*(V)$",
    )
    ax_heat.plot(
        df_gs["volume_A3_per_atom"],
        df_gs["M_gs_muB"],
        "o-",
        color="#00e676",
        markeredgecolor="black",
        markeredgewidth=0.6,
        markersize=4.5,
        linewidth=2.4,
        label="全局基态磁矩 $M_{\\mathrm{gs}}(V)$",
    )
    ax_heat.scatter(
        [v0_exact],
        [m0_exact],
        marker="*",
        s=210,
        color="#ff2d55",
        edgecolors="black",
        linewidths=0.9,
        zorder=10,
        label=f"平衡态 ($V_0={v0_exact:.2f}$, $M_0={m0_exact:.2f}$)",
    )
    cbar_c = fig.colorbar(pcm, ax=ax_heat, pad=0.015)
    cbar_c.set_label(r"偏离当前体积基态激发能 $E(V,M)-E_{\mathrm{gs}}(V)$ (meV/atom)")
    ax_heat.set_xlabel(r"原子体积 $V$ ($\mathrm{\AA}^3$/atom)")
    ax_heat.set_ylabel(r"磁矩长度 $M$ ($\mu_{\mathrm{B}}$/atom)")
    ax_heat.set_title("(c) $(V, M)$ 纵向激发能热力图与磁体积演化 $M_{\\mathrm{gs}}(V)$")
    ax_heat.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

    # --- Panel (d): Fixed-volume longitudinal spin potential E(M) - E_gs(V) ---
    target_vols = [8.4, 9.4, 10.4, v0_exact, 13.0]
    slice_colors = ["#7b1fa2", "#1976d2", "#00897b", "#d32f2f", "#ef6c00"]
    for t_vol, col in zip(target_vols, slice_colors):
        nearest_v = float(volumes[int(np.argmin(np.abs(volumes - t_vol)))])
        sub = df_grid[np.isclose(df_grid["volume_A3_per_atom"], nearest_v)].sort_values("spin_length_muB")
        sub_pos = sub[sub["spin_length_muB"] > 0.0]
        sub_zero = sub[sub["spin_length_muB"] == 0.0]
        gs_row = df_gs[np.isclose(df_gs["volume_A3_per_atom"], nearest_v)].iloc[0]

        lbl = (
            f"$V={nearest_v:.2f}\\,\\mathrm{{\\AA}}^3$ ($a={gs_row['lattice_a_A']:.2f}\\,\\mathrm{{\\AA}}$, "
            f"$M_{{\\mathrm{{gs}}}}={gs_row['M_gs_muB']:.2f}$)"
        )
        ax_slice.plot(
            sub_pos["spin_length_muB"],
            sub_pos["dE_above_local_gs_meV_per_atom"],
            "-",
            color=col,
            linewidth=2.0,
            label=lbl,
        )
        # Mark M=0 NM point explicitly as an open square
        ax_slice.scatter(
            sub_zero["spin_length_muB"],
            sub_zero["dE_above_local_gs_meV_per_atom"],
            marker="s",
            s=46,
            facecolors="white",
            edgecolors=col,
            linewidths=1.6,
            zorder=7,
        )
        # Mark minimum M_gs(V) as a filled circle
        ax_slice.scatter(
            [gs_row["M_gs_muB"]],
            [0.0],
            marker="o",
            s=52,
            color=col,
            edgecolors="black",
            linewidths=0.8,
            zorder=8,
        )

    ax_slice.set_xlim(-0.08, 3.12)
    ax_slice.set_ylim(-20.0, 650.0)
    ax_slice.set_xlabel(r"磁矩长度 $M$ ($\mu_{\mathrm{B}}$/atom)")
    ax_slice.set_ylabel(r"纵向激发能 $E(V, M) - E_{\mathrm{gs}}(V)$ (meV/atom)")
    ax_slice.set_title("(d) 固定体积下的纵向自旋势能截面（空心方框: $M=0$ NM，实心圆: $M_{\\mathrm{gs}}$）")
    ax_slice.grid(True, alpha=0.28)
    ax_slice.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    fig.suptitle(
        f"SpinGNN2 V1-SpinAware (Job 807551) — BCC Fe 铁磁态 $E(V, M)$ 能量面与基态/非基态分布  "
        f"[$E_0 = {e0_exact:.4f}$ eV/atom, $V_0 = {v0_exact:.2f}\\,\\mathrm{{\\AA}}^3$/atom ($a_0 = {a0_exact:.3f}\\,\\mathrm{{\\AA}}$), $M_0 = {m0_exact:.2f}\\,\\mu_{{\\mathrm{{B}}}}$]",
        fontsize=12.0,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.972])
    out_png = OUT_DIR / "bcc_fm_ev_spin_scan.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved plot to: {out_png}", flush=True)


if __name__ == "__main__":
    main()
