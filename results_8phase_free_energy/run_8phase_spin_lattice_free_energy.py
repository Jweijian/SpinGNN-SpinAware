"""Production CLI & workflow runner for 8-phase Fe Spin-Lattice Anharmonic Free Energies (V1.1).

Computes `F(T, V)`, zero-pressure Gibbs free energy `G(T, P=0) = min_V F(T, V)`, Jung-et-al.
excitation-ladder decompositions (`0K_struct`, `0K_mag`, `qh`, `ah`, `mag_th`), derived
thermodynamic properties (`C_P`, `alpha_L`, `B_T`, `B_S`), and two-phase transition mechanism
attributions across:
  BCC-FM, BCC-AFM, BCC-NM, BCC-PM, FCC-FM, FCC-AFM, FCC-NM, FCC-PM.

Supports per-phase checkpointing (`--resume`), in-place V1.0->V1.1 decomposition upgrade
(`--upgrade-decomposition`), and instant re-plotting/export (`--plot-only`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import pandas as pd

V1_DIR = Path(__file__).resolve().parents[1]
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

from ase_spin_tool import (
    CANONICAL_8PHASE_ORDER,
    AnharmonicFreeEnergyConfig,
    PhaseFreeEnergySurface,
    SpinAwarePredictor,
    build_fe_8phase_specs,
    compare_phase_surfaces,
    compute_phase_free_energy_surface,
    decompose_phase_transition,
    load_phase_surfaces,
    plot_jung_single_phase_decomposition,
    plot_jung_thermodynamic_properties,
    plot_phase_free_energy_comparison,
    plot_phase_transition_attribution,
    upgrade_surface_with_decomposition,
)


OUT_DIR = Path(__file__).resolve().parent
ALL_PHASES = list(CANONICAL_8PHASE_ORDER)


def export_tables_and_plots(
    surfaces: Dict[str, PhaseFreeEnergySurface],
    out_dir: Path,
) -> dict:
    """Export comprehensive CSV tables, transition attribution reports, and publication figures."""
    df_dense, summary = compare_phase_surfaces(surfaces, reference_phase="BCC-FM")
    df_dense.to_csv(out_dir / "fe_8phase_free_energy_vs_T.csv", index=False)

    anchor_frames = [s.to_anchor_dataframe() for s in surfaces.values()]
    pd.concat(anchor_frames, ignore_index=True).to_csv(
        out_dir / "fe_8phase_TV_anchor_grid.csv", index=False
    )

    plot_phase_free_energy_comparison(
        surfaces,
        reference_phase="BCC-FM",
        out_path=out_dir / "fe_8phase_anharmonic_free_energy.png",
        dpi=200,
        close_fig=True,
    )

    # Export V1.1 excitation-ladder decompositions & transition mechanism attributions if populated
    if all(s.has_decomposition for s in surfaces.values()):
        decomp_frames = [s.to_decomposition_dataframe() for s in surfaces.values()]
        pd.concat(decomp_frames, ignore_index=True).to_csv(
            out_dir / "fe_8phase_decomposed_thermodynamics_vs_T.csv", index=False
        )

        # 1. Jung et al. Fig. 5 & Fig. 6 figures for alpha-Fe (BCC-FM) and gamma-Fe (FCC-PM)
        if "BCC-FM" in surfaces:
            plot_jung_single_phase_decomposition(
                surfaces["BCC-FM"],
                iso_temperature_K=1350.0,
                out_path=out_dir / "fe_BCC_FM_jung_decomposition.png",
                dpi=180,
                close_fig=True,
            )
            plot_jung_thermodynamic_properties(
                surfaces["BCC-FM"],
                out_path=out_dir / "fe_BCC_FM_jung_thermodynamics.png",
                dpi=180,
                close_fig=True,
            )
        if "FCC-PM" in surfaces:
            plot_jung_single_phase_decomposition(
                surfaces["FCC-PM"],
                iso_temperature_K=1350.0,
                out_path=out_dir / "fe_FCC_PM_jung_decomposition.png",
                dpi=180,
                close_fig=True,
            )
            plot_jung_thermodynamic_properties(
                surfaces["FCC-PM"],
                out_path=out_dir / "fe_FCC_PM_jung_thermodynamics.png",
                dpi=180,
                close_fig=True,
            )

        # 2. Key polymorphic & magnetic phase-transition driving-force attributions
        key_pairs = [
            ("BCC-FM", "FCC-PM"),   # alpha-Fe -> gamma-Fe structural + magnetic A3 transition
            ("BCC-FM", "BCC-PM"),   # BCC ferromagnetic -> paramagnetic disordering
            ("FCC-AFM", "FCC-PM"),  # FCC collinear AFM -> paramagnetic austenite
        ]
        transitions_plot = []
        transitions_json: Dict[str, dict] = {}
        for pa, pb in key_pairs:
            if pa in surfaces and pb in surfaces:
                tr = decompose_phase_transition(surfaces[pa], surfaces[pb], include_ordered_magnon=True)
                transitions_plot.append(tr)
                transitions_json[f"{pa}_to_{pb}"] = tr.to_summary_dict()

        if transitions_plot:
            plot_phase_transition_attribution(
                transitions_plot,
                out_path=out_dir / "fe_phase_transition_mechanism_attribution.png",
                dpi=180,
                close_fig=True,
            )
        summary["transition_mechanism_attributions"] = transitions_json
        (out_dir / "fe_8phase_transition_mechanisms.json").write_text(
            json.dumps(transitions_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    (out_dir / "fe_8phase_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 8-phase Fe Spin-Lattice Anharmonic Free Energies (V1.1).")
    parser.add_argument("--phases", nargs="+", default=ALL_PHASES, help="Subset of phases to compute.")
    parser.add_argument("--fcc-afm-variant", choices=["afmd", "afm1"], default="afmd")
    parser.add_argument("--resume", action="store_true", help="Reuse existing per-phase JSON checkpoints.")
    parser.add_argument(
        "--upgrade-decomposition",
        action="store_true",
        help="Upgrade existing V1.0 checkpoints in-place with V1.1 Jung-et-al. decomposition & thermodynamics.",
    )
    parser.add_argument("--plot-only", action="store_true", help="Only regenerate CSVs and plots from checkpoints.")
    parser.add_argument(
        "--anchor-temps",
        nargs="+",
        type=float,
        default=[150.0, 450.0, 750.0, 1050.0, 1350.0, 1650.0, 1850.0],
    )
    parser.add_argument("--cold-iters", type=int, default=5)
    parser.add_argument("--warm-iters", type=int, default=3)
    parser.add_argument("--sscha-pairs", type=int, default=8)
    parser.add_argument("--upsample-pairs", type=int, default=12)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    specs = build_fe_8phase_specs(fcc_afm_variant=args.fcc_afm_variant)
    cfg = AnharmonicFreeEnergyConfig.production(
        anchor_temperatures_K=tuple(float(t) for t in args.anchor_temps),
        n_cold_sscha_iter=args.cold_iters,
        n_warm_sscha_iter=args.warm_iters,
        n_sscha_pairs=args.sscha_pairs,
        n_upsample_pairs=args.upsample_pairs,
    )

    if args.upgrade_decomposition:
        t_up = time.perf_counter()
        predictor = SpinAwarePredictor(V1_DIR / "models" / "best_model.pth", device="cuda")
        for p_name in args.phases:
            ckpt_file = ckpt_dir / f"{p_name}.json"
            if not ckpt_file.is_file():
                continue
            surf_old = PhaseFreeEnergySurface.load_json(ckpt_file)
            print(f"\n=== Upgrading {p_name} with V1.1 Excitation Decomposition ===", flush=True)
            surf_new = upgrade_surface_with_decomposition(
                predictor,
                specs[p_name],
                surf_old,
                config=cfg,
                progress_callback=lambda msg: print(msg, flush=True),
            )
            surf_new.save_json(ckpt_file)
        print(f"\nUpgraded checkpoints in {time.perf_counter() - t_up:.1f}s", flush=True)
    elif not args.plot_only:
        t_all = time.perf_counter()
        predictor = SpinAwarePredictor(V1_DIR / "models" / "best_model.pth", device="cuda")
        for p_name in args.phases:
            if p_name not in specs:
                raise ValueError(f"Unknown phase {p_name!r}; valid: {list(specs.keys())}")
            ckpt_file = ckpt_dir / f"{p_name}.json"
            if args.resume and ckpt_file.is_file():
                print(f"[SKIP] Loaded existing checkpoint for {p_name}: {ckpt_file}", flush=True)
                continue
            print(f"\n================ Computing {p_name} ================", flush=True)
            surf = compute_phase_free_energy_surface(
                predictor,
                specs[p_name],
                config=cfg,
                progress_callback=lambda msg: print(msg, flush=True),
            )
            surf.save_json(ckpt_file)
            print(
                f"[DONE] {p_name} saved to {ckpt_file.name} in {surf.elapsed_seconds:.1f}s "
                f"(mean SE = {surf.mean_se_upsampled_meV_atom:.2f} meV/atom)",
                flush=True,
            )
        print(f"\nTotal compute elapsed: {time.perf_counter() - t_all:.1f}s", flush=True)

    loaded = load_phase_surfaces(ckpt_dir, phases=ALL_PHASES)
    if loaded:
        summary = export_tables_and_plots(loaded, OUT_DIR)
        print("\n=== EXPORTED SUMMARY CROSSINGS ===", json.dumps(summary["phase_crossings_K"], indent=2), flush=True)
        if "transition_mechanism_attributions" in summary:
            print("\n=== PHASE TRANSITION MECHANISM ATTRIBUTIONS ===", flush=True)
            for k, v in summary["transition_mechanism_attributions"].items():
                print(f"  * {k}: {v['summary_cn']}", flush=True)


if __name__ == "__main__":
    main()
