"""Production CLI & workflow runner for 8-phase Fe Spin-Lattice Anharmonic Free Energies.

Computes `F(T, V)` and zero-pressure Gibbs free energy `G(T, P=0) = min_V F(T, V)` for:
  BCC-FM, BCC-AFM, BCC-NM, BCC-PM, FCC-FM, FCC-AFM, FCC-NM, FCC-PM
using Variational SSCHA / TDEP (`hiPhive` + `symfc` + `Phonopy`) + Direct Free-Energy Upsampling
coupled to `SpinGNN2 V1-SpinAware`.

Supports per-phase checkpointing (`--resume`), subset selection (`--phases`), and instant
re-plotting/export (`--plot-only`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict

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
    load_phase_surfaces,
    plot_phase_free_energy_comparison,
)


OUT_DIR = Path(__file__).resolve().parent
ALL_PHASES = list(CANONICAL_8PHASE_ORDER)


def export_tables_and_plots(
    surfaces: Dict[str, PhaseFreeEnergySurface],
    out_dir: Path,
) -> dict:
    """Export comprehensive CSV tables, summary JSON, and publication 4-panel figure."""
    df_dense, summary = compare_phase_surfaces(surfaces, reference_phase="BCC-FM")
    df_dense.to_csv(out_dir / "fe_8phase_free_energy_vs_T.csv", index=False)

    anchor_frames = [s.to_anchor_dataframe() for s in surfaces.values()]
    pd.concat(anchor_frames, ignore_index=True).to_csv(
        out_dir / "fe_8phase_TV_anchor_grid.csv", index=False
    )

    (out_dir / "fe_8phase_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_phase_free_energy_comparison(
        surfaces,
        reference_phase="BCC-FM",
        out_path=out_dir / "fe_8phase_anharmonic_free_energy.png",
        dpi=200,
        close_fig=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 8-phase Fe Spin-Lattice Anharmonic Free Energies.")
    parser.add_argument("--phases", nargs="+", default=ALL_PHASES, help="Subset of phases to compute.")
    parser.add_argument("--fcc-afm-variant", choices=["afmd", "afm1"], default="afmd")
    parser.add_argument("--resume", action="store_true", help="Reuse existing per-phase JSON checkpoints.")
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

    if not args.plot_only:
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


if __name__ == "__main__":
    main()
