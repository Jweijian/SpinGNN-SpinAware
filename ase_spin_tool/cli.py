"""Command-line interface for V1-SpinAware ASE magnetic-moment energy prediction.

Examples
--------
1. Single-point FM / AFM prediction (collinear signed moments in mu_B):
   spingnn-ase predict -s examples/structures/Fe-BCC-mp-13.vasp --magmoms "2.2,2.2"
   spingnn-ase predict -s examples/structures/Fe-BCC-mp-13.vasp --magmoms "2.2,-2.2"

2. Single-point noncollinear 3D vectors in mu_B (semicolon-separated or JSON):
   spingnn-ase predict -s examples/structures/Fe-BCC-mp-13.vasp --magmoms "0,0,2.2; 1.55,0,1.55"

3. Scan magnetic-moment magnitude M from 0.0 to 3.0 mu_B for FM and AFM orders:
   spingnn-ase scan -s examples/structures/Fe-BCC-mp-13.vasp --orders fm,afm --min 0.0 --max 3.0 --steps 16 --out-csv bcc_scan.csv

4. Deploy a raw `best_model.pth` + `config.yaml` into a TorchScript `.pth`:
   spingnn-ase deploy --checkpoint models/best_model.pth --config config.yaml -o Fe_spin_aware_deployed.pth

5. Smoke test immediately before downloading trained weights (`--demo`):
   spingnn-ase scan -s examples/structures/Fe-BCC-mp-13.vasp --demo --orders fm,afm --min 0.0 --max 3.0 --steps 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
import sys

import numpy as np
import pandas as pd

from .free_energy_decomposition import (
    decompose_phase_transition,
    plot_jung_single_phase_decomposition,
    plot_jung_thermodynamic_properties,
    plot_phase_transition_attribution,
)
from .predictor import (
    DEFAULT_CONFIG_PATH,
    SpinAwarePredictor,
    deploy_spin_aware_model,
)
from .spin_free_energy import (
    PhaseFreeEnergySurface,
    build_fe_8phase_specs,
    compute_phase_free_energy_surface,
)
from .spin_phonon import compute_spin_phonons


def parse_magmom_spec(text: str) -> Any:
    """Parse CLI magnetic-moment string into str preset, float, 1D list, or 2D list."""
    raw = text.strip()
    if not raw:
        raise ValueError("Empty magnetic-moment specification")
    if raw.lower() in ("fm", "up", "down", "dn", "afm", "nm", "nonmagnetic", "zero"):
        return raw.lower()
    if raw.startswith("["):
        return json.loads(raw)
    if ";" in raw:
        rows = [
            [float(tok.strip()) for tok in part.split(",") if tok.strip()]
            for part in raw.split(";")
            if part.strip()
        ]
        return rows
    parts = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if len(parts) == 1:
        return parts[0]
    return parts


def parse_axis(text: str) -> List[float]:
    vals = [float(tok.strip()) for tok in text.split(",") if tok.strip()]
    if len(vals) != 3:
        raise ValueError(f"--axis must have 3 comma-separated components (e.g. '0,0,1'), got {text!r}")
    return vals


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Path to deployed TorchScript .pth, training session directory, or raw best_model.pth",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"Optional config.yaml path (default fallback: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Allow running with untrained random weights from config.yaml for pipeline smoke testing",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device (default: auto -> cuda if available else cpu)",
    )


def _build_predictor(args: argparse.Namespace, reference_atoms=None) -> SpinAwarePredictor:
    device = None if args.device == "auto" else args.device
    cfg = args.config
    if args.model is None and cfg is None and args.demo:
        cfg = DEFAULT_CONFIG_PATH
    return SpinAwarePredictor(
        model_path=args.model,
        config_path=cfg,
        device=device,
        allow_untrained_config=bool(args.demo),
        reference_atoms=reference_atoms,
    )


def _cmd_predict(args: argparse.Namespace) -> int:
    atoms = SpinAwarePredictor.load_structure(args.structure)
    predictor = _build_predictor(args, reference_atoms=atoms)

    magmoms = parse_magmom_spec(args.magmoms) if args.magmoms is not None else None
    directions = parse_magmom_spec(args.directions) if args.directions is not None else None
    spin_lengths = parse_magmom_spec(args.spin_lengths) if args.spin_lengths is not None else None
    axis = parse_axis(args.axis)

    res = predictor.predict(
        atoms,
        magmoms=magmoms,
        directions=directions,
        spin_lengths=spin_lengths,
        axis=axis,
        mode=args.mode,
        compute_longitudinal_grad=bool(args.longitudinal_grad),
    )

    if res.is_untrained_demo:
        print("[WARNING] Running with UNTRAINED demo weights (--demo). Values are for pipeline verification only.")
    print(f"Model source      : {predictor.info['source_kind']} (device={predictor.device}, spin_length_as_node={res.spin_length_as_node})")
    print(f"Structure         : {Path(args.structure).name} ({res.n_atoms} atoms: {' '.join(res.symbols)})")
    print(f"Spin lengths (muB): {np.array2string(res.spin_lengths_muB, precision=4)}")
    print(f"Total M (muB)     : {np.array2string(res.total_magnetization_muB, precision=4)}  (|M|/atom = {res.net_moment_per_atom_muB:.4f} muB)")
    print(f"Total Energy      : {res.energy_eV:.8f} eV")
    print(f"Energy / atom     : {res.energy_per_atom_eV:.8f} eV/atom")
    if res.pressure_GPa is not None:
        print(f"Pressure          : {res.pressure_GPa:.4f} GPa  (-tr(sigma)/3, compression > 0)")
    if res.max_force_eV_A is not None:
        print(f"Max |Force|       : {res.max_force_eV_A:.6f} eV/A")
    if res.spin_forces_vert_eV is not None:
        max_torque = float(np.max(np.linalg.norm(res.spin_forces_vert_eV, axis=1)))
        print(f"Max |Spin Torque| : {max_torque:.6f} eV")
    if res.dE_dspin_length_eV_per_muB is not None:
        print(f"dE/dM (eV/muB)    : {np.array2string(res.dE_dspin_length_eV_per_muB, precision=6)}")
        print(f"-dE/dM (eV/muB)   : {np.array2string(res.longitudinal_field_eV_per_muB, precision=6)}")

    if args.out_json is not None:
        out_path = Path(args.out_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_info": predictor.info,
            "structure": str(Path(args.structure).resolve()),
            "prediction": res.to_jsonable(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON result : {out_path}")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    atoms = SpinAwarePredictor.load_structure(args.structure)
    predictor = _build_predictor(args, reference_atoms=atoms)
    axis = parse_axis(args.axis)

    if args.values is not None:
        grid = np.asarray([float(x.strip()) for x in args.values.split(",") if x.strip()], dtype=np.float64)
    else:
        if args.steps < 2:
            raise ValueError("--steps must be >= 2")
        grid = np.linspace(float(args.min), float(args.max), int(args.steps))

    orders = [o.strip() for o in args.orders.split(",") if o.strip()]
    frames: List[pd.DataFrame] = []
    for order in orders:
        dir_spec = parse_magmom_spec(order)
        df_order = predictor.scan_spin_lengths(
            atoms,
            grid,
            directions=dir_spec,
            axis=axis,
            compute_longitudinal_grad=bool(args.longitudinal_grad),
        )
        df_order.insert(0, "magnetic_order", order)
        frames.append(df_order)

    combined = pd.concat(frames, ignore_index=True)
    e_global_min = float(combined["energy_per_atom_eV"].min())
    combined["delta_E_global_meV_per_atom"] = (combined["energy_per_atom_eV"] - e_global_min) * 1000.0

    if predictor.info["is_untrained_demo"]:
        print("[WARNING] Running with UNTRAINED demo weights (--demo). Values are for pipeline verification only.")

    cols = [
        "magnetic_order",
        "input_spin_length_muB",
        "energy_eV",
        "energy_per_atom_eV",
        "delta_E_global_meV_per_atom",
        "pressure_GPa",
    ]
    if "mean_dE_dM_eV_per_muB" in combined.columns:
        cols.append("mean_dE_dM_eV_per_muB")
    print(combined[cols].to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    if args.out_csv is not None:
        csv_path = Path(args.out_csv).expanduser().resolve()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False)
        print(f"Saved CSV table   : {csv_path}")

    if args.out_plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_path = Path(args.out_plot).expanduser().resolve()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=160)
        for order, grp in combined.groupby("magnetic_order", sort=False):
            ax.plot(
                grp["input_spin_length_muB"],
                grp["delta_E_global_meV_per_atom"],
                marker="o",
                linewidth=1.8,
                markersize=4.5,
                label=str(order).upper(),
            )
        ax.set_xlabel(r"Spin length $M_i$ ($\mu_{\mathrm{B}}$)")
        ax.set_ylabel(r"$\Delta E$ (meV / atom)")
        title_tag = " [UNTRAINED DEMO]" if predictor.info["is_untrained_demo"] else ""
        ax.set_title(f"{Path(args.structure).name}: Energy vs. Spin Length{title_tag}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"Saved plot        : {plot_path}")
    return 0


def format_band_ticks(res) -> Tuple[List[float], List[str]]:
    ticks = [float(res.band_distances[0][0])]
    for d in res.band_distances:
        ticks.append(float(d[-1]))
    raw = list(res.band_labels)
    conns = list(res.band_path_connections)
    n_seg = len(res.band_distances)
    if not raw:
        return ticks, [str(i) for i in range(len(ticks))]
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
        else:
            labels.append("")
    return ticks, labels
def _cmd_deploy(args: argparse.Namespace) -> int:
    out_path = deploy_spin_aware_model(
        args.out_file,
        train_dir=args.train_dir,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        allow_untrained_config=bool(args.demo),
    )
    print(f"Deployed TorchScript model saved to: {out_path}")
    return 0


def _cmd_phonon(args: argparse.Namespace) -> int:
    atoms = SpinAwarePredictor.load_structure(args.structure)
    predictor = _build_predictor(args, reference_atoms=atoms)
    magmoms = parse_magmom_spec(args.magmoms) if args.magmoms is not None else None
    directions = parse_magmom_spec(args.directions) if args.directions is not None else None
    spin_lengths = parse_magmom_spec(args.spin_lengths) if args.spin_lengths is not None else None
    axis = parse_axis(args.axis)
    sc_dims = [int(x.strip()) for x in args.supercell.split(",") if x.strip()]
    if len(sc_dims) == 1:
        sc_dims = sc_dims * 3
    if len(sc_dims) != 3:
        raise ValueError("--supercell must be 'N' or 'Nx,Ny,Nz'")

    res = compute_spin_phonons(
        predictor,
        atoms,
        magmoms=magmoms,
        directions=directions,
        spin_lengths=spin_lengths,
        axis=axis,
        spin_mode=args.spin_mode,
        supercell_matrix=sc_dims,
        displacement=float(args.displacement),
        n_spin_samples=int(args.n_spin_samples),
        dlm_relax_m=bool(args.dlm_relax_m),
    )

    print(f"Spin-phonon mode  : {res.spin_mode} (NoSOC SSG collinear={res.collinear_nosoc_symmetry_used})")
    print(f"Supercell / Prim  : {sc_dims} ({res.n_supercell_atoms} atoms) / primitive={res.n_primitive_atoms} atoms ({res.n_displacements} disps)")
    print(f"Unitcell M (muB)  : {np.array2string(res.unitcell_spin_lengths_muB, precision=4)}")
    print(f"Freq range (THz)  : [{res.min_frequency_THz:.4f}, {res.max_frequency_THz:.4f}]  (dynamically_stable={not res.has_imaginary_modes})")
    print(f"Band path labels  : {' -> '.join(res.band_labels)}")
    print(f"Diagnostics       : {json.dumps(res.diagnostics)}")

    if args.out_plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_path = Path(args.out_plot).expanduser().resolve()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig, (ax_b, ax_d) = plt.subplots(
            1, 2, figsize=(8.6, 4.4), dpi=180, gridspec_kw={"width_ratios": [3.2, 1.2]}, sharey=True
        )
        tick_pos, tick_labels = format_band_ticks(res)
        for dist, freq in zip(res.band_distances, res.band_frequencies_THz):
            for b in range(freq.shape[1]):
                ax_b.plot(dist, freq[:, b], color="#1565c0", linewidth=1.6)
        for tp in tick_pos[1:-1]:
            ax_b.axvline(tp, color="#888888", linewidth=0.7, linestyle="--")
        ax_b.axhline(0.0, color="#d32f2f", linewidth=0.9, linestyle=":")
        ax_b.set_xticks(tick_pos)
        ax_b.set_xticklabels(tick_labels)
        ax_b.set_xlim(tick_pos[0], tick_pos[-1])
        ax_b.set_ylabel("Frequency (THz)")
        ax_b.set_title(f"{Path(args.structure).name} Phonons ({res.spin_mode})")
        ax_b.grid(True, alpha=0.25)

        ax_d.plot(res.dos_values, res.dos_frequencies_THz, color="#1565c0", linewidth=1.5)
        ax_d.fill_betweenx(res.dos_frequencies_THz, 0.0, res.dos_values, color="#1565c0", alpha=0.18)
        ax_d.axhline(0.0, color="#d32f2f", linewidth=0.9, linestyle=":")
        ax_d.set_xlabel("DOS")
        ax_d.set_title("Total DOS")
        ax_d.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"Saved phonon plot : {plot_path}")

    if args.out_json is not None:
        out_path = Path(args.out_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "spin_mode": res.spin_mode,
            "supercell": sc_dims,
            "n_supercell_atoms": res.n_supercell_atoms,
            "n_primitive_atoms": res.n_primitive_atoms,
            "unitcell_spin_lengths_muB": res.unitcell_spin_lengths_muB.tolist(),
            "min_frequency_THz": res.min_frequency_THz,
            "max_frequency_THz": res.max_frequency_THz,
            "has_imaginary_modes": res.has_imaginary_modes,
            "band_labels": res.band_labels,
            "diagnostics": res.diagnostics,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON summary: {out_path}")
    return 0


def _cmd_free_energy(args: argparse.Namespace) -> int:
    specs = build_fe_8phase_specs(fcc_afm_variant=args.fcc_afm_variant)
    if args.phase not in specs:
        raise ValueError(f"Unknown --phase {args.phase!r}. Available: {', '.join(specs.keys())}")
    spec = specs[args.phase]
    uc, _, _, _ = spec.build_unitcell_and_supercell(spec.volumes_A3_per_atom[0])
    predictor = _build_predictor(args, reference_atoms=uc)
    anchor_t = [float(x.strip()) for x in args.anchor_temps.split(",") if x.strip()]
    surf = compute_phase_free_energy_surface(
        predictor,
        spec,
        anchor_temperatures_K=anchor_t,
        n_cold_sscha_iter=int(args.cold_iters),
        n_warm_sscha_iter=int(args.warm_iters),
        n_sscha_pairs=int(args.sscha_pairs),
        n_upsample_pairs=int(args.upsample_pairs),
        progress_callback=lambda msg: print(msg, flush=True),
    )
    temps = np.asarray(surf.dense_temperatures_K)
    g_con = np.asarray(surf.G_constrained_upsampled_eV_atom)
    v_eq = np.asarray(surf.V_eq_constrained_A3_atom)
    m_eq = np.asarray(surf.M_eq_constrained_muB)
    print(f"\n=== {surf.phase_name} Anharmonic Spin-Lattice Free Energy Summary (P = 0) ===")
    for tk in (100.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0):
        print(
            f"  T = {tk:6.1f} K | G = {float(np.interp(tk, temps, g_con)):.5f} eV/at | "
            f"V_eq = {float(np.interp(tk, temps, v_eq)):.3f} A^3/at | "
            f"M* = {float(np.interp(tk, temps, m_eq)):.3f} mu_B"
        )
    if args.out_json is not None:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(surf.to_jsonable(), indent=2), encoding="utf-8")
        print(f"Saved free-energy surface JSON: {out_p}")
    return 0


def _cmd_decompose(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")

    ckpt_dir = Path(args.checkpoint_dir).expanduser().resolve()
    fa = ckpt_dir / f"{args.phase_a}.json"
    fb = ckpt_dir / f"{args.phase_b}.json"
    if not fa.is_file():
        raise FileNotFoundError(f"Checkpoint for --phase-a not found: {fa}")
    if not fb.is_file():
        raise FileNotFoundError(f"Checkpoint for --phase-b not found: {fb}")

    surf_a = PhaseFreeEnergySurface.load_json(fa)
    surf_b = PhaseFreeEnergySurface.load_json(fb)
    tr = decompose_phase_transition(
        surf_a,
        surf_b,
        include_ordered_magnon=not bool(args.no_ordered_magnon),
        fallback_eval_temperature_K=float(args.eval_temp),
    )
    print(tr.summary_cn)
    print(json.dumps(tr.at_eval_meV_atom, indent=2))
    print("Thermal driver shares (%):", json.dumps(tr.thermal_driver_shares_pct, indent=2))

    if args.out_plot is not None:
        plot_phase_transition_attribution(tr, out_path=args.out_plot, close_fig=True)
        print(f"Saved transition attribution plot: {Path(args.out_plot).resolve()}")
    if args.out_single_plot is not None:
        plot_jung_single_phase_decomposition(surf_a, out_path=args.out_single_plot, close_fig=True)
        print(f"Saved single-phase Jung decomposition plot: {Path(args.out_single_plot).resolve()}")
    if args.out_thermo_plot is not None:
        plot_jung_thermodynamic_properties(surf_a, out_path=args.out_thermo_plot, close_fig=True)
        print(f"Saved thermodynamic properties plot: {Path(args.out_thermo_plot).resolve()}")
    if args.out_json is not None:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(tr.to_summary_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved decomposition JSON: {out_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predict_spin_ase.py",
        description="V1-SpinAware ASE toolkit: input arbitrary magnetic moments and predict energy/forces/stress.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- predict ---
    p_pred = sub.add_parser("predict", help="Single-point calculation with custom magnetic moments")
    p_pred.add_argument("-s", "--structure", type=Path, required=True, help="Structure file (POSCAR/.vasp/.cif/.extxyz)")
    _add_common_model_args(p_pred)
    p_pred.add_argument(
        "--magmoms",
        type=str,
        default=None,
        help="Magnetic moments in mu_B: scalar '2.2', collinear '2.2,-2.2', 3D '0,0,2.2; 0,0,-2.2', JSON, or 'nm'",
    )
    p_pred.add_argument(
        "--directions",
        type=str,
        default=None,
        help="Decoupled spin directions: 'fm', 'afm', 'down', 'nm', or vectors (use with --spin-lengths)",
    )
    p_pred.add_argument(
        "--spin-lengths",
        type=str,
        default=None,
        help="Decoupled non-negative spin magnitudes in mu_B: scalar '2.2' or per-atom '2.2,1.8'",
    )
    p_pred.add_argument("--axis", type=str, default="0,0,1", help="Collinear quantization axis (default: 0,0,1)")
    p_pred.add_argument(
        "--mode",
        choices=("auto", "vector", "collinear"),
        default="auto",
        help="Disambiguate 1D length-3 inputs on 3-atom structures",
    )
    p_pred.add_argument(
        "--longitudinal-grad",
        action="store_true",
        help="Also compute dE/dM_i and longitudinal effective field -dE/dM_i (eV/mu_B)",
    )
    p_pred.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path")
    p_pred.set_defaults(func=_cmd_predict)

    # --- scan ---
    p_scan = sub.add_parser("scan", help="Scan spin_length (mu_B) on a fixed structure across magnetic orders")
    p_scan.add_argument("-s", "--structure", type=Path, required=True, help="Structure file (POSCAR/.vasp/.cif/.extxyz)")
    _add_common_model_args(p_scan)
    p_scan.add_argument(
        "--orders",
        type=str,
        default="fm",
        help="Comma-separated magnetic orders to scan, e.g. 'fm' or 'fm,afm' (default: fm)",
    )
    p_scan.add_argument("--min", type=float, default=0.0, help="Minimum spin_length in mu_B (default: 0.0)")
    p_scan.add_argument("--max", type=float, default=3.0, help="Maximum spin_length in mu_B (default: 3.0)")
    p_scan.add_argument("--steps", type=int, default=16, help="Number of grid points (default: 16)")
    p_scan.add_argument("--values", type=str, default=None, help="Explicit comma-separated spin_length list in mu_B")
    p_scan.add_argument("--axis", type=str, default="0,0,1", help="Collinear quantization axis (default: 0,0,1)")
    p_scan.add_argument("--longitudinal-grad", action="store_true", help="Compute mean dE/dM at each grid point")
    p_scan.add_argument("--out-csv", type=Path, default=None, help="Optional CSV path for scan results")
    p_scan.add_argument("--out-plot", type=Path, default=None, help="Optional PNG path for E(M) curve plot")
    p_scan.set_defaults(func=_cmd_scan)

    # --- deploy ---
    p_dep = sub.add_parser("deploy", help="Compile training session or best_model.pth into a TorchScript .pth")
    p_dep.add_argument("-o", "--out-file", type=Path, required=True, help="Output deployed TorchScript .pth path")
    p_dep.add_argument("--train-dir", type=Path, default=None, help="Training session directory containing config.yaml and best_model.pth")
    p_dep.add_argument("--checkpoint", type=Path, default=None, help="Raw state_dict checkpoint file (e.g. best_model.pth)")
    p_dep.add_argument("--config", type=Path, default=None, help="config.yaml path (used with --checkpoint or --demo)")
    p_dep.add_argument("--demo", action="store_true", help="Deploy an untrained model from config.yaml for testing")
    p_dep.set_defaults(func=_cmd_deploy)

    # --- phonon ---
    p_ph = sub.add_parser("phonon", help="Compute spin-coupled phonon dispersion and DOS")
    p_ph.add_argument("-s", "--structure", type=Path, required=True, help="Unit-cell structure file")
    _add_common_model_args(p_ph)
    p_ph.add_argument(
        "--spin-mode",
        choices=("clamped", "adiabatic_m", "schur_m", "paramagnetic_dlm"),
        default="adiabatic_m",
        help="Spin-lattice coupling mode (default: adiabatic_m)",
    )
    p_ph.add_argument("--magmoms", type=str, default=None, help="Magnetic moments in mu_B (e.g. '2.235,2.235', '2.2,-2.2', 'nm')")
    p_ph.add_argument("--directions", type=str, default=None, help="Spin directions ('fm', 'afm', 'nm', or vectors)")
    p_ph.add_argument("--spin-lengths", type=str, default=None, help="Spin lengths in mu_B (e.g. '2.235')")
    p_ph.add_argument("--axis", type=str, default="0,0,1", help="Collinear quantization axis (default: 0,0,1)")
    p_ph.add_argument("--supercell", type=str, default="3,3,3", help="Supercell dimensions 'N' or 'Nx,Ny,Nz' (default: 3,3,3)")
    p_ph.add_argument("--displacement", type=float, default=0.01, help="Atomic displacement in A (default: 0.01)")
    p_ph.add_argument("--n-spin-samples", type=int, default=16, help="Number of random spin snapshots for paramagnetic_dlm")
    p_ph.add_argument("--dlm-relax-m", action="store_true", help="Adiabatically relax local spin lengths per DLM snapshot")
    p_ph.add_argument("--out-plot", type=Path, default=None, help="Optional PNG path for phonon dispersion + DOS plot")
    p_ph.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    p_ph.set_defaults(func=_cmd_phonon)

    # --- free-energy ---
    p_fe = sub.add_parser(
        "free-energy",
        help="Compute Spin-Lattice SSCHA/TDEP + Direct Upsampling anharmonic free energy vs T",
    )
    _add_common_model_args(p_fe)
    p_fe.add_argument(
        "--phase",
        type=str,
        required=True,
        help="Phase name: BCC-FM, BCC-AFM, BCC-NM, BCC-PM, FCC-FM, FCC-AFM, FCC-NM, or FCC-PM",
    )
    p_fe.add_argument("--fcc-afm-variant", choices=("afmd", "afm1"), default="afmd")
    p_fe.add_argument("--anchor-temps", type=str, default="150,450,750,1050,1350,1650,1850")
    p_fe.add_argument("--cold-iters", type=int, default=5)
    p_fe.add_argument("--warm-iters", type=int, default=3)
    p_fe.add_argument("--sscha-pairs", type=int, default=8)
    p_fe.add_argument("--upsample-pairs", type=int, default=12)
    p_fe.add_argument("--out-json", type=Path, default=None, help="Optional JSON path for full (T, V) surface")
    p_fe.set_defaults(func=_cmd_free_energy)

    # --- decompose ---
    p_dec = sub.add_parser(
        "decompose",
        help="Decompose free energy into structural, quasiharmonic, anharmonic, and magnetic contributions",
    )
    p_dec.add_argument("--phase-a", type=str, default="BCC-FM", help="Low-temperature / reference phase name")
    p_dec.add_argument("--phase-b", type=str, default="FCC-PM", help="High-temperature / competing phase name")
    p_dec.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results_8phase_free_energy/checkpoints"),
        help="Directory containing saved <PHASE>.json surfaces",
    )
    p_dec.add_argument("--eval-temp", type=float, default=1000.0, help="Fallback evaluation T (K) when no crossing exists")
    p_dec.add_argument("--no-ordered-magnon", action="store_true", help="Exclude ordered QMF transverse magnon term")
    p_dec.add_argument("--out-plot", type=Path, default=None, help="Optional PNG path for transition attribution figure")
    p_dec.add_argument("--out-single-plot", type=Path, default=None, help="Optional PNG path for phase-a Jung Fig. 5 plot")
    p_dec.add_argument("--out-thermo-plot", type=Path, default=None, help="Optional PNG path for phase-a Jung Fig. 6 plot")
    p_dec.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    p_dec.set_defaults(func=_cmd_decompose)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
