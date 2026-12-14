"""Core ASE calculator wrapper and magnetic-moment utilities for V1-SpinAware.

In V1-SpinAware (`spin_length_as_node: true`), each atom's magnetic state is
represented by two decoupled ASE fields:
  1. `atoms.get_initial_magnetic_moments()` -> shape (N, 3) spin direction vectors
     (normalized internally to unit vectors `s_hat_i`; `[0, 0, 0]` for zero moment).
  2. `atoms.arrays["spin_length"]` -> shape (N,) non-negative magnetic moment
     magnitudes `M_i = ||M_i||` in Bohr magnetons (mu_B), fed directly as a `0e`
     node scalar feature into the NoSOC energy branch.

This module lets callers supply magnetic moments in any convenient physical form:
  - 3D Cartesian vectors `(N, 3)` or uniform `(3,)` in mu_B
  - Collinear signed scalars `(N,)` or uniform scalar `m` (e.g. `[+2.2, -2.2]`)
    along an arbitrary quantization axis (default `+z`)
  - Explicitly decoupled `(directions, spin_lengths)` for continuous amplitude scans
and works seamlessly with both standard ASE (`atoms.get_potential_energy()`,
`atoms.get_forces()`, `atoms.get_stress()`) and batch evaluation helpers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import runpy
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import ase
from ase import Atoms
from ase.io import read as ase_read
from ase.stress import voigt_6_to_full_3x3_stress
from ase.units import GPa
import numpy as np
import pandas as pd
import torch
import yaml


V1_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = V1_ROOT / "source"
DEFAULT_CONFIG_PATH = V1_ROOT / "config.yaml"
DEFAULT_DEPLOYED_MODEL_PATH = V1_ROOT / "models" / "Fe_8892_spin_length_node_deployed.pth"
DEFAULT_CHECKPOINT_PATH = V1_ROOT / "models" / "best_model.pth"

MagmomMode = Literal["auto", "vector", "collinear"]


def ensure_spin_aware_source(source_root: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Ensure `nequip`, `allegro`, and `spingnn2` resolve to V1-SpinAware/source."""
    repo = Path(source_root or SOURCE_ROOT).resolve()
    guard = repo / "_spingnn_source.py"
    if not guard.is_file():
        raise FileNotFoundError(f"Cannot locate _spingnn_source.py under {repo}")
    activator = runpy.run_path(str(guard))["activate_source_tree"]
    return activator(repo_root=repo, include_spingnn2=(repo / "src" / "spingnn2").is_dir())


def _unit_axis(axis: Sequence[float]) -> np.ndarray:
    vec = np.asarray(axis, dtype=np.float64).reshape(-1)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"`axis` must be a finite 3-vector, got {axis!r}")
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("`axis` must be non-zero")
    return vec / norm


def _resolve_direction_preset(
    preset: str,
    n_atoms: int,
    axis_unit: np.ndarray,
) -> np.ndarray:
    key = preset.strip().lower()
    if key in ("fm", "up", "+z", "ferro", "ferromagnetic"):
        return np.tile(axis_unit, (n_atoms, 1))
    if key in ("down", "dn", "-z"):
        return np.tile(-axis_unit, (n_atoms, 1))
    if key in ("afm", "antiferro", "antiferromagnetic", "checkerboard"):
        if n_atoms < 2:
            raise ValueError(
                f"Preset {preset!r} requires at least 2 atoms in the cell (got {n_atoms}); "
                "build a supercell first for AFM ordering."
            )
        signs = np.where(np.arange(n_atoms) % 2 == 0, 1.0, -1.0)[:, None]
        return signs * axis_unit[None, :]
    if key in ("nm", "nonmagnetic", "zero"):
        return np.zeros((n_atoms, 3), dtype=np.float64)
    raise ValueError(
        f"Unknown direction preset {preset!r}. Supported presets: "
        "'fm' ('up'), 'down', 'afm', 'nm'."
    )


def prepare_magmoms(
    n_atoms: int,
    magmoms: Optional[Any] = None,
    *,
    directions: Optional[Any] = None,
    spin_lengths: Optional[Any] = None,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    mode: MagmomMode = "auto",
    zero_tol: float = 1e-12,
    zero_dir_when_zero_length: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize arbitrary magnetic-moment inputs into `(unit_directions, spin_lengths)`.

    Parameters
    ----------
    n_atoms:
        Number of atoms `N` in the structure.
    magmoms:
        Combined magnetic moment specification in mu_B. May be:
          - scalar float `m` (collinear FM along `axis`, e.g. `2.2` or `-2.2`)
          - 1D collinear array `(N,)` of signed moments (e.g. `[2.2, -2.2]`)
          - 1D vector `(3,)` broadcast to all atoms (when `N != 3` or `mode='vector'`)
          - 2D Cartesian vector array `(N, 3)` or `(1, 3)` in mu_B
          - 2D collinear column `(N, 1)` in mu_B
        Cannot be combined with `directions` or `spin_lengths`.
    directions:
        Decoupled spin directions: preset name (`'fm'`, `'afm'`, `'down'`, `'nm'`),
        3D vector `(3,)` / `(N, 3)`, or collinear signs `(N,)`.
    spin_lengths:
        Decoupled non-negative per-atom moment magnitudes in mu_B: scalar float
        or `(N,)` array. Required when `directions` is used (unless preset `'nm'`).
    axis:
        Quantization axis used for collinear scalar moments / presets (default `(0, 0, 1)`).
    mode:
        `'auto'`, `'vector'`, or `'collinear'`. Disambiguates 1D length-3 arrays
        when `n_atoms == 3`.
    zero_tol:
        Moments with magnitude `<= zero_tol` are treated as strictly zero (`0.0`).
    zero_dir_when_zero_length:
        If `True` (default, matching V1-SpinAware training data), atoms with
        `spin_length == 0` receive `direction = [0, 0, 0]`.

    Returns
    -------
    unit_directions : np.ndarray, shape (N, 3), float64
        Unit vectors `s_hat_i` (or `[0, 0, 0]` where `spin_length == 0`).
    lengths : np.ndarray, shape (N,), float64
        Non-negative magnetic moment magnitudes `M_i` in mu_B.
    """
    if n_atoms <= 0:
        raise ValueError(f"n_atoms must be positive, got {n_atoms}")
    if mode not in ("auto", "vector", "collinear"):
        raise ValueError(f"mode must be 'auto', 'vector', or 'collinear', got {mode!r}")
    if zero_tol < 0 or not np.isfinite(zero_tol):
        raise ValueError(f"zero_tol must be a non-negative finite number, got {zero_tol}")

    axis_unit = _unit_axis(axis)

    if magmoms is not None and (directions is not None or spin_lengths is not None):
        raise ValueError(
            "Pass either `magmoms` OR `(directions, spin_lengths)`, not both."
        )

    # --- Path A: Decoupled (directions, spin_lengths) ---
    if directions is not None or spin_lengths is not None:
        if isinstance(directions, str) and directions.strip().lower() in ("nm", "nonmagnetic", "zero"):
            raw_dirs = np.zeros((n_atoms, 3), dtype=np.float64)
            if spin_lengths is None:
                spin_lengths = 0.0
        elif directions is None:
            raw_dirs = np.tile(axis_unit, (n_atoms, 3)[:1] + (1,))
        elif isinstance(directions, str):
            raw_dirs = _resolve_direction_preset(directions, n_atoms, axis_unit)
        else:
            raw_dirs, _ = prepare_magmoms(
                n_atoms,
                directions,
                axis=axis_unit,
                mode=mode,
                zero_tol=zero_tol,
                zero_dir_when_zero_length=True,
            )

        if spin_lengths is None:
            raise ValueError(
                "`spin_lengths` (in mu_B) must be provided when `directions` is specified."
            )
        len_arr = np.asarray(spin_lengths, dtype=np.float64)
        if not np.all(np.isfinite(len_arr)):
            raise ValueError("`spin_lengths` must contain finite numbers")
        if len_arr.ndim == 0:
            lengths = np.full(n_atoms, float(len_arr), dtype=np.float64)
        elif len_arr.shape in ((n_atoms,), (n_atoms, 1)):
            lengths = len_arr.reshape(n_atoms).astype(np.float64, copy=True)
        elif len_arr.shape == (1,):
            lengths = np.full(n_atoms, float(len_arr.item()), dtype=np.float64)
        else:
            raise ValueError(
                f"`spin_lengths` must be a scalar or have shape ({n_atoms},), got {len_arr.shape}"
            )
        if np.any(lengths < -zero_tol):
            raise ValueError(
                "`spin_lengths` must be non-negative magnitudes in mu_B. "
                "For antiparallel moments, pass signed `magmoms=[+2.2, -2.2]` "
                "or specify `directions='afm'` with positive `spin_lengths`."
            )
        lengths = np.where(lengths <= zero_tol, 0.0, lengths)

        dir_norms = np.linalg.norm(raw_dirs, axis=1, keepdims=True)
        unit_dirs = np.divide(
            raw_dirs,
            dir_norms,
            out=np.zeros_like(raw_dirs),
            where=dir_norms > zero_tol,
        )
        # If direction is zero anywhere while requested length > 0, that's contradictory
        bad_zero_dir = (lengths > zero_tol) & (dir_norms.reshape(-1) <= zero_tol)
        if np.any(bad_zero_dir):
            raise ValueError(
                "Atoms with positive `spin_lengths` cannot have zero `directions` vector."
            )
        if zero_dir_when_zero_length:
            unit_dirs = np.where((lengths > zero_tol)[:, None], unit_dirs, 0.0)
        return unit_dirs, lengths

    # --- Path B: Combined `magmoms` ---
    if magmoms is None:
        raise ValueError("Provide `magmoms` or `(directions, spin_lengths)`.")

    if isinstance(magmoms, str):
        if magmoms.strip().lower() in ("nm", "nonmagnetic", "zero"):
            return np.zeros((n_atoms, 3), dtype=np.float64), np.zeros(n_atoms, dtype=np.float64)
        raise ValueError(
            f"Preset {magmoms!r} specifies only directions; also pass `spin_lengths=<muB>` "
            "via `directions=..., spin_lengths=...`."
        )

    arr = np.asarray(magmoms, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("`magmoms` must contain only finite numbers")

    vectors: Optional[np.ndarray] = None
    scalars: Optional[np.ndarray] = None

    if arr.ndim == 0:
        if mode == "vector":
            raise ValueError("Scalar `magmoms` is incompatible with mode='vector'")
        scalars = np.full(n_atoms, float(arr), dtype=np.float64)
    elif arr.ndim == 1:
        if mode == "vector":
            if arr.shape != (3,):
                raise ValueError(f"mode='vector' expects 1D shape (3,), got {arr.shape}")
            vectors = np.tile(arr.reshape(1, 3), (n_atoms, 1))
        elif mode == "collinear":
            if arr.shape == (1,):
                scalars = np.full(n_atoms, float(arr[0]), dtype=np.float64)
            elif arr.shape == (n_atoms,):
                scalars = arr.copy()
            else:
                raise ValueError(
                    f"mode='collinear' expects 1D shape ({n_atoms},) or (1,), got {arr.shape}"
                )
        else:  # mode == "auto"
            if n_atoms == 3 and arr.shape == (3,):
                raise ValueError(
                    "Ambiguous 1D array of length 3 for a 3-atom structure: "
                    "pass `mode='collinear'` for per-atom moments [m1, m2, m3], "
                    "or `mode='vector'` / shape (1, 3) for a uniform 3D vector [mx, my, mz]."
                )
            if arr.shape == (n_atoms,):
                scalars = arr.copy()
            elif arr.shape == (3,):
                vectors = np.tile(arr.reshape(1, 3), (n_atoms, 1))
            elif arr.shape == (1,):
                scalars = np.full(n_atoms, float(arr[0]), dtype=np.float64)
            else:
                raise ValueError(
                    f"1D `magmoms` must have length {n_atoms} (per-atom collinear) "
                    f"or 3 (uniform 3D vector), got shape {arr.shape}"
                )
    elif arr.ndim == 2:
        if arr.shape == (n_atoms, 3) and mode != "collinear":
            vectors = arr.copy()
        elif arr.shape == (1, 3) and mode != "collinear":
            vectors = np.tile(arr, (n_atoms, 1))
        elif arr.shape == (n_atoms, 1) and mode != "vector":
            scalars = arr.reshape(n_atoms).copy()
        else:
            raise ValueError(
                f"2D `magmoms` must have shape ({n_atoms}, 3), (1, 3), or ({n_atoms}, 1) "
                f"compatible with mode={mode!r}; got {arr.shape}"
            )
    else:
        raise ValueError(f"`magmoms` must be 0D, 1D, or 2D, got shape {arr.shape}")

    if scalars is not None:
        lengths = np.abs(scalars)
        active = lengths > zero_tol
        lengths = np.where(active, lengths, 0.0)
        signs = np.where(scalars >= 0.0, 1.0, -1.0)[:, None]
        unit_dirs = np.where(active[:, None], signs * axis_unit[None, :], 0.0)
        return unit_dirs, lengths

    assert vectors is not None
    norms = np.linalg.norm(vectors, axis=1)
    active = norms > zero_tol
    lengths = np.where(active, norms, 0.0)
    unit_dirs = np.divide(
        vectors,
        norms[:, None],
        out=np.zeros_like(vectors),
        where=active[:, None],
    )
    return unit_dirs, lengths


def set_atoms_magmoms(
    atoms: Atoms,
    magmoms: Optional[Any] = None,
    *,
    directions: Optional[Any] = None,
    spin_lengths: Optional[Any] = None,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    mode: MagmomMode = "auto",
    zero_tol: float = 1e-12,
    zero_dir_when_zero_length: bool = True,
    copy: bool = False,
) -> Atoms:
    """Populate `initial_magmoms` (unit directions) and `arrays['spin_length']` (mu_B) on ASE `Atoms`."""
    target = atoms.copy() if copy else atoms
    unit_dirs, lengths = prepare_magmoms(
        len(target),
        magmoms,
        directions=directions,
        spin_lengths=spin_lengths,
        axis=axis,
        mode=mode,
        zero_tol=zero_tol,
        zero_dir_when_zero_length=zero_dir_when_zero_length,
    )
    target.arrays.pop("initial_magmoms", None)
    target.arrays.pop("spin_length", None)
    target.set_initial_magnetic_moments(unit_dirs)
    target.set_array("spin_length", lengths)
    return target


def _infer_avg_num_neighbors_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> Optional[float]:
    for key, tensor in state_dict.items():
        if key.endswith("env_sum_normalizations") and tensor.numel() > 0:
            inv_sqrt = float(tensor.detach().cpu().reshape(-1)[0].double().item())
            if inv_sqrt > 0.0 and np.isfinite(inv_sqrt):
                return float(1.0 / (inv_sqrt * inv_sqrt))
    return None


def _estimate_avg_num_neighbors_from_atoms(atoms: Atoms, r_max: float) -> float:
    ensure_spin_aware_source()
    from nequip.data import AtomicData

    graph = AtomicData.from_ase(atoms=atoms, r_max=float(r_max))
    n_atoms = max(1, int(graph.num_nodes))
    n_edges = int(graph.edge_index.shape[1])
    return max(1.0, float(n_edges) / float(n_atoms))


def _normalize_config_for_build(
    config_dict: Dict[str, Any],
    *,
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    reference_atoms: Optional[Atoms] = None,
    fallback_avg_num_neighbors: float = 60.0,
) -> Tuple[Any, Any]:
    """Ensure `type_names`, `num_types`, and `avg_num_neighbors` are concrete for `model_from_config`."""
    ensure_spin_aware_source()
    from nequip.data.transforms import TypeMapper
    from nequip.scripts.train import default_config
    from nequip.utils import Config
    from nequip.utils._global_options import _set_global_options

    cfg_dict = dict(config_dict)
    if "type_names" not in cfg_dict or "num_types" not in cfg_dict:
        if "chemical_symbol_to_type" in cfg_dict:
            sym_map = cfg_dict["chemical_symbol_to_type"]
            ordered = [sym for sym, _ in sorted(sym_map.items(), key=lambda kv: kv[1])]
            cfg_dict.setdefault("type_names", ordered)
            cfg_dict.setdefault("num_types", len(ordered))
        elif "type_names" in cfg_dict:
            cfg_dict["num_types"] = len(cfg_dict["type_names"])

    if cfg_dict.get("avg_num_neighbors", "auto") == "auto":
        inferred = (
            _infer_avg_num_neighbors_from_state_dict(state_dict)
            if state_dict is not None
            else None
        )
        if inferred is not None:
            cfg_dict["avg_num_neighbors"] = inferred
        elif reference_atoms is not None:
            cfg_dict["avg_num_neighbors"] = _estimate_avg_num_neighbors_from_atoms(
                reference_atoms, float(cfg_dict["r_max"])
            )
        else:
            cfg_dict["avg_num_neighbors"] = float(fallback_avg_num_neighbors)

    config = Config.from_dict(cfg_dict, defaults=default_config)
    _set_global_options(config, warn_on_override=False)

    if "chemical_symbol_to_type" in cfg_dict:
        type_mapper = TypeMapper(chemical_symbol_to_type=cfg_dict["chemical_symbol_to_type"])
    else:
        type_names = list(cfg_dict["type_names"])
        chem_map = {
            sym: idx
            for idx, sym in enumerate(type_names)
            if sym in ase.data.chemical_symbols
        }
        if len(chem_map) != len(type_names):
            raise ValueError(
                f"Cannot auto-map type_names={type_names!r} to chemical symbols; "
                "provide `chemical_symbol_to_type` in config."
            )
        type_mapper = TypeMapper(chemical_symbol_to_type=chem_map)

    return config, type_mapper


def _is_torchscript_archive(path: Path) -> bool:
    ensure_spin_aware_source()
    import nequip.scripts.deploy as deploy_mod

    try:
        with path.open("rb") as fh:
            deploy_mod.load_deployed_model(
                fh, device="cpu", freeze=False, set_global_options=False
            )
        return True
    except Exception:
        return False


def load_spin_aware_calculator(
    model_path: Optional[Union[str, Path]] = None,
    *,
    config_path: Optional[Union[str, Path]] = None,
    model_name: str = "best_model.pth",
    device: Optional[Union[str, torch.device]] = None,
    species_to_type_name: Optional[Dict[str, str]] = None,
    allow_untrained_config: bool = False,
    reference_atoms: Optional[Atoms] = None,
    freeze_deployed: bool = False,
    source_root: Optional[Union[str, Path]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a V1-SpinAware ASE `NequIPCalculator` from any supported artifact.

    Supported inputs
    ----------------
    1. Deployed TorchScript `.pth` file (`spingnn-deploy build ...`)
    2. Training session directory containing `config.yaml` and `best_model.pth`
    3. Raw `state_dict` `.pth` file paired with `config_path=".../config.yaml"`
    4. Config YAML alone when `allow_untrained_config=True` (for smoke/demo tests)

    Returns
    -------
    calculator : nequip.ase.NequIPCalculator
    info : dict
        Metadata describing `source_kind`, `device`, `r_max`, `type_names`,
        `spin_length_as_node`, `is_untrained_demo`, and `model_path`.
    """
    ensure_spin_aware_source(source_root)
    import allegro  # noqa: F401 - registers allegro builders
    from nequip.ase import NequIPCalculator
    from nequip.model import model_from_config
    import nequip.scripts.deploy as deploy_mod
    from nequip.utils._global_options import cast_model_dtype, model_dtype_from_config

    resolved_device = (
        str(device)
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if model_path is None and config_path is None:
        if allow_untrained_config and DEFAULT_CONFIG_PATH.is_file():
            config_path = DEFAULT_CONFIG_PATH
        elif DEFAULT_CHECKPOINT_PATH.is_file() and DEFAULT_CONFIG_PATH.is_file():
            # Eager state_dict model is ~19x faster than legacy TorchScript JIT on PyTorch 2.11 + Blackwell GPU
            model_path = DEFAULT_CHECKPOINT_PATH
            config_path = DEFAULT_CONFIG_PATH
        elif DEFAULT_DEPLOYED_MODEL_PATH.is_file():
            model_path = DEFAULT_DEPLOYED_MODEL_PATH
        else:
            raise ValueError(
                "Provide `model_path` (deployed .pth, training session directory, "
                "or best_model.pth) or set `config_path` with `allow_untrained_config=True`."
            )

    p = Path(model_path).expanduser().resolve() if model_path is not None else None

    # Case 1: Training session directory
    if p is not None and p.is_dir():
        cfg_file = Path(config_path).resolve() if config_path is not None else (p / "config.yaml")
        ckpt_file = p / model_name
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Training directory missing config.yaml: {cfg_file}")
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Training directory missing {model_name}: {ckpt_file}")
        p = ckpt_file
        config_path = cfg_file

    # Case 2: Deployed TorchScript `.pth` (use Python binary stream so Windows non-ASCII paths work)
    if p is not None and p.is_file() and p.suffix in (".pth", ".pt", ".jit") and _is_torchscript_archive(p):
        with p.open("rb") as fh:
            model, metadata = deploy_mod.load_deployed_model(
                model_path=fh,
                device=resolved_device,
                freeze=freeze_deployed,
                set_global_options="warn",
            )
        r_max = float(metadata[deploy_mod.R_MAX_KEY])
        type_names = metadata[deploy_mod.TYPE_NAMES_KEY].split(" ")
        req_inputs = metadata.get(deploy_mod.REQUIRED_INPUTS_KEY, "").split()
        spin_len_node = "spin_length" in req_inputs

        if species_to_type_name is None:
            species_to_type_name = {s: s for s in ase.data.chemical_symbols}
        type_name_to_index = {n: i for i, n in enumerate(type_names)}
        chem_map = {
            sym: type_name_to_index[species_to_type_name[sym]]
            for sym in ase.data.chemical_symbols
            if sym in species_to_type_name and species_to_type_name[sym] in type_name_to_index
        }
        from nequip.data.transforms import TypeMapper

        calc = NequIPCalculator(
            model=model,
            r_max=r_max,
            device=resolved_device,
            transform=TypeMapper(chemical_symbol_to_type=chem_map),
            spin_length_as_node=spin_len_node,
        )
        if not spin_len_node:
            warnings.warn(
                f"Deployed model {p.name!r} has spin_length_as_node=False "
                "(legacy SpinGNN model): energy depends only on spin directions, "
                "NOT on spin_length magnitudes.",
                UserWarning,
                stacklevel=2,
            )
        info = {
            "source_kind": "deployed_torchscript",
            "model_path": str(p),
            "config_path": None,
            "device": resolved_device,
            "r_max": r_max,
            "type_names": type_names,
            "spin_length_as_node": spin_len_node,
            "is_untrained_demo": False,
        }
        return calc, info

    # Case 3: YAML file passed directly as `model_path`
    if p is not None and p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        config_path = p
        p = None

    # Case 4: Raw `state_dict` checkpoint (`best_model.pth`) + `config.yaml`
    if p is not None and p.is_file():
        if config_path is None:
            sibling_cfg = p.parent / "config.yaml"
            if sibling_cfg.is_file():
                config_path = sibling_cfg
            elif DEFAULT_CONFIG_PATH.is_file():
                config_path = DEFAULT_CONFIG_PATH
            else:
                raise ValueError(
                    f"{p} is a raw state_dict checkpoint, not a deployed TorchScript model. "
                    "Please also pass `config_path='.../config.yaml'`."
                )
        cfg_file = Path(config_path).expanduser().resolve()
        raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        with p.open("rb") as fh:
            state_dict = torch.load(fh, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"Expected a state_dict mapping in {p}, got {type(state_dict)}")

        config, type_mapper = _normalize_config_for_build(
            raw_cfg, state_dict=state_dict, reference_atoms=reference_atoms
        )
        model = model_from_config(config=config, initialize=False)
        cast_model_dtype(
            model,
            model_dtype_from_config(config),
            device=torch.device(resolved_device),
        )
        model.load_state_dict(state_dict)
        model.eval()

        spin_len_node = bool(config.get("spin_length_as_node", False))
        calc = NequIPCalculator(
            model=model,
            r_max=float(config["r_max"]),
            device=resolved_device,
            transform=type_mapper,
            spin_length_as_node=spin_len_node,
        )
        info = {
            "source_kind": "checkpoint_state_dict",
            "model_path": str(p),
            "config_path": str(cfg_file),
            "device": resolved_device,
            "r_max": float(config["r_max"]),
            "type_names": list(config["type_names"]),
            "spin_length_as_node": spin_len_node,
            "is_untrained_demo": False,
        }
        return calc, info

    # Case 5: Untrained config demo mode
    if config_path is not None:
        if not allow_untrained_config:
            raise ValueError(
                f"Only a config file ({config_path}) was provided without model weights. "
                "Pass `model_path` to load trained weights, or set `allow_untrained_config=True` "
                "for an untrained smoke-test model."
            )
        cfg_file = Path(config_path).expanduser().resolve()
        raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        config, type_mapper = _normalize_config_for_build(
            raw_cfg, reference_atoms=reference_atoms
        )
        torch.manual_seed(int(config.get("seed", 20261104)))
        # initialize=False skips dataset-dependent PerSpeciesRescale/RescaleEnergyEtc
        # statistics (leaving scale=1, shift=0) while randomly initializing NN weights.
        model = model_from_config(config=config, initialize=False)
        cast_model_dtype(
            model,
            model_dtype_from_config(config),
            device=torch.device(resolved_device),
        )
        model.eval()

        spin_len_node = bool(config.get("spin_length_as_node", False))
        calc = NequIPCalculator(
            model=model,
            r_max=float(config["r_max"]),
            device=resolved_device,
            transform=type_mapper,
            spin_length_as_node=spin_len_node,
        )
        info = {
            "source_kind": "untrained_config_demo",
            "model_path": None,
            "config_path": str(cfg_file),
            "device": resolved_device,
            "r_max": float(config["r_max"]),
            "type_names": list(config["type_names"]),
            "spin_length_as_node": spin_len_node,
            "is_untrained_demo": True,
        }
        return calc, info

    raise FileNotFoundError(f"Model path does not exist: {model_path}")


def deploy_spin_aware_model(
    out_file: Union[str, Path],
    *,
    train_dir: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    allow_untrained_config: bool = False,
    source_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Compile a V1-SpinAware model into a standalone TorchScript `.pth` file for ASE."""
    ensure_spin_aware_source(source_root)
    import allegro  # noqa: F401
    from nequip.model import model_from_config
    import nequip.scripts.deploy as deploy_mod
    from nequip.utils._global_options import cast_model_dtype, model_dtype_from_config
    from nequip.utils.versions import check_code_version

    out_path = Path(out_file).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if train_dir is not None:
        tdir = Path(train_dir).expanduser().resolve()
        deploy_mod.main(args=["build", "--train-dir", str(tdir), str(out_path)])
        return out_path

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path).expanduser().resolve()
        cfg_file = (
            Path(config_path).expanduser().resolve()
            if config_path is not None
            else (ckpt.parent / "config.yaml")
        )
        if not cfg_file.is_file() and DEFAULT_CONFIG_PATH.is_file():
            cfg_file = DEFAULT_CONFIG_PATH
        raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        with ckpt.open("rb") as fh:
            state_dict = torch.load(fh, map_location="cpu", weights_only=True)
        config, _ = _normalize_config_for_build(raw_cfg, state_dict=state_dict)
        check_code_version(config, add_to_config=True)
        deploy_mod.check_deployable_model_dtype(config)
        model = model_from_config(config=config, initialize=False, deploy=True)
        cast_model_dtype(model, model_dtype_from_config(config), device=torch.device("cpu"))
        model.load_state_dict(state_dict)
        model.eval()
    elif config_path is not None and allow_untrained_config:
        cfg_file = Path(config_path).expanduser().resolve()
        raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        config, _ = _normalize_config_for_build(raw_cfg)
        check_code_version(config, add_to_config=True)
        deploy_mod.check_deployable_model_dtype(config)
        torch.manual_seed(int(config.get("seed", 20261104)))
        model = model_from_config(config=config, initialize=False, deploy=True)
        cast_model_dtype(model, model_dtype_from_config(config), device=torch.device("cpu"))
        model.eval()
    else:
        raise ValueError(
            "Provide `train_dir`, or `checkpoint_path` (+ `config_path`), "
            "or `config_path` with `allow_untrained_config=True`."
        )

    deploy_mod._enable_equal_cutoff_dense_edge_prune(
        model, config, strict_lammps_prefilter=not config.get("spin_length_as_node", False)
    )
    required_inputs = sorted(set(model.irreps_in) | {"atom_types"})
    provided_outputs = sorted(model.irreps_out)
    if config.get("spin_length_as_node", False) and "spin_length" in provided_outputs:
        provided_outputs.remove("spin_length")
    metadata = deploy_mod.assemble_deploy_metadata(
        config, model, provided_outputs, required_inputs
    )
    compiled = deploy_mod._compile_for_deploy(model)
    encoded_meta = {k: v.encode("ascii") for k, v in metadata.items()}
    with out_path.open("wb") as fh:
        torch.jit.save(compiled, fh, _extra_files=encoded_meta)
    return out_path


@dataclass
class PredictionResult:
    """Structured single-point magnetic-structural prediction output."""

    n_atoms: int
    symbols: List[str]
    energy_eV: float
    energy_per_atom_eV: float
    atomic_energies_eV: Optional[np.ndarray]
    forces_eV_A: Optional[np.ndarray]
    max_force_eV_A: Optional[float]
    stress_voigt_eV_A3: Optional[np.ndarray]
    stress_GPa: Optional[np.ndarray]
    pressure_GPa: Optional[float]
    spin_directions: np.ndarray
    spin_lengths_muB: np.ndarray
    magnetic_moments_muB: np.ndarray
    total_magnetization_muB: np.ndarray
    net_moment_per_atom_muB: float
    mean_spin_length_muB: float
    spin_forces_eV: Optional[np.ndarray]
    spin_forces_vert_eV: Optional[np.ndarray]
    dE_dspin_length_eV_per_muB: Optional[np.ndarray]
    longitudinal_field_eV_per_muB: Optional[np.ndarray]
    spin_length_as_node: bool
    is_untrained_demo: bool

    def summary_dict(self) -> Dict[str, Any]:
        """Flat scalar summary suitable for DataFrames and JSON logs."""
        row: Dict[str, Any] = {
            "n_atoms": self.n_atoms,
            "formula": "".join(sorted(set(self.symbols))) if len(set(self.symbols)) == 1 else f"{len(self.symbols)}atoms",
            "mean_spin_length_muB": self.mean_spin_length_muB,
            "net_moment_per_atom_muB": self.net_moment_per_atom_muB,
            "Mx_total_muB": float(self.total_magnetization_muB[0]),
            "My_total_muB": float(self.total_magnetization_muB[1]),
            "Mz_total_muB": float(self.total_magnetization_muB[2]),
            "energy_eV": self.energy_eV,
            "energy_per_atom_eV": self.energy_per_atom_eV,
            "pressure_GPa": self.pressure_GPa,
            "max_force_eV_A": self.max_force_eV_A,
            "max_spin_torque_eV": (
                float(np.max(np.linalg.norm(self.spin_forces_vert_eV, axis=1)))
                if self.spin_forces_vert_eV is not None
                else None
            ),
        }
        if self.dE_dspin_length_eV_per_muB is not None:
            row["mean_dE_dM_eV_per_muB"] = float(np.mean(self.dE_dspin_length_eV_per_muB))
        return row

    def to_jsonable(self) -> Dict[str, Any]:
        raw = asdict(self)
        out: Dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, np.ndarray):
                out[k] = v.tolist()
            else:
                out[k] = v
        return out


class SpinAwarePredictor:
    """High-level ASE interface for V1-SpinAware magnetic-moment -> energy prediction."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        *,
        config_path: Optional[Union[str, Path]] = None,
        model_name: str = "best_model.pth",
        device: Optional[Union[str, torch.device]] = None,
        species_to_type_name: Optional[Dict[str, str]] = None,
        allow_untrained_config: bool = False,
        reference_atoms: Optional[Atoms] = None,
        source_root: Optional[Union[str, Path]] = None,
    ):
        self.calculator, self.info = load_spin_aware_calculator(
            model_path=model_path,
            config_path=config_path,
            model_name=model_name,
            device=device,
            species_to_type_name=species_to_type_name,
            allow_untrained_config=allow_untrained_config,
            reference_atoms=reference_atoms,
            freeze_deployed=False,
            source_root=source_root,
        )

    @property
    def spin_length_as_node(self) -> bool:
        return bool(self.info["spin_length_as_node"])

    @property
    def device(self) -> str:
        return str(self.info["device"])

    @staticmethod
    def load_structure(structure: Union[Atoms, str, Path], format: Optional[str] = None) -> Atoms:
        if isinstance(structure, Atoms):
            return structure.copy()
        path = Path(structure).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Structure file not found: {path}")
        if format is None and path.suffix.lower() == ".vasp":
            format = "vasp"
        return ase_read(str(path), format=format)

    def attach(
        self,
        atoms: Atoms,
        magmoms: Optional[Any] = None,
        *,
        directions: Optional[Any] = None,
        spin_lengths: Optional[Any] = None,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        mode: MagmomMode = "auto",
        copy: bool = True,
    ) -> Atoms:
        """Return an ASE `Atoms` with magnetic state populated and `atoms.calc` attached."""
        frame = atoms.copy() if copy else atoms
        if magmoms is not None or directions is not None or spin_lengths is not None:
            set_atoms_magmoms(
                frame,
                magmoms,
                directions=directions,
                spin_lengths=spin_lengths,
                axis=axis,
                mode=mode,
                copy=False,
            )
        elif not (frame.has("initial_magmoms") and frame.has("spin_length")):
            if frame.has("initial_magmoms"):
                # Convert standard ASE initial_magmoms (vectors or scalars) into (s_hat, spin_length)
                set_atoms_magmoms(
                    frame,
                    frame.get_initial_magnetic_moments(),
                    axis=axis,
                    mode=mode,
                    copy=False,
                )
            else:
                raise ValueError(
                    "Structure has no magnetic moments set: pass `magmoms=...` "
                    "or `(directions=..., spin_lengths=...)`."
                )
        frame.calc = self.calculator
        return frame

    def unwrap_energy_core(self) -> Tuple[Any, float]:
        """Return `(pure_energy_module, total_energy_scale)` bypassing outer force/stress autograd wrappers.

        In eval mode, `ParaStressForceSpinOutput.forward` consumes the autograd
        graph via `autograd.grad(..., create_graph=False)`. Evaluating the inner
        `SequentialGraphNetwork` directly keeps the graph alive for exact
        single-pass `dE/d(spin_length)` and `d^2E/dR d(spin_length)` derivatives.
        """
        mod = self.calculator.model
        energy_scale = float(self.calculator.energy_units_to_eV)
        while hasattr(mod, "scale_by") and hasattr(mod, "model"):
            if getattr(mod, "has_scale", False):
                energy_scale *= float(mod.scale_by.detach().cpu().item())
            mod = mod.model
        if hasattr(mod, "func"):
            mod = mod.func
        return mod, energy_scale

    def _compute_longitudinal_gradient(self, frame: Atoms) -> np.ndarray:
        """Compute exact dE / d(spin_length_i) in eV / mu_B via single-pass energy-core autograd."""
        from nequip.data import AtomicDataDict

        if not self.spin_length_as_node:
            return np.zeros(len(frame), dtype=np.float64)

        data = self.calculator._prepare_model_data(frame)
        spin_len = data[AtomicDataDict.SPIN_LENGTH_KEY].detach().clone().requires_grad_(True)
        data[AtomicDataDict.SPIN_LENGTH_KEY] = spin_len
        ecore, e_scale = self.unwrap_energy_core()
        unit_scale = float(e_scale / self.calculator.spin_units_to_ub)
        try:
            with torch.enable_grad():
                out = ecore(data)
                grad = torch.autograd.grad(
                    [out[AtomicDataDict.TOTAL_ENERGY_KEY].sum()],
                    [spin_len],
                    allow_unused=True,
                )[0]
            if grad is not None:
                return (grad.detach().cpu().numpy().reshape(-1) * unit_scale).astype(np.float64)
        except RuntimeError:
            pass

        # Central finite-difference fallback for frozen TorchScript graphs
        is_f64 = spin_len.dtype == torch.float64
        eps = 1e-5 if is_f64 else 1e-2
        base_lengths = frame.arrays["spin_length"].astype(np.float64).copy()
        grads = np.zeros(len(frame), dtype=np.float64)
        probe = frame.copy()
        probe.calc = self.calculator
        for idx in range(len(frame)):
            if base_lengths[idx] > eps:
                lp, lm = base_lengths.copy(), base_lengths.copy()
                lp[idx] += eps
                lm[idx] -= eps
                probe.set_array("spin_length", lp)
                ep = float(probe.get_potential_energy())
                probe.set_array("spin_length", lm)
                em = float(probe.get_potential_energy())
                grads[idx] = (ep - em) / (2.0 * eps)
            else:
                # Forward difference at M_i = 0 (keeping unit direction if non-zero)
                lp = base_lengths.copy()
                lp[idx] = base_lengths[idx] + eps
                probe.set_array("spin_length", lp)
                ep = float(probe.get_potential_energy())
                probe.set_array("spin_length", base_lengths.copy())
                e0 = float(probe.get_potential_energy())
                grads[idx] = (ep - e0) / eps
        return grads

    def predict(
        self,
        structure: Union[Atoms, str, Path],
        magmoms: Optional[Any] = None,
        *,
        directions: Optional[Any] = None,
        spin_lengths: Optional[Any] = None,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        mode: MagmomMode = "auto",
        compute_longitudinal_grad: bool = False,
    ) -> PredictionResult:
        """Predict energy, forces, stress/pressure, and spin torques for a magnetic state."""
        raw_atoms = self.load_structure(structure)
        frame = self.attach(
            raw_atoms,
            magmoms,
            directions=directions,
            spin_lengths=spin_lengths,
            axis=axis,
            mode=mode,
            copy=True,
        )

        energy = float(frame.get_potential_energy())
        results = self.calculator.results

        forces = (
            np.array(results["forces"], dtype=np.float64, copy=True)
            if "forces" in results
            else None
        )
        max_force = (
            float(np.max(np.linalg.norm(forces, axis=1)))
            if forces is not None and len(forces) > 0
            else None
        )
        atomic_energies = (
            np.array(results["energies"], dtype=np.float64, copy=True).reshape(-1)
            if "energies" in results
            else None
        )

        stress_voigt: Optional[np.ndarray] = None
        stress_gpa: Optional[np.ndarray] = None
        pressure_gpa: Optional[float] = None
        if "stress" in results and np.all(frame.pbc):
            stress_voigt = np.array(results["stress"], dtype=np.float64, copy=True)
            stress_3x3 = voigt_6_to_full_3x3_stress(stress_voigt)
            stress_gpa = stress_3x3 / GPa
            pressure_gpa = float(-np.trace(stress_gpa) / 3.0)

        spin_forces = (
            np.array(results["spin_forces"], dtype=np.float64, copy=True)
            if "spin_forces" in results
            else None
        )
        spin_forces_vert = (
            np.array(results["spin_forces_vert"], dtype=np.float64, copy=True)
            if "spin_forces_vert" in results
            else None
        )

        unit_dirs = np.asarray(frame.get_initial_magnetic_moments(), dtype=np.float64).reshape(-1, 3)
        lengths = np.asarray(frame.arrays["spin_length"], dtype=np.float64).reshape(-1)
        moments = unit_dirs * lengths[:, None]
        total_mag = np.sum(moments, axis=0)

        dE_dM: Optional[np.ndarray] = None
        long_field: Optional[np.ndarray] = None
        if compute_longitudinal_grad:
            dE_dM = self._compute_longitudinal_gradient(frame)
            long_field = -dE_dM

        n_atoms = len(frame)
        return PredictionResult(
            n_atoms=n_atoms,
            symbols=frame.get_chemical_symbols(),
            energy_eV=energy,
            energy_per_atom_eV=energy / n_atoms,
            atomic_energies_eV=atomic_energies,
            forces_eV_A=forces,
            max_force_eV_A=max_force,
            stress_voigt_eV_A3=stress_voigt,
            stress_GPa=stress_gpa,
            pressure_GPa=pressure_gpa,
            spin_directions=unit_dirs,
            spin_lengths_muB=lengths,
            magnetic_moments_muB=moments,
            total_magnetization_muB=total_mag,
            net_moment_per_atom_muB=float(np.linalg.norm(total_mag) / n_atoms),
            mean_spin_length_muB=float(np.mean(lengths)),
            spin_forces_eV=spin_forces,
            spin_forces_vert_eV=spin_forces_vert,
            dE_dspin_length_eV_per_muB=dE_dM,
            longitudinal_field_eV_per_muB=long_field,
            spin_length_as_node=self.spin_length_as_node,
            is_untrained_demo=bool(self.info["is_untrained_demo"]),
        )

    def scan_spin_lengths(
        self,
        structure: Union[Atoms, str, Path],
        spin_lengths: Iterable[float],
        *,
        directions: Any = "fm",
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        mode: MagmomMode = "auto",
        compute_longitudinal_grad: bool = False,
    ) -> pd.DataFrame:
        """Scan magnetic moment amplitude `M` (in mu_B) at fixed crystal structure & spin directions."""
        atoms = self.load_structure(structure)
        rows: List[Dict[str, Any]] = []
        for m_val in spin_lengths:
            m_float = float(m_val)
            res = self.predict(
                atoms,
                directions=directions,
                spin_lengths=m_float,
                axis=axis,
                mode=mode,
                compute_longitudinal_grad=compute_longitudinal_grad,
            )
            row = {"input_spin_length_muB": m_float}
            row.update(res.summary_dict())
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            e_min = float(df["energy_per_atom_eV"].min())
            df["delta_E_meV_per_atom"] = (df["energy_per_atom_eV"] - e_min) * 1000.0
        return df

    def compare_states(
        self,
        structure: Union[Atoms, str, Path],
        states: Mapping[str, Any],
        *,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        reference_state: Optional[str] = None,
        compute_longitudinal_grad: bool = False,
    ) -> pd.DataFrame:
        """Compare multiple named magnetic moment configurations on the same crystal structure.

        Each value in `states` may be:
          - any `magmoms` value accepted by `predict` (scalar, 1D `[2.2, -2.2]`, 2D `(N, 3)`, `'nm'`)
          - a dict `{"directions": ..., "spin_lengths": ...}`
          - a tuple `(directions, spin_lengths)`
        """
        atoms = self.load_structure(structure)
        rows: List[Dict[str, Any]] = []
        for label, spec in states.items():
            if isinstance(spec, Mapping):
                res = self.predict(
                    atoms,
                    magmoms=spec.get("magmoms"),
                    directions=spec.get("directions"),
                    spin_lengths=spec.get("spin_lengths"),
                    axis=spec.get("axis", axis),
                    mode=spec.get("mode", "auto"),
                    compute_longitudinal_grad=compute_longitudinal_grad,
                )
            elif isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], (str, list, tuple, np.ndarray)):
                # Check if tuple is `(directions, spin_lengths)` vs a 2-atom collinear tuple `(2.2, -2.2)`
                first, second = spec
                if isinstance(first, str) or (
                    np.asarray(first).ndim >= 1 and np.asarray(second).ndim <= 1
                    and not (np.asarray(first).ndim == 0 and np.asarray(second).ndim == 0)
                ):
                    res = self.predict(
                        atoms,
                        directions=first,
                        spin_lengths=second,
                        axis=axis,
                        compute_longitudinal_grad=compute_longitudinal_grad,
                    )
                else:
                    res = self.predict(
                        atoms,
                        magmoms=list(spec),
                        axis=axis,
                        compute_longitudinal_grad=compute_longitudinal_grad,
                    )
            else:
                res = self.predict(
                    atoms,
                    magmoms=spec,
                    axis=axis,
                    compute_longitudinal_grad=compute_longitudinal_grad,
                )
            row = {"state": label}
            row.update(res.summary_dict())
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            if reference_state is not None and reference_state in set(df["state"]):
                e_ref = float(df.loc[df["state"] == reference_state, "energy_per_atom_eV"].iloc[0])
            else:
                e_ref = float(df["energy_per_atom_eV"].iloc[0])
            df["delta_E_meV_per_atom"] = (df["energy_per_atom_eV"] - e_ref) * 1000.0
        return df
