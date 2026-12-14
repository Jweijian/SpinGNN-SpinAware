"""Spin-coupled phonon calculation methods for V1-SpinAware (SpinGNN2) + Phonopy.

Implements four physically distinct treatments of magnetic degrees of freedom
`(s_hat_i, M_i)` in lattice dynamics of `E({R_i}, {s_hat_i}, {M_i})`:

1. `clamped` (Frozen-Spin Phonons):
   Both spin directions `s_hat_i` and spin magnitudes `M_i` are held constant
   during atomic displacements:
       Phi_clamped = (d^2 E / dR_i dR_j)_{s_hat, M}

2. `adiabatic_m` (Adiabatic Longitudinal-Spin-Relaxed Phonons via Supercell M-Relaxation):
   Longitudinal Stoner fluctuations (~1 eV) are fast compared to phonons (~30 meV).
   At the undisplaced structure and at every displaced supercell `R^(0) + u`,
   all active magnetic moment magnitudes `{M_k}` are relaxed via GPU L-BFGS-B
   until `dE / dM_k = 0`, and exact Hellmann-Feynman forces `F(R+u, s_hat, M*(R+u))`
   are fed into Phonopy. Matches unconstrained DFT (`ISPIN=2`) finite-displacement phonons.

3. `schur_m` (Analytical Linear-Response Schur-Complement Adiabatic Phonons):
   Computes `Phi_clamped` plus exact second-order GPU autograd blocks on the
   undisplaced supercell:
       H_MM = d^2 E / dM_k dM_l,   K = d^2 E / dR_{i,alpha} dM_k
       Phi_ad = Phi_clamped - K @ H_MM^{-1} @ K^T
   Mathematically equivalent to `adiabatic_m` in the harmonic limit without
   needing iterative inner M-relaxations on displaced supercells.

4. `paramagnetic_dlm` (Paramagnetic Disordered-Local-Moment Spin-Space-Averaged Phonons):
   Models high-temperature paramagnetic phases (T > T_C) where `<s_hat_i . s_hat_j> = 0`
   macroscopically while local moments remain finite (`M_i > 0`). Uses `N_spin`
   Haar-uniform random 3D spin snapshots on the supercell with control-variate
   undisplaced-force subtraction `<F(R+u, s^(m)) - F(R, s^(m))>_m` (and optional
   per-snapshot adiabatic `M_k` relaxation) to restore full crystallographic symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import warnings

from ase import Atoms
import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from scipy.optimize import minimize
import torch

from .predictor import MagmomMode, SpinAwarePredictor, prepare_magmoms, set_atoms_magmoms


SpinPhononMode = Literal["clamped", "adiabatic_m", "schur_m", "paramagnetic_dlm"]


def _detect_collinear_representation(
    unit_dirs: np.ndarray,
    spin_lengths: np.ndarray,
    *,
    tol: float = 1e-6,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """Detect if magnetic vectors `M_i = M_i * s_hat_i` are collinear.

    For NoSOC Hamiltonians (`Allegro_nosoc`), passing 1D signed scalars `m_i`
    to `PhonopyAtoms` invokes collinear spin-space-group symmetry in `spglib`:
    preserving full crystallographic point-group symmetry (e.g. 48 cubic O_h ops
    in BCC FM/AFM) while still detecting Type-IV magnetic supercells (e.g. B2 AFM).
    """
    active = np.where(spin_lengths > 1e-10)[0]
    if len(active) == 0:
        return True, None, None  # Non-magnetic (all M_i == 0)

    ref_axis = unit_dirs[active[0]].astype(np.float64)
    ref_norm = float(np.linalg.norm(ref_axis))
    if ref_norm <= 1e-10:
        return True, None, None
    ref_axis = ref_axis / ref_norm

    cross_norms = np.linalg.norm(np.cross(unit_dirs[active], ref_axis[None, :]), axis=1)
    if np.all(cross_norms <= tol):
        dots = unit_dirs @ ref_axis
        signed_scalars = np.where(spin_lengths > 1e-10, dots * spin_lengths, 0.0)
        return True, ref_axis, signed_scalars
    return False, None, None


def _phonopy_sc_to_ase(
    sc: PhonopyAtoms,
    *,
    collinear_axis: Optional[np.ndarray],
) -> Atoms:
    """Convert a Phonopy supercell (with 1D scalar or 3D vector magmoms) into a SpinAware ASE `Atoms`."""
    atoms = Atoms(
        symbols=list(sc.symbols),
        cell=np.array(sc.cell, dtype=np.float64),
        scaled_positions=np.array(sc.scaled_positions, dtype=np.float64),
        pbc=True,
    )
    mm = sc.magnetic_moments
    if mm is None:
        set_atoms_magmoms(atoms, "nm")
    else:
        mm_arr = np.asarray(mm, dtype=np.float64)
        if mm_arr.ndim == 1:
            axis = collinear_axis if collinear_axis is not None else np.array([0.0, 0.0, 1.0])
            set_atoms_magmoms(atoms, mm_arr, axis=axis, mode="collinear")
        else:
            set_atoms_magmoms(atoms, mm_arr, mode="vector")
    return atoms


def _compute_H_MM_on_graph(
    ecore: Any,
    base_data: Dict[str, torch.Tensor],
    m_cur: np.ndarray,
    active_idx: np.ndarray,
    e_scale: float,
    spin_unit_factor: float,
    eig_floor: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(grad_active, regularized_H_inv)` on `base_data` via GPU 2nd-order autograd."""
    from nequip.data import AtomicDataDict

    model_dtype = base_data[AtomicDataDict.POSITIONS_KEY].dtype
    model_device = base_data[AtomicDataDict.POSITIONS_KEY].device
    n_act = len(active_idx)

    sl_tensor = torch.as_tensor(
        (m_cur / spin_unit_factor).reshape(-1, 1),
        dtype=model_dtype,
        device=model_device,
    ).requires_grad_(True)
    run_data = dict(base_data)
    run_data[AtomicDataDict.SPIN_LENGTH_KEY] = sl_tensor

    with torch.enable_grad():
        out = ecore(run_data)
        e_tot = out[AtomicDataDict.TOTAL_ENERGY_KEY].sum() * e_scale
        g_sl = torch.autograd.grad([e_tot], [sl_tensor], create_graph=True)[0].reshape(-1)
        H_mat = np.zeros((n_act, n_act), dtype=np.float64)
        for c_idx, atom_k in enumerate(active_idx):
            retain = c_idx < (n_act - 1)
            h_col = torch.autograd.grad([g_sl[int(atom_k)]], [sl_tensor], retain_graph=retain)[0]
            H_mat[:, c_idx] = (
                h_col.detach().cpu().numpy().reshape(-1)[active_idx].astype(np.float64)
                / (spin_unit_factor * spin_unit_factor)
            )
    g_act = g_sl.detach().cpu().numpy().reshape(-1)[active_idx].astype(np.float64) / spin_unit_factor
    H_sym = 0.5 * (H_mat + H_mat.T)
    eigvals, eigvecs = np.linalg.eigh(H_sym)
    # Positive-definite Levenberg-Marquardt floor ensures descent direction even near inflection points
    safe_eigs = np.maximum(eigvals, eig_floor)
    H_inv = (eigvecs * (1.0 / safe_eigs)[None, :]) @ eigvecs.T
    return g_act, H_inv


def relax_supercell_spin_lengths(
    predictor: SpinAwarePredictor,
    frame: Atoms,
    *,
    m_bounds: Tuple[float, float] = (0.02, 4.50),
    gtol: float = 1e-6,
    maxiter: int = 40,
    precomputed_H_inv: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float, int]:
    """Relax per-atom `spin_length` on a fixed crystal & spin-direction frame until `dE/dM_k = 0`.

    Uses a two-stage GPU solver:
      1. Coarse bounded L-BFGS-B when starting far from equilibrium (`max|dE/dM| > 0.02 eV/muB`).
      2. Gradient-only Newton/quasi-Newton polish (`M <- M - H_MM^{-1} dE/dM`).
         Crucial for `float32` models: on a 54+ atom supercell (`E_tot ~ -450 eV`),
         a 0.01 A phonon displacement lowers energy by `~2.5e-5 eV` (< 1 float32 ULP
         of `E_tot`), which stalls energy-line-search optimizers (`L-BFGS-B`),
         whereas `dE/dM` (`~1.4e-3 eV/muB`) has `1e-10` float32 resolution and
         converges to `~2e-7 eV/muB` in 2-3 Newton steps!
    """
    from nequip.data import AtomicDataDict

    if not predictor.spin_length_as_node:
        m0 = np.asarray(frame.arrays["spin_length"], dtype=np.float64).reshape(-1).copy()
        frame.calc = predictor.calculator
        return m0, float(frame.get_potential_energy()), 0.0, 0

    unit_dirs = np.asarray(frame.get_initial_magnetic_moments(), dtype=np.float64).reshape(-1, 3)
    m_init = np.asarray(frame.arrays["spin_length"], dtype=np.float64).reshape(-1).copy()
    active_mask = np.linalg.norm(unit_dirs, axis=1) > 1e-10
    if not np.any(active_mask):
        frame.calc = predictor.calculator
        return m_init, float(frame.get_potential_energy()), 0.0, 0

    base_data = predictor.calculator._prepare_model_data(frame)
    ecore, e_scale = predictor.unwrap_energy_core()
    spin_unit_factor = float(predictor.calculator.spin_units_to_ub)
    model_dtype = base_data[AtomicDataDict.POSITIONS_KEY].dtype
    model_device = base_data[AtomicDataDict.POSITIONS_KEY].device

    active_idx = np.where(active_mask)[0]
    m_full = m_init.copy()
    n_evals = 0

    def eval_e_and_grad(x_active: np.ndarray) -> Tuple[float, np.ndarray]:
        nonlocal n_evals
        n_evals += 1
        m_cur = m_full.copy()
        m_cur[active_idx] = x_active
        sl_tensor = torch.as_tensor(
            (m_cur / spin_unit_factor).reshape(-1, 1),
            dtype=model_dtype,
            device=model_device,
        ).requires_grad_(True)
        run_data = dict(base_data)
        run_data[AtomicDataDict.SPIN_LENGTH_KEY] = sl_tensor
        with torch.enable_grad():
            out = ecore(run_data)
            e_tot = out[AtomicDataDict.TOTAL_ENERGY_KEY].sum() * e_scale
            grad_sl = torch.autograd.grad([e_tot], [sl_tensor])[0]
        e_val = float(e_tot.detach().cpu().item())
        g_full = grad_sl.detach().cpu().numpy().reshape(-1).astype(np.float64) / spin_unit_factor
        return e_val, g_full[active_idx]

    x_cur = np.clip(m_init[active_idx], m_bounds[0], m_bounds[1])
    e_cur, g_cur = eval_e_and_grad(x_cur)

    # Stage 1: Coarse L-BFGS-B if far from the quadratic minimum basin
    if float(np.max(np.abs(g_cur))) > 0.02 and precomputed_H_inv is None:
        res = minimize(
            eval_e_and_grad,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            bounds=[m_bounds] * len(active_idx),
            options={"gtol": 5e-3, "ftol": 1e-12, "maxiter": maxiter},
        )
        x_cur = np.clip(res.x, m_bounds[0], m_bounds[1])
        e_cur, g_cur = eval_e_and_grad(x_cur)

    # Stage 2: Exact gradient-norm Newton polish (immune to float32 total-energy ULP floor)
    H_inv = precomputed_H_inv
    for newton_it in range(12):
        max_g = float(np.max(np.abs(g_cur)))
        if max_g <= gtol:
            break
        # Project gradient to zero at active box boundaries pointing outward
        at_lo = (x_cur <= m_bounds[0] + 1e-12) & (g_cur > 0.0)
        at_hi = (x_cur >= m_bounds[1] - 1e-12) & (g_cur < 0.0)
        g_eff = np.where(at_lo | at_hi, 0.0, g_cur)
        if float(np.max(np.abs(g_eff))) <= gtol:
            break

        if H_inv is None or (precomputed_H_inv is None and newton_it % 3 == 0):
            m_tmp = m_full.copy()
            m_tmp[active_idx] = x_cur
            _, H_inv = _compute_H_MM_on_graph(
                ecore, base_data, m_tmp, active_idx, e_scale, spin_unit_factor
            )

        step = -(H_inv @ g_eff)
        max_step = float(np.max(np.abs(step)))
        if max_step > 0.35:
            step = step * (0.35 / max_step)

        # Backtracking on ||g_eff||_2
        g_norm0 = float(np.linalg.norm(g_eff))
        accepted = False
        alpha = 1.0
        for _ in range(5):
            x_trial = np.clip(x_cur + alpha * step, m_bounds[0], m_bounds[1])
            e_trial, g_trial = eval_e_and_grad(x_trial)
            g_trial_eff = np.where(
                ((x_trial <= m_bounds[0] + 1e-12) & (g_trial > 0.0))
                | ((x_trial >= m_bounds[1] - 1e-12) & (g_trial < 0.0)),
                0.0,
                g_trial,
            )
            if float(np.linalg.norm(g_trial_eff)) < g_norm0 or float(np.max(np.abs(g_trial_eff))) <= gtol:
                x_cur, e_cur, g_cur = x_trial, e_trial, g_trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            # Refresh exact Hessian once if precomputed Hessian was slightly stale
            if H_inv is precomputed_H_inv:
                H_inv = None
                continue
            break

    m_opt = m_full.copy()
    m_opt[active_idx] = x_cur
    at_lo = (x_cur <= m_bounds[0] + 1e-12) & (g_cur > 0.0)
    at_hi = (x_cur >= m_bounds[1] - 1e-12) & (g_cur < 0.0)
    max_g_final = float(np.max(np.abs(np.where(at_lo | at_hi, 0.0, g_cur)))) if len(g_cur) else 0.0
    return m_opt, e_cur, max_g_final, n_evals


def relax_supercell_full_magnetic_config(
    predictor: SpinAwarePredictor,
    frame: Atoms,
    *,
    m_bounds: Tuple[float, float] = (0.02, 4.50),
    gtol_m: float = 1e-6,
    gtol_s: float = 1e-5,
    max_dir_iter: int = 60,
    precomputed_H_inv: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Optimize full 3D magnetic configuration `(unit_dirs, spin_lengths)` on a fixed structure.

    Simultaneously relaxes:
      - Transverse spin directions `s_hat_k` on `S^2` via Riemannian Barzilai-Borwein
        gradient descent until max transverse torque `||g_perp||_inf <= gtol_s`
      - Longitudinal spin magnitudes `M_k` via exact gradient-norm Newton polish
        until `||dE/dM||_inf <= gtol_m`

    Returns `(opt_unit_dirs, opt_spin_lengths, opt_energy_eV, info_dict)`.
    """
    from nequip.data import AtomicDataDict

    unit_dirs = np.asarray(frame.get_initial_magnetic_moments(), dtype=np.float64).reshape(-1, 3).copy()
    m_cur = np.asarray(frame.arrays["spin_length"], dtype=np.float64).reshape(-1).copy()
    norms = np.linalg.norm(unit_dirs, axis=1, keepdims=True)
    active_mask = (norms.reshape(-1) > 1e-10) & (m_cur > 1e-10)
    if not np.any(active_mask):
        frame.calc = predictor.calculator
        e0 = float(frame.get_potential_energy())
        return np.zeros_like(unit_dirs), np.zeros_like(m_cur), e0, {
            "dir_iters": 0, "m_evals": 0, "max_torque_eV": 0.0, "max_dE_dM_eV_per_muB": 0.0
        }

    unit_dirs[active_mask] = unit_dirs[active_mask] / norms[active_mask]
    unit_dirs[~active_mask] = 0.0
    m_cur[~active_mask] = 0.0

    probe = frame.copy()
    probe.set_initial_magnetic_moments(unit_dirs)
    probe.set_array("spin_length", m_cur)

    base_data = predictor.calculator._prepare_model_data(probe)
    ecore, e_scale = predictor.unwrap_energy_core()
    spin_unit_factor = float(predictor.calculator.spin_units_to_ub)
    model_dtype = base_data[AtomicDataDict.POSITIONS_KEY].dtype
    model_device = base_data[AtomicDataDict.POSITIONS_KEY].device
    active_idx = np.where(active_mask)[0]

    def eval_joint(s_dirs: np.ndarray, m_vals: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        s_t = torch.as_tensor(s_dirs, dtype=model_dtype, device=model_device).requires_grad_(True)
        sl_t = torch.as_tensor(
            (m_vals / spin_unit_factor).reshape(-1, 1), dtype=model_dtype, device=model_device
        ).requires_grad_(True)
        run_data = dict(base_data)
        run_data[AtomicDataDict.SPIN_KEY] = s_t
        run_data.pop(AtomicDataDict.SPIN_NONLEAF_KEY, None)
        run_data.pop(AtomicDataDict.EDGE_SISJ_KEY, None)
        run_data[AtomicDataDict.SPIN_LENGTH_KEY] = sl_t
        with torch.enable_grad():
            out = ecore(run_data)
            e_tot = out[AtomicDataDict.TOTAL_ENERGY_KEY].sum() * e_scale
            g_s, g_m = torch.autograd.grad([e_tot], [s_t, sl_t])
        g_s_np = g_s.detach().cpu().numpy().astype(np.float64)
        # Project spin gradient onto tangent plane of S^2: g_perp = g_s - (g_s . s) s
        proj = np.sum(g_s_np * s_dirs, axis=1, keepdims=True) * s_dirs
        g_perp = np.where(active_mask[:, None], g_s_np - proj, 0.0)
        g_m_np = g_m.detach().cpu().numpy().reshape(-1).astype(np.float64) / spin_unit_factor
        g_m_np = np.where(active_mask, g_m_np, 0.0)
        return float(e_tot.detach().cpu().item()), g_perp, g_m_np

    e_val, g_perp, g_m = eval_joint(unit_dirs, m_cur)
    dir_iters = 0
    prev_s: Optional[np.ndarray] = None
    prev_gp: Optional[np.ndarray] = None

    # 1. Relax transverse spin directions (and coarse longitudinal M) if transverse torque is non-zero
    for it in range(max_dir_iter):
        max_torque = float(np.max(np.linalg.norm(g_perp, axis=1)))
        if max_torque <= gtol_s:
            break
        dir_iters += 1
        if prev_s is not None and prev_gp is not None:
            ds = (unit_dirs - prev_s).reshape(-1)
            dg = (g_perp - prev_gp).reshape(-1)
            denom = float(np.dot(ds, dg))
            alpha_s = float(np.clip(np.dot(ds, ds) / denom, 0.02, 2.5)) if denom > 1e-14 else 0.35
        else:
            alpha_s = 0.35

        prev_s = unit_dirs.copy()
        prev_gp = g_perp.copy()

        trial_s = unit_dirs.copy()
        trial_s[active_mask] = trial_s[active_mask] - alpha_s * g_perp[active_mask]
        t_norms = np.linalg.norm(trial_s[active_mask], axis=1, keepdims=True)
        trial_s[active_mask] = trial_s[active_mask] / np.maximum(t_norms, 1e-12)

        # Gentle simultaneous longitudinal step
        trial_m = m_cur.copy()
        if predictor.spin_length_as_node:
            trial_m[active_idx] = np.clip(
                trial_m[active_idx] - 0.5 * g_m[active_idx], m_bounds[0], m_bounds[1]
            )
        unit_dirs = trial_s
        m_cur = trial_m
        e_val, g_perp, g_m = eval_joint(unit_dirs, m_cur)

    # 2. Exact longitudinal Newton polish at the converged spin directions
    probe.set_initial_magnetic_moments(unit_dirs)
    probe.set_array("spin_length", m_cur)
    m_opt, e_opt, max_gm, m_evals = relax_supercell_spin_lengths(
        predictor,
        probe,
        m_bounds=m_bounds,
        gtol=gtol_m,
        precomputed_H_inv=precomputed_H_inv,
    )
    _, g_perp_final, _ = eval_joint(unit_dirs, m_opt)
    max_torque_final = float(np.max(np.linalg.norm(g_perp_final, axis=1)))
    return unit_dirs, m_opt, e_opt, {
        "dir_iters": dir_iters,
        "m_evals": m_evals,
        "max_torque_eV": max_torque_final,
        "max_dE_dM_eV_per_muB": max_gm,
    }


def compute_optimal_mag_ensemble_phonons(
    predictor: SpinAwarePredictor,
    structure: Union[Atoms, str],
    magmoms: Optional[Any] = None,
    *,
    directions: Optional[Any] = None,
    spin_lengths: Optional[Any] = None,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    mode: MagmomMode = "auto",
    supercell_matrix: Sequence[int] = (4, 4, 4),
    primitive_matrix: Any = "auto",
    n_snapshots: int = 16,
    displacement: float = 0.015,
    random_seed: int = 20261213,
    perturb_initial_spin_deg: float = 0.0,
    optimize_directions: bool = True,
    mesh: Sequence[int] = (24, 24, 24),
) -> Tuple[SpinPhononResult, List[Atoms]]:
    """Sample multiple displaced supercells, find each structure's optimal 3D magnetic config, and fit phonons via `symfc`.

    Workflow:
      1. Relax the undisplaced reference unit cell's magnetic configuration `(s_hat^(0), M^(0))`.
      2. Generate `n_snapshots` randomly displaced supercells (`distance_sampling='atom'`).
      3. Independently optimize full 3D magnetic vectors `(s_hat_k^{*(s)}, M_k^{*(s)})`
         on EACH sampled structure `s` until `dE/dM_k = 0` and transverse spin torque = 0,
         and collect each structure's relaxed `Atoms` (with `forces`, `energy`,
         `initial_magmoms`, and `spin_length` stored).
      4. Reconstruct crystal-symmetric harmonic force constants from all collected
         optimal-magnetism structures using `symfc`.
    """
    unit_atoms = predictor.load_structure(structure)
    n_uc = len(unit_atoms)
    uc_dirs, uc_lengths = prepare_magmoms(
        n_uc, magmoms, directions=directions, spin_lengths=spin_lengths, axis=axis, mode=mode
    )
    uc_probe = unit_atoms.copy()
    uc_probe.arrays.pop("initial_magmoms", None)
    uc_probe.arrays.pop("spin_length", None)
    uc_probe.set_initial_magnetic_moments(uc_dirs)
    uc_probe.set_array("spin_length", uc_lengths)
    if optimize_directions:
        uc_dirs, uc_lengths, e_uc, uc_info = relax_supercell_full_magnetic_config(predictor, uc_probe)
    else:
        uc_lengths, e_uc, max_g, n_ev = relax_supercell_spin_lengths(predictor, uc_probe)
        uc_info = {"dir_iters": 0, "m_evals": n_ev, "max_torque_eV": 0.0, "max_dE_dM_eV_per_muB": max_g}

    is_col, col_ax, signed_m = _detect_collinear_representation(uc_dirs, uc_lengths)
    phonopy_mm = signed_m if is_col else (uc_dirs * uc_lengths[:, None])
    pa_unit = PhonopyAtoms(
        symbols=unit_atoms.get_chemical_symbols(),
        cell=unit_atoms.cell.array,
        scaled_positions=unit_atoms.get_scaled_positions(wrap=False),
        magnetic_moments=phonopy_mm,
    )

    sc_mat = np.asarray(supercell_matrix, dtype=int)
    sc_mat_arg: Any = sc_mat.tolist() if sc_mat.shape == (3,) else sc_mat
    sc_mat_3x3 = np.diag(sc_mat) if sc_mat.shape == (3,) else sc_mat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = phonopy.Phonopy(pa_unit, supercell_matrix=sc_mat_arg, primitive_matrix=primitive_matrix)

    ph.generate_displacements(
        distance=0.5 * float(displacement),
        max_distance=1.5 * float(displacement),
        number_of_snapshots=int(n_snapshots),
        random_seed=int(random_seed),
        distance_sampling="atom",
    )
    snapshots = ph.supercells_with_displacements
    n_sc = len(ph.supercell)

    # Precompute undisplaced supercell H_MM^{-1} to accelerate Newton M-polish when directions stay collinear
    ase_sc0 = _phonopy_sc_to_ase(ph.supercell, collinear_axis=col_ax if is_col else None)
    sc0_dirs = np.asarray(ase_sc0.get_initial_magnetic_moments(), dtype=np.float64).reshape(n_sc, 3)
    sc0_act = np.where(np.linalg.norm(sc0_dirs, axis=1) > 1e-10)[0]
    H_inv_sc0: Optional[np.ndarray] = None
    if len(sc0_act) > 0 and predictor.spin_length_as_node:
        ecore, e_scale = predictor.unwrap_energy_core()
        d_sc0 = predictor.calculator._prepare_model_data(ase_sc0)
        _, H_inv_sc0 = _compute_H_MM_on_graph(
            ecore, d_sc0, ase_sc0.arrays["spin_length"].astype(np.float64),
            sc0_act, e_scale, float(predictor.calculator.spin_units_to_ub),
        )

    rng = np.random.default_rng(random_seed + 7)
    collected_atoms: List[Atoms] = []
    forces_set: List[np.ndarray] = []
    all_opt_m: List[np.ndarray] = []
    max_res_gm = 0.0
    max_res_torque = 0.0
    max_canting_deg = 0.0
    total_dir_iters = 0
    total_m_evals = 0

    from ase.calculators.singlepoint import SinglePointCalculator

    for snap_sc in snapshots:
        ase_sc = _phonopy_sc_to_ase(snap_sc, collinear_axis=col_ax if is_col else None)
        ref_dirs = np.asarray(ase_sc.get_initial_magnetic_moments(), dtype=np.float64).copy()

        if perturb_initial_spin_deg > 0.0 and len(sc0_act) > 0:
            rad = np.deg2rad(float(perturb_initial_spin_deg))
            noise = rng.standard_normal(ref_dirs.shape) * rad
            pert = ref_dirs + noise
            p_norm = np.linalg.norm(pert[sc0_act], axis=1, keepdims=True)
            pert[sc0_act] = pert[sc0_act] / np.maximum(p_norm, 1e-12)
            ase_sc.set_initial_magnetic_moments(pert)

        if optimize_directions:
            opt_dirs, opt_m, e_opt, s_info = relax_supercell_full_magnetic_config(
                predictor, ase_sc, precomputed_H_inv=H_inv_sc0
            )
        else:
            opt_dirs = np.asarray(ase_sc.get_initial_magnetic_moments(), dtype=np.float64).copy()
            opt_m, e_opt, gm_s, ev_s = relax_supercell_spin_lengths(
                predictor, ase_sc, precomputed_H_inv=H_inv_sc0
            )
            s_info = {"dir_iters": 0, "m_evals": ev_s, "max_torque_eV": 0.0, "max_dE_dM_eV_per_muB": gm_s}

        ase_sc.set_initial_magnetic_moments(opt_dirs)
        ase_sc.set_array("spin_length", opt_m)
        ase_sc.calc = predictor.calculator
        f_opt = np.array(ase_sc.get_forces(), dtype=np.float64, copy=True)
        e_eval = float(ase_sc.get_potential_energy())
        forces_set.append(f_opt)
        all_opt_m.append(opt_m.copy())

        if len(sc0_act) > 0:
            # Measure internal non-collinearity relative to the snapshot's own mean axis
            # (invariant under NoSOC global SO(3)_spin zero-mode rotations)
            if is_col:
                signs = np.where(np.sum(ref_dirs[sc0_act] * ref_dirs[sc0_act[0]], axis=1) >= 0.0, 1.0, -1.0)[:, None]
                aligned = opt_dirs[sc0_act] * signs
                mean_ax = np.mean(aligned, axis=0)
                mean_ax = mean_ax / max(float(np.linalg.norm(mean_ax)), 1e-12)
                cos_ang = np.clip(np.sum(aligned * mean_ax[None, :], axis=1), -1.0, 1.0)
            else:
                cos_ang = np.clip(np.sum(opt_dirs[sc0_act] * ref_dirs[sc0_act], axis=1), -1.0, 1.0)
            ang_deg = float(np.max(np.rad2deg(np.arccos(cos_ang))))
            max_canting_deg = max(max_canting_deg, ang_deg)

        max_res_gm = max(max_res_gm, float(s_info["max_dE_dM_eV_per_muB"]))
        max_res_torque = max(max_res_torque, float(s_info["max_torque_eV"]))
        total_dir_iters += int(s_info["dir_iters"])
        total_m_evals += int(s_info["m_evals"])

        saved_frame = ase_sc.copy()
        saved_frame.set_initial_magnetic_moments(opt_dirs)
        saved_frame.set_array("spin_length", opt_m)
        saved_frame.set_array("optimal_magnetic_moments_muB", opt_dirs * opt_m[:, None])
        saved_frame.calc = SinglePointCalculator(saved_frame, energy=e_eval, forces=f_opt)
        collected_atoms.append(saved_frame)

    ph.forces = forces_set
    ph.produce_force_constants(fc_calculator="symfc")
    ph.symmetrize_force_constants()

    ph.auto_band_structure()
    bs = ph.band_structure
    band_qpoints = [np.array(q, dtype=np.float64) for q in bs.qpoints]
    band_distances = [np.array(d, dtype=np.float64) for d in bs.distances]
    band_freqs = [np.array(f, dtype=np.float64) for f in bs.frequencies]
    band_labels = list(bs.labels) if bs.labels is not None else []
    band_conns = (
        [bool(c) for c in bs.path_connections]
        if getattr(bs, "path_connections", None) is not None
        else [True] * len(band_distances)
    )

    ph.run_mesh(list(mesh))
    ph.run_total_dos()
    tdos = ph.total_dos
    dos_freq = np.array(tdos.frequency_points, dtype=np.float64)
    dos_val = np.array(tdos.dos, dtype=np.float64)

    all_band_f = np.concatenate([f.reshape(-1) for f in band_freqs])
    mesh_f = np.array(ph.mesh.frequencies, dtype=np.float64).reshape(-1)
    min_freq = float(min(all_band_f.min(), mesh_f.min()))
    max_freq = float(max(all_band_f.max(), mesh_f.max()))

    m_flat = np.concatenate(all_opt_m)
    diagnostics = {
        "workflow": "per_structure_optimal_magnetic_config_symfc",
        "n_snapshots": int(n_snapshots),
        "atom_displacement_A": float(displacement),
        "optimize_directions": bool(optimize_directions),
        "perturb_initial_spin_deg": float(perturb_initial_spin_deg),
        "reference_unitcell_info": uc_info,
        "total_direction_iters": total_dir_iters,
        "total_m_newton_evals": total_m_evals,
        "max_residual_dE_dM_eV_per_muB": max_res_gm,
        "max_residual_spin_torque_eV": max_res_torque,
        "max_final_canting_angle_from_ref_deg": max_canting_deg,
        "sampled_optimal_M_stats_muB": {
            "mean": float(np.mean(m_flat)),
            "std": float(np.std(m_flat)),
            "min": float(np.min(m_flat)),
            "max": float(np.max(m_flat)),
        },
    }

    result = SpinPhononResult(
        phonon=ph,
        spin_mode="adiabatic_m",
        supercell_matrix=sc_mat_3x3,
        n_supercell_atoms=n_sc,
        n_primitive_atoms=len(ph.primitive),
        n_displacements=len(snapshots),
        unitcell_spin_lengths_muB=uc_lengths,
        unitcell_spin_directions=uc_dirs,
        collinear_nosoc_symmetry_used=is_col,
        min_frequency_THz=min_freq,
        max_frequency_THz=max_freq,
        has_imaginary_modes=min_freq < -0.05,
        band_qpoints=band_qpoints,
        band_distances=band_distances,
        band_frequencies_THz=band_freqs,
        band_labels=band_labels,
        band_path_connections=band_conns,
        dos_frequencies_THz=dos_freq,
        dos_values=dos_val,
        diagnostics=diagnostics,
    )
    return result, collected_atoms


def compute_schur_longitudinal_blocks(
    predictor: SpinAwarePredictor,
    undisplaced_frame: Atoms,
    *,
    eig_floor: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact `H_MM`, `K`, and `Delta_Phi = K @ H_MM^{-1} @ K^T` via 2nd-order GPU autograd.

    Parameters
    ----------
    predictor:
        Loaded `SpinAwarePredictor` (`spin_length_as_node=True`).
    undisplaced_frame:
        Supercell `Atoms` at longitudinal spin equilibrium (`dE/dM_k = 0`).
    eig_floor:
        Minimum eigenvalue threshold (eV / mu_B^2) when inverting `H_MM`.

    Returns
    -------
    H_MM : np.ndarray, shape (N_active, N_active)
        Longitudinal spin Hessian `d^2 E / dM_k dM_l` in `eV / mu_B^2`.
    K_mat : np.ndarray, shape (3 * N_sc, N_active)
        Spin-lattice cross-Hessian `d^2 E / dR_{i,alpha} dM_k` in `eV / (A * mu_B)`.
    delta_phi : np.ndarray, shape (N_sc, N_sc, 3, 3)
        Positive-semidefinite longitudinal magnetovolume softening correction
        `Delta_Phi` such that `Phi_adiabatic = Phi_clamped - Delta_Phi`.
    """
    from nequip.data import AtomicDataDict

    n_sc = len(undisplaced_frame)
    unit_dirs = np.asarray(undisplaced_frame.get_initial_magnetic_moments(), dtype=np.float64).reshape(n_sc, 3)
    active_idx = np.where(np.linalg.norm(unit_dirs, axis=1) > 1e-10)[0]
    n_act = len(active_idx)
    if n_act == 0 or not predictor.spin_length_as_node:
        return (
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((3 * n_sc, 0), dtype=np.float64),
            np.zeros((n_sc, n_sc, 3, 3), dtype=np.float64),
        )

    base_data = predictor.calculator._prepare_model_data(undisplaced_frame)
    # Remove any cached edge geometry so `ecore` dynamically differentiates `edge_vectors` wrt `pos`
    for geom_key in (AtomicDataDict.EDGE_VECTORS_KEY, AtomicDataDict.EDGE_LENGTH_KEY):
        base_data.pop(geom_key, None)

    ecore, e_scale = predictor.unwrap_energy_core()
    len_unit = float(predictor.calculator.length_units_to_A)
    spin_unit = float(predictor.calculator.spin_units_to_ub)

    pos = base_data[AtomicDataDict.POSITIONS_KEY].detach().clone().requires_grad_(True)
    sl = base_data[AtomicDataDict.SPIN_LENGTH_KEY].detach().clone().requires_grad_(True)
    run_data = dict(base_data)
    run_data[AtomicDataDict.POSITIONS_KEY] = pos
    run_data[AtomicDataDict.SPIN_LENGTH_KEY] = sl

    with torch.enable_grad():
        out = ecore(run_data)
        e_tot = out[AtomicDataDict.TOTAL_ENERGY_KEY].sum() * e_scale
        g_sl = torch.autograd.grad([e_tot], [sl], create_graph=True)[0].reshape(-1)

        H_full = np.zeros((n_act, n_act), dtype=np.float64)
        K_mat = np.zeros((3 * n_sc, n_act), dtype=np.float64)
        for c_idx, atom_k in enumerate(active_idx):
            retain = c_idx < (n_act - 1)
            h_col, k_col = torch.autograd.grad(
                [g_sl[int(atom_k)]],
                [sl, pos],
                retain_graph=retain,
            )
            H_full[:, c_idx] = (
                h_col.detach().cpu().numpy().reshape(-1)[active_idx].astype(np.float64)
                / (spin_unit * spin_unit)
            )
            K_mat[:, c_idx] = (
                k_col.detach().cpu().numpy().reshape(3 * n_sc).astype(np.float64)
                / (spin_unit * len_unit)
            )

    H_sym = 0.5 * (H_full + H_full.T)
    eigvals, eigvecs = np.linalg.eigh(H_sym)
    inv_eigvals = np.where(eigvals > eig_floor, 1.0 / np.maximum(eigvals, eig_floor), 0.0)
    H_inv = (eigvecs * inv_eigvals[None, :]) @ eigvecs.T

    delta_flat = K_mat @ H_inv @ K_mat.T
    delta_flat = 0.5 * (delta_flat + delta_flat.T)
    delta_phi = delta_flat.reshape(n_sc, 3, n_sc, 3).transpose(0, 2, 1, 3)
    return H_sym, K_mat, delta_phi


def _sample_haar_unit_vectors(n_samples: int, n_atoms: int, seed: int) -> np.ndarray:
    """Generate `(n_samples, n_atoms, 3)` isotropic unit spin vectors on S^2 with antithetic pairing."""
    rng = np.random.default_rng(seed)
    half = (n_samples + 1) // 2
    raw = rng.standard_normal((half, n_atoms, 3))
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    u_pos = raw / norms
    # Antithetic shuffle across sites (randomizing local dot products while balancing net magnetization)
    u_anti = np.empty_like(u_pos)
    for m in range(half):
        # Orthogonal reflection / sign-alternating pair so <s_i . s_j> variance shrinks rapidly
        perm_signs = rng.choice([-1.0, 1.0], size=(n_atoms, 1))
        u_anti[m] = u_pos[m] * perm_signs
    paired = np.concatenate([u_pos, u_anti], axis=0)[:n_samples]
    return paired


@dataclass
class SpinPhononResult:
    """Container for spin-coupled Phonopy calculation outputs and diagnostics."""

    phonon: phonopy.Phonopy
    spin_mode: SpinPhononMode
    supercell_matrix: np.ndarray
    n_supercell_atoms: int
    n_primitive_atoms: int
    n_displacements: int
    unitcell_spin_lengths_muB: np.ndarray
    unitcell_spin_directions: np.ndarray
    collinear_nosoc_symmetry_used: bool
    min_frequency_THz: float
    max_frequency_THz: float
    has_imaginary_modes: bool
    band_qpoints: List[np.ndarray]
    band_distances: List[np.ndarray]
    band_frequencies_THz: List[np.ndarray]
    band_labels: List[str]
    band_path_connections: List[bool]
    dos_frequencies_THz: np.ndarray
    dos_values: np.ndarray
    diagnostics: Dict[str, Any]

    def evaluate_qpath(self, qpoints_segments: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Evaluate phonon frequencies (THz) along custom segments of reduced q-points."""
        freqs_out: List[np.ndarray] = []
        for seg in qpoints_segments:
            q_arr = np.asarray(seg, dtype=np.float64)
            self.phonon.run_qpoints(q_arr)
            freqs_out.append(np.array(self.phonon.qpoints.frequencies, dtype=np.float64))
        return freqs_out


def compute_spin_phonons(
    predictor: SpinAwarePredictor,
    structure: Union[Atoms, str],
    magmoms: Optional[Any] = None,
    *,
    directions: Optional[Any] = None,
    spin_lengths: Optional[Any] = None,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    mode: MagmomMode = "auto",
    spin_mode: SpinPhononMode = "adiabatic_m",
    supercell_matrix: Sequence[int] = (3, 3, 3),
    primitive_matrix: Any = "auto",
    displacement: float = 0.01,
    is_plusminus: bool = True,
    relax_initial_m: Optional[bool] = None,
    nosoc_symmetry: bool = True,
    n_spin_samples: int = 16,
    dlm_relax_m: bool = False,
    rng_seed: int = 20261212,
    mesh: Sequence[int] = (24, 24, 24),
    symmetrize_fc: bool = True,
) -> SpinPhononResult:
    """Compute spin-state-dependent phonon dispersions and DOS using `V1-SpinAware` + `Phonopy`.

    Parameters
    ----------
    predictor:
        Initialized `SpinAwarePredictor`.
    structure:
        Unit cell `ase.Atoms` or structure path.
    magmoms / directions / spin_lengths:
        Target magnetic state (e.g. `magmoms=[2.235, 2.235]` for FM, `[2.235, -2.235]`
        for AFM, `'nm'` for nonmagnetic, or `directions='fm', spin_lengths=1.6`).
        For `paramagnetic_dlm`, `spin_lengths` (or scalar `magmoms`) specifies the
        local moment magnitude `M_PM` in mu_B.
    spin_mode:
        - `'clamped'`: fixed `(s_hat, M)` during atomic displacements
        - `'adiabatic_m'`: relax `{M_k}` to `dE/dM_k = 0` at every displaced supercell
        - `'schur_m'`: analytical `Phi_clamped - K @ H_MM^{-1} @ K^T` via 2nd-order GPU autograd
        - `'paramagnetic_dlm'`: spin-space-averaged disordered local moments (`T > T_C`)
    supercell_matrix:
        3-element diagonal `(nx, ny, nz)` or 3x3 integer supercell matrix.
    primitive_matrix:
        `'auto'` (recommended: automatically selects 1-atom primitive cell for BCC FM/PM/NM
        and 2-atom B2 magnetic primitive cell for BCC AFM) or `'P'` / 3x3 matrix.
    displacement:
        Finite atomic displacement amplitude in Angstrom (default `0.01`).
    is_plusminus:
        Use central `±displacement` differences (recommended `True` for high accuracy).
    relax_initial_m:
        Whether to relax unit-cell `spin_length` to `dE/dM_i = 0` before phonon
        displacements. Defaults to `True` for `'adiabatic_m'` and `'schur_m'`,
        and `False` for `'clamped'` and `'paramagnetic_dlm'`.
    """
    if spin_mode not in ("clamped", "adiabatic_m", "schur_m", "paramagnetic_dlm"):
        raise ValueError(f"Unsupported spin_mode={spin_mode!r}")

    unit_atoms = predictor.load_structure(structure)
    n_uc = len(unit_atoms)

    if spin_mode == "paramagnetic_dlm":
        if spin_lengths is not None:
            _, uc_lengths = prepare_magmoms(n_uc, directions="fm", spin_lengths=spin_lengths, axis=axis)
        elif magmoms is not None:
            _, uc_lengths = prepare_magmoms(n_uc, magmoms, axis=axis, mode=mode)
        else:
            raise ValueError("For `paramagnetic_dlm`, specify local moment magnitude via `spin_lengths` or `magmoms`.")
        if np.all(uc_lengths <= 1e-10):
            raise ValueError("`paramagnetic_dlm` requires positive local moment magnitudes M > 0 (use `clamped` + `'nm'` for M=0).")
        uc_dirs = np.zeros((n_uc, 3), dtype=np.float64)
    else:
        uc_dirs, uc_lengths = prepare_magmoms(
            n_uc,
            magmoms,
            directions=directions,
            spin_lengths=spin_lengths,
            axis=axis,
            mode=mode,
        )

    if relax_initial_m is None:
        relax_initial_m = spin_mode in ("adiabatic_m", "schur_m")

    diagnostics: Dict[str, Any] = {"spin_mode": spin_mode}

    if relax_initial_m and spin_mode != "paramagnetic_dlm":
        uc_probe = unit_atoms.copy()
        uc_probe.arrays.pop("initial_magmoms", None)
        uc_probe.arrays.pop("spin_length", None)
        uc_probe.set_initial_magnetic_moments(uc_dirs)
        uc_probe.set_array("spin_length", uc_lengths)
        uc_lengths, e_uc_opt, max_g_uc, n_ev_uc = relax_supercell_spin_lengths(predictor, uc_probe)
        diagnostics["initial_m_relax"] = {
            "relaxed_spin_lengths_muB": uc_lengths.tolist(),
            "energy_per_atom_eV": e_uc_opt / n_uc,
            "max_grad_eV_per_muB": max_g_uc,
            "gpu_evals": n_ev_uc,
        }

    # Build PhonopyAtoms with exact Spin-Space-Group symmetry representation
    collinear_axis: Optional[np.ndarray] = None
    collinear_used = False
    if spin_mode == "paramagnetic_dlm":
        phonopy_mm = None
    else:
        is_col, col_ax, signed_m = _detect_collinear_representation(uc_dirs, uc_lengths)
        if nosoc_symmetry and is_col:
            collinear_used = True
            collinear_axis = col_ax
            phonopy_mm = signed_m  # None if all M == 0, else 1D signed array
        else:
            phonopy_mm = uc_dirs * uc_lengths[:, None]

    pa_unit = PhonopyAtoms(
        symbols=unit_atoms.get_chemical_symbols(),
        cell=unit_atoms.cell.array,
        scaled_positions=unit_atoms.get_scaled_positions(wrap=False),
        magnetic_moments=phonopy_mm,
    )

    sc_mat = np.asarray(supercell_matrix, dtype=int)
    if sc_mat.shape == (3,):
        sc_mat_arg: Any = sc_mat.tolist()
        sc_mat_3x3 = np.diag(sc_mat)
    elif sc_mat.shape == (3, 3):
        sc_mat_arg = sc_mat
        sc_mat_3x3 = sc_mat
    else:
        raise ValueError(f"`supercell_matrix` must have shape (3,) or (3, 3), got {sc_mat.shape}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = phonopy.Phonopy(
            pa_unit,
            supercell_matrix=sc_mat_arg,
            primitive_matrix=primitive_matrix,
        )
    ph.generate_displacements(distance=float(displacement), is_plusminus=bool(is_plusminus))
    disp_supercells = ph.supercells_with_displacements
    n_sc = len(ph.supercell)

    # --- Evaluate forces across displaced supercells according to `spin_mode` ---
    forces_set: List[np.ndarray] = []

    if spin_mode in ("clamped", "schur_m"):
        for sc in disp_supercells:
            ase_sc = _phonopy_sc_to_ase(sc, collinear_axis=collinear_axis)
            ase_sc.calc = predictor.calculator
            forces_set.append(np.array(ase_sc.get_forces(), dtype=np.float64, copy=True))

        ph.forces = forces_set
        ph.produce_force_constants()

        if spin_mode == "schur_m":
            ase_sc0 = _phonopy_sc_to_ase(ph.supercell, collinear_axis=collinear_axis)
            H_MM, K_mat, delta_phi = compute_schur_longitudinal_blocks(predictor, ase_sc0)
            phi_clamped = np.array(ph.force_constants, dtype=np.float64, copy=True)
            ph.force_constants = phi_clamped - delta_phi
            diagnostics["schur_m"] = {
                "H_MM_min_eig_eV_per_muB2": float(np.linalg.eigvalsh(H_MM).min()) if H_MM.size else 0.0,
                "H_MM_max_eig_eV_per_muB2": float(np.linalg.eigvalsh(H_MM).max()) if H_MM.size else 0.0,
                "max_abs_delta_phi_eV_per_A2": float(np.max(np.abs(delta_phi))),
                "K_frobenius_norm": float(np.linalg.norm(K_mat)),
            }

    elif spin_mode == "adiabatic_m":
        # Precompute undisplaced supercell H_MM^{-1} once so every displaced supercell
        # converges its Newton M-relaxation in 2-3 GPU evaluations (~50 ms)!
        ase_sc0 = _phonopy_sc_to_ase(ph.supercell, collinear_axis=collinear_axis)
        sc0_dirs = np.asarray(ase_sc0.get_initial_magnetic_moments(), dtype=np.float64).reshape(n_sc, 3)
        sc0_act = np.where(np.linalg.norm(sc0_dirs, axis=1) > 1e-10)[0]
        H_inv_sc0: Optional[np.ndarray] = None
        if len(sc0_act) > 0 and predictor.spin_length_as_node:
            ecore, e_scale = predictor.unwrap_energy_core()
            d_sc0 = predictor.calculator._prepare_model_data(ase_sc0)
            _, H_inv_sc0 = _compute_H_MM_on_graph(
                ecore,
                d_sc0,
                ase_sc0.arrays["spin_length"].astype(np.float64),
                sc0_act,
                e_scale,
                float(predictor.calculator.spin_units_to_ub),
            )

        max_inner_grad = 0.0
        total_inner_evals = 0
        max_delta_m = 0.0
        for sc in disp_supercells:
            ase_sc = _phonopy_sc_to_ase(sc, collinear_axis=collinear_axis)
            m_before = ase_sc.arrays["spin_length"].copy()
            m_opt, _, g_max, n_ev = relax_supercell_spin_lengths(
                predictor, ase_sc, precomputed_H_inv=H_inv_sc0
            )
            max_inner_grad = max(max_inner_grad, g_max)
            total_inner_evals += n_ev
            max_delta_m = max(max_delta_m, float(np.max(np.abs(m_opt - m_before))))
            ase_sc.set_array("spin_length", m_opt)
            ase_sc.calc = predictor.calculator
            forces_set.append(np.array(ase_sc.get_forces(), dtype=np.float64, copy=True))

        ph.forces = forces_set
        ph.produce_force_constants()
        diagnostics["adiabatic_m"] = {
            "total_inner_gpu_evals": total_inner_evals,
            "max_residual_dE_dM_eV_per_muB": max_inner_grad,
            "max_induced_delta_M_muB": max_delta_m,
        }

    elif spin_mode == "paramagnetic_dlm":
        if n_spin_samples < 2:
            raise ValueError("`n_spin_samples` must be >= 2 for `paramagnetic_dlm`")
        # Map unit-cell local moment lengths onto supercell sites via species / mean
        m_sc_template = np.full(n_sc, float(np.mean(uc_lengths)), dtype=np.float64)
        spin_dirs_samples = _sample_haar_unit_vectors(int(n_spin_samples), n_sc, int(rng_seed))

        ase_sc0_base = _phonopy_sc_to_ase(ph.supercell, collinear_axis=None)
        f0_samples: List[np.ndarray] = []
        m0_samples: List[np.ndarray] = []
        for s_idx in range(int(n_spin_samples)):
            sc0_m = ase_sc0_base.copy()
            sc0_m.set_initial_magnetic_moments(spin_dirs_samples[s_idx])
            sc0_m.set_array("spin_length", m_sc_template.copy())
            if dlm_relax_m:
                m_rel, _, _, _ = relax_supercell_spin_lengths(predictor, sc0_m)
                sc0_m.set_array("spin_length", m_rel)
                m0_samples.append(m_rel)
            else:
                m0_samples.append(m_sc_template.copy())
            sc0_m.calc = predictor.calculator
            f0_samples.append(np.array(sc0_m.get_forces(), dtype=np.float64, copy=True))

        for sc in disp_supercells:
            ase_disp_base = _phonopy_sc_to_ase(sc, collinear_axis=None)
            df_accum = np.zeros((n_sc, 3), dtype=np.float64)
            for s_idx in range(int(n_spin_samples)):
                sc_m = ase_disp_base.copy()
                sc_m.set_initial_magnetic_moments(spin_dirs_samples[s_idx])
                sc_m.set_array("spin_length", m0_samples[s_idx].copy())
                if dlm_relax_m:
                    m_rel_d, _, _, _ = relax_supercell_spin_lengths(predictor, sc_m)
                    sc_m.set_array("spin_length", m_rel_d)
                sc_m.calc = predictor.calculator
                f_disp = np.array(sc_m.get_forces(), dtype=np.float64, copy=True)
                # Control-variate subtraction eliminates O(1) random-spin exchange forces at u=0
                df_accum += (f_disp - f0_samples[s_idx])
            forces_set.append(df_accum / float(n_spin_samples))

        ph.forces = forces_set
        ph.produce_force_constants()
        all_m0 = np.concatenate(m0_samples)
        diagnostics["paramagnetic_dlm"] = {
            "n_spin_samples": int(n_spin_samples),
            "dlm_relax_m": bool(dlm_relax_m),
            "mean_local_moment_muB": float(np.mean(all_m0)),
            "std_local_moment_muB": float(np.std(all_m0)),
            "rms_undisplaced_exchange_force_removed_eV_A": float(
                np.sqrt(np.mean(np.stack(f0_samples) ** 2))
            ),
        }

    if symmetrize_fc:
        ph.symmetrize_force_constants()

    ph.auto_band_structure()
    bs = ph.band_structure
    band_qpoints = [np.array(q, dtype=np.float64) for q in bs.qpoints]
    band_distances = [np.array(d, dtype=np.float64) for d in bs.distances]
    band_freqs = [np.array(f, dtype=np.float64) for f in bs.frequencies]
    band_labels = list(bs.labels) if bs.labels is not None else []
    band_conns = [bool(c) for c in bs.path_connections] if getattr(bs, "path_connections", None) is not None else [True] * len(band_distances)

    ph.run_mesh(list(mesh))
    ph.run_total_dos()
    tdos = ph.total_dos
    dos_freq = np.array(tdos.frequency_points, dtype=np.float64)
    dos_val = np.array(tdos.dos, dtype=np.float64)

    all_band_f = np.concatenate([f.reshape(-1) for f in band_freqs])
    mesh_f = np.array(ph.mesh.frequencies, dtype=np.float64).reshape(-1)
    min_freq = float(min(all_band_f.min(), mesh_f.min()))
    max_freq = float(max(all_band_f.max(), mesh_f.max()))

    return SpinPhononResult(
        phonon=ph,
        spin_mode=spin_mode,
        supercell_matrix=sc_mat_3x3,
        n_supercell_atoms=n_sc,
        n_primitive_atoms=len(ph.primitive),
        n_displacements=len(disp_supercells),
        unitcell_spin_lengths_muB=uc_lengths,
        unitcell_spin_directions=uc_dirs,
        collinear_nosoc_symmetry_used=collinear_used,
        min_frequency_THz=min_freq,
        max_frequency_THz=max_freq,
        has_imaginary_modes=min_freq < -0.05,
        band_qpoints=band_qpoints,
        band_distances=band_distances,
        band_frequencies_THz=band_freqs,
        band_labels=band_labels,
        band_path_connections=band_conns,
        dos_frequencies_THz=dos_freq,
        dos_values=dos_val,
        diagnostics=diagnostics,
    )
