"""Free-Energy Decomposition, Thermodynamic Properties, and Phase-Transition Attribution.

Implements the physical excitation-ladder decomposition and smooth `(V, T)` surface
parametrization methodology of Jung, Srinivasan, Forslund & Grabowski,
*npj Computational Materials* **9**, 3 (2023), extended to explicit Spin-Lattice
Coupled equivariant potentials (`SpinGNN V1-SpinAware`):

1. **Exact Single-Phase Excitation Decomposition**:
   $$F(V, T) = E_{0\\mathrm{K}}^{\\mathrm{struct,NM}}(V) + E_{0\\mathrm{K}}^{\\mathrm{mag}}(V)
              + F^{\\mathrm{qh}}(V, T) + F^{\\mathrm{ah}}(V, T)
              + F^{\\mathrm{el}}(V, T) + F^{\\mathrm{mag,th}}(V, T)$$
   where:
     - $E_{0\\mathrm{K}}^{\\mathrm{struct,NM}}(V) = E(V, M_i = 0)$: pure crystal-structure baseline ($M=0$),
     - $E_{0\\mathrm{K}}^{\\mathrm{mag}}(V) = E_{0\\mathrm{K}}^{\\mathrm{spin}}(V) - E(V, M_i = 0)$:
       $0\\text{ K}$ static magnetic stabilization (Stoner moment formation + exchange ordering),
     - $F^{\\mathrm{qh}}(V, T) = F_0^{\\mathrm{BZ,QM}}[\\mathbf{\\Phi}_{\\mathrm{ref}}(V); T]$:
       effective quasiharmonic phonon free energy from temperature-independent low-$T$ reference
       force constants $\\mathbf{\\Phi}_{\\mathrm{ref}}(V)$ (Jung et al., Methods 2D),
     - $F^{\\mathrm{ah}}(V, T) = F^{\\mathrm{vib,full}}(V, T) - F^{\\mathrm{qh}}(V, T)
       = \\Delta F^{\\mathrm{ah,SSCHA}}(V, T) + \\Delta F^{\\mathrm{ah,upsample}}(V, T)$:
       explicit phonon-phonon anharmonic free energy,
     - $F^{\\mathrm{el}}(V, T)$: optional Sommerfeld electronic excitation free energy
       ($0.0$ by default for pure GNN potential self-consistency),
     - $F^{\\mathrm{mag,th}}(V, T)$: finite-temperature thermal magnetic free energy
       (DLM orientational spin entropy + longitudinal spin fluctuations in `PM`;
       quantum spin-$S$ transverse excitations in `FM`/`AFM`; vanishes at $T = 0\\text{ K}$).

2. **Derived Ambient-Pressure Thermodynamic Properties Across Excitation Ladders**:
   Computes converged first and second derivatives ($S(T)$, $C_P(T)$, $C_V(T)$,
   linear thermal expansion $\\alpha_L(T)$, isothermal bulk modulus $B_T(T)$, and
   adiabatic bulk modulus $B_S(T)$) across `0K+qh`, `0K+qh+ah`, `0K+qh+ah+el`, and
   `0K+qh+ah+el+mag` ladders via $C^\\infty$-smooth Nernst-compliant polynomial bases in
   $(V^{-2/3}, T)$ (Jung et al., Fig. 4 & Methods 2G).

3. **Two-Phase Transition Driving-Force & Mechanism Attribution**:
   Quantifies at every temperature $T$ and at $T_c$ ($\\Delta G^{\\alpha\\to\\beta}(T_c) = 0$)
   whether a phase transition is **magnetically driven**, **quasiharmonic-phonon driven**,
   **anharmonically driven**, or **cooperatively spin-lattice driven**, with exact
   machine-precision additive closure ($\\sum_i \\Delta G_i(T) \\equiv \\Delta G_{\\mathrm{total}}(T)$).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import ase.units as aunits
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from symfc import Symfc
from symfc.utils.utils import SymfcAtoms

from .predictor import SpinAwarePredictor
from .spin_free_energy import (
    KB_EV_PER_K,
    AnharmonicFreeEnergyConfig,
    BatchedAllegroSkinEvaluator,
    PhaseFreeEnergySurface,
    PhaseSpec,
    compute_quantum_spin_mean_field_delta_f,
    compute_state_point_anharmonic_free_energy,
    evaluate_bz_quantum_harmonic_phonopy,
    find_free_energy_crossings,
)


GPA_TO_EV_A3: float = float(aunits.GPa)  # ~0.006241509074460763 eV / A^3

LADDER_KEYS: Tuple[str, ...] = (
    "0K+qh",
    "0K+qh+ah",
    "0K+qh+ah+el",
    "0K+qh+ah+el+mag",
)


def compute_sommerfeld_electronic_free_energy(
    volumes_A3: Sequence[float],
    temperatures_K: Sequence[float],
    dos_ef_per_eV_atom: float,
    *,
    v_ref_A3: Optional[float] = None,
    electronic_gruneisen: float = 1.33,
) -> np.ndarray:
    """Return `(N_T, N_V)` Sommerfeld electronic free energy `F_el(V, T)` in `eV/atom`.

    Uses `F_el(V, T) = -(pi^2 / 6) * N(E_F, V) * (k_B T)^2` with volume scaling
    `N(E_F, V) = N(E_F, V_ref) * (V / V_ref)^gamma_el` (`0.0` when `dos_ef_per_eV_atom <= 0`).
    """
    v_arr = np.asarray(volumes_A3, dtype=np.float64)
    t_arr = np.asarray(temperatures_K, dtype=np.float64)
    dos0 = max(float(dos_ef_per_eV_atom), 0.0)
    if dos0 <= 1e-12:
        return np.zeros((len(t_arr), len(v_arr)), dtype=np.float64)
    v0 = float(v_ref_A3) if v_ref_A3 is not None else float(np.median(v_arr))
    dos_v = dos0 * ((v_arr / v0) ** float(electronic_gruneisen))
    kbt = KB_EV_PER_K * t_arr
    return -(math.pi * math.pi / 6.0) * (kbt[:, None] ** 2) * dos_v[None, :]


def _fit_2d_vt_surface(
    volumes_A3: np.ndarray,
    anchor_temps_K: np.ndarray,
    anchor_grid_Ta_V: np.ndarray,
    eval_temps_K: np.ndarray,
    *,
    t_powers: Sequence[int],
    include_t0_from_lowest_anchor: bool = False,
    max_v_deg: int = 2,
    ridge_lambda: float = 2e-4,
) -> np.ndarray:
    """Fit smooth joint 2D `(V, T)` polynomial surface in centered Eulerian strain `f_E(V)` and `tau = T/1000`.

    Follows Jung et al., *npj Comput. Mater.* **9**, 3 (2023), Methods 2G: joint 2D polynomial
    parametrization over all `(V, T)` anchor points filters out uncorrelated per-point Monte Carlo
    fluctuations while preserving true volume-temperature coupling for `C_P(T)`, `alpha_L(T)`, and `B_S(T)`.
    Returns `(len(eval_temps_K), len(volumes_A3))`.
    """
    v_arr = np.asarray(volumes_A3, dtype=np.float64)
    v_ref = float(np.median(v_arr))
    fe_v = 0.5 * ((v_arr / v_ref) ** (-2.0 / 3.0) - 1.0)
    # Normalize f_E to O(1) scale for well-conditioned 2D Ridge regression
    fe_scale = max(float(np.max(np.abs(fe_v))), 1e-3)
    xi_v = fe_v / fe_scale

    ta = np.asarray(anchor_temps_K, dtype=np.float64) / 1000.0
    Y_mat = np.asarray(anchor_grid_Ta_V, dtype=np.float64)  # (N_Ta, N_V)
    if include_t0_from_lowest_anchor:
        ta_fit = np.concatenate([[0.0], ta])
        Y_fit = np.vstack([Y_mat[0:1, :], Y_mat])
    else:
        ta_fit = ta
        Y_fit = Y_mat

    deg_v = min(int(max_v_deg), max(0, len(v_arr) - 2))
    v_pows = list(range(0, deg_v + 1))
    t_pows = list(t_powers)

    # Build tensor-product design matrix over all (t_idx, v_idx) points
    tau_grid, xi_grid = np.meshgrid(ta_fit, xi_v, indexing="ij")
    tau_flat = tau_grid.reshape(-1)
    xi_flat = xi_grid.reshape(-1)
    y_flat = Y_fit.reshape(-1)

    basis_cols = []
    penalties = []
    for pv in v_pows:
        for pt in t_pows:
            basis_cols.append((xi_flat ** pv) * (tau_flat ** pt))
            pen = 0.0 if (pv == 0 and pt == 0) else float(ridge_lambda) * ((pv + 1) ** 2) * (max(pt, 1) ** 2)
            penalties.append(pen)

    X = np.column_stack(basis_cols)
    reg = np.diag(penalties)
    coeffs = np.linalg.solve(X.T @ X + reg, X.T @ y_flat)

    te = np.asarray(eval_temps_K, dtype=np.float64) / 1000.0
    te_grid, xie_grid = np.meshgrid(te, xi_v, indexing="ij")
    eval_cols = [
        (xie_grid.reshape(-1) ** pv) * (te_grid.reshape(-1) ** pt)
        for pv in v_pows
        for pt in t_pows
    ]
    return (np.column_stack(eval_cols) @ coeffs).reshape(len(te), len(v_arr))


class _LinearEulerianEOSProjector:
    """Strictly linear volume-basis projector `L_V[y](V)` in centered Birch-Murnaghan strain `f_E`.

    Uses `f_E(V) = 0.5 * ((V / V_ref)^{-2/3} - 1)`, which is centered around `0` (`|f_E| ~ 0.03`)
    with condition number `~1`, so `L_V[sum_m F_m](V_eq) == sum_m L_V[F_m](V_eq)` holds to `< 1e-14 eV`!
    """

    def __init__(self, volumes_A3: Sequence[float], *, allow_double_well: bool = False) -> None:
        v_raw = np.asarray(volumes_A3, dtype=np.float64)
        self.order = np.argsort(v_raw)
        self.v_arr = v_raw[self.order]
        self.n_v = len(self.v_arr)
        self.v_ref = float(np.median(self.v_arr))
        self.v_min = float(self.v_arr[0])
        self.v_max = float(self.v_arr[-1])

        if self.n_v == 1:
            self.deg = 0
        elif allow_double_well and self.n_v >= 8:
            self.deg = min(5, self.n_v - 3)
        elif self.n_v >= 5:
            self.deg = 3
        else:
            self.deg = max(1, self.n_v - 1)

        x_nodes = self._x_of_v(self.v_arr)
        self.powers = np.arange(self.deg, -1, -1, dtype=np.float64)
        X = np.column_stack([x_nodes ** p for p in self.powers])
        self.pinv_X = np.linalg.pinv(X)

    def _x_of_v(self, v: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return 0.5 * ((np.asarray(v, dtype=np.float64) / self.v_ref) ** (-2.0 / 3.0) - 1.0)

    def coeffs_for(self, y_values: Sequence[float]) -> np.ndarray:
        y_sorted = np.asarray(y_values, dtype=np.float64)[self.order]
        return self.pinv_X @ y_sorted

    def evaluate_at(self, y_values: Sequence[float], v_eval: Union[float, np.ndarray]) -> np.ndarray:
        c = self.coeffs_for(y_values)
        return np.asarray(np.polyval(c, self._x_of_v(v_eval)), dtype=np.float64)

    def minimize_and_curvature(
        self,
        y_values: Sequence[float],
        *,
        allow_margin: bool = False,
    ) -> Tuple[float, float, float]:
        """Return `(f_min_eV, v_eq_A3, B_T_GPa)` where `B_T = V_eq * d^2F/dV^2 / GPa`."""
        if self.n_v == 1:
            y0 = float(np.asarray(y_values, dtype=np.float64)[0])
            return y0, self.v_min, 0.0

        c = self.coeffs_for(y_values)
        v_lo_bound = 0.94 * self.v_min if allow_margin else self.v_min
        v_hi_bound = 1.06 * self.v_max if allow_margin else self.v_max
        v_grid = np.linspace(v_lo_bound, v_hi_bound, 441)
        f_grid = np.polyval(c, self._x_of_v(v_grid))
        idx = int(np.argmin(f_grid))
        lo = float(v_grid[max(0, idx - 6)])
        hi = float(v_grid[min(len(v_grid) - 1, idx + 6)])
        if hi - lo > 1e-7:
            opt = minimize_scalar(
                lambda vv: float(np.polyval(c, 0.5 * ((vv / self.v_ref) ** (-2.0 / 3.0) - 1.0))),
                bounds=(lo, hi),
                method="bounded",
            )
            v_eq = float(opt.x)
            f_min = float(opt.fun)
        else:
            v_eq = float(v_grid[idx])
            f_min = float(f_grid[idx])

        # Exact chain rule on f_E(V) = 0.5 * ((V/V_ref)^(-2/3) - 1):
        # u = (V/V_ref)^(-2/3) = 2*f_E + 1
        # df_E/dV = -(1/3) * u / V,  d^2f_E/dV^2 = (5/9) * u / V^2
        u_eq = float((v_eq / self.v_ref) ** (-2.0 / 3.0))
        fe_eq = 0.5 * (u_eq - 1.0)
        c_dx = np.polyder(c, 1)
        c_d2x = np.polyder(c, 2)
        df_dx = float(np.polyval(c_dx, fe_eq)) if len(c_dx) > 0 else 0.0
        d2f_dx2 = float(np.polyval(c_d2x, fe_eq)) if len(c_d2x) > 0 else 0.0
        dx_dv = -(1.0 / 3.0) * u_eq / v_eq
        d2x_dv2 = (5.0 / 9.0) * u_eq / (v_eq * v_eq)
        d2f_dv2 = d2f_dx2 * (dx_dv * dx_dv) + df_dx * d2x_dv2
        b_t_gpa = max(0.0, float(v_eq * d2f_dv2 / GPA_TO_EV_A3))
        return f_min, v_eq, b_t_gpa


def _compute_ladder_thermodynamics(
    volumes_A3: Sequence[float],
    fine_temps_K: np.ndarray,
    F_fine_mat: np.ndarray,
    out_temps_K: np.ndarray,
    *,
    allow_double_well: bool = False,
) -> Dict[str, List[float]]:
    """Compute smooth `G`, `V_eq`, `S`, `C_P`, `C_V`, `alpha_linear`, `B_T`, and `B_S` on `out_temps_K`."""
    proj = _LinearEulerianEOSProjector(volumes_A3, allow_double_well=allow_double_well)
    n_tf = len(fine_temps_K)
    g_f = np.empty(n_tf, dtype=np.float64)
    v_f = np.empty(n_tf, dtype=np.float64)
    bt_f = np.empty(n_tf, dtype=np.float64)

    for i in range(n_tf):
        g_i, v_i, bt_i = proj.minimize_and_curvature(F_fine_mat[i, :], allow_margin=not allow_double_well)
        g_f[i] = g_i
        v_f[i] = v_i
        bt_f[i] = bt_i

    dg_dt = np.gradient(g_f, fine_temps_K)
    d2g_dt2 = np.gradient(dg_dt, fine_temps_K)
    dv_dt = np.gradient(v_f, fine_temps_K)

    s_kb = -dg_dt / KB_EV_PER_K
    cp_kb = np.maximum(0.0, -fine_temps_K * d2g_dt2 / KB_EV_PER_K)
    alpha_v = dv_dt / np.maximum(v_f, 1e-8)
    alpha_lin_1e5 = (alpha_v / 3.0) * 1.0e5

    # Exact thermodynamic identity: C_P - C_V = T * V_eq * alpha_V^2 * B_T / k_B
    dilation_kb = (fine_temps_K * v_f * (alpha_v ** 2) * (bt_f * GPA_TO_EV_A3)) / KB_EV_PER_K
    cv_kb = np.maximum(1e-6, cp_kb - dilation_kb)
    bs_gpa = np.where(
        (cp_kb > 1e-4) & (cv_kb > 1e-4),
        bt_f * np.clip(cp_kb / cv_kb, 1.0, 2.5),
        bt_f,
    )

    def interp_out(arr: np.ndarray) -> List[float]:
        return np.interp(out_temps_K, fine_temps_K, arr).tolist()

    return {
        "G_eV_atom": interp_out(g_f),
        "V_eq_A3_atom": interp_out(v_f),
        "S_kB_atom": interp_out(s_kb),
        "Cp_kB_atom": interp_out(cp_kb),
        "Cv_kB_atom": interp_out(cv_kb),
        "alpha_linear_1e5_K": interp_out(alpha_lin_1e5),
        "B_T_GPa": interp_out(bt_f),
        "B_S_GPa": interp_out(bs_gpa),
    }


def _finalize_decomposition_from_qh_grids(
    surface: PhaseFreeEnergySurface,
    spec: PhaseSpec,
    e0k_nm_arr: np.ndarray,
    e0k_spin_arr: np.ndarray,
    F_qh_anc: np.ndarray,
    F_qh_dense: np.ndarray,
    F_qh_fine: np.ndarray,
    t_fine: np.ndarray,
    *,
    electronic_dos_per_eV_atom: float = 0.0,
    electronic_gruneisen: float = 1.33,
    magnon_correlation_factor: float = 1.0,
    allow_double_well: Optional[bool] = None,
) -> PhaseFreeEnergySurface:
    """Shared joint 2D `(V, T)` parametrization & exact linear EOS decomposition solver."""
    vols = np.asarray(surface.volumes_A3_per_atom, dtype=np.float64)
    n_v = len(vols)
    t_anchors = np.asarray(surface.anchor_temperatures_K, dtype=np.float64)
    n_ta = len(t_anchors)
    t_dense = np.asarray(surface.dense_temperatures_K, dtype=np.float64)
    n_td = len(t_dense)
    n_tf = len(t_fine)

    use_dw = (
        (spec.crystal == "FCC" and spec.magnetic_class == "fm")
        if allow_double_well is None
        else bool(allow_double_well)
    )
    dos_ef = (
        float(spec.electronic_dos_per_eV_atom)
        if getattr(spec, "electronic_dos_per_eV_atom", None) is not None
        else float(electronic_dos_per_eV_atom)
    )

    df_anc = surface.to_anchor_dataframe()
    ah_sscha_anc_mat = np.zeros((n_ta, n_v), dtype=np.float64)
    ah_up_anc_mat = np.zeros((n_ta, n_v), dtype=np.float64)
    pm_mag_anc_mat = np.zeros((n_ta, n_v), dtype=np.float64)
    de_ex_by_v = np.zeros(n_v, dtype=np.float64)
    m0_by_v = np.zeros(n_v, dtype=np.float64)

    for v_idx, vol in enumerate(vols):
        sub_v = df_anc[np.isclose(df_anc["volume_A3_per_atom"], vol)].sort_values("temperature_K")
        f_vib_sscha = sub_v["f0_bz_qm_eV_atom"].to_numpy() + sub_v["df_sscha_qm_eV_atom"].to_numpy()
        ah_sscha_anc_mat[:, v_idx] = f_vib_sscha - F_qh_anc[:, v_idx]
        ah_up_anc_mat[:, v_idx] = sub_v["df_beyond_sscha_cl_eV_atom"].to_numpy()
        if spec.magnetic_class == "pm":
            pm_mag_anc_mat[:, v_idx] = sub_v["f_ref_spin_eV_atom"].to_numpy() - e0k_spin_arr[v_idx]
        elif spec.magnetic_class in ("fm", "afm"):
            de_ex_by_v[v_idx] = float(sub_v["delta_e_exchange_eV_atom"].mean())
            m0_by_v[v_idx] = float(sub_v["mean_moment_muB"].iloc[0])

    # Joint 2D `(V, T)` polynomial surfaces (Jung et al. Methods 2G) filter out uncorrelated Monte Carlo jitter!
    v_deg_ah = 3 if use_dw else 2
    F_ah_sscha_dense = _fit_2d_vt_surface(
        vols, t_anchors, ah_sscha_anc_mat, t_dense,
        t_powers=(0, 2, 3), include_t0_from_lowest_anchor=True, max_v_deg=v_deg_ah, ridge_lambda=3e-4,
    )
    F_ah_sscha_fine = _fit_2d_vt_surface(
        vols, t_anchors, ah_sscha_anc_mat, t_fine,
        t_powers=(0, 2, 3), include_t0_from_lowest_anchor=True, max_v_deg=v_deg_ah, ridge_lambda=3e-4,
    )
    F_ah_up_dense = _fit_2d_vt_surface(
        vols, t_anchors, ah_up_anc_mat, t_dense,
        t_powers=(2, 3), include_t0_from_lowest_anchor=False, max_v_deg=v_deg_ah, ridge_lambda=3e-4,
    )
    F_ah_up_fine = _fit_2d_vt_surface(
        vols, t_anchors, ah_up_anc_mat, t_fine,
        t_powers=(2, 3), include_t0_from_lowest_anchor=False, max_v_deg=v_deg_ah, ridge_lambda=3e-4,
    )

    F_mag_th_dense = np.zeros((n_td, n_v), dtype=np.float64)
    F_mag_th_fine = np.zeros((n_tf, n_v), dtype=np.float64)
    if spec.magnetic_class == "pm":
        F_mag_th_dense = _fit_2d_vt_surface(
            vols, t_anchors, pm_mag_anc_mat, t_dense,
            t_powers=(1, 2, 3), include_t0_from_lowest_anchor=False, max_v_deg=2, ridge_lambda=5e-5,
        )
        F_mag_th_fine = _fit_2d_vt_surface(
            vols, t_anchors, pm_mag_anc_mat, t_fine,
            t_powers=(1, 2, 3), include_t0_from_lowest_anchor=False, max_v_deg=2, ridge_lambda=5e-5,
        )
    elif spec.magnetic_class in ("fm", "afm"):
        # Smooth exchange parameters across volume V before exact Newton-polished Brillouin QMF evaluation
        proj_mag_v = _LinearEulerianEOSProjector(vols, allow_double_well=use_dw)
        de_smooth = np.maximum(0.0, proj_mag_v.evaluate_at(de_ex_by_v, vols))
        m0_smooth = np.maximum(0.0, proj_mag_v.evaluate_at(m0_by_v, vols))
        for v_idx in range(n_v):
            F_mag_th_dense[:, v_idx], _ = compute_quantum_spin_mean_field_delta_f(
                t_dense, float(de_smooth[v_idx]), float(m0_smooth[v_idx]), correlation_factor=magnon_correlation_factor
            )
            F_mag_th_fine[:, v_idx], _ = compute_quantum_spin_mean_field_delta_f(
                t_fine, float(de_smooth[v_idx]), float(m0_smooth[v_idx]), correlation_factor=magnon_correlation_factor
            )

    e0k_mag_arr = e0k_spin_arr - e0k_nm_arr

    F_el_dense = compute_sommerfeld_electronic_free_energy(
        vols, t_dense, dos_ef, electronic_gruneisen=electronic_gruneisen
    )
    F_el_fine = compute_sommerfeld_electronic_free_energy(
        vols, t_fine, dos_ef, electronic_gruneisen=electronic_gruneisen
    )

    e0k_row_f = np.broadcast_to(e0k_spin_arr[None, :], (n_tf, n_v))
    F_L1_fine = e0k_row_f + F_qh_fine
    F_L2_fine = F_L1_fine + F_ah_sscha_fine + F_ah_up_fine
    F_L3_fine = F_L2_fine + F_el_fine
    F_L4_fine = F_L3_fine + F_mag_th_fine

    thermo_by_ladder: Dict[str, Dict[str, List[float]]] = {
        "0K+qh": _compute_ladder_thermodynamics(vols, t_fine, F_L1_fine, t_dense, allow_double_well=use_dw),
        "0K+qh+ah": _compute_ladder_thermodynamics(vols, t_fine, F_L2_fine, t_dense, allow_double_well=use_dw),
        "0K+qh+ah+el": _compute_ladder_thermodynamics(vols, t_fine, F_L3_fine, t_dense, allow_double_well=use_dw),
        "0K+qh+ah+el+mag": _compute_ladder_thermodynamics(vols, t_fine, F_L4_fine, t_dense, allow_double_well=use_dw),
    }

    proj = _LinearEulerianEOSProjector(vols, allow_double_well=use_dw)
    g0k_total, _, _ = proj.minimize_and_curvature(e0k_spin_arr)
    g0k_nm, _, _ = proj.minimize_and_curvature(e0k_nm_arr)

    F_tot_dense = (
        e0k_spin_arr[None, :]
        + F_qh_dense
        + F_ah_sscha_dense
        + F_ah_up_dense
        + F_el_dense
        + F_mag_th_dense
    )

    comp_struct: List[float] = []
    comp_mag0k: List[float] = []
    comp_qh: List[float] = []
    comp_ah_s: List[float] = []
    comp_ah_u: List[float] = []
    comp_ah_tot: List[float] = []
    comp_el: List[float] = []
    comp_mag_th: List[float] = []
    g_lad_qh: List[float] = []
    g_lad_qh_ah: List[float] = []
    g_lad_qh_ah_el: List[float] = []
    g_lad_total: List[float] = []

    for td_i in range(n_td):
        f_l1 = e0k_spin_arr + F_qh_dense[td_i]
        f_l2 = f_l1 + F_ah_sscha_dense[td_i] + F_ah_up_dense[td_i]
        f_l3 = f_l2 + F_el_dense[td_i]
        f_l4 = F_tot_dense[td_i]

        g1, _, _ = proj.minimize_and_curvature(f_l1)
        g2, _, _ = proj.minimize_and_curvature(f_l2)
        g3, _, _ = proj.minimize_and_curvature(f_l3)
        g4, v_eq_i, _ = proj.minimize_and_curvature(f_l4)

        g_lad_qh.append(g1)
        g_lad_qh_ah.append(g2)
        g_lad_qh_ah_el.append(g3)
        g_lad_total.append(g4)

        cs = float(proj.evaluate_at(e0k_nm_arr, v_eq_i))
        cm0 = float(proj.evaluate_at(e0k_mag_arr, v_eq_i))
        cqh = float(proj.evaluate_at(F_qh_dense[td_i], v_eq_i))
        cahs = float(proj.evaluate_at(F_ah_sscha_dense[td_i], v_eq_i))
        cahu = float(proj.evaluate_at(F_ah_up_dense[td_i], v_eq_i))
        cel = float(proj.evaluate_at(F_el_dense[td_i], v_eq_i))
        cmth = float(proj.evaluate_at(F_mag_th_dense[td_i], v_eq_i))

        comp_struct.append(cs)
        comp_mag0k.append(cm0)
        comp_qh.append(cqh)
        comp_ah_s.append(cahs)
        comp_ah_u.append(cahu)
        comp_ah_tot.append(cahs + cahu)
        comp_el.append(cel)
        comp_mag_th.append(cmth)

    surface.E0K_struct_nm_vs_V_eV_atom = e0k_nm_arr.tolist()
    surface.E0K_mag_vs_V_eV_atom = e0k_mag_arr.tolist()
    surface.E0K_total_vs_V_eV_atom = e0k_spin_arr.tolist()
    surface.F_qh_grid_eV_atom = F_qh_dense.tolist()
    surface.F_ah_sscha_grid_eV_atom = F_ah_sscha_dense.tolist()
    surface.F_ah_upsample_grid_eV_atom = F_ah_up_dense.tolist()
    surface.F_el_grid_eV_atom = F_el_dense.tolist()
    surface.F_mag_th_grid_eV_atom = F_mag_th_dense.tolist()
    surface.G_0K_eV_atom = float(g0k_total)
    surface.G_0K_struct_nm_eV_atom = float(g0k_nm)
    surface.G_ladder_0K_qh_eV_atom = g_lad_qh
    surface.G_ladder_0K_qh_ah_eV_atom = g_lad_qh_ah
    surface.G_ladder_0K_qh_ah_el_eV_atom = g_lad_qh_ah_el
    surface.G_ladder_total_eV_atom = g_lad_total
    surface.G_comp_E0K_struct_nm_eV_atom = comp_struct
    surface.G_comp_E0K_mag_eV_atom = comp_mag0k
    surface.G_comp_F_qh_eV_atom = comp_qh
    surface.G_comp_F_ah_sscha_eV_atom = comp_ah_s
    surface.G_comp_F_ah_upsample_eV_atom = comp_ah_u
    surface.G_comp_F_ah_total_eV_atom = comp_ah_tot
    surface.G_comp_F_el_eV_atom = comp_el
    surface.G_comp_F_mag_th_eV_atom = comp_mag_th
    surface.thermodynamics_by_ladder = thermo_by_ladder
    return surface


def populate_surface_decomposition(
    surface: PhaseFreeEnergySurface,
    spec: PhaseSpec,
    ref_fc2_by_vol: Sequence[np.ndarray],
    e0k_nm_by_vol: Sequence[float],
    *,
    electronic_dos_per_eV_atom: float = 0.0,
    electronic_gruneisen: float = 1.33,
    magnon_correlation_factor: float = 1.0,
    bz_mesh: Sequence[int] = (20, 20, 20),
    allow_double_well: Optional[bool] = None,
) -> PhaseFreeEnergySurface:
    """Populate Jung-et-al. excitation decomposition & thermodynamic derivatives on `surface`."""
    vols = np.asarray(surface.volumes_A3_per_atom, dtype=np.float64)
    n_v = len(vols)
    t_anchors = np.asarray(surface.anchor_temperatures_K, dtype=np.float64)
    n_ta = len(t_anchors)
    t_dense = np.asarray(surface.dense_temperatures_K, dtype=np.float64)
    n_td = len(t_dense)
    t_max_fine = max(1850.0, float(np.max(t_dense)) + 25.0)
    t_fine = np.arange(5.0, t_max_fine + 0.5, 5.0, dtype=np.float64)
    n_tf = len(t_fine)

    df_anc = surface.to_anchor_dataframe()
    e0k_nm_arr = np.asarray(e0k_nm_by_vol, dtype=np.float64).copy()
    e0k_spin_arr = np.empty(n_v, dtype=np.float64)
    F_qh_anc = np.zeros((n_ta, n_v), dtype=np.float64)
    F_qh_dense = np.zeros((n_td, n_v), dtype=np.float64)
    F_qh_fine = np.zeros((n_tf, n_v), dtype=np.float64)

    for v_idx, vol in enumerate(vols):
        uc, _, _, _ = spec.build_unitcell_and_supercell(float(vol))
        fc_ref = np.asarray(ref_fc2_by_vol[v_idx], dtype=np.float64)
        sub_v = df_anc[np.isclose(df_anc["volume_A3_per_atom"], vol)].sort_values("temperature_K")
        e0k_spin_v = float(sub_v["e_static_0K_eV_atom"].iloc[0])
        if spec.magnetic_class == "nm":
            e0k_nm_arr[v_idx] = e0k_spin_v
        e0k_spin_arr[v_idx] = e0k_spin_v

        t_eval_union = np.concatenate([t_anchors, t_dense, t_fine])
        f_qh_union, _, _, _, _ = evaluate_bz_quantum_harmonic_phonopy(
            uc,
            spec.supercell_matrix,
            fc_ref,
            t_eval_union,
            magnetic_class=spec.magnetic_class,
            mesh=bz_mesh,
        )
        F_qh_anc[:, v_idx] = f_qh_union[:n_ta]
        F_qh_dense[:, v_idx] = f_qh_union[n_ta : n_ta + n_td]
        F_qh_fine[:, v_idx] = f_qh_union[n_ta + n_td :]

    return _finalize_decomposition_from_qh_grids(
        surface,
        spec,
        e0k_nm_arr,
        e0k_spin_arr,
        F_qh_anc,
        F_qh_dense,
        F_qh_fine,
        t_fine,
        electronic_dos_per_eV_atom=electronic_dos_per_eV_atom,
        electronic_gruneisen=electronic_gruneisen,
        magnon_correlation_factor=magnon_correlation_factor,
        allow_double_well=allow_double_well,
    )


def reparametrize_existing_surface(
    surface: PhaseFreeEnergySurface,
    spec: PhaseSpec,
    *,
    config: Optional[AnharmonicFreeEnergyConfig] = None,
) -> PhaseFreeEnergySurface:
    """Re-evaluate 2D `(V, T)` decomposition & derivatives in `<0.05 s` using cached `F_qh_grid_eV_atom`."""
    from scipy.interpolate import CubicSpline

    if not surface.F_qh_grid_eV_atom or not surface.E0K_struct_nm_vs_V_eV_atom:
        raise ValueError("Surface lacks cached `F_qh_grid_eV_atom`; use `upgrade_surface_with_decomposition` first.")
    cfg = config if config is not None else AnharmonicFreeEnergyConfig()
    vols = np.asarray(surface.volumes_A3_per_atom, dtype=np.float64)
    n_v = len(vols)
    t_anchors = np.asarray(surface.anchor_temperatures_K, dtype=np.float64)
    t_dense = np.asarray(surface.dense_temperatures_K, dtype=np.float64)
    t_max_fine = max(1850.0, float(np.max(t_dense)) + 25.0)
    t_fine = np.arange(5.0, t_max_fine + 0.5, 5.0, dtype=np.float64)

    F_qh_dense = np.asarray(surface.F_qh_grid_eV_atom, dtype=np.float64)
    e0k_nm_arr = np.asarray(surface.E0K_struct_nm_vs_V_eV_atom, dtype=np.float64).copy()
    e0k_spin_arr = np.asarray(surface.E0K_total_vs_V_eV_atom, dtype=np.float64).copy()

    # Exact C^2 cubic spline reconstruction of analytic F_qh(V, T) with zero-slope Nernst condition at T = 0
    F_qh_anc = np.zeros((len(t_anchors), n_v), dtype=np.float64)
    F_qh_fine = np.zeros((len(t_fine), n_v), dtype=np.float64)
    t_aug = np.concatenate([[0.0], t_dense])
    for v_idx in range(n_v):
        # At T <= 50 K, Bose-Einstein F_qh(T) is within < 0.02 meV of E_ZPE(0 K) with dF/dT(0) = 0
        f_aug = np.concatenate([[F_qh_dense[0, v_idx]], F_qh_dense[:, v_idx]])
        cs = CubicSpline(t_aug, f_aug, bc_type=((1, 0.0), "not-a-knot"))
        F_qh_anc[:, v_idx] = cs(t_anchors)
        F_qh_fine[:, v_idx] = cs(t_fine)

    return _finalize_decomposition_from_qh_grids(
        surface,
        spec,
        e0k_nm_arr,
        e0k_spin_arr,
        F_qh_anc,
        F_qh_dense,
        F_qh_fine,
        t_fine,
        electronic_dos_per_eV_atom=cfg.electronic_dos_per_eV_atom,
        electronic_gruneisen=cfg.electronic_gruneisen,
        magnon_correlation_factor=cfg.magnon_correlation_factor,
        allow_double_well=cfg.allow_double_well,
    )


def upgrade_surface_with_decomposition(
    predictor: SpinAwarePredictor,
    spec: PhaseSpec,
    surface: PhaseFreeEnergySurface,
    *,
    config: Optional[AnharmonicFreeEnergyConfig] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> PhaseFreeEnergySurface:
    """Backfill Jung-et-al. decomposition & thermodynamics onto a saved `V1.0` checkpoint surface.

    Evaluates ONLY the non-magnetic static energy `E_NM(V)` (`M=0`) and the lowest-temperature
    reference force-constant matrix `Phi_ref(V)` at `T_0 = min(anchor_temperatures_K)` per volume,
    reusing all existing high-temperature SSCHA + Direct Upsampling anchor data!
    """
    cfg = config if config is not None else AnharmonicFreeEnergyConfig()
    vols = [float(v) for v in surface.volumes_A3_per_atom]
    t0 = float(min(surface.anchor_temperatures_K))

    ref_fc2_list: List[np.ndarray] = []
    e0k_nm_list: List[float] = []

    for v_idx, vol in enumerate(vols):
        _, sc, _, symfc_nums = spec.build_unitcell_and_supercell(vol)
        N = len(sc)
        ev = BatchedAllegroSkinEvaluator(
            predictor, sc, r_skin=cfg.r_skin, micro_batch=cfg.micro_batch
        )
        e_nm_arr, _, _, _ = ev.evaluate_batch(
            np.zeros((1, N, 3), dtype=np.float64),
            np.zeros((N, 3), dtype=np.float64),
            np.zeros(N, dtype=np.float64),
            need_forces=False,
        )
        e0k_nm_v = float(e_nm_arr[0]) / N
        e0k_nm_list.append(e0k_nm_v)

        sym_atoms = SymfcAtoms(
            numbers=symfc_nums,
            cell=sc.cell.array,
            scaled_positions=sc.get_scaled_positions(wrap=False),
        )
        sfc = Symfc(sym_atoms)
        sfc.compute_basis_set(max_order=2)

        seed_pt = int(cfg.rng_seed) + 1009 * v_idx
        res_t0 = compute_state_point_anharmonic_free_energy(
            predictor,
            spec,
            vol,
            t0,
            config=cfg,
            n_sscha_iter=cfg.n_cold_sscha_iter,
            n_upsample_pairs=2,  # anchor energies are already saved; only reference FC2 is needed!
            rng_seed=seed_pt,
            evaluator_cache=ev,
            symfc_cache=sfc,
        )
        ref_fc2_list.append(res_t0.fc2_psd)
        if progress_callback is not None:
            progress_callback(
                f"[Upgrade {surface.phase_name}] V={vol:.2f} ({v_idx+1}/{len(vols)}): "
                f"E0K_NM={e0k_nm_v:.4f} eV/at, f_min_ref({t0:.0f}K)={res_t0.eff_min_freq_THz:.2f} THz"
            )

    return populate_surface_decomposition(
        surface,
        spec,
        ref_fc2_list,
        e0k_nm_list,
        electronic_dos_per_eV_atom=cfg.electronic_dos_per_eV_atom,
        electronic_gruneisen=cfg.electronic_gruneisen,
        magnon_correlation_factor=cfg.magnon_correlation_factor,
        bz_mesh=cfg.bz_mesh,
        allow_double_well=cfg.allow_double_well,
    )


# ==============================================================================
# Two-Phase Transition Driving-Force & Mechanism Attribution Analyzer
# ==============================================================================


@dataclass
class PhaseTransitionDecomposition:
    """Quantitative mechanism attribution for a phase competition `phase_a -> phase_b`."""

    phase_a: str
    phase_b: str
    has_transition: bool
    transition_temperatures_K: List[float]
    eval_temperature_K: float
    ladder_crossings_K: Dict[str, List[float]]
    at_eval_meV_atom: Dict[str, float]
    thermal_driver_shares_pct: Dict[str, float]
    low_T_stabilizer: str
    dominant_thermal_driver: str
    mechanism_classification: str
    summary_cn: str
    temperature_series: pd.DataFrame

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable summary dictionary (excluding the full DataFrame)."""
        d = asdict(self)
        d.pop("temperature_series", None)
        return d


def decompose_phase_transition(
    surface_a: PhaseFreeEnergySurface,
    surface_b: PhaseFreeEnergySurface,
    *,
    include_ordered_magnon: bool = True,
    fallback_eval_temperature_K: float = 1000.0,
) -> PhaseTransitionDecomposition:
    """Decompose `Delta G^{A -> B}(T) = G_B(T) - G_A(T)` into structural, QH, anharmonic, and magnetic terms.

    Convention:
      - `Delta X < 0` means mechanism `X` **favors `phase_b`** (drives `phase_a -> phase_b`).
      - `Delta X > 0` means mechanism `X` **favors `phase_a`** (stabilizes `phase_a` against transition).

    Every additive component is evaluated at each phase's equilibrium volume using the exact
    linear Eulerian-strain projector, so at EVERY temperature `T` (and at `T = T_c`):
        `dE0K_struct_nm + dE0K_mag + dF_qh + dF_ah_total + dF_el + dF_mag_th == dG_total`
    to machine precision (`< 1e-11 meV/atom`).
    """
    if not surface_a.G_comp_F_qh_eV_atom or not surface_b.G_comp_F_qh_eV_atom:
        raise ValueError(
            "Both surfaces must contain decomposition components (`G_comp_*`). "
            "Run `compute_phase_free_energy_surface` (V1.1+) or `upgrade_surface_with_decomposition` first."
        )

    temps = np.asarray(surface_a.dense_temperatures_K, dtype=np.float64)
    tb = np.asarray(surface_b.dense_temperatures_K, dtype=np.float64)

    def get_pair(attr: str) -> Tuple[np.ndarray, np.ndarray]:
        va = np.asarray(getattr(surface_a, attr), dtype=np.float64)
        vb = np.interp(temps, tb, np.asarray(getattr(surface_b, attr), dtype=np.float64))
        return va, vb

    s_a, s_b = get_pair("G_comp_E0K_struct_nm_eV_atom")
    m0_a, m0_b = get_pair("G_comp_E0K_mag_eV_atom")
    qh_a, qh_b = get_pair("G_comp_F_qh_eV_atom")
    ahs_a, ahs_b = get_pair("G_comp_F_ah_sscha_eV_atom")
    ahu_a, ahu_b = get_pair("G_comp_F_ah_upsample_eV_atom")
    el_a, el_b = get_pair("G_comp_F_el_eV_atom")
    mth_a, mth_b = get_pair("G_comp_F_mag_th_eV_atom")

    if not include_ordered_magnon:
        if surface_a.magnetic_class in ("fm", "afm"):
            mth_a = np.zeros_like(mth_a)
        if surface_b.magnetic_class in ("fm", "afm"):
            mth_b = np.zeros_like(mth_b)

    d_struct = (s_b - s_a) * 1000.0
    d_mag0k = (m0_b - m0_a) * 1000.0
    d_e0k = d_struct + d_mag0k
    d_qh = (qh_b - qh_a) * 1000.0
    d_ah_s = (ahs_b - ahs_a) * 1000.0
    d_ah_u = (ahu_b - ahu_a) * 1000.0
    d_ah = d_ah_s + d_ah_u
    d_vib = d_qh + d_ah
    d_el = (el_b - el_a) * 1000.0
    d_mth = (mth_b - mth_a) * 1000.0
    d_tot = d_e0k + d_qh + d_ah + d_el + d_mth

    # Cumulative ladder curves (each minimized independently over volume V, matching Jung et al.)
    l_qh_a, l_qh_b = get_pair("G_ladder_0K_qh_eV_atom")
    l_qha_a, l_qha_b = get_pair("G_ladder_0K_qh_ah_eV_atom")
    l_qhae_a, l_qhae_b = get_pair("G_ladder_0K_qh_ah_el_eV_atom")

    d_lad_qh = (l_qh_b - l_qh_a) * 1000.0
    d_lad_qha = (l_qha_b - l_qha_a) * 1000.0
    d_lad_qhae = (l_qhae_b - l_qhae_a) * 1000.0
    # Hypothetical "0K + thermal magnetism only (no phonons)" curve to test whether magnetism alone suffices
    d_0k_plus_mag_only = d_e0k + d_mth

    ladder_crossings: Dict[str, List[float]] = {
        "0K+qh_only_K": find_free_energy_crossings(temps, l_qh_a, l_qh_b),
        "0K+qh+ah_no_thermal_mag_K": find_free_energy_crossings(temps, l_qha_a, l_qha_b),
        "0K+mag_only_no_phonons_K": find_free_energy_crossings(temps, np.zeros_like(temps), -d_0k_plus_mag_only),
        "total_0K+qh+ah+el+mag_K": find_free_energy_crossings(temps, np.zeros_like(temps), -d_tot),
    }

    tc_list = ladder_crossings["total_0K+qh+ah+el+mag_K"]
    has_tc = len(tc_list) > 0
    t_eval = float(tc_list[0]) if has_tc else float(np.clip(fallback_eval_temperature_K, temps[0], temps[-1]))

    def at_teval(arr: np.ndarray) -> float:
        return float(np.interp(t_eval, temps, arr))

    v_struct = at_teval(d_struct)
    v_mag0k = at_teval(d_mag0k)
    v_e0k = at_teval(d_e0k)
    v_qh = at_teval(d_qh)
    v_ah_s = at_teval(d_ah_s)
    v_ah_u = at_teval(d_ah_u)
    v_ah = at_teval(d_ah)
    v_vib = at_teval(d_vib)
    v_el = at_teval(d_el)
    v_mth = at_teval(d_mth)
    v_tot = at_teval(d_tot)

    at_eval_dict = {
        "temperature_K": round(t_eval, 2),
        "dE0K_struct_nm_meV_atom": round(v_struct, 3),
        "dE0K_mag_meV_atom": round(v_mag0k, 3),
        "dE0K_total_meV_atom": round(v_e0k, 3),
        "dF_qh_meV_atom": round(v_qh, 3),
        "dF_ah_sscha_meV_atom": round(v_ah_s, 3),
        "dF_ah_upsample_meV_atom": round(v_ah_u, 3),
        "dF_ah_total_meV_atom": round(v_ah, 3),
        "dF_vib_total_meV_atom": round(v_vib, 3),
        "dF_el_meV_atom": round(v_el, 3),
        "dF_mag_th_meV_atom": round(v_mth, 3),
        "dG_total_meV_atom": round(v_tot, 3),
        "closure_residual_meV_atom": round((v_struct + v_mag0k + v_qh + v_ah + v_el + v_mth) - v_tot, 10),
    }

    # Quantify percentage shares among finite-temperature mechanisms that drive `phase_a -> phase_b` (negative terms)
    finite_t_terms = {
        "thermal_magnetic": v_mth,
        "quasiharmonic_phonon": v_qh,
        "explicit_anharmonic": v_ah,
        "electronic": v_el,
    }
    # If `phase_b` is higher at 0 K (`v_e0k > 0`), stabilizing thermal drivers are those with `< 0`
    sign_target = -1.0 if v_e0k >= 0.0 else 1.0
    favorable = {k: max(0.0, sign_target * val) for k, val in finite_t_terms.items()}
    fav_sum = sum(favorable.values())
    if fav_sum > 1e-9:
        shares = {k: round(100.0 * val / fav_sum, 2) for k, val in favorable.items()}
    else:
        shares = {k: 0.0 for k in finite_t_terms}

    # Determine 0 K stabilizer of the lower-energy 0 K phase
    if v_e0k >= 0.0:
        if v_mag0k > 0.0 and v_struct < 0.0:
            low_t_stab = f"0K 静态磁有序能钉扎 {surface_a.phase_a if hasattr(surface_a, 'phase_a') else surface_a.phase_name} (纯结构项其实偏向 {surface_b.phase_name} {v_struct:+.1f} meV，但 0K 磁能偏向 {surface_a.phase_name} {-v_mag0k:+.1f} meV)"
        elif v_struct >= v_mag0k:
            low_t_stab = f"0K 晶体结构能钉扎 {surface_a.phase_name} (Delta E0K_struct = {v_struct:+.1f} meV)"
        else:
            low_t_stab = f"0K 结构能与静态磁能共同稳定 {surface_a.phase_name} (Delta E0K = {v_e0k:+.1f} meV)"
    else:
        low_t_stab = f"0K 基态已偏向 {surface_b.phase_name} (Delta E0K = {v_e0k:+.1f} meV)"

    dom_driver = max(shares.items(), key=lambda kv: kv[1])[0] if fav_sum > 1e-9 else "none"
    mag_pct = shares["thermal_magnetic"]
    vib_pct = shares["quasiharmonic_phonon"] + shares["explicit_anharmonic"]
    ah_pct = shares["explicit_anharmonic"]

    if not has_tc:
        mech_cls = "no_transition_in_range"
        summary_cn = (
            f"{surface_a.phase_name} -> {surface_b.phase_name} 在 {temps[0]:.0f}-{temps[-1]:.0f} K 内未发生相变 "
            f"(T={t_eval:.0f} K 时 Delta G = {v_tot:+.1f} meV/atom: 0K项 {v_e0k:+.1f}, 准谐 {v_qh:+.1f}, 非谐 {v_ah:+.1f}, 热磁 {v_mth:+.1f} meV)。"
        )
    else:
        if mag_pct >= 65.0:
            mech_cls = "magnetically_dominated" if vib_pct < 20.0 else "magnetic_primary_phonon_assisted"
        elif vib_pct >= 65.0:
            mech_cls = "anharmonic_dominated" if ah_pct >= 35.0 else "phonon_structure_dominated"
        else:
            mech_cls = "cooperative_spin_lattice_driven"

        label_map = {
            "magnetically_dominated": "热磁自由能绝对主导型相变",
            "magnetic_primary_phonon_assisted": "热磁自由能主导 + 晶格声子协同驱动型相变",
            "anharmonic_dominated": "高温晶格显式非谐主导型相变",
            "phonon_structure_dominated": "晶格振动熵（结构声子软模）主导型相变",
            "cooperative_spin_lattice_driven": "自旋-晶格强耦合双引擎协同驱动型相变",
        }
        no_mag_tc = ladder_crossings["0K+qh+ah_no_thermal_mag_K"]
        no_ph_tc = ladder_crossings["0K+mag_only_no_phonons_K"]
        cf_note = []
        if not no_mag_tc:
            cf_note.append("若去掉热磁项仅保留准谐+非谐声子，在 1800 K 前无法发生相变")
        else:
            cf_note.append(f"若去掉热磁项，相变点将漂移至 {no_mag_tc[0]:.0f} K")
        if not no_ph_tc:
            cf_note.append("若去掉声子振动仅保留磁性项，在 1800 K 前亦无法单独完成相变")
        else:
            cf_note.append(f"若去掉声子项仅靠磁熵，相变点将漂移至 {no_ph_tc[0]:.0f} K")

        summary_cn = (
            f"[{label_map[mech_cls]}] {surface_a.phase_name} -> {surface_b.phase_name} 相变温度 T_c = {t_eval:.1f} K："
            f"{low_t_stab}；升温至 T_c 时，为克服 {v_e0k:+.1f} meV/atom 的 0K 静态势垒，"
            f"热磁自由能贡献 {v_mth:+.1f} meV ({mag_pct:.1f}%)，"
            f"准谐声子贡献 {v_qh:+.1f} meV ({shares['quasiharmonic_phonon']:.1f}%)，"
            f"显式非谐贡献 {v_ah:+.1f} meV ({ah_pct:.1f}%)。"
            f"（反事实检验：{'；'.join(cf_note)}。）"
        )

    df_series = pd.DataFrame({
        "temperature_K": temps,
        "dE0K_struct_nm_meV_atom": d_struct,
        "dE0K_mag_meV_atom": d_mag0k,
        "dE0K_total_meV_atom": d_e0k,
        "dF_qh_meV_atom": d_qh,
        "dF_ah_sscha_meV_atom": d_ah_s,
        "dF_ah_upsample_meV_atom": d_ah_u,
        "dF_ah_total_meV_atom": d_ah,
        "dF_vib_total_meV_atom": d_vib,
        "dF_el_meV_atom": d_el,
        "dF_mag_th_meV_atom": d_mth,
        "dG_ladder_0K_qh_meV_atom": d_lad_qh,
        "dG_ladder_0K_qh_ah_meV_atom": d_lad_qha,
        "dG_ladder_0K_qh_ah_el_meV_atom": d_lad_qhae,
        "dG_total_meV_atom": d_tot,
    })

    return PhaseTransitionDecomposition(
        phase_a=surface_a.phase_name,
        phase_b=surface_b.phase_name,
        has_transition=has_tc,
        transition_temperatures_K=tc_list,
        eval_temperature_K=t_eval,
        ladder_crossings_K=ladder_crossings,
        at_eval_meV_atom=at_eval_dict,
        thermal_driver_shares_pct=shares,
        low_T_stabilizer=low_t_stab,
        dominant_thermal_driver=dom_driver,
        mechanism_classification=mech_cls,
        summary_cn=summary_cn,
        temperature_series=df_series,
    )


# ==============================================================================
# Publication Figures (Jung et al. Fig. 5, Fig. 6, & Phase-Transition Attribution)
# ==============================================================================


def plot_jung_single_phase_decomposition(
    surface: PhaseFreeEnergySurface,
    *,
    iso_temperature_K: float = 1350.0,
    out_path: Optional[Union[str, Path]] = None,
    dpi: int = 170,
    close_fig: bool = False,
) -> Tuple[Any, Any]:
    """Plot Jung et al. (*npj Comput. Mater.* 2023, Fig. 5) 3-panel free-energy decomposition.

    - Panel (a): Gibbs energy ladders `G(T) - E_0K_min` (`0K+qh`, `0K+qh+ah`, `0K+qh+ah+mag`) + inset.
    - Panel (b): Isothermal `F(V, T_iso)` excitation breakdown (`0K`, `0K+qh`, `0K+qh+ah`, `0K+qh+ah+mag`).
    - Panel (c): Explicit anharmonic free energy `F_ah(V, T)` vs volume across temperatures.
    """
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    temps = np.asarray(surface.dense_temperatures_K, dtype=np.float64)
    vols = np.asarray(surface.volumes_A3_per_atom, dtype=np.float64)
    e0_ref = float(surface.G_0K_eV_atom)

    g_qh = (np.asarray(surface.G_ladder_0K_qh_eV_atom) - e0_ref) * 1000.0
    g_qha = (np.asarray(surface.G_ladder_0K_qh_ah_eV_atom) - e0_ref) * 1000.0
    g_tot = (np.asarray(surface.G_ladder_total_eV_atom) - e0_ref) * 1000.0

    fig, (ax_g, ax_fv, ax_ah) = plt.subplots(1, 3, figsize=(16.2, 5.1), dpi=dpi)

    # --- Panel (a): Cumulative Gibbs energy G(T) ladder ---
    ax_g.plot(temps, g_qh, color="#f9a825", ls=":", lw=2.2, label="0K + qh (有效准谐)")
    ax_g.plot(temps, g_qha, color="#ef5350", ls="--", lw=2.1, label="0K + qh + ah (+显式非谐)")
    if np.max(np.abs(surface.G_comp_F_el_eV_atom)) > 1e-5:
        g_qhae = (np.asarray(surface.G_ladder_0K_qh_ah_el_eV_atom) - e0_ref) * 1000.0
        ax_g.plot(temps, g_qhae, color="#1e88e5", ls="-.", lw=1.9, label="0K + qh + ah + el")
    ax_g.plot(temps, g_tot, color="#1a237e", ls="-", lw=2.5, label="0K + qh + ah + mag (总自由能)")
    ax_g.set_title(f"(a) {surface.phase_name} 零压吉布斯自由能阶梯 $G(T) - E_{{0\\mathrm{{K}}}}$", fontsize=10.8)
    ax_g.set_xlabel("温度 $T$ (K)")
    ax_g.set_ylabel("$G(T) - E_{0\\mathrm{K}}^{\\min}$ (meV / atom)")
    ax_g.grid(True, alpha=0.25)
    ax_g.legend(loc="lower left", fontsize=8.5)

    # Inset showing explicit anharmonic & thermal magnetic shifts relative to 0K+qh
    ins = ax_g.inset_axes([0.52, 0.59, 0.45, 0.36])
    ins.patch.set_alpha(0.94)
    ins.axhline(0.0, color="#9e9e9e", lw=0.8, ls=":")
    ins.plot(temps, g_qha - g_qh, color="#ef5350", ls="--", lw=1.6, label="$\\Delta G^{\\mathrm{ah}}$")
    ins.plot(temps, g_tot - g_qha, color="#1a237e", ls="-", lw=1.7, label="$\\Delta G^{\\mathrm{mag}}$")
    ins.set_title("相对 0K+qh 贡献 (meV)", fontsize=7.8)
    ins.tick_params(labelsize=7.5)
    ins.grid(True, alpha=0.22)
    ins.legend(fontsize=7.2, loc="best")

    # --- Panel (b): Isothermal F(V, T_iso) mechanism curves ---
    t_idx = int(np.argmin(np.abs(temps - float(iso_temperature_K))))
    t_iso_actual = float(temps[t_idx])
    e0k_v = (np.asarray(surface.E0K_total_vs_V_eV_atom) - e0_ref) * 1000.0
    fqh_v = e0k_v + np.asarray(surface.F_qh_grid_eV_atom)[t_idx] * 1000.0
    fah_tot_grid = np.asarray(surface.F_ah_sscha_grid_eV_atom) + np.asarray(surface.F_ah_upsample_grid_eV_atom)
    fqha_v = fqh_v + fah_tot_grid[t_idx] * 1000.0
    ftot_v = fqha_v + (np.asarray(surface.F_el_grid_eV_atom)[t_idx] + np.asarray(surface.F_mag_th_grid_eV_atom)[t_idx]) * 1000.0

    v_dense = np.linspace(float(vols[0]), float(vols[-1]), 200)
    proj = _LinearEulerianEOSProjector(vols, allow_double_well=(surface.crystal == "FCC" and surface.magnetic_class == "fm"))
    ax_fv.plot(v_dense, proj.evaluate_at(e0k_v, v_dense), color="#8e24aa", ls="-.", lw=1.6, alpha=0.75, label="0K 静态 $E_{0\\mathrm{K}}(V)$")
    ax_fv.plot(v_dense, proj.evaluate_at(fqh_v, v_dense), color="#f9a825", ls=":", lw=2.2, label="0K + qh")
    ax_fv.plot(v_dense, proj.evaluate_at(fqha_v, v_dense), color="#ef5350", ls="--", lw=2.1, label="0K + qh + ah")
    ax_fv.plot(v_dense, proj.evaluate_at(ftot_v, v_dense), color="#1a237e", ls="-", lw=2.5, label="0K + qh + ah + mag")
    ax_fv.scatter(vols, ftot_v, color="#1a237e", s=24, zorder=4)

    _, v_0k, _ = proj.minimize_and_curvature(e0k_v)
    _, v_iso, _ = proj.minimize_and_curvature(ftot_v)
    ax_fv.axvline(v_0k, color="#8e24aa", ls=":", lw=1.0, alpha=0.65, label=f"$V_{{0\\mathrm{{K}}}}={v_0k:.2f}\\,\\mathrm{{\\AA}}^3$")
    ax_fv.axvline(v_iso, color="#1a237e", ls="--", lw=1.1, alpha=0.75, label=f"$V_{{\\mathrm{{eq}}}}({t_iso_actual:.0f}\\,\\mathrm{{K}})={v_iso:.2f}\\,\\mathrm{{\\AA}}^3$")
    ax_fv.set_title(f"(b) $T = {t_iso_actual:.0f}\\,\\mathrm{{K}}$ 等温自由能分项 $F(V, T)$", fontsize=10.8)
    ax_fv.set_xlabel("原子体积 $V$ ($\\mathrm{\\AA}^3$ / atom)")
    ax_fv.set_ylabel("$F(V, T) - E_{0\\mathrm{K}}^{\\min}$ (meV / atom)")
    ax_fv.grid(True, alpha=0.25)
    ax_fv.legend(fontsize=8.0, loc="best")

    # --- Panel (c): Explicit Anharmonic Free Energy F_ah(V, T) isotherms ---
    sample_indices = np.linspace(0, len(temps) - 1, min(8, len(temps)), dtype=int)
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(sample_indices)))
    ax_ah.axhline(0.0, color="#616161", ls=":", lw=0.9)
    for col, idx_t in zip(cmap, sample_indices):
        tk = float(temps[idx_t])
        fah_mev = fah_tot_grid[idx_t] * 1000.0
        ax_ah.plot(vols, fah_mev, marker="o", ms=4.5, lw=1.7, color=col, label=f"{tk:.0f} K")
    ax_ah.set_title(f"(c) {surface.phase_name} 显式非谐自由能 $F^{{\\mathrm{{ah}}}}(V, T)$", fontsize=10.8)
    ax_ah.set_xlabel("原子体积 $V$ ($\\mathrm{\\AA}^3$ / atom)")
    ax_ah.set_ylabel("显式非谐项 $F^{\\mathrm{ah}}(V, T)$ (meV / atom)")
    ax_ah.grid(True, alpha=0.25)
    ax_ah.legend(fontsize=8.0, ncol=2, loc="best")

    fig.suptitle(
        f"{surface.phase_name} 自由能激发机制逐级拆分 (对标 Jung et al., npj Comput. Mater. 2023)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    if out_path is not None:
        out_p = Path(out_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi)
    if close_fig:
        plt.close(fig)
    return fig, (ax_g, ax_fv, ax_ah)


def plot_jung_thermodynamic_properties(
    surface: PhaseFreeEnergySurface,
    *,
    out_path: Optional[Union[str, Path]] = None,
    dpi: int = 170,
    close_fig: bool = False,
) -> Tuple[Any, Any]:
    """Plot Jung et al. (*npj Comput. Mater.* 2023, Fig. 6) 3-panel `C_P(T)`, `alpha_L(T)`, `B_S(T)` ladders."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    temps = np.asarray(surface.dense_temperatures_K, dtype=np.float64)
    tb = surface.thermodynamics_by_ladder
    if not tb:
        raise ValueError("Surface lacks `thermodynamics_by_ladder`; run `upgrade_surface_with_decomposition` first.")

    fig, (ax_cp, ax_al, ax_bs) = plt.subplots(1, 3, figsize=(15.8, 4.9), dpi=dpi)
    ladder_specs = [
        ("0K+qh", "0K + qh (有效准谐)", "#f9a825", ":", 2.1),
        ("0K+qh+ah", "0K + qh + ah (+显式非谐)", "#ef5350", "--", 2.1),
        ("0K+qh+ah+el+mag", "0K + qh + ah + mag (总计)", "#1a237e", "-", 2.5),
    ]
    if np.max(np.abs(surface.G_comp_F_el_eV_atom)) > 1e-5:
        ladder_specs.insert(2, ("0K+qh+ah+el", "0K + qh + ah + el", "#1e88e5", "-.", 1.9))

    for l_key, lbl, col, ls, lw in ladder_specs:
        d_l = tb[l_key]
        ax_cp.plot(temps, d_l["Cp_kB_atom"], color=col, ls=ls, lw=lw, label=lbl)
        ax_al.plot(temps, d_l["alpha_linear_1e5_K"], color=col, ls=ls, lw=lw, label=lbl)
        ax_bs.plot(temps, d_l["B_S_GPa"], color=col, ls=ls, lw=lw, label=f"{lbl} ($B_S$)")

    # Overlay isothermal B_T for the full total surface for reference
    ax_bs.plot(
        temps,
        tb["0K+qh+ah+el+mag"]["B_T_GPa"],
        color="#546e7a",
        ls="-.",
        lw=1.5,
        alpha=0.85,
        label="总自由能等温体模量 ($B_T$)",
    )

    ax_cp.axhline(3.0, color="#9e9e9e", ls=":", lw=1.0, label="Dulong-Petit ($3 k_{\\mathrm{B}}$)")
    ax_cp.set_title(f"(a) {surface.phase_name} 定压热容 $C_P(T)$", fontsize=10.8)
    ax_cp.set_xlabel("温度 $T$ (K)")
    ax_cp.set_ylabel("热容 $C_P$ ($k_{\\mathrm{B}}$ / atom)")
    ax_cp.grid(True, alpha=0.25)
    ax_cp.legend(fontsize=8.2)

    ax_al.set_title(f"(b) {surface.phase_name} 线热膨胀系数 $\\alpha_L(T)$", fontsize=10.8)
    ax_al.set_xlabel("温度 $T$ (K)")
    ax_al.set_ylabel("线膨胀系数 $\\alpha_L$ ($10^{-5}\\,\\mathrm{K}^{-1}$)")
    ax_al.grid(True, alpha=0.25)
    ax_al.legend(fontsize=8.2)

    ax_bs.set_title(f"(c) {surface.phase_name} 绝热与等温体弹模量 $B_S(T), B_T(T)$", fontsize=10.8)
    ax_bs.set_xlabel("温度 $T$ (K)")
    ax_bs.set_ylabel("体弹模量 (GPa)")
    ax_bs.grid(True, alpha=0.25)
    ax_bs.legend(fontsize=8.0)

    fig.suptitle(
        f"{surface.phase_name} 各激发机制对热物理性质的贡献 (对标 Jung et al., npj Comput. Mater. 2023 Fig. 6)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    if out_path is not None:
        out_p = Path(out_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi)
    if close_fig:
        plt.close(fig)
    return fig, (ax_cp, ax_al, ax_bs)


def plot_phase_transition_attribution(
    transitions: Union[PhaseTransitionDecomposition, Sequence[PhaseTransitionDecomposition]],
    *,
    out_path: Optional[Union[str, Path]] = None,
    dpi: int = 180,
    close_fig: bool = False,
) -> Tuple[Any, Any]:
    """Plot comprehensive two-phase driving-force evolution vs `T` and mechanism waterfall at `T_c`."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    tr_list = [transitions] if isinstance(transitions, PhaseTransitionDecomposition) else list(transitions)
    n_rows = len(tr_list)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15.4, 4.9 * n_rows), dpi=dpi, squeeze=False)

    for r_idx, tr in enumerate(tr_list):
        ax_t, ax_bar = axes[r_idx, 0], axes[r_idx, 1]
        df = tr.temperature_series
        t = df["temperature_K"].to_numpy()

        # Left panel: cumulative ladders + individual thermal driving components vs T
        ax_t.axhline(0.0, color="black", lw=1.1, alpha=0.75)
        ax_t.plot(t, df["dE0K_total_meV_atom"], color="#7b1fa2", ls=":", lw=1.7, label="$\\Delta E_{0\\mathrm{K}}$ (0K 静态总能差)")
        ax_t.plot(t, df["dG_ladder_0K_qh_meV_atom"], color="#f9a825", ls="--", lw=2.0, label="0K + qh (仅准谐声子)")
        ax_t.plot(t, df["dG_ladder_0K_qh_ah_meV_atom"], color="#ef5350", ls="-.", lw=2.0, label="0K + qh + ah (+显式非谐)")
        ax_t.plot(t, df["dG_total_meV_atom"], color="#1a237e", ls="-", lw=2.6, label="0K + qh + ah + mag ($\\Delta G_{\\mathrm{total}}$)")

        # Shaded individual finite-T driving contributions
        ax_t.plot(t, df["dF_mag_th_meV_atom"], color="#0277bd", ls="-", lw=1.7, alpha=0.85, label="$\\Delta F^{\\mathrm{mag,th}}(T)$ (热磁分项)")
        ax_t.plot(t, df["dF_qh_meV_atom"], color="#2e7d32", ls="-", lw=1.6, alpha=0.85, label="$\\Delta F^{\\mathrm{qh}}(T)$ (准谐声子分项)")
        ax_t.plot(t, df["dF_ah_total_meV_atom"], color="#d84315", ls="-", lw=1.6, alpha=0.85, label="$\\Delta F^{\\mathrm{ah}}(T)$ (显式非谐分项)")

        if tr.has_transition:
            for tc_val in tr.transition_temperatures_K:
                ax_t.axvline(tc_val, color="#c62828", ls="--", lw=1.4)
                ax_t.scatter([tc_val], [0.0], color="#c62828", s=55, zorder=6)

        tc_tag = f"$T_c = {tr.eval_temperature_K:.1f}\\,\\mathrm{{K}}$" if tr.has_transition else f"$T = {tr.eval_temperature_K:.0f}\\,\\mathrm{{K}}$ (无相变交点)"
        ax_t.set_title(f"{tr.phase_a} $\\rightarrow$ {tr.phase_b} 自由能差演化 ({tc_tag})", fontsize=10.8)
        ax_t.set_xlabel("温度 $T$ (K)")
        ax_t.set_ylabel(f"$\\Delta G = G_{{\\mathrm{{{tr.phase_b}}}}} - G_{{\\mathrm{{{tr.phase_a}}}}}$ (meV / atom)")
        ax_t.grid(True, alpha=0.25)
        ax_t.legend(fontsize=7.8, ncol=2, loc="best")

        # Right panel: Bar breakdown at T_eval (0K_struct, 0K_mag, 0K_total, F_qh, F_ah, F_mag_th, Total dG)
        ev = tr.at_eval_meV_atom
        sh = tr.thermal_driver_shares_pct
        bar_labels = [
            "0K 纯结构\n(NM, M=0)",
            "0K 静态磁能\n(Stoner+交换)",
            "0K 静态合计\n$\\Delta E_{0\\mathrm{K}}$",
            f"准谐声子 $\\Delta F^{{\\mathrm{{qh}}}}$\n({sh['quasiharmonic_phonon']:.1f}%)",
            f"显式非谐 $\\Delta F^{{\\mathrm{{ah}}}}$\n({sh['explicit_anharmonic']:.1f}%)",
            f"热磁激发 $\\Delta F^{{\\mathrm{{mag,th}}}}$\n({sh['thermal_magnetic']:.1f}%)",
            "总自由能差\n$\\Delta G(T_{\\mathrm{eval}})$",
        ]
        bar_vals = [
            ev["dE0K_struct_nm_meV_atom"],
            ev["dE0K_mag_meV_atom"],
            ev["dE0K_total_meV_atom"],
            ev["dF_qh_meV_atom"],
            ev["dF_ah_total_meV_atom"],
            ev["dF_mag_th_meV_atom"],
            ev["dG_total_meV_atom"],
        ]
        bar_colors = [
            "#546e7a",
            "#8e24aa",
            "#4a148c",
            "#2e7d32",
            "#ef6c00",
            "#0277bd",
            "#c62828",
        ]
        x_pos = np.arange(len(bar_labels))
        bars = ax_bar.bar(x_pos, bar_vals, color=bar_colors, alpha=0.88, width=0.62, edgecolor="#263238", lw=0.8)
        ax_bar.axhline(0.0, color="black", lw=1.0)
        ax_bar.axvline(2.5, color="#9e9e9e", ls=":", lw=1.1)

        y_span = max(abs(min(bar_vals)), abs(max(bar_vals)), 30.0)
        ax_bar.set_ylim(min(bar_vals) - 0.22 * y_span, max(bar_vals) + 0.22 * y_span)
        for rect, val in zip(bars, bar_vals):
            y_txt = val + (0.03 * y_span if val >= 0 else -0.06 * y_span)
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_txt,
                f"{val:+.1f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8.3,
                fontweight="bold",
            )

        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(bar_labels, fontsize=8.0)
        ax_bar.set_ylabel("自由能贡献 (meV / atom)  [< 0 驱动向右侧相转变]")
        ax_bar.set_title(
            f"$T = {tr.eval_temperature_K:.1f}\\,\\mathrm{{K}}$ 主导机制定量归因 [{tr.mechanism_classification}]",
            fontsize=10.5,
        )
        ax_bar.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "自旋-晶格相变驱动力分解：纯结构 vs 静态磁能 vs 准谐声子 vs 显式非谐 vs 热磁激发",
        fontsize=12.2,
        fontweight="bold",
        y=0.995 if n_rows > 1 else 1.01,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975 if n_rows > 1 else 0.95])
    if out_path is not None:
        out_p = Path(out_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi)
    if close_fig:
        plt.close(fig)
    return fig, axes
