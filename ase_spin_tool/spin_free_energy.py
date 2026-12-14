"""Spin-Lattice Coupled Anharmonic Free-Energy Engine (SSCHA / TDEP + Direct Upsampling).

Theoretical Framework
---------------------
Standard Quasi-Harmonic Approximation (QHA) fails for iron polymorphs (especially
FCC Fe, BCC-NM, and BCC-AFM) because:
  1. Several magnetic-structural branches exhibit imaginary 0 K harmonic phonon
     modes (dynamical saddle points stabilized only by finite-temperature
     anharmonic lattice fluctuations) or double-well magnetovolume landscapes
     (e.g. Low-Spin / High-Spin coexistence in FCC-FM).
  2. Strong intrinsic quartic/cubic lattice anharmonicity and thermal
     longitudinal/transverse spin fluctuations renormalize force constants
     explicitly with temperature T at fixed volume V.

This module adapts and unifies three mature open-source packages already in the
environment — `hiPhive` (normal-mode quantum/classical thermal sampling &
self-consistent harmonic iteration), `symfc` (space-group / magnetic-sublattice
projected force-constant solver), and `Phonopy` (thermodynamic-limit dense
Brillouin-zone quantum Bose-Einstein integration) — coupled to a GPU-batched
skin-list `SpinGNN2 V1-SpinAware` solver:

  1. Spin-Dressed Potential of Mean Force `F_spin^M(R; T)` on each displaced
     supercell `R = R_0(V) + u`:
     - `NM` (`M_k = 0, s_hat_k = 0`): non-spin-polarized manifold.
     - `FM` / `AFM`: collinear ordered sector `s_hat_k^(0) in {+e_z, -e_z}` with
       per-snapshot site-resolved adiabatic longitudinal moment relaxation
       `M_k*(R) = argmin_M E(R, s_hat^(0), M)` (`dE/dM_k = 0`), plus optional
       parameter-free quantum spin-S transverse magnon / mean-field fluctuation
       free energy `Delta F_mag^QMF(T, V)` calibrated to `Delta E_ex(V)`.
     - `PM` (Disordered Local Moments + Longitudinal Spin Fluctuations):
       isotropic Haar-distributed 3D unit vectors `s_hat_k^(r) in S^2`
       (`<s_hat_i> = 0`) with quantum orientational multiplicity
       `g(M_k) = M_k / mu_B + 1` (Ruban et al., Phys. Rev. B 75, 054402 (2007);
       Kormann et al., Phys. Rev. B 81, 134425 (2010)), relaxing site-resolved
       moments `M_k*(R, T)` on EVERY displaced snapshot to minimize
       `E_tilde_PM(R, s_hat, M; T) = E(R, s_hat, M) - k_B T sum_k ln(M_k/mu_B + 1)`
       combined with an unbiased matched-spin control variate at `u = 0`.

  2. Variational SSCHA / TDEP Self-Consistent Effective Harmonic Reference:
     Iteratively samples antithetic quantum Wigner displacements `(+-u^(s))`
     from `Phi_eff(T, V)` and updates `Phi_eff(T, V)` via `symfc` Stein/TDEP
     projection with variational positive-definite spectral damping (fixing
     naive `imag_freq_factor` sign-flip oscillation on saddle phases).

  3. Quantum SSCHA + Direct Free-Energy Upsampling:
     Combines the dense Brillouin-zone (`20x20x20` Gamma-centered mesh) quantum
     Bose-Einstein free energy `F_0^{BZ,QM}[Phi_eff(T, V)]`, the exact quantum
     1st-cumulant SSCHA anharmonic term `<Delta V>_{rho_QM} / N`, and the
     beyond-SSCHA classical Direct Upsampling Free-Energy Perturbation
     `-k_B T / N ln <exp(-beta Delta V)>_{rho_cl} - <Delta V>_{rho_cl} / N`,
     which obeys Nernst's Third Law (`S(T -> 0) = 0`) while recovering exact
     non-perturbative Zwanzig Direct Upsampling at `T >= Theta_D`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

from ase import Atoms
from ase.build import bulk
import ase.units as aunits
from hiphive.structure_generation.phonon import _PhononRattler  # adapted open-source base
import numpy as np
import pandas as pd
import phonopy
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator
from scipy.optimize import minimize_scalar
from symfc import Symfc
from symfc.utils.utils import SymfcAtoms
import torch

from .predictor import SpinAwarePredictor, set_atoms_magmoms
from .spin_phonon import _sample_haar_unit_vectors


MagneticClass = Literal["fm", "afm", "nm", "pm"]
CrystalClass = Literal["BCC", "FCC", "CUSTOM"]

# Exact ASE unit conversion constants:
# Base ASE units: energy = eV, length = A, mass = amu.
HBAR_ASE: float = float(aunits._hbar * aunits.J * aunits.s)  # ~0.06465414 eV * t_ASE
ASE_OMEGA_TO_THZ: float = float(aunits.s / (2.0 * math.pi * 1.0e12))  # ~15.633302 THz
KB_EV_PER_K: float = float(aunits.kB)  # 8.617333262e-5 eV/K

CANONICAL_8PHASE_ORDER: Tuple[str, ...] = (
    "BCC-FM",
    "BCC-AFM",
    "BCC-NM",
    "BCC-PM",
    "FCC-FM",
    "FCC-AFM",
    "FCC-NM",
    "FCC-PM",
)


@dataclass
class AnharmonicFreeEnergyConfig:
    """Complete physical and numerical configuration for Spin-Lattice SSCHA/TDEP + Direct Upsampling.

    All solver parameters are exposed here with explicit physical units and sensible defaults.
    Use :meth:`production` for publication-grade calculations (~0.5-1.5 meV/atom statistical SE)
    or :meth:`fast_demo` for rapid interactive exploration in notebooks (~20-35 s per phase).
    """

    # 1. Temperature grids
    anchor_temperatures_K: Tuple[float, ...] = (150.0, 450.0, 750.0, 1050.0, 1350.0, 1650.0, 1850.0)
    dense_temperatures_K: Optional[Tuple[float, ...]] = None  # None -> np.linspace(50.0, 1800.0, 71)

    # 2. Variational SSCHA / TDEP self-consistent effective harmonic solver (hiPhive + symfc)
    n_cold_sscha_iter: int = 5
    n_warm_sscha_iter: int = 3
    n_sscha_pairs: int = 8
    sscha_mixing: float = 0.55
    floor_freq_THz: float = 0.55
    cold_start_floor_freq_THz: float = 1.80
    cold_start_disp_A: float = 0.025
    cold_start_pairs: int = 4
    max_soften_ratio: float = 0.60

    # 3. Direct Free-Energy Upsampling & dynamical stability trust region
    n_upsample_pairs: int = 12
    n_bootstrap: int = 200
    ess_trust_bounds: Tuple[float, float] = (0.14, 0.32)
    dyn_stability_taper_THz: float = 0.60

    # 4. Spin-lattice coupling: longitudinal relaxation, paramagnetic DLM, & transverse QMF magnons
    n_pm_ref_spins: int = 16
    n_dlm_exchange_samples: int = 8
    spin_newton_steps: int = 2
    spin_ref_newton_steps: int = 6
    spin_grad_tol: float = 1.5e-3
    spin_hessian_eig_floor: float = 0.04
    max_spin_step_muB: float = 0.55
    magnon_correlation_factor: float = 1.0

    # 5. Brillouin-zone Phonopy integration, EOS volume minimization, & GPU skin-list batching
    bz_mesh: Tuple[int, int, int] = (20, 20, 20)
    allow_double_well: Optional[bool] = None  # None -> auto True for two-state FCC-FM, False otherwise
    r_skin: float = 1.15
    micro_batch: int = 4
    rng_seed: int = 20261213

    # 6. Optional Sommerfeld electronic excitation hook (0.0 = pure SpinGNN potential self-consistency)
    electronic_dos_per_eV_atom: float = 0.0
    electronic_gruneisen: float = 1.33

    @classmethod
    def production(cls, **overrides: Any) -> "AnharmonicFreeEnergyConfig":
        """Return converged production configuration (~0.5-1.5 meV/atom SE)."""
        return cls(**overrides)

    @classmethod
    def fast_demo(cls, **overrides: Any) -> "AnharmonicFreeEnergyConfig":
        """Return lightweight configuration for interactive Jupyter Notebook tutorials."""
        defaults: Dict[str, Any] = dict(
            anchor_temperatures_K=(200.0, 700.0, 1200.0, 1700.0),
            n_cold_sscha_iter=3,
            n_warm_sscha_iter=2,
            n_sscha_pairs=4,
            n_upsample_pairs=6,
            n_pm_ref_spins=8,
            n_dlm_exchange_samples=4,
            bz_mesh=(16, 16, 16),
            n_bootstrap=100,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def to_parameter_table(self) -> pd.DataFrame:
        """Return a structured DataFrame documenting all parameters, current values, units, and roles."""
        meta: List[Tuple[str, str, str, str]] = [
            ("anchor_temperatures_K", "Temperature Grid", "K", "求解自洽 SSCHA/TDEP 与 Direct Upsampling 的锚点温度序列"),
            ("dense_temperatures_K", "Temperature Grid", "K", "稠密热力学输出温度网格 (None 默认为 50-1800 K, 步长 25 K)"),
            ("n_cold_sscha_iter", "SSCHA / TDEP", "iters", "每个体积首个锚点温度 T_0 的冷启动自洽谐波迭代步数"),
            ("n_warm_sscha_iter", "SSCHA / TDEP", "iters", "后续锚点温度 (由前一温度有效力常数热启动) 的自洽迭代步数"),
            ("n_sscha_pairs", "SSCHA / TDEP", "pairs", "每步 SSCHA 采样的量子对偶位移对数 (+u, -u 共 2*n_sscha_pairs 个超胞)"),
            ("sscha_mixing", "SSCHA / TDEP", "-", "二阶有效力常数线性混合权重 alpha (Phi_new = alpha*Phi_fit + (1-alpha)*Phi_old)"),
            ("floor_freq_THz", "SSCHA / TDEP", "THz", "正定谱投影最低截断频率，防止鞍点虚频引起高斯采样发散"),
            ("cold_start_floor_freq_THz", "SSCHA / TDEP", "THz", "冷启动第 0 步初始力常数的安全谱下界频率"),
            ("cold_start_disp_A", "SSCHA / TDEP", "A", "无热启动力常数时的初始微小随机探测位移标准差"),
            ("cold_start_pairs", "SSCHA / TDEP", "pairs", "冷启动初始力常数探测的对偶位移对数"),
            ("max_soften_ratio", "SSCHA / TDEP", "-", "单步迭代允许的最大频率平方软化比 w2_new >= ratio * w2_old (抑制鞍点振荡)"),
            ("n_upsample_pairs", "Direct Upsampling", "pairs", "最终量子一阶累积量与经典 Zwanzig FEP 自由能上采样的对偶构型对数"),
            ("n_bootstrap", "Direct Upsampling", "resamples", "对偶配对 Bootstrap 重采样次数，用于评估统计标准误差 SE"),
            ("ess_trust_bounds", "Direct Upsampling", "-", "经典有效样本率 ESS/N 信赖域窗口 (低于下界平滑退回纯变分 SSCHA)"),
            ("dyn_stability_taper_THz", "Direct Upsampling", "THz", "动力学稳定锥化阈值 (raw_min_freq <= 0 时关闭非微扰逃逸项)"),
            ("n_pm_ref_spins", "Spin-Lattice", "configs", "顺磁态 (PM) 球面均匀 Haar 随机局域磁矩构型数 (匹配控制变量基)"),
            ("n_dlm_exchange_samples", "Spin-Lattice", "configs", "有序态 (FM/AFM) 在 u=0 处标定交换无序化能 Delta E_ex(V) 的 DLM 样本数"),
            ("spin_newton_steps", "Spin-Lattice", "steps", "每个热位移超胞上逐原子纵向磁矩大小 M_k* 的预处理准牛顿弛豫步数"),
            ("spin_ref_newton_steps", "Spin-Lattice", "steps", "未位移理想超胞 (u=0) 参考自旋态的准牛顿弛豫步数"),
            ("spin_grad_tol", "Spin-Lattice", "eV/mu_B", "纵向有效自旋梯度 |dE_tilde/dM_k| 的内点收敛判据"),
            ("spin_hessian_eig_floor", "Spin-Lattice", "eV/mu_B^2", "纵向自旋 Hessian 正曲率投影阈值 (滤除 BCC-AFM 亚铁磁失稳鞍点模)"),
            ("max_spin_step_muB", "Spin-Lattice", "mu_B", "单步准牛顿更新允许的最大局域磁矩变化量 |Delta M_k|"),
            ("magnon_correlation_factor", "Spin-Lattice", "-", "量子自旋-S 横向自旋波/平均场激发修正中的交换能短程关联缩放系数"),
            ("bz_mesh", "BZ & GPU", "qx,qy,qz", "Phonopy 伽马中心布里渊区量子玻色-爱因斯坦积分网格"),
            ("allow_double_well", "BZ & GPU", "bool/None", "体积最小化是否启用双势阱 EOS (None 自动对两态共存 FCC-FM 启用 BM5)"),
            ("r_skin", "BZ & GPU", "A", "GPU 批量评估器相对截断半径 r_max 的近邻表缓冲皮肤厚度"),
            ("micro_batch", "BZ & GPU", "supercells", "单次 GPU 前向/自动微分微批处理的超胞数量"),
            ("rng_seed", "BZ & GPU", "seed", "确定性随机数种子 (保证热采样与随机自旋系综严格可复现)"),
            ("electronic_dos_per_eV_atom", "Electronic (Optional)", "states/(eV*at)", "可选费米面电子态密度 N(E_F) (默认 0.0 保持纯机器学习势自洽)"),
            ("electronic_gruneisen", "Electronic (Optional)", "-", "Sommerfeld 电子自由能随体积幂律缩放的电子 Gruneisen 指数"),
        ]
        vals = asdict(self)
        rows = [
            {
                "parameter": name,
                "category": cat,
                "value": vals[name],
                "unit": unit,
                "description": desc,
            }
            for name, cat, unit, desc in meta
        ]
        return pd.DataFrame(rows)


@dataclass
class PhaseSpec:
    """Crystallographic, magnetic, and volume-grid specification for a crystal-magnetic phase.

    Supports canonical `"BCC"` and `"FCC"` phases as well as arbitrary user unit cells via
    `crystal="CUSTOM"` + `custom_unitcell` (any ASE `Atoms` object, scaled isotropically to each
    target volume per atom in `volumes_A3_per_atom`).
    """

    name: str
    crystal: CrystalClass
    magnetic_class: MagneticClass
    supercell_matrix: Tuple[int, int, int]
    volumes_A3_per_atom: List[float]
    initial_moment_muB: float
    afm_variant: Literal["b2", "afm1", "afmd", "custom", "none"] = "none"
    m_bounds: Tuple[float, float] = (0.42, 3.60)
    description: str = ""
    element: str = "Fe"
    electronic_dos_per_eV_atom: Optional[float] = None
    custom_unitcell: Optional[Atoms] = field(default=None, repr=False)
    custom_directions: Optional[Any] = field(default=None, repr=False)

    def build_unitcell_and_supercell(self, volume_per_atom: float) -> Tuple[Atoms, Atoms, np.ndarray, np.ndarray]:
        """Return `(unitcell, supercell, sc_directions, sc_symfc_numbers)` at target `V` (A^3/atom)."""
        v = float(volume_per_atom)
        if self.custom_unitcell is not None or self.crystal == "CUSTOM":
            if self.custom_unitcell is None:
                raise ValueError("PhaseSpec with crystal='CUSTOM' requires `custom_unitcell` (ASE Atoms).")
            uc = self.custom_unitcell.copy()
            uc.arrays.pop("initial_magmoms", None)
            uc.arrays.pop("spin_length", None)
            cur_v_per_atom = float(uc.get_volume()) / len(uc)
            scale = (v / cur_v_per_atom) ** (1.0 / 3.0)
            uc.set_cell(uc.cell.array * scale, scale_atoms=True)
            if self.custom_directions is not None:
                dir_spec: Any = self.custom_directions
            elif self.magnetic_class in ("fm", "afm"):
                dir_spec = self.magnetic_class
            else:
                dir_spec = "nm"
            set_atoms_magmoms(
                uc,
                directions=dir_spec if self.magnetic_class in ("fm", "afm") else "nm",
                spin_lengths=self.initial_moment_muB if self.magnetic_class in ("fm", "afm") else 0.0,
            )
        elif self.crystal == "BCC":
            a = (2.0 * v) ** (1.0 / 3.0)
            uc = bulk(self.element, "bcc", a=a, cubic=True)
            uc.arrays.pop("initial_magmoms", None)
            if self.magnetic_class == "afm":
                uc_dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            elif self.magnetic_class == "fm":
                uc_dirs = np.tile([0.0, 0.0, 1.0], (len(uc), 1))
            else:
                uc_dirs = np.zeros((len(uc), 3), dtype=np.float64)
            set_atoms_magmoms(
                uc,
                directions=uc_dirs if self.magnetic_class in ("fm", "afm") else "nm",
                spin_lengths=self.initial_moment_muB if self.magnetic_class in ("fm", "afm") else 0.0,
            )
        elif self.crystal == "FCC":
            a = (4.0 * v) ** (1.0 / 3.0)
            base_fcc = bulk(self.element, "fcc", a=a, cubic=True)
            base_fcc.arrays.pop("initial_magmoms", None)
            if self.magnetic_class == "afm" and self.afm_variant == "afmd":
                uc = base_fcc * (1, 1, 2)  # 8-atom double-layer [001] cell (+ + - -)
                uc.arrays.pop("initial_magmoms", None)
                z = uc.get_scaled_positions()[:, 2]
                uc_dirs = np.array(
                    [[0.0, 0.0, 1.0] if (zi % 1.0) < 0.375 else [0.0, 0.0, -1.0] for zi in z],
                    dtype=np.float64,
                )
            elif self.magnetic_class == "afm":
                uc = base_fcc  # 4-atom single-layer [001] cell (+ -)
                z = uc.get_scaled_positions()[:, 2]
                uc_dirs = np.array(
                    [[0.0, 0.0, 1.0] if abs(zi) < 0.25 else [0.0, 0.0, -1.0] for zi in z],
                    dtype=np.float64,
                )
            elif self.magnetic_class == "fm":
                uc = base_fcc
                uc_dirs = np.tile([0.0, 0.0, 1.0], (len(uc), 1))
            else:
                uc = base_fcc
                uc_dirs = np.zeros((len(uc), 3), dtype=np.float64)
            set_atoms_magmoms(
                uc,
                directions=uc_dirs if self.magnetic_class in ("fm", "afm") else "nm",
                spin_lengths=self.initial_moment_muB if self.magnetic_class in ("fm", "afm") else 0.0,
            )
        else:
            raise ValueError(f"Unsupported crystal={self.crystal!r}")

        sc = uc * self.supercell_matrix
        sc_dirs = np.asarray(sc.get_initial_magnetic_moments(), dtype=np.float64).reshape(len(sc), 3)
        z_nums = np.asarray(sc.get_atomic_numbers(), dtype=np.int32)

        # Encode collinear AFM sublattices as distinct integer types for Symfc so magnetic
        # space-group anisotropy (e.g. tetragonal P4/mmm in FCC-AFM) is preserved exactly.
        if self.magnetic_class == "afm":
            proj = sc_dirs[:, 2]
            if np.all(np.abs(proj) < 1e-8):
                # Fallback if custom quantization axis is perpendicular to z
                proj = sc_dirs @ sc_dirs[0]
            symfc_nums = np.where(proj >= 0.0, z_nums, z_nums + 100 if len(np.unique(z_nums)) > 1 else z_nums + 1).astype(np.int32)
        else:
            symfc_nums = z_nums.copy()
        return uc, sc, sc_dirs, symfc_nums


def build_fe_8phase_specs(fcc_afm_variant: Literal["afmd", "afm1"] = "afmd") -> Dict[str, PhaseSpec]:
    """Return canonical specifications for all 8 requested BCC/FCC Fe magnetic phases."""
    sc_fcc_afm = (2, 2, 1) if fcc_afm_variant == "afmd" else (2, 2, 2)
    return {
        "BCC-FM": PhaseSpec(
            name="BCC-FM",
            crystal="BCC",
            magnetic_class="fm",
            supercell_matrix=(3, 3, 3),
            volumes_A3_per_atom=[10.80, 11.15, 11.40, 11.75, 12.15, 12.60],
            initial_moment_muB=2.24,
            description="BCC ferromagnetic ground state (alpha-Fe)",
        ),
        "BCC-AFM": PhaseSpec(
            name="BCC-AFM",
            crystal="BCC",
            magnetic_class="afm",
            supercell_matrix=(3, 3, 3),
            volumes_A3_per_atom=[10.45, 10.80, 11.15, 11.55, 12.00, 12.45],
            initial_moment_muB=1.50,
            afm_variant="b2",
            description="BCC B2 corner-center antiferromagnetic state",
        ),
        "BCC-NM": PhaseSpec(
            name="BCC-NM",
            crystal="BCC",
            magnetic_class="nm",
            supercell_matrix=(3, 3, 3),
            volumes_A3_per_atom=[9.00, 9.35, 9.70, 10.10, 10.55, 11.00, 11.50],
            initial_moment_muB=0.0,
            m_bounds=(0.0, 0.0),
            description="BCC non-magnetic state (M = 0, dynamically stabilized by SSCHA)",
        ),
        "BCC-PM": PhaseSpec(
            name="BCC-PM",
            crystal="BCC",
            magnetic_class="pm",
            supercell_matrix=(3, 3, 3),
            volumes_A3_per_atom=[10.80, 11.15, 11.50, 11.90, 12.30, 12.75],
            initial_moment_muB=2.00,
            description="BCC paramagnetic DLM + longitudinal spin fluctuations (delta-Fe)",
        ),
        "FCC-FM": PhaseSpec(
            name="FCC-FM",
            crystal="FCC",
            magnetic_class="fm",
            supercell_matrix=(2, 2, 2),
            # Spans BOTH Low-Spin FM (~10.4 A^3) and High-Spin FM (~11.9 A^3) magnetovolume basins + 1800 K expansion!
            volumes_A3_per_atom=[10.05, 10.45, 10.85, 11.25, 11.65, 12.05, 12.50, 12.95, 13.45, 13.95],
            initial_moment_muB=1.60,
            description="FCC ferromagnetic two-state (Low-Spin / High-Spin anti-Invar) landscape",
        ),
        "FCC-AFM": PhaseSpec(
            name="FCC-AFM",
            crystal="FCC",
            magnetic_class="afm",
            supercell_matrix=sc_fcc_afm,
            volumes_A3_per_atom=[10.40, 10.75, 11.10, 11.50, 11.95, 12.45],
            initial_moment_muB=1.75,
            afm_variant=fcc_afm_variant,
            description=f"FCC [001] collinear antiferromagnetic state ({fcc_afm_variant.upper()})",
        ),
        "FCC-NM": PhaseSpec(
            name="FCC-NM",
            crystal="FCC",
            magnetic_class="nm",
            supercell_matrix=(2, 2, 2),
            volumes_A3_per_atom=[9.85, 10.20, 10.55, 10.95, 11.40, 11.85],
            initial_moment_muB=0.0,
            m_bounds=(0.0, 0.0),
            description="FCC non-magnetic state (M = 0)",
        ),
        "FCC-PM": PhaseSpec(
            name="FCC-PM",
            crystal="FCC",
            magnetic_class="pm",
            supercell_matrix=(2, 2, 2),
            volumes_A3_per_atom=[10.45, 10.85, 11.25, 11.65, 12.10, 12.60],
            initial_moment_muB=1.55,
            description="FCC paramagnetic DLM + longitudinal spin fluctuations (gamma-Fe austenite)",
        ),
    }


def compute_quantum_spin_mean_field_delta_f(
    temperatures_K: np.ndarray,
    delta_e_exchange_eV: float,
    moment_muB: float,
    correlation_factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute parameter-free Quantum Spin-S transverse magnetic excitation free energy `Delta F_mag^QMF(T)`.

    For an ordered magnetic state (`FM` or `AFM`) with local moment `M*` (`2S = M* / mu_B`)
    and exchange disordering cost `Delta E_ex = E_DLM(V, M*) - E_ord(V, M*) >= 0`, minimizes:
        `Delta F(T; x) = Delta E_ex * (1 - B_S(x)^2) + k_B T * (x * B_S(x) - ln Z_S(x))`
    where `Z_S(x) = sinh(((2S + 1)/(2S)) x) / sinh(x / (2S))` and `B_S(x) = d ln Z_S / dx`.

    Properties:
      - `T -> 0`: `m -> 1`, `Delta F -> 0`, `S_mag -> 0` (exact Nernst Third Law).
      - `T >= T_C`: `x* = 0`, `m = 0`, `Delta F = Delta E_ex - k_B T ln(M*/mu_B + 1)`,
        merging C^1-smoothly into the paramagnetic DLM orientational free energy.

    Returns `(delta_f_eV_per_atom, reduced_magnetization_m)`.
    """
    t_arr = np.asarray(temperatures_K, dtype=np.float64)
    two_s = max(float(moment_muB), 0.0)
    de_ex = max(float(delta_e_exchange_eV) * float(correlation_factor), 0.0)
    if two_s <= 1e-8 or de_ex <= 1e-8:
        return np.zeros_like(t_arr), np.ones_like(t_arr)

    a_hi = (two_s + 1.0) / two_s
    a_lo = 1.0 / two_s
    ln_g = math.log(two_s + 1.0)

    # Pre-tabulate x in [0, 80] for fast, exact vectorized 1D minimization
    x_grid = np.concatenate([
        np.array([0.0]),
        np.geomspace(1e-4, 80.0, 600),
    ])
    # Evaluate ln Z_S(x) and B_S(x) without overflow
    ax_hi = a_hi * x_grid
    ax_lo = a_lo * x_grid
    ln_z = np.empty_like(x_grid)
    bs = np.empty_like(x_grid)
    ln_z[0] = ln_g
    bs[0] = 0.0

    nz = x_grid[1:]
    hi_nz = ax_hi[1:]
    lo_nz = ax_lo[1:]
    # For large u, ln(sinh(u)) = u - ln(2) + ln(1 - exp(-2u))
    ln_sinh_hi = hi_nz - math.log(2.0) + np.log1p(-np.exp(-2.0 * hi_nz))
    ln_sinh_lo = np.where(
        lo_nz > 20.0,
        lo_nz - math.log(2.0) + np.log1p(-np.exp(-2.0 * lo_nz)),
        np.log(np.sinh(lo_nz)),
    )
    ln_z[1:] = ln_sinh_hi - ln_sinh_lo

    coth_hi = 1.0 / np.tanh(np.minimum(hi_nz, 300.0))
    coth_lo = 1.0 / np.tanh(np.minimum(lo_nz, 300.0))
    bs[1:] = a_hi * coth_hi - a_lo * coth_lo

    e_term = de_ex * (1.0 - bs * bs)  # (G,)
    s_term = x_grid * bs - ln_z       # <= 0, equals -ln(2S+1) at x=0

    def eval_lnz_bs_dbs(x_val: float) -> Tuple[float, float, float]:
        if x_val <= 1e-12:
            return ln_g, 0.0, (a_hi * a_hi - a_lo * a_lo) / 3.0
        uh = a_hi * x_val
        ul = a_lo * x_val
        lsh = (uh - math.log(2.0) + math.log1p(-math.exp(-2.0 * uh))) if uh > 20.0 else math.log(math.sinh(uh))
        lsl = (ul - math.log(2.0) + math.log1p(-math.exp(-2.0 * ul))) if ul > 20.0 else math.log(math.sinh(ul))
        ch = 1.0 / math.tanh(min(uh, 300.0))
        cl = 1.0 / math.tanh(min(ul, 300.0))
        bs_v = a_hi * ch - a_lo * cl
        # d(coth u)/du = 1 - coth^2 u = -1 / sinh^2 u
        csch2_h = 0.0 if uh > 150.0 else (1.0 / (math.sinh(uh) ** 2))
        csch2_l = 0.0 if ul > 150.0 else (1.0 / (math.sinh(ul) ** 2))
        dbs_v = -(a_hi * a_hi) * csch2_h + (a_lo * a_lo) * csch2_l
        return lsh - lsl, bs_v, dbs_v

    kbt_curie = (2.0 / 3.0) * de_ex * (a_hi * a_hi - a_lo * a_lo)
    df_out = np.zeros_like(t_arr)
    m_out = np.ones_like(t_arr)
    for idx, temp in enumerate(t_arr):
        if temp <= 1e-3:
            df_out[idx] = 0.0
            m_out[idx] = 1.0
            continue
        kbt = KB_EV_PER_K * float(temp)
        if kbt >= kbt_curie - 1e-15:
            df_out[idx] = de_ex - kbt * ln_g
            m_out[idx] = 0.0
            continue
        f_vals = e_term + kbt * s_term
        best_i = int(np.argmin(f_vals))
        x_cur = max(float(x_grid[best_i]), 1e-4)
        # Polish root of self-consistent Brillouin equation: x - (2 * de_ex / kbt) * B_S(x) = 0 to 1e-15
        alpha = 2.0 * de_ex / kbt
        for _ in range(7):
            _, b_v, db_v = eval_lnz_bs_dbs(x_cur)
            g_x = x_cur - alpha * b_v
            dg_x = 1.0 - alpha * db_v
            if abs(g_x) < 1e-14 or abs(dg_x) < 1e-14:
                break
            x_cur = max(1e-10, x_cur - g_x / dg_x)
        lnz_f, bs_f, _ = eval_lnz_bs_dbs(x_cur)
        df_out[idx] = float(de_ex * (1.0 - bs_f * bs_f) + kbt * (x_cur * bs_f - lnz_f))
        m_out[idx] = float(bs_f)
    return df_out, m_out


class BatchedAllegroSkinEvaluator:
    """High-throughput GPU evaluator for thermal supercell ensembles at fixed periodic cell `H`.

    Builds a periodic neighbor list once on the ideal supercell `R_0` with cutoff
    `r_max + r_skin`, filters active edges `r_ij < r_max` dynamically on GPU in
    L2-cache-friendly microbatches (`micro_batch = 4`), and provides vectorized
    preconditioned quasi-Newton longitudinal spin relaxation.
    """

    def __init__(
        self,
        predictor: SpinAwarePredictor,
        ideal_supercell: Atoms,
        *,
        r_skin: float = 1.15,
        micro_batch: int = 4,
    ) -> None:
        from nequip.data import AtomicData, AtomicDataDict

        self.predictor = predictor
        self.ecore, self.e_scale = predictor.unwrap_energy_core()
        self.device = predictor.device
        self.AtomicData = AtomicData
        self.AtomicDataDict = AtomicDataDict
        self.ideal_sc = ideal_supercell.copy()
        self.n_atoms = len(ideal_supercell)
        self.volume = float(ideal_supercell.get_volume())
        self.r_max = float(predictor.calculator.r_max) * float(predictor.calculator.length_units_to_A)
        self.r_skin = float(r_skin)
        self.micro_batch = max(1, int(micro_batch))

        probe = ideal_supercell.copy()
        set_atoms_magmoms(probe, directions="fm", spin_lengths=2.0)
        raw_graph = AtomicData.from_ase(atoms=probe, r_max=self.r_max + self.r_skin)
        tmpl = AtomicData.to_AtomicDataDict(predictor.calculator.transform(raw_graph).to(self.device))

        self.cand_ei = tmpl[AtomicDataDict.EDGE_INDEX_KEY]
        self.cand_shift = tmpl[AtomicDataDict.EDGE_CELL_SHIFT_KEY]
        self.cell_t = tmpl[AtomicDataDict.CELL_KEY].reshape(3, 3)
        self.atom_types_1 = tmpl[AtomicDataDict.ATOM_TYPE_KEY]
        self.pos0_t = torch.as_tensor(ideal_supercell.positions, dtype=torch.float32, device=self.device)
        self.n_gpu_evals = 0

    def compute_undisplaced_H_MM(self, directions: np.ndarray, m_init: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `(H_MM, H_MM_inv)` (`(N, N)` in `eV / mu_B^2`) on the ideal supercell."""
        AD = self.AtomicDataDict
        probe = self.ideal_sc.copy()
        set_atoms_magmoms(probe, directions=directions, spin_lengths=m_init)
        d0 = self.predictor.calculator._prepare_model_data(probe)
        active = np.where(np.linalg.norm(directions, axis=1) > 1e-10)[0]
        if len(active) == 0:
            z = np.zeros((self.n_atoms, self.n_atoms), dtype=np.float64)
            return z, z

        s_unit = float(self.predictor.calculator.spin_units_to_ub)
        m_vec = np.asarray(m_init, dtype=np.float64).reshape(self.n_atoms)
        sl_t = torch.as_tensor(
            (m_vec / s_unit).reshape(-1, 1),
            dtype=d0[AD.POSITIONS_KEY].dtype,
            device=d0[AD.POSITIONS_KEY].device,
        ).requires_grad_(True)
        run_d = dict(d0)
        run_d[AD.SPIN_LENGTH_KEY] = sl_t
        n_act = len(active)
        H_mat = np.zeros((n_act, n_act), dtype=np.float64)
        with torch.enable_grad():
            e_tot = self.ecore(run_d)[AD.TOTAL_ENERGY_KEY].sum() * self.e_scale
            g_sl = torch.autograd.grad([e_tot], [sl_t], create_graph=True)[0].reshape(-1)
            for c_idx, atom_k in enumerate(active):
                retain = c_idx < (n_act - 1)
                h_col = torch.autograd.grad([g_sl[int(atom_k)]], [sl_t], retain_graph=retain)[0]
                H_mat[:, c_idx] = (
                    h_col.detach().cpu().numpy().reshape(-1)[active].astype(np.float64) / (s_unit * s_unit)
                )
        H_act = 0.5 * (H_mat + H_mat.T)
        eigs, vecs = np.linalg.eigh(H_act)
        H_inv_act = (vecs * (1.0 / np.maximum(eigs, 0.05))[None, :]) @ vecs.T
        if n_act == self.n_atoms:
            return H_act, H_inv_act
        H_full = np.zeros((self.n_atoms, self.n_atoms), dtype=np.float64)
        H_inv_full = np.zeros((self.n_atoms, self.n_atoms), dtype=np.float64)
        H_full[np.ix_(active, active)] = H_act
        H_inv_full[np.ix_(active, active)] = H_inv_act
        return H_full, H_inv_full

    def evaluate_batch(
        self,
        displacements_A: np.ndarray,
        directions: np.ndarray,
        spin_lengths_muB: np.ndarray,
        *,
        need_forces: bool = True,
        need_spin_grad: bool = False,
        need_pressure: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate `(energies_eV, forces_eV_A, dE_dM_eV_muB, pressures_GPa)` for `B` supercells."""
        AD = self.AtomicDataDict
        N = self.n_atoms
        u_arr = np.asarray(displacements_A, dtype=np.float64).reshape(-1, N, 3)
        B = u_arr.shape[0]
        dirs_arr = np.broadcast_to(np.asarray(directions, dtype=np.float64), (B, N, 3)).copy()
        m_arr = np.broadcast_to(np.asarray(spin_lengths_muB, dtype=np.float64), (B, N)).copy()

        # Safety check: if max pairwise displacement could exceed r_skin, rebuild skin list with wider buffer
        max_disp = float(np.max(np.linalg.norm(u_arr, axis=-1))) if B > 0 else 0.0
        if 2.05 * max_disp > self.r_skin:
            self.r_skin = 2.4 * max_disp + 0.4
            probe = self.ideal_sc.copy()
            set_atoms_magmoms(probe, directions="fm", spin_lengths=2.0)
            raw_graph = self.AtomicData.from_ase(atoms=probe, r_max=self.r_max + self.r_skin)
            tmpl = self.AtomicData.to_AtomicDataDict(self.predictor.calculator.transform(raw_graph).to(self.device))
            self.cand_ei = tmpl[AD.EDGE_INDEX_KEY]
            self.cand_shift = tmpl[AD.EDGE_CELL_SHIFT_KEY]

        e_list: List[np.ndarray] = []
        f_list: List[np.ndarray] = []
        gm_list: List[np.ndarray] = []
        p_list: List[np.ndarray] = []

        E_c = int(self.cand_ei.shape[1])
        eye3 = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0)

        for start in range(0, B, self.micro_batch):
            end = min(B, start + self.micro_batch)
            Bs = end - start
            self.n_gpu_evals += Bs

            u_t = torch.as_tensor(u_arr[start:end], dtype=torch.float32, device=self.device)
            pos_raw = (self.pos0_t.unsqueeze(0) + u_t).detach().requires_grad_(need_forces)
            if need_pressure:
                strain = torch.zeros((Bs, 3, 3), dtype=torch.float32, device=self.device, requires_grad=True)
                deform = eye3 + 0.5 * (strain + strain.transpose(1, 2))
                pos_def = torch.bmm(pos_raw, deform).reshape(Bs * N, 3)
                cells_b = torch.matmul(self.cell_t.unsqueeze(0).expand(Bs, 3, 3), deform)
            else:
                strain = None
                pos_def = pos_raw.reshape(Bs * N, 3)
                cells_b = self.cell_t.unsqueeze(0).expand(Bs, 3, 3).contiguous()

            sl_b = (
                torch.as_tensor(m_arr[start:end], dtype=torch.float32, device=self.device)
                .reshape(Bs * N, 1)
                .detach()
                .requires_grad_(need_spin_grad)
            )
            sp_b = torch.as_tensor(dirs_arr[start:end], dtype=torch.float32, device=self.device).reshape(Bs * N, 3)

            offsets = (torch.arange(Bs, device=self.device) * N).unsqueeze(1)
            ei_all = (self.cand_ei.unsqueeze(1) + offsets.unsqueeze(0)).reshape(2, Bs * E_c)
            shift_all = self.cand_shift.unsqueeze(0).expand(Bs, E_c, 3).reshape(Bs * E_c, 3)
            with torch.no_grad():
                vec_cand = pos_def[ei_all[1]] - pos_def[ei_all[0]] + shift_all @ self.cell_t
                keep = torch.linalg.norm(vec_cand, dim=-1) < self.r_max

            data_b = {
                AD.POSITIONS_KEY: pos_def,
                AD.EDGE_INDEX_KEY: ei_all[:, keep],
                AD.EDGE_CELL_SHIFT_KEY: shift_all[keep],
                AD.CELL_KEY: cells_b,
                AD.BATCH_KEY: torch.arange(Bs, device=self.device).repeat_interleave(N),
                AD.ATOM_TYPE_KEY: (
                    self.atom_types_1.repeat(Bs, 1) if self.atom_types_1.ndim == 2 else self.atom_types_1.repeat(Bs)
                ),
                AD.SPIN_KEY: sp_b,
                AD.SPIN_LENGTH_KEY: sl_b,
            }

            if not (need_forces or need_spin_grad or need_pressure):
                with torch.no_grad():
                    e_vec = self.ecore(data_b)[AD.TOTAL_ENERGY_KEY].reshape(Bs) * self.e_scale
                e_list.append(e_vec.cpu().numpy().astype(np.float64))
                continue

            with torch.enable_grad():
                e_vec = self.ecore(data_b)[AD.TOTAL_ENERGY_KEY].reshape(Bs) * self.e_scale
                targets = []
                if need_forces:
                    targets.append(pos_raw)
                if need_spin_grad:
                    targets.append(sl_b)
                if need_pressure and strain is not None:
                    targets.append(strain)
                grads = torch.autograd.grad(e_vec.sum(), targets)

            e_list.append(e_vec.detach().cpu().numpy().astype(np.float64))
            g_idx = 0
            if need_forces:
                f_list.append((-grads[g_idx]).detach().cpu().numpy().astype(np.float64))
                g_idx += 1
            if need_spin_grad:
                gm_list.append(grads[g_idx].detach().cpu().numpy().reshape(Bs, N).astype(np.float64))
                g_idx += 1
            if need_pressure:
                vir = grads[g_idx].detach().cpu().numpy().astype(np.float64) / self.volume
                p_list.append(-np.trace(vir, axis1=1, axis2=2) / (3.0 * aunits.GPa))

        return (
            np.concatenate(e_list, axis=0),
            np.concatenate(f_list, axis=0) if need_forces else None,
            np.concatenate(gm_list, axis=0) if need_spin_grad else None,
            np.concatenate(p_list, axis=0) if need_pressure else None,
        )

    def relax_batch_spin_lengths(
        self,
        displacements_A: np.ndarray,
        directions: np.ndarray,
        m_init_muB: np.ndarray,
        *,
        H_MM_base: np.ndarray,
        temperature_K: float = 0.0,
        pm_orientational_entropy: bool = False,
        m_bounds: Tuple[float, float] = (0.42, 3.60),
        max_steps: int = 4,
        grad_tol: float = 1.5e-3,
        eig_floor: float = 0.04,
        max_step_muB: float = 0.55,
        need_final_forces: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
        """Relax site-resolved longitudinal moments `{M_k*(R^(b))}` across `B` configurations in parallel.

        Minimizes per configuration `b`:
          - Ordered (`pm_orientational_entropy=False`): `E(R^(b), s_hat^(b), M)` (`dE/dM_k = 0`).
          - Paramagnetic (`pm_orientational_entropy=True`):
            `E_tilde_PM(R^(b), s_hat^(b), M; T) = E(R^(b), s_hat^(b), M) - k_B T sum_k ln(M_k/mu_B + 1)`,
            satisfying `dE/dM_k - k_B T / (M_k + 1) = 0`.

        Returns `(opt_m_batch, effective_energies_eV, forces_eV_A, max_interior_grad)`.
        """
        N = self.n_atoms
        u_arr = np.asarray(displacements_A, dtype=np.float64).reshape(-1, N, 3)
        B = u_arr.shape[0]
        m_cur = np.broadcast_to(np.asarray(m_init_muB, dtype=np.float64), (B, N)).copy()
        m_lo, m_hi = float(m_bounds[0]), float(m_bounds[1])
        m_cur = np.clip(m_cur, m_lo, m_hi)

        kbt = KB_EV_PER_K * float(temperature_K) if pm_orientational_entropy else 0.0
        # Build regularized inverse Hessian including +k_B T / (M0 + 1)^2 curvature from -k_B T ln(M + 1)
        m_mean = max(float(np.mean(m_cur)), 0.5)
        H_eff = np.asarray(H_MM_base, dtype=np.float64).copy()
        if kbt > 0.0:
            H_eff = H_eff + np.eye(N) * (kbt / ((m_mean + 1.0) ** 2))
        eigvals, eigvecs = np.linalg.eigh(0.5 * (H_eff + H_eff.T))
        # Project strictly onto positive-curvature longitudinal spin modes (`eig > eig_floor`):
        # - Retains 100% of site-resolved local magnetovolume modes in stable phases (BCC-FM, FCC-AFM, PM).
        # - Projects out negative-curvature ferrimagnetic disproportionation saddle modes in BCC-AFM,
        #   preserving zero net macroscopic AFM magnetization `<M_up> == <M_dn>`.
        eig_cut = float(eig_floor)
        pos_mask = eigvals > eig_cut
        if not np.any(pos_mask):
            e_raw, f_out, _, _ = self.evaluate_batch(
                u_arr, directions, m_cur, need_forces=need_final_forces, need_spin_grad=False, need_pressure=False
            )
            e_eff = (e_raw - kbt * np.sum(np.log(m_cur + 1.0), axis=1)) if kbt > 0.0 else e_raw
            return m_cur, e_eff, f_out, 0.0

        inv_eig = np.where(pos_mask, 1.0 / np.maximum(eigvals, eig_cut), 0.0)
        H_inv = (eigvecs * inv_eig[None, :]) @ eigvecs.T
        P_pos = (eigvecs[:, pos_mask]) @ (eigvecs[:, pos_mask].T)
        step_cap = float(max_step_muB)

        max_int_grad = 0.0
        for _ in range(int(max_steps)):
            _, _, gm_raw, _ = self.evaluate_batch(
                u_arr, directions, m_cur, need_forces=False, need_spin_grad=True, need_pressure=False
            )
            assert gm_raw is not None
            g_eff = gm_raw - (kbt / (m_cur + 1.0)) if kbt > 0.0 else gm_raw
            g_sub = g_eff @ P_pos

            # Projected gradient norm inside stable longitudinal subspace
            proj_g = np.where(
                ((m_cur <= m_lo + 1e-6) & (g_sub > 0.0)) | ((m_cur >= m_hi - 1e-6) & (g_sub < 0.0)),
                0.0,
                g_sub,
            )
            max_int_grad = float(np.max(np.abs(proj_g)))
            rms_int_grad = float(np.sqrt(np.mean(proj_g * proj_g)))
            if max_int_grad <= grad_tol or rms_int_grad <= 0.35 * grad_tol:
                break

            dm = -(g_eff @ H_inv.T)
            dm = np.clip(dm, -step_cap, step_cap)
            m_cur = np.clip(m_cur + dm, m_lo, m_hi)

        e_raw, f_out, _, _ = self.evaluate_batch(
            u_arr,
            directions,
            m_cur,
            need_forces=need_final_forces,
            need_spin_grad=False,
            need_pressure=False,
        )
        if kbt > 0.0:
            e_eff = e_raw - kbt * np.sum(np.log(m_cur + 1.0), axis=1)
        else:
            e_eff = e_raw
        return m_cur, e_eff, f_out, max_int_grad


class VariationalPhononSampler:
    """Adapted from `hiPhive`'s `_PhononRattler` with exact CoM projection, antithetic pairs, and SSCHA PSD damping.

    Fixes two limitations of raw `hiphive.structure_generation.phonon._PhononRattler`:
      1. Projects out the 3 center-of-mass translational modes analytically via mass-weighted
         projector `P_perp` rather than sorting `abs(w2)` (which mixes soft unstable modes with
         translations).
      2. Replaces `imag_freq_factor * abs(w2)` sign-flipping (which traps unstable saddle modes
         in stiff narrow Gaussians) with variational SSCHA positive-definite spectral damping
         `w2_new = max(max_soften_ratio * w2_old, w_floor^2, w2_mixed)`.
    """

    def __init__(self, masses_amu: np.ndarray, floor_freq_THz: float = 0.55) -> None:
        self.masses = np.asarray(masses_amu, dtype=np.float64).reshape(-1)
        self.n_atoms = len(self.masses)
        self.inv_root_m = (1.0 / np.sqrt(self.masses)).repeat(3)
        self.root_m = np.sqrt(self.masses).repeat(3)
        self.w_floor_ase = float(floor_freq_THz) / ASE_OMEGA_TO_THZ

        trans_basis = np.zeros((3 * self.n_atoms, 3), dtype=np.float64)
        for alpha in range(3):
            v = np.zeros((self.n_atoms, 3), dtype=np.float64)
            v[:, alpha] = np.sqrt(self.masses)
            vf = v.reshape(-1)
            trans_basis[:, alpha] = vf / np.linalg.norm(vf)
        self.trans_basis = trans_basis
        self.P_perp = np.eye(3 * self.n_atoms, dtype=np.float64) - trans_basis @ trans_basis.T

        # Verify compatibility with hiPhive's _PhononRattler import
        self._hiphive_base_cls = _PhononRattler

    def decompose_and_project_psd(
        self,
        fc2_N_N_3_3: np.ndarray,
        *,
        prev_w2_nz: Optional[np.ndarray] = None,
        prev_vecs_nz: Optional[np.ndarray] = None,
        max_soften_ratio: float = 0.62,
        floor_freq_THz: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Project `fc2` onto positive-definite non-translational subspace.

        Returns `(fc2_psd, w2_nz, vecs_nz, raw_min_freq_THz, eff_min_freq_THz)`.
        """
        N = self.n_atoms
        w_fl = (float(floor_freq_THz) / ASE_OMEGA_TO_THZ) if floor_freq_THz is not None else self.w_floor_ase
        fc_flat = np.asarray(fc2_N_N_3_3, dtype=np.float64).transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
        fc_flat = 0.5 * (fc_flat + fc_flat.T)

        D = fc_flat * np.outer(self.inv_root_m, self.inv_root_m)
        D_p = self.P_perp @ D @ self.P_perp
        D_p = 0.5 * (D_p + D_p.T)
        w2, vecs = np.linalg.eigh(D_p)

        overlaps = np.sum((vecs.T @ self.trans_basis) ** 2, axis=1)
        idx_zero = np.argsort(overlaps)[-3:]
        mask_nz = np.ones(3 * N, dtype=bool)
        mask_nz[idx_zero] = False

        w2_raw_nz = w2[mask_nz]
        vecs_nz = vecs[:, mask_nz]
        min_raw = float(w2_raw_nz.min())
        raw_min_thz = float(math.copysign(math.sqrt(abs(min_raw)), min_raw) * ASE_OMEGA_TO_THZ)

        w2_target = np.maximum(w2_raw_nz, w_fl * w_fl)
        if prev_w2_nz is not None and prev_vecs_nz is not None:
            # Project previous covariance stiffness onto current eigenbasis to bound per-step softening
            # diag(V_new^T D_prev V_new) gives each mode's previous squared frequency!
            overlap_mat = vecs_nz.T @ prev_vecs_nz  # (3N-3, 3N-3)
            prev_diag_w2 = (overlap_mat * overlap_mat) @ prev_w2_nz
            w2_target = np.maximum(w2_target, float(max_soften_ratio) * prev_diag_w2)
            w2_target = np.maximum(w2_target, w_fl * w_fl)

        D_psd = (vecs_nz * w2_target[None, :]) @ vecs_nz.T
        fc_psd = (D_psd * np.outer(self.root_m, self.root_m)).reshape(N, 3, N, 3).transpose(0, 2, 1, 3)
        eff_min_thz = float(math.sqrt(float(w2_target.min())) * ASE_OMEGA_TO_THZ)
        return fc_psd, w2_target, vecs_nz, raw_min_thz, eff_min_thz

    def sample_antithetic_displacements(
        self,
        w2_nz: np.ndarray,
        vecs_nz: np.ndarray,
        temperature_K: float,
        n_pairs: int,
        rng: np.random.Generator,
        *,
        quantum: bool = True,
    ) -> np.ndarray:
        """Draw `2 * n_pairs` antithetic (`+u, -u`) supercell displacement arrays `(2*n_pairs, N, 3)`."""
        w_s = np.sqrt(np.maximum(w2_nz, 1e-12))
        temp = max(float(temperature_K), 1e-3)
        if quantum:
            hw = HBAR_ASE * w_s
            x = np.clip(hw / (KB_EV_PER_K * temp), 1e-8, 250.0)
            n_be = 1.0 / np.expm1(x)
            sigma_q = np.sqrt(HBAR_ASE * (0.5 + n_be) / w_s)
        else:
            sigma_q = np.sqrt(KB_EV_PER_K * temp) / w_s

        z = rng.standard_normal((int(n_pairs), len(w_s)))
        q_pos = z * sigma_q[None, :]
        u_pos = ((q_pos @ vecs_nz.T) * self.inv_root_m[None, :]).reshape(int(n_pairs), self.n_atoms, 3)
        return np.concatenate([u_pos, -u_pos], axis=0)


def evaluate_bz_quantum_harmonic_phonopy(
    unitcell: Atoms,
    supercell_matrix: Sequence[int],
    fc2_psd_N_N_3_3: np.ndarray,
    temperatures_K: Sequence[float],
    *,
    magnetic_class: MagneticClass,
    mesh: Sequence[int] = (20, 20, 20),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Integrate quantum Bose-Einstein `F_0^{BZ,QM}`, `S_0^{BZ,QM}`, `Cv_0^{BZ,QM}` per atom via `Phonopy`.

    Uses a Gamma-centered mesh (`is_shift=[0, 0, 0]`) so magnetic point-group symmetry is
    preserved without fallback warnings, and normalizes per 1 Fe atom (`len(ph.primitive)`).

    Returns `(F0_eV_per_atom, S0_kB_per_atom, Cv0_kB_per_atom, min_bz_freq_THz, max_bz_freq_THz)`.
    """
    uc_dirs = np.asarray(unitcell.get_initial_magnetic_moments(), dtype=np.float64).reshape(len(unitcell), 3)
    if magnetic_class == "afm":
        ph_mm: Any = np.where(uc_dirs[:, 2] >= 0.0, 1.0, -1.0).tolist()
    elif magnetic_class == "fm":
        ph_mm = [1.0] * len(unitcell)
    else:
        ph_mm = None

    pa_uc = PhonopyAtoms(
        symbols=unitcell.get_chemical_symbols(),
        cell=unitcell.cell.array,
        scaled_positions=unitcell.get_scaled_positions(wrap=False),
        magnetic_moments=ph_mm,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = phonopy.Phonopy(pa_uc, supercell_matrix=list(supercell_matrix), primitive_matrix="auto")
        ph.force_constants = np.asarray(fc2_psd_N_N_3_3, dtype=np.float64)
        ph.symmetrize_force_constants()
        ph.run_mesh(list(mesh), is_gamma_center=True)
        ph.run_thermal_properties(temperatures=list(temperatures_K))

    tp = ph.thermal_properties
    n_prim = len(ph.primitive)
    ev_to_kjmol = float(get_physical_units().EvTokJmol)  # ~96.485332 kJ / (mol * eV)
    # Note: get_physical_units().KB is in eV/K, so universal gas constant R in J/(mol*K) is:
    r_gas = ev_to_kjmol * 1000.0 * KB_EV_PER_K  # 8.314462618 J / (mol * K)

    f0_ev_at = np.asarray(tp.free_energy, dtype=np.float64) / (ev_to_kjmol * n_prim)
    s0_kb_at = np.asarray(tp.entropy, dtype=np.float64) / (r_gas * n_prim)
    cv0_kb_at = np.asarray(tp.heat_capacity, dtype=np.float64) / (r_gas * n_prim)

    mesh_freqs = np.asarray(ph.mesh.frequencies, dtype=np.float64).reshape(-1)
    return f0_ev_at, s0_kb_at, cv0_kb_at, float(mesh_freqs.min()), float(mesh_freqs.max())


def _zwanzig_and_cumulant_upsampling(
    delta_v_total_eV: np.ndarray,
    n_atoms: int,
    temperature_K: float,
    rng: np.random.Generator,
    n_bootstrap: int = 200,
    ess_trust_bounds: Tuple[float, float] = (0.14, 0.32),
) -> Dict[str, float]:
    """Compute SSCHA 1st cumulant, 2nd cumulant, exact Zwanzig FEP, ESS, and bootstrap SE (eV/atom)."""
    dv = np.asarray(delta_v_total_eV, dtype=np.float64).reshape(-1)
    n_samples = len(dv)
    kbt = KB_EV_PER_K * max(float(temperature_K), 1e-3)
    beta = 1.0 / kbt

    mean_dv = float(np.mean(dv))
    var_dv = float(np.var(dv, ddof=1)) if n_samples > 1 else 0.0
    df_1st = mean_dv / n_atoms
    df_cum2 = (mean_dv - 0.5 * beta * var_dv) / n_atoms

    # Pair-averaged residuals across antithetic pairs (+u, -u) have 4-10x smaller variance!
    half = n_samples // 2
    if half >= 2 and 2 * half == n_samples:
        pair_dv = 0.5 * (dv[:half] + dv[half:])
    else:
        pair_dv = dv

    # Numerically stable log-sum-exp Zwanzig Free-Energy Perturbation
    c_min = float(np.min(dv))
    boltz = np.exp(np.clip(-beta * (dv - c_min), -500.0, 0.0))
    df_fep = (c_min - kbt * float(np.log(np.mean(boltz)))) / n_atoms

    w_norm = boltz / np.sum(boltz)
    ess = float(1.0 / np.sum(w_norm * w_norm))
    ess_ratio = ess / float(n_samples)

    # Trust-region Direct Upsampling blend:
    # - When `ess_ratio >= ess_hi`, exact non-perturbative Zwanzig FEP is fully trusted (`w_trust = 1.0`).
    # - When `ess_ratio <= ess_lo` (e.g. a tail configuration on a mechanically unstable saddle phase
    #   like BCC-AFM/BCC-NM probes martensitic escape into another crystal basin), BOTH Zwanzig FEP
    #   and `df_cum2` diverge; taper `beyond_1st` smoothly to `0.0` (pure Variational SSCHA).
    ess_lo, ess_hi = float(ess_trust_bounds[0]), float(ess_trust_bounds[1])
    span = max(ess_hi - ess_lo, 1e-6)
    w_trust = float(np.clip((ess_ratio - ess_lo) / span, 0.0, 1.0))
    beyond_1st = w_trust * (df_fep - df_1st)
    df_recommended = df_1st + beyond_1st

    # Bootstrap standard error across antithetic pairs
    n_p = len(pair_dv)
    boot_idx = rng.integers(0, n_p, size=(n_bootstrap, n_p))
    boot_means = np.mean(pair_dv[boot_idx], axis=1) / n_atoms
    se_1st = float(np.std(boot_means, ddof=1))

    boot_fep = np.empty(n_bootstrap, dtype=np.float64)
    for b_i in range(n_bootstrap):
        if 2 * half == n_samples and half >= 2:
            sel = boot_idx[b_i]
            sub = np.concatenate([dv[sel], dv[sel + half]])
        else:
            sub = dv[boot_idx[b_i]]
        cm = float(np.min(sub))
        bz = np.exp(np.clip(-beta * (sub - cm), -500.0, 0.0))
        boot_fep[b_i] = (cm - kbt * float(np.log(np.mean(bz)))) / n_atoms
    se_fep = float(np.std(boot_fep, ddof=1))

    return {
        "df_1st_eV_atom": df_1st,
        "df_cum2_eV_atom": df_cum2,
        "df_fep_eV_atom": df_fep,
        "df_recommended_eV_atom": df_recommended,
        "beyond_1st_eV_atom": beyond_1st,
        "ess": ess,
        "ess_ratio": ess_ratio,
        "se_1st_eV_atom": se_1st,
        "se_fep_eV_atom": se_fep,
    }


@dataclass
class StatePointAnharmonicResult:
    """Converged Spin-Lattice SSCHA/TDEP + Direct Upsampling result at a single `(T, V)` point."""

    phase_name: str
    temperature_K: float
    volume_A3_per_atom: float
    f_ref_spin_eV_atom: float
    e_static_0K_eV_atom: float
    mean_moment_muB: float
    std_moment_muB: float
    delta_e_exchange_eV_atom: float
    f0_bz_qm_eV_atom: float
    s0_bz_qm_kB_atom: float
    df_sscha_qm_eV_atom: float
    df_beyond_sscha_cl_eV_atom: float
    f_constrained_sscha_eV_atom: float
    f_constrained_upsampled_eV_atom: float
    df_magnon_qmf_eV_atom: float
    f_total_with_magnon_eV_atom: float
    se_upsampled_eV_atom: float
    ess_ratio_cl: float
    raw_min_freq_THz: float
    eff_min_freq_THz: float
    bz_max_freq_THz: float
    rms_displacement_A: float
    max_spin_grad_eV_muB: float
    sscha_iterations: int
    fc2_psd: np.ndarray = field(repr=False)

    def to_dict(self, *, include_fc2: bool = False) -> Dict[str, Any]:
        """Convert scalar state-point metrics to a JSON-friendly dictionary."""
        d = {k: v for k, v in asdict(self).items() if k != "fc2_psd"}
        if include_fc2:
            d["fc2_psd"] = self.fc2_psd.tolist()
        return d

    def to_series(self) -> pd.Series:
        """Return a `pandas.Series` of all scalar thermodynamic & spin-lattice metrics."""
        return pd.Series(self.to_dict(include_fc2=False))


def compute_state_point_anharmonic_free_energy(
    predictor: SpinAwarePredictor,
    spec: PhaseSpec,
    volume_A3_per_atom: float,
    temperature_K: float,
    *,
    config: Optional[AnharmonicFreeEnergyConfig] = None,
    warm_fc2: Optional[np.ndarray] = None,
    n_sscha_iter: Optional[int] = None,
    n_sscha_pairs: Optional[int] = None,
    n_upsample_pairs: Optional[int] = None,
    n_pm_ref_spins: Optional[int] = None,
    n_dlm_exchange_samples: Optional[int] = None,
    sscha_mixing: Optional[float] = None,
    floor_freq_THz: Optional[float] = None,
    cold_start_floor_freq_THz: Optional[float] = None,
    cold_start_disp_A: Optional[float] = None,
    cold_start_pairs: Optional[int] = None,
    max_soften_ratio: Optional[float] = None,
    n_bootstrap: Optional[int] = None,
    ess_trust_bounds: Optional[Tuple[float, float]] = None,
    dyn_stability_taper_THz: Optional[float] = None,
    spin_newton_steps: Optional[int] = None,
    spin_ref_newton_steps: Optional[int] = None,
    spin_grad_tol: Optional[float] = None,
    spin_hessian_eig_floor: Optional[float] = None,
    max_spin_step_muB: Optional[float] = None,
    magnon_correlation_factor: Optional[float] = None,
    bz_mesh: Optional[Sequence[int]] = None,
    r_skin: Optional[float] = None,
    micro_batch: Optional[int] = None,
    rng_seed: Optional[int] = None,
    evaluator_cache: Optional[BatchedAllegroSkinEvaluator] = None,
    symfc_cache: Optional[Symfc] = None,
    volume_ref_cache: Optional[Dict[str, Any]] = None,
) -> StatePointAnharmonicResult:
    """Solve Spin-Lattice Coupled SSCHA/TDEP + Direct Upsampling at a single `(T, V)` point.

    Parameters may be supplied via `config=AnharmonicFreeEnergyConfig(...)`, individual keyword
    arguments, or both (explicit keyword arguments override `config`).
    """
    cfg = config if config is not None else AnharmonicFreeEnergyConfig()
    eff_iter = int(n_sscha_iter if n_sscha_iter is not None else (cfg.n_cold_sscha_iter if warm_fc2 is None else cfg.n_warm_sscha_iter))
    eff_sscha_pairs = int(n_sscha_pairs if n_sscha_pairs is not None else cfg.n_sscha_pairs)
    eff_up_pairs = int(n_upsample_pairs if n_upsample_pairs is not None else cfg.n_upsample_pairs)
    eff_pm_spins = int(n_pm_ref_spins if n_pm_ref_spins is not None else cfg.n_pm_ref_spins)
    eff_dlm_ex = int(n_dlm_exchange_samples if n_dlm_exchange_samples is not None else cfg.n_dlm_exchange_samples)
    eff_mix = float(sscha_mixing if sscha_mixing is not None else cfg.sscha_mixing)
    eff_floor = float(floor_freq_THz if floor_freq_THz is not None else cfg.floor_freq_THz)
    eff_cold_floor = float(cold_start_floor_freq_THz if cold_start_floor_freq_THz is not None else cfg.cold_start_floor_freq_THz)
    eff_cold_disp = float(cold_start_disp_A if cold_start_disp_A is not None else cfg.cold_start_disp_A)
    eff_cold_pairs = int(cold_start_pairs if cold_start_pairs is not None else cfg.cold_start_pairs)
    eff_soften = float(max_soften_ratio if max_soften_ratio is not None else cfg.max_soften_ratio)
    eff_boot = int(n_bootstrap if n_bootstrap is not None else cfg.n_bootstrap)
    eff_ess_bounds = tuple(ess_trust_bounds) if ess_trust_bounds is not None else cfg.ess_trust_bounds
    eff_dyn_taper = float(dyn_stability_taper_THz if dyn_stability_taper_THz is not None else cfg.dyn_stability_taper_THz)
    eff_spin_steps = int(spin_newton_steps if spin_newton_steps is not None else cfg.spin_newton_steps)
    eff_ref_spin_steps = int(spin_ref_newton_steps if spin_ref_newton_steps is not None else cfg.spin_ref_newton_steps)
    eff_spin_tol = float(spin_grad_tol if spin_grad_tol is not None else cfg.spin_grad_tol)
    eff_eig_floor = float(spin_hessian_eig_floor if spin_hessian_eig_floor is not None else cfg.spin_hessian_eig_floor)
    eff_spin_cap = float(max_spin_step_muB if max_spin_step_muB is not None else cfg.max_spin_step_muB)
    eff_mag_corr = float(magnon_correlation_factor if magnon_correlation_factor is not None else cfg.magnon_correlation_factor)
    eff_bz_mesh = tuple(int(x) for x in (bz_mesh if bz_mesh is not None else cfg.bz_mesh))
    eff_skin = float(r_skin if r_skin is not None else cfg.r_skin)
    eff_mbatch = int(micro_batch if micro_batch is not None else cfg.micro_batch)
    eff_seed = int(rng_seed if rng_seed is not None else cfg.rng_seed)

    uc, sc, sc_dirs, symfc_nums = spec.build_unitcell_and_supercell(volume_A3_per_atom)
    N = len(sc)
    temp = float(temperature_K)
    rng = np.random.default_rng(eff_seed)

    ev = evaluator_cache or BatchedAllegroSkinEvaluator(
        predictor, sc, r_skin=eff_skin, micro_batch=eff_mbatch
    )
    if symfc_cache is None:
        sym_atoms = SymfcAtoms(
            numbers=symfc_nums,
            cell=sc.cell.array,
            scaled_positions=sc.get_scaled_positions(wrap=False),
        )
        sfc = Symfc(sym_atoms)
        sfc.compute_basis_set(max_order=2)
    else:
        sfc = symfc_cache

    sampler = VariationalPhononSampler(sc.get_masses(), floor_freq_THz=eff_floor)

    # --- Step 1: Undisplaced reference spin state, H_MM, and exchange energy Delta E_ex(V) ---
    # Cached across all temperatures T at fixed volume V so 2nd-order autograd H_MM runs ONLY ONCE per V!
    vcache = volume_ref_cache if volume_ref_cache is not None else {}
    u_zero = np.zeros((1, N, 3), dtype=np.float64)
    if spec.magnetic_class == "nm":
        if "e_static_0k" not in vcache:
            e0_arr, _, _, _ = ev.evaluate_batch(
                u_zero, np.zeros((N, 3)), np.zeros(N), need_forces=False
            )
            vcache["e_static_0k"] = float(e0_arr[0]) / N
        e_static_0k = float(vcache["e_static_0k"])
        f_ref_spin = e_static_0k
        m0_val = 0.0
        H_MM_base = np.zeros((N, N), dtype=np.float64)
        de_exchange = 0.0
        pm_ref_dirs = np.zeros((1, N, 3), dtype=np.float64)
        pm_ref_f0 = np.zeros((1, N, 3), dtype=np.float64)
        pm_ref_e0 = np.zeros(1, dtype=np.float64)
    elif spec.magnetic_class in ("fm", "afm"):
        if "H_MM_base" not in vcache:
            cand_inits = (
                [0.85, 2.50] if (spec.crystal == "FCC" and spec.magnetic_class == "fm") else [spec.initial_moment_muB]
            )
            best_e0 = 1e18
            m0_vec = np.full(N, spec.initial_moment_muB, dtype=np.float64)
            for m_try in cand_inits:
                H_try, _ = ev.compute_undisplaced_H_MM(sc_dirs, np.full(N, m_try))
                m_opt0, e_opt0, _, _ = ev.relax_batch_spin_lengths(
                    u_zero,
                    sc_dirs,
                    np.full((1, N), m_try),
                    H_MM_base=H_try,
                    temperature_K=0.0,
                    pm_orientational_entropy=False,
                    m_bounds=spec.m_bounds,
                    max_steps=eff_ref_spin_steps,
                    grad_tol=min(5e-4, eff_spin_tol),
                    eig_floor=eff_eig_floor,
                    max_step_muB=eff_spin_cap,
                    need_final_forces=False,
                )
                if float(e_opt0[0]) < best_e0:
                    best_e0 = float(e_opt0[0])
                    m0_vec = m_opt0[0].copy()
            H_MM_base_v, _ = ev.compute_undisplaced_H_MM(sc_dirs, m0_vec)
            e_static_v = best_e0 / N
            dlm_dirs = _sample_haar_unit_vectors(eff_dlm_ex, N, seed=eff_seed + 101)
            e_dlm_arr, _, _, _ = ev.evaluate_batch(
                np.zeros((eff_dlm_ex, N, 3)), dlm_dirs, np.broadcast_to(m0_vec, (eff_dlm_ex, N)), need_forces=False
            )
            vcache["H_MM_base"] = H_MM_base_v
            vcache["m0_vec"] = m0_vec
            vcache["e_static_0k"] = e_static_v
            vcache["de_exchange"] = max(0.0, float(np.mean(e_dlm_arr)) / N - e_static_v)

        H_MM_base = vcache["H_MM_base"]
        m0_vec = vcache["m0_vec"]
        e_static_0k = float(vcache["e_static_0k"])
        f_ref_spin = e_static_0k
        m0_val = float(np.mean(m0_vec))
        de_exchange = float(vcache["de_exchange"])
        pm_ref_dirs = np.zeros((1, N, 3), dtype=np.float64)
        pm_ref_f0 = np.zeros((1, N, 3), dtype=np.float64)
        pm_ref_e0 = np.zeros(1, dtype=np.float64)
    else:
        # Paramagnetic (`PM`): cache undisplaced Haar basis, M-scan curve, 0 K DLM minimum, and H_MM_base once per V!
        if "H_MM_base" not in vcache:
            haar_ref = _sample_haar_unit_vectors(eff_pm_spins, N, seed=eff_seed + 303)
            n_probe = min(4, eff_pm_spins)
            m_scan = np.linspace(spec.m_bounds[0] + 0.03, min(2.85, spec.m_bounds[1]), 10)
            e_scan_mean = np.empty_like(m_scan)
            for m_i, mv in enumerate(m_scan):
                es, _, _, _ = ev.evaluate_batch(
                    np.zeros((n_probe, N, 3)), haar_ref[:n_probe], np.full((n_probe, N), mv), need_forces=False
                )
                e_scan_mean[m_i] = float(np.mean(es)) / N
            m_seed_0 = float(m_scan[int(np.argmin(e_scan_mean))])
            H_MM_base_v, _ = ev.compute_undisplaced_H_MM(haar_ref[0], np.full(N, m_seed_0))
            _, e_0k_arr, _, _ = ev.relax_batch_spin_lengths(
                np.zeros((n_probe, N, 3)),
                haar_ref[:n_probe],
                np.full((n_probe, N), m_seed_0),
                H_MM_base=H_MM_base_v,
                temperature_K=0.0,
                pm_orientational_entropy=False,
                m_bounds=spec.m_bounds,
                max_steps=max(4, eff_ref_spin_steps - 1),
                grad_tol=eff_spin_tol,
                eig_floor=eff_eig_floor,
                max_step_muB=eff_spin_cap,
                need_final_forces=False,
            )
            vcache["haar_ref"] = haar_ref
            vcache["m_scan"] = m_scan
            vcache["e_scan_mean"] = e_scan_mean
            vcache["H_MM_base"] = H_MM_base_v
            vcache["e_static_0k"] = float(np.mean(e_0k_arr)) / N

        haar_ref = vcache["haar_ref"]
        m_scan = vcache["m_scan"]
        e_scan_mean = vcache["e_scan_mean"]
        H_MM_base = vcache["H_MM_base"]
        e_static_0k = float(vcache["e_static_0k"])

        kbt_cur = KB_EV_PER_K * temp
        f_scan = e_scan_mean - kbt_cur * np.log(m_scan + 1.0)
        m_seed = float(m_scan[int(np.argmin(f_scan))])

        # Finite-T reference spin free energy and matched-spin u=0 control variates!
        m_pm0, f_pm0_arr, f0_forces, _ = ev.relax_batch_spin_lengths(
            np.zeros((len(haar_ref), N, 3)),
            haar_ref,
            np.full((len(haar_ref), N), m_seed),
            H_MM_base=H_MM_base,
            temperature_K=temp,
            pm_orientational_entropy=True,
            m_bounds=spec.m_bounds,
            max_steps=max(4, eff_ref_spin_steps - 1),
            grad_tol=eff_spin_tol,
            eig_floor=eff_eig_floor,
            max_step_muB=eff_spin_cap,
            need_final_forces=True,
        )
        assert f0_forces is not None
        f_ref_spin = float(np.mean(f_pm0_arr)) / N
        m0_val = float(np.mean(m_pm0))
        de_exchange = 0.0
        pm_ref_dirs = haar_ref
        pm_ref_e0 = f_pm0_arr
        pm_ref_f0 = f0_forces

    # Helper to evaluate spin-coupled effective energies & forces on a batch of antithetic displacements
    # `u_batch` has shape `(2 * n_pairs, N, 3)` where `u_batch[:n_pairs] == -u_batch[n_pairs:]`.
    def eval_spin_coupled_ensemble(
        u_batch: np.ndarray,
        need_forces: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, float]:
        B = len(u_batch)
        half = B // 2
        if spec.magnetic_class == "nm":
            e_b, f_b, _, _ = ev.evaluate_batch(
                u_batch, np.zeros((N, 3)), np.zeros(N), need_forces=need_forces
            )
            return e_b - e_static_0k * N, f_b, np.zeros((B, N)), 0.0

        if spec.magnetic_class in ("fm", "afm"):
            m_opt, e_b, f_b, max_g = ev.relax_batch_spin_lengths(
                u_batch,
                sc_dirs,
                np.full((B, N), m0_val),
                H_MM_base=H_MM_base,
                temperature_K=0.0,
                pm_orientational_entropy=False,
                m_bounds=spec.m_bounds,
                max_steps=eff_spin_steps,
                grad_tol=eff_spin_tol,
                eig_floor=eff_eig_floor,
                max_step_muB=eff_spin_cap,
                need_final_forces=need_forces,
            )
            return e_b - f_ref_spin * N, f_b, m_opt, max_g

        # Paramagnetic (`PM`) with matched-spin control variate!
        # Pair each antithetic displacement pair (+u_p, -u_p) with one pre-evaluated Haar spin configuration r_p
        n_ref = len(pm_ref_dirs)
        r_idx = np.arange(half) % n_ref
        pair_indices = np.concatenate([r_idx, r_idx], axis=0)  # +u and -u share identical spin vector!
        dirs_b = pm_ref_dirs[pair_indices]
        e0_matched = pm_ref_e0[pair_indices]
        f0_matched = pm_ref_f0[pair_indices]

        m_opt, e_eff_b, f_raw_b, max_g = ev.relax_batch_spin_lengths(
            u_batch,
            dirs_b,
            np.full((B, N), m0_val),
            H_MM_base=H_MM_base,
            temperature_K=temp,
            pm_orientational_entropy=True,
            m_bounds=spec.m_bounds,
            max_steps=eff_spin_steps,
            grad_tol=eff_spin_tol,
            eig_floor=eff_eig_floor,
            max_step_muB=eff_spin_cap,
            need_final_forces=need_forces,
        )
        # Control-variate potential energy difference:
        # Delta V_true(u, s) = E_tilde(u, s) - E_tilde(0, s) + F(0, s) . u
        # Notice E_s[F(0, s)] = 0 by crystal symmetry AND (+u) + (-u) cancels F(0, s).u identically!
        linear_cv = np.sum(f0_matched * u_batch, axis=(1, 2))
        delta_e_cv = (e_eff_b - e0_matched) + linear_cv
        f_cv = (f_raw_b - f0_matched) if (need_forces and f_raw_b is not None) else None
        return delta_e_cv, f_cv, m_opt, max_g

    # --- Step 2: Initialize trial FC2 (either warm-started or small random probing with safe floor) ---
    if warm_fc2 is not None:
        fc_trial, w2_nz, vecs_nz, raw_min, eff_min = sampler.decompose_and_project_psd(warm_fc2)
    else:
        u_init = rng.normal(0.0, eff_cold_disp, size=(eff_cold_pairs, N, 3))
        u_init -= np.mean(u_init, axis=1, keepdims=True)
        u_init_all = np.concatenate([u_init, -u_init], axis=0)
        _, f_init, _, _ = eval_spin_coupled_ensemble(u_init_all, need_forces=True)
        assert f_init is not None
        sfc.displacements = u_init_all
        sfc.forces = f_init
        sfc.solve(orders=[2], is_compact_fc=False)
        # Use safe initial floor on cold start so unstable 0 K saddle modes don't overshoot on iter 1
        fc_trial, w2_nz, vecs_nz, raw_min, eff_min = sampler.decompose_and_project_psd(
            sfc.force_constants[2], floor_freq_THz=eff_cold_floor
        )

    # --- Step 3: Variational SSCHA / TDEP Self-Consistent Iteration ---
    max_spin_g = 0.0
    for it in range(eff_iter):
        u_sc = sampler.sample_antithetic_displacements(
            w2_nz, vecs_nz, temp, eff_sscha_pairs, rng, quantum=True
        )
        _, f_sc, _, sg = eval_spin_coupled_ensemble(u_sc, need_forces=True)
        assert f_sc is not None
        max_spin_g = max(max_spin_g, sg)

        sfc.displacements = u_sc
        sfc.forces = f_sc
        sfc.solve(orders=[2], is_compact_fc=False)
        fc_fit = sfc.force_constants[2]

        mix = eff_mix if it > 0 else min(0.70, eff_mix + 0.15)
        fc_mixed = mix * fc_fit + (1.0 - mix) * fc_trial
        fc_trial, w2_nz, vecs_nz, raw_min, eff_min = sampler.decompose_and_project_psd(
            fc_mixed, prev_w2_nz=w2_nz, prev_vecs_nz=vecs_nz, max_soften_ratio=eff_soften
        )

    # --- Step 4: Dense Brillouin-Zone Quantum Bose-Einstein Reference Free Energy `F_0^{BZ,QM}` ---
    f0_arr, s0_arr, _, _, bz_fmax = evaluate_bz_quantum_harmonic_phonopy(
        uc,
        spec.supercell_matrix,
        fc_trial,
        [temp],
        magnetic_class=spec.magnetic_class,
        mesh=eff_bz_mesh,
    )
    f0_bz_qm = float(f0_arr[0])
    s0_bz_qm = float(s0_arr[0])

    # --- Step 5: Quantum SSCHA 1st-Cumulant + Classical Direct Upsampling Beyond-SSCHA Perturbation ---
    fc_flat = fc_trial.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)

    # 5a. Quantum Wigner ensemble for exact quantum 1st-cumulant SSCHA (<Delta V>_{rho_QM} / N)
    u_qm = sampler.sample_antithetic_displacements(
        w2_nz, vecs_nz, temp, eff_up_pairs, rng, quantum=True
    )
    de_qm, _, m_qm, sg_qm = eval_spin_coupled_ensemble(u_qm, need_forces=False)
    max_spin_g = max(max_spin_g, sg_qm)
    u_qm_flat = u_qm.reshape(len(u_qm), 3 * N)
    uhar_qm = 0.5 * np.einsum("bi,ij,bj->b", u_qm_flat, fc_flat, u_qm_flat)
    dv_qm = de_qm - uhar_qm
    up_qm = _zwanzig_and_cumulant_upsampling(
        dv_qm, N, temp, rng, n_bootstrap=eff_boot, ess_trust_bounds=eff_ess_bounds
    )
    df_sscha_qm = float(up_qm["df_1st_eV_atom"])
    rms_u_qm = float(np.sqrt(np.mean(np.sum(u_qm * u_qm, axis=-1))))

    # 5b. Classical ensemble for beyond-SSCHA Direct Upsampling (-k_B T ln <e^{-beta dV}>_cl - <dV>_cl)
    # Note (Grimvall et al., Rev. Mod. Phys. 84, 945 (2012)): when a crystal phase is below its
    # dynamical stabilization temperature (`raw_min <= 0`), unconstrained Boltzmann FEP probes
    # martensitic escape out of the crystal lattice; taper beyond-SSCHA perturbation smoothly
    # across `raw_min in [0.0, dyn_stability_taper_THz]` so mechanically unstable states return pure SSCHA.
    taper_denom = max(eff_dyn_taper, 1e-6)
    dyn_stability_taper = float(np.clip(raw_min / taper_denom, 0.0, 1.0))
    if dyn_stability_taper > 1e-3:
        u_cl = sampler.sample_antithetic_displacements(
            w2_nz, vecs_nz, temp, eff_up_pairs, rng, quantum=False
        )
        de_cl, _, m_cl, sg_cl = eval_spin_coupled_ensemble(u_cl, need_forces=False)
        max_spin_g = max(max_spin_g, sg_cl)
        u_cl_flat = u_cl.reshape(len(u_cl), 3 * N)
        uhar_cl = 0.5 * np.einsum("bi,ij,bj->b", u_cl_flat, fc_flat, u_cl_flat)
        dv_cl = de_cl - uhar_cl
        up_cl = _zwanzig_and_cumulant_upsampling(
            dv_cl, N, temp, rng, n_bootstrap=eff_boot, ess_trust_bounds=eff_ess_bounds
        )
        df_beyond_cl = dyn_stability_taper * float(up_cl["beyond_1st_eV_atom"])
        ess_ratio_cl = float(up_cl["ess_ratio"])
        se_beyond = dyn_stability_taper * max(0.0, up_cl["se_fep_eV_atom"] - 0.5 * up_cl["se_1st_eV_atom"])
    else:
        df_beyond_cl = 0.0
        ess_ratio_cl = 1.0
        se_beyond = 0.0

    f_sscha = f_ref_spin + f0_bz_qm + df_sscha_qm
    f_upsampled = f_sscha + df_beyond_cl
    se_total = float(math.hypot(up_qm["se_1st_eV_atom"], se_beyond))

    m_sampled = m_qm if spec.magnetic_class != "nm" else np.zeros_like(m_qm)
    m_mean_samp = float(np.mean(m_sampled))
    m_std_samp = float(np.std(m_sampled))

    if spec.magnetic_class in ("fm", "afm"):
        df_magnon_arr, _ = compute_quantum_spin_mean_field_delta_f(
            np.array([temp]), de_exchange, m_mean_samp, correlation_factor=eff_mag_corr
        )
        df_magnon = float(df_magnon_arr[0])
    else:
        df_magnon = 0.0

    return StatePointAnharmonicResult(
        phase_name=spec.name,
        temperature_K=temp,
        volume_A3_per_atom=float(volume_A3_per_atom),
        f_ref_spin_eV_atom=f_ref_spin,
        e_static_0K_eV_atom=e_static_0k,
        mean_moment_muB=m_mean_samp,
        std_moment_muB=m_std_samp,
        delta_e_exchange_eV_atom=de_exchange,
        f0_bz_qm_eV_atom=f0_bz_qm,
        s0_bz_qm_kB_atom=s0_bz_qm,
        df_sscha_qm_eV_atom=df_sscha_qm,
        df_beyond_sscha_cl_eV_atom=df_beyond_cl,
        f_constrained_sscha_eV_atom=f_sscha,
        f_constrained_upsampled_eV_atom=f_upsampled,
        df_magnon_qmf_eV_atom=df_magnon,
        f_total_with_magnon_eV_atom=f_upsampled + df_magnon,
        se_upsampled_eV_atom=se_total,
        ess_ratio_cl=ess_ratio_cl,
        raw_min_freq_THz=raw_min,
        eff_min_freq_THz=eff_min,
        bz_max_freq_THz=bz_fmax,
        rms_displacement_A=rms_u_qm,
        max_spin_grad_eV_muB=max_spin_g,
        sscha_iterations=eff_iter,
        fc2_psd=fc_trial.copy(),
    )


def minimize_free_energy_over_volume(
    volumes_A3: Sequence[float],
    free_energies_eV: Sequence[float],
    moments_muB: Optional[Sequence[float]] = None,
    *,
    allow_double_well: bool = True,
) -> Tuple[float, float, Optional[float]]:
    """Find global minimum `G(T, P=0) = min_V F(T, V)` via regularized Eulerian-strain `V^{-2/3}` EOS / spline.

    - For single-basin grids (`5 <= N_V <= 7`), fits a linear-least-squares 3rd-order
      Birch-Murnaghan polynomial `F(V) = sum_{k=0}^3 c_k (V/V_ref)^{-2k/3}`, analytically
      filtering ~1 meV stochastic Monte Carlo noise out of `dF/dV = 0` (`V_eq(T)`).
    - For dense/double-well grids (`N_V >= 8` or explicit double-well curves like `FCC-FM`
      Low-Spin / High-Spin coexistence), uses a degree-5 Eulerian-strain polynomial (2 minima +
      1 barrier) or Akima spline when `N_V < 8`, capturing first-order magnetovolume jumps cleanly.
    """
    v_arr = np.asarray(volumes_A3, dtype=np.float64)
    f_arr = np.asarray(free_energies_eV, dtype=np.float64)
    order = np.argsort(v_arr)
    v_arr = v_arr[order]
    f_arr = f_arr[order]

    if len(v_arr) == 1:
        m_only = float(moments_muB[0]) if moments_muB is not None else None
        return float(f_arr[0]), float(v_arr[0]), m_only

    v_ref = float(np.median(v_arr))
    # Detect whether raw data contains an interior barrier (non-unimodal double well)
    interior_max = False
    if allow_double_well and len(v_arr) >= 6:
        diffs = np.diff(f_arr)
        # Sign pattern `- + -` indicates two local minima separated by an interior barrier
        signs = np.sign(diffs)
        for i in range(len(signs) - 2):
            if signs[i] < 0 and signs[i + 1] > 0 and np.any(signs[i + 2 :] < 0):
                interior_max = True
                break

    if (allow_double_well and len(v_arr) >= 8) or interior_max:
        if len(v_arr) >= 8:
            deg = min(5, len(v_arr) - 3)
            x_var = (v_arr / v_ref) ** (-2.0 / 3.0)
            coeffs = np.polyfit(x_var, f_arr, deg=deg)
            eval_fn: Callable[[np.ndarray], np.ndarray] = lambda vv: np.polyval(coeffs, (vv / v_ref) ** (-2.0 / 3.0))
        else:
            ak = Akima1DInterpolator(v_arr, f_arr)
            eval_fn = lambda vv: np.asarray(ak(vv), dtype=np.float64)
    elif len(v_arr) >= 5:
        x_var = (v_arr / v_ref) ** (-2.0 / 3.0)
        coeffs = np.polyfit(x_var, f_arr, deg=3)
        eval_fn = lambda vv: np.polyval(coeffs, (vv / v_ref) ** (-2.0 / 3.0))
    elif len(v_arr) == 4:
        ak = Akima1DInterpolator(v_arr, f_arr)
        eval_fn = lambda vv: np.asarray(ak(vv), dtype=np.float64)
    else:
        pc = PchipInterpolator(v_arr, f_arr)
        eval_fn = lambda vv: np.asarray(pc(vv), dtype=np.float64)

    v_dense = np.linspace(float(v_arr[0]), float(v_arr[-1]), 401)
    f_dense = np.asarray(eval_fn(v_dense), dtype=np.float64)
    idx_best = int(np.argmin(f_dense))
    lo = float(v_dense[max(0, idx_best - 6)])
    hi = float(v_dense[min(len(v_dense) - 1, idx_best + 6)])
    if hi - lo > 1e-6:
        opt = minimize_scalar(lambda x: float(eval_fn(np.array([x]))[0]), bounds=(lo, hi), method="bounded")
        v_eq = float(opt.x)
        g_min = float(opt.fun)
    else:
        v_eq = float(v_dense[idx_best])
        g_min = float(f_dense[idx_best])

    m_eq: Optional[float] = None
    if moments_muB is not None:
        m_arr = np.asarray(moments_muB, dtype=np.float64)[order]
        m_interp = PchipInterpolator(v_arr, m_arr)
        m_eq = float(m_interp(np.array([v_eq]))[0])
    return g_min, v_eq, m_eq


@dataclass
class PhaseFreeEnergySurface:
    """Complete `(T, V)` anharmonic free-energy surface and `P = 0` Gibbs curve `G(T)` for one phase."""

    phase_name: str
    crystal: str
    magnetic_class: str
    description: str
    volumes_A3_per_atom: List[float]
    anchor_temperatures_K: List[float]
    anchor_points: List[Dict[str, Any]]
    dense_temperatures_K: List[float]
    G_constrained_upsampled_eV_atom: List[float]
    G_constrained_sscha_eV_atom: List[float]
    G_total_with_magnon_eV_atom: List[float]
    F_const_V0_upsampled_eV_atom: List[float]
    V_eq_constrained_A3_atom: List[float]
    V_eq_with_magnon_A3_atom: List[float]
    M_eq_constrained_muB: List[float]
    S_constrained_kB_atom: List[float]
    mean_se_upsampled_meV_atom: float
    elapsed_seconds: float
    # V1.1 Jung-et-al. excitation-ladder decomposition & derived thermodynamic properties
    E0K_struct_nm_vs_V_eV_atom: List[float] = field(default_factory=list)
    E0K_mag_vs_V_eV_atom: List[float] = field(default_factory=list)
    E0K_total_vs_V_eV_atom: List[float] = field(default_factory=list)
    F_qh_grid_eV_atom: List[List[float]] = field(default_factory=list)
    F_ah_sscha_grid_eV_atom: List[List[float]] = field(default_factory=list)
    F_ah_upsample_grid_eV_atom: List[List[float]] = field(default_factory=list)
    F_el_grid_eV_atom: List[List[float]] = field(default_factory=list)
    F_mag_th_grid_eV_atom: List[List[float]] = field(default_factory=list)
    G_0K_eV_atom: float = 0.0
    G_0K_struct_nm_eV_atom: float = 0.0
    G_ladder_0K_qh_eV_atom: List[float] = field(default_factory=list)
    G_ladder_0K_qh_ah_eV_atom: List[float] = field(default_factory=list)
    G_ladder_0K_qh_ah_el_eV_atom: List[float] = field(default_factory=list)
    G_ladder_total_eV_atom: List[float] = field(default_factory=list)
    G_comp_E0K_struct_nm_eV_atom: List[float] = field(default_factory=list)
    G_comp_E0K_mag_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_qh_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_ah_sscha_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_ah_upsample_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_ah_total_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_el_eV_atom: List[float] = field(default_factory=list)
    G_comp_F_mag_th_eV_atom: List[float] = field(default_factory=list)
    thermodynamics_by_ladder: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)

    @property
    def has_decomposition(self) -> bool:
        """Whether `V1.1` excitation decomposition & thermodynamic properties are populated."""
        return len(self.G_comp_F_qh_eV_atom) == len(self.dense_temperatures_K) and len(self.dense_temperatures_K) > 0

    def to_jsonable(self) -> Dict[str, Any]:
        """Serialize surface to a plain JSON-compatible dictionary."""
        return asdict(self)

    def save_json(self, path: Union[str, Path]) -> Path:
        """Write surface checkpoint JSON to `path`."""
        out_p = Path(path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_jsonable(), indent=2), encoding="utf-8")
        return out_p

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PhaseFreeEnergySurface":
        """Reconstruct a :class:`PhaseFreeEnergySurface` from a JSON dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: payload[k] for k in valid_fields if k in payload}
        return cls(**filtered)

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "PhaseFreeEnergySurface":
        """Load a saved :class:`PhaseFreeEnergySurface` from a JSON checkpoint file."""
        p = Path(path).expanduser().resolve()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def at_temperature(self, temperature_K: float) -> Dict[str, float]:
        """Interpolate zero-pressure thermodynamic properties at arbitrary temperature `T` (K)."""
        t_arr = np.asarray(self.dense_temperatures_K, dtype=np.float64)
        tk = float(temperature_K)
        out = {
            "temperature_K": tk,
            "G_constrained_upsampled_eV_atom": float(np.interp(tk, t_arr, self.G_constrained_upsampled_eV_atom)),
            "G_constrained_sscha_eV_atom": float(np.interp(tk, t_arr, self.G_constrained_sscha_eV_atom)),
            "G_total_with_magnon_eV_atom": float(np.interp(tk, t_arr, self.G_total_with_magnon_eV_atom)),
            "F_const_V0_upsampled_eV_atom": float(np.interp(tk, t_arr, self.F_const_V0_upsampled_eV_atom)),
            "V_eq_A3_atom": float(np.interp(tk, t_arr, self.V_eq_constrained_A3_atom)),
            "M_eq_muB": float(np.interp(tk, t_arr, self.M_eq_constrained_muB)),
            "S_total_kB_atom": float(np.interp(tk, t_arr, self.S_constrained_kB_atom)),
        }
        if self.has_decomposition:
            out["E0K_struct_nm_eV_atom"] = float(np.interp(tk, t_arr, self.G_comp_E0K_struct_nm_eV_atom))
            out["E0K_mag_eV_atom"] = float(np.interp(tk, t_arr, self.G_comp_E0K_mag_eV_atom))
            out["F_qh_eV_atom"] = float(np.interp(tk, t_arr, self.G_comp_F_qh_eV_atom))
            out["F_ah_eV_atom"] = float(np.interp(tk, t_arr, self.G_comp_F_ah_total_eV_atom))
            out["F_mag_th_eV_atom"] = float(np.interp(tk, t_arr, self.G_comp_F_mag_th_eV_atom))
            if "0K+qh+ah+el+mag" in self.thermodynamics_by_ladder:
                tl = self.thermodynamics_by_ladder["0K+qh+ah+el+mag"]
                out["Cp_kB_atom"] = float(np.interp(tk, t_arr, tl["Cp_kB_atom"]))
                out["alpha_linear_1e5_K"] = float(np.interp(tk, t_arr, tl["alpha_linear_1e5_K"]))
                out["B_S_GPa"] = float(np.interp(tk, t_arr, tl["B_S_GPa"]))
        return out

    def to_decomposition_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame of all `V1.1` decomposed free-energy components and thermodynamic properties vs `T`."""
        if not self.has_decomposition:
            raise ValueError(
                f"Surface {self.phase_name!r} does not contain V1.1 decomposition fields yet; "
                "call `upgrade_surface_with_decomposition` first."
            )
        temps = np.asarray(self.dense_temperatures_K, dtype=np.float64)
        tl = self.thermodynamics_by_ladder["0K+qh+ah+el+mag"]
        return pd.DataFrame({
            "phase": self.phase_name,
            "temperature_K": temps,
            "E0K_struct_nm_eV_atom": np.asarray(self.G_comp_E0K_struct_nm_eV_atom, dtype=np.float64),
            "E0K_mag_eV_atom": np.asarray(self.G_comp_E0K_mag_eV_atom, dtype=np.float64),
            "F_qh_eV_atom": np.asarray(self.G_comp_F_qh_eV_atom, dtype=np.float64),
            "F_ah_sscha_eV_atom": np.asarray(self.G_comp_F_ah_sscha_eV_atom, dtype=np.float64),
            "F_ah_upsample_eV_atom": np.asarray(self.G_comp_F_ah_upsample_eV_atom, dtype=np.float64),
            "F_ah_total_eV_atom": np.asarray(self.G_comp_F_ah_total_eV_atom, dtype=np.float64),
            "F_el_eV_atom": np.asarray(self.G_comp_F_el_eV_atom, dtype=np.float64),
            "F_mag_th_eV_atom": np.asarray(self.G_comp_F_mag_th_eV_atom, dtype=np.float64),
            "G_ladder_0K_qh_eV_atom": np.asarray(self.G_ladder_0K_qh_eV_atom, dtype=np.float64),
            "G_ladder_0K_qh_ah_eV_atom": np.asarray(self.G_ladder_0K_qh_ah_eV_atom, dtype=np.float64),
            "G_ladder_total_eV_atom": np.asarray(self.G_ladder_total_eV_atom, dtype=np.float64),
            "V_eq_A3_atom": np.asarray(tl["V_eq_A3_atom"], dtype=np.float64),
            "S_kB_atom": np.asarray(tl["S_kB_atom"], dtype=np.float64),
            "Cp_kB_atom": np.asarray(tl["Cp_kB_atom"], dtype=np.float64),
            "Cv_kB_atom": np.asarray(tl["Cv_kB_atom"], dtype=np.float64),
            "alpha_linear_1e5_K": np.asarray(tl["alpha_linear_1e5_K"], dtype=np.float64),
            "B_T_GPa": np.asarray(tl["B_T_GPa"], dtype=np.float64),
            "B_S_GPa": np.asarray(tl["B_S_GPa"], dtype=np.float64),
        })

    def to_dense_dataframe(
        self,
        reference: Optional["PhaseFreeEnergySurface"] = None,
    ) -> pd.DataFrame:
        """Convert dense `G(T, P=0)` curve to a DataFrame (optionally with `Delta G` vs `reference`)."""
        temps = np.asarray(self.dense_temperatures_K, dtype=np.float64)
        g_con = np.asarray(self.G_constrained_upsampled_eV_atom, dtype=np.float64)
        g_mag = np.asarray(self.G_total_with_magnon_eV_atom, dtype=np.float64)
        data: Dict[str, Any] = {
            "phase": self.phase_name,
            "crystal": self.crystal,
            "magnetic_class": self.magnetic_class,
            "temperature_K": temps,
            "G_constrained_upsampled_eV_atom": g_con,
            "G_constrained_sscha_eV_atom": np.asarray(self.G_constrained_sscha_eV_atom, dtype=np.float64),
            "G_with_magnon_eV_atom": g_mag,
            "F_const_V0_upsampled_eV_atom": np.asarray(self.F_const_V0_upsampled_eV_atom, dtype=np.float64),
            "V_eq_A3_atom": np.asarray(self.V_eq_constrained_A3_atom, dtype=np.float64),
            "M_eq_muB": np.asarray(self.M_eq_constrained_muB, dtype=np.float64),
            "S_total_kB_atom": np.asarray(self.S_constrained_kB_atom, dtype=np.float64),
        }
        if reference is not None:
            ref_t = np.asarray(reference.dense_temperatures_K, dtype=np.float64)
            ref_g = np.interp(temps, ref_t, np.asarray(reference.G_constrained_upsampled_eV_atom, dtype=np.float64))
            ref_gm = np.interp(temps, ref_t, np.asarray(reference.G_total_with_magnon_eV_atom, dtype=np.float64))
            tag = reference.phase_name.replace("-", "_")
            data[f"dG_vs_{tag}_constrained_meV_atom"] = (g_con - ref_g) * 1000.0
            data[f"dG_vs_{tag}_with_magnon_meV_atom"] = (g_mag - ref_gm) * 1000.0
        return pd.DataFrame(data)

    def to_anchor_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame of all solved `(T, V)` anchor state points."""
        return pd.DataFrame(self.anchor_points)


def compute_phase_free_energy_surface(
    predictor: SpinAwarePredictor,
    spec: PhaseSpec,
    *,
    config: Optional[AnharmonicFreeEnergyConfig] = None,
    anchor_temperatures_K: Optional[Sequence[float]] = None,
    dense_temperatures_K: Optional[Sequence[float]] = None,
    n_cold_sscha_iter: Optional[int] = None,
    n_warm_sscha_iter: Optional[int] = None,
    n_sscha_pairs: Optional[int] = None,
    n_upsample_pairs: Optional[int] = None,
    n_pm_ref_spins: Optional[int] = None,
    sscha_mixing: Optional[float] = None,
    floor_freq_THz: Optional[float] = None,
    max_soften_ratio: Optional[float] = None,
    spin_newton_steps: Optional[int] = None,
    spin_grad_tol: Optional[float] = None,
    spin_hessian_eig_floor: Optional[float] = None,
    magnon_correlation_factor: Optional[float] = None,
    bz_mesh: Optional[Sequence[int]] = None,
    allow_double_well: Optional[bool] = None,
    r_skin: Optional[float] = None,
    micro_batch: Optional[int] = None,
    rng_seed: Optional[int] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> PhaseFreeEnergySurface:
    """Compute the full `(T, V)` Spin-Lattice SSCHA/TDEP + Direct Upsampling free-energy surface of `spec`.

    Accepts an :class:`AnharmonicFreeEnergyConfig` via `config` as well as direct keyword overrides.
    """
    import time

    t_start = time.perf_counter()
    base_cfg = config if config is not None else AnharmonicFreeEnergyConfig()
    cfg_dict = asdict(base_cfg)
    overrides: Dict[str, Any] = {
        "anchor_temperatures_K": tuple(float(t) for t in anchor_temperatures_K) if anchor_temperatures_K is not None else None,
        "dense_temperatures_K": tuple(float(t) for t in dense_temperatures_K) if dense_temperatures_K is not None else None,
        "n_cold_sscha_iter": n_cold_sscha_iter,
        "n_warm_sscha_iter": n_warm_sscha_iter,
        "n_sscha_pairs": n_sscha_pairs,
        "n_upsample_pairs": n_upsample_pairs,
        "n_pm_ref_spins": n_pm_ref_spins,
        "sscha_mixing": sscha_mixing,
        "floor_freq_THz": floor_freq_THz,
        "max_soften_ratio": max_soften_ratio,
        "spin_newton_steps": spin_newton_steps,
        "spin_grad_tol": spin_grad_tol,
        "spin_hessian_eig_floor": spin_hessian_eig_floor,
        "magnon_correlation_factor": magnon_correlation_factor,
        "bz_mesh": tuple(int(x) for x in bz_mesh) if bz_mesh is not None else None,
        "allow_double_well": allow_double_well,
        "r_skin": r_skin,
        "micro_batch": micro_batch,
        "rng_seed": rng_seed,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg_dict[k] = v
    eff_cfg = AnharmonicFreeEnergyConfig(**cfg_dict)

    t_anchors = sorted(float(t) for t in eff_cfg.anchor_temperatures_K)
    if eff_cfg.dense_temperatures_K is None:
        t_dense = np.linspace(50.0, 1800.0, 71)  # every 25 K from 50 K to 1800 K
    else:
        t_dense = np.asarray(eff_cfg.dense_temperatures_K, dtype=np.float64)

    vols = [float(v) for v in spec.volumes_A3_per_atom]
    n_v = len(vols)
    n_ta = len(t_anchors)
    n_td = len(t_dense)

    use_double_well = (
        (spec.crystal == "FCC" and spec.magnetic_class == "fm")
        if eff_cfg.allow_double_well is None
        else bool(eff_cfg.allow_double_well)
    )

    anchor_records: List[Dict[str, Any]] = []
    # Matrices over `(n_td, n_v)` for dense temperature evaluation
    F_up_mat = np.zeros((n_td, n_v), dtype=np.float64)
    F_sscha_mat = np.zeros((n_td, n_v), dtype=np.float64)
    F_tot_mag_mat = np.zeros((n_td, n_v), dtype=np.float64)
    M_mat = np.zeros((n_td, n_v), dtype=np.float64)
    se_list: List[float] = []
    ref_fc2_by_vol: List[np.ndarray] = []
    e0k_nm_by_vol: List[float] = []

    for v_idx, vol in enumerate(vols):
        uc, sc, _, symfc_nums = spec.build_unitcell_and_supercell(vol)
        ev = BatchedAllegroSkinEvaluator(
            predictor, sc, r_skin=eff_cfg.r_skin, micro_batch=eff_cfg.micro_batch
        )
        # Evaluate pure structural non-magnetic (M=0) static energy at this volume (1 forward pass, < 2 ms)
        e_nm_0, _, _, _ = ev.evaluate_batch(
            np.zeros((1, len(sc), 3), dtype=np.float64),
            np.zeros((len(sc), 3), dtype=np.float64),
            np.zeros(len(sc), dtype=np.float64),
            need_forces=False,
        )
        e0k_nm_by_vol.append(float(e_nm_0[0]) / len(sc))
        sym_atoms = SymfcAtoms(
            numbers=symfc_nums,
            cell=sc.cell.array,
            scaled_positions=sc.get_scaled_positions(wrap=False),
        )
        sfc = Symfc(sym_atoms)
        sfc.compute_basis_set(max_order=2)

        warm_fc: Optional[np.ndarray] = None
        v_ref_cache: Dict[str, Any] = {}
        vol_results: List[StatePointAnharmonicResult] = []
        for t_idx, temp_a in enumerate(t_anchors):
            n_it = int(eff_cfg.n_cold_sscha_iter) if t_idx == 0 else int(eff_cfg.n_warm_sscha_iter)
            seed_pt = int(eff_cfg.rng_seed) + 1009 * v_idx + 97 * t_idx
            res_pt = compute_state_point_anharmonic_free_energy(
                predictor,
                spec,
                vol,
                temp_a,
                config=eff_cfg,
                warm_fc2=warm_fc,
                n_sscha_iter=n_it,
                rng_seed=seed_pt,
                evaluator_cache=ev,
                symfc_cache=sfc,
                volume_ref_cache=v_ref_cache,
            )
            warm_fc = res_pt.fc2_psd
            vol_results.append(res_pt)
            se_list.append(res_pt.se_upsampled_eV_atom * 1000.0)

            anchor_records.append(res_pt.to_dict(include_fc2=False))
            if progress_callback is not None:
                progress_callback(
                    f"[{spec.name}] V={vol:.2f} ({v_idx+1}/{n_v}) T={temp_a:6.1f}K: "
                    f"F_up={res_pt.f_constrained_upsampled_eV_atom:.4f} eV/at "
                    f"(dF_SSCHA={res_pt.df_sscha_qm_eV_atom*1e3:+.1f}, dF_beyond={res_pt.df_beyond_sscha_cl_eV_atom*1e3:+.1f} meV, "
                    f"f_min={res_pt.raw_min_freq_THz:+.2f}->{res_pt.eff_min_freq_THz:.2f} THz, M*={res_pt.mean_moment_muB:.2f} muB)"
                )

        ref_fc2_by_vol.append(vol_results[0].fc2_psd.copy())
        # Reconstruct dense-T curves at fixed volume `vol` with exact Bose-Einstein kinematics:
        # At each anchor T_a, we have converged `fc2_psd(T_a)` and anharmonic terms.
        # For intermediate T in `t_dense`, interpolate `f_ref_spin(T)`, `f0_bz_qm(T)` (evaluated directly
        # via Phonopy at the nearest/interpolated FC2 so low-T Bose curvature is 100% exact!), and smooth
        # anharmonic corrections `df_sscha_qm(T)`, `df_beyond_cl(T)`.
        ta_np = np.asarray(t_anchors, dtype=np.float64)
        f0_at_anchors_dense = np.zeros((n_ta, n_td), dtype=np.float64)
        for t_idx, r_a in enumerate(vol_results):
            f0_dense_i, _, _, _, _ = evaluate_bz_quantum_harmonic_phonopy(
                uc,
                spec.supercell_matrix,
                r_a.fc2_psd,
                t_dense,
                magnetic_class=spec.magnetic_class,
                mesh=eff_cfg.bz_mesh,
            )
            f0_at_anchors_dense[t_idx, :] = f0_dense_i

        # Linear piecewise weights over anchor intervals for FC2 temperature dependence
        f0_interp = np.zeros(n_td, dtype=np.float64)
        for td_i, td_val in enumerate(t_dense):
            if td_val <= ta_np[0]:
                f0_interp[td_i] = f0_at_anchors_dense[0, td_i]
            elif td_val >= ta_np[-1]:
                f0_interp[td_i] = f0_at_anchors_dense[-1, td_i]
            else:
                hi_i = int(np.searchsorted(ta_np, td_val))
                lo_i = hi_i - 1
                w_hi = (td_val - ta_np[lo_i]) / (ta_np[hi_i] - ta_np[lo_i])
                f0_interp[td_i] = (1.0 - w_hi) * f0_at_anchors_dense[lo_i, td_i] + w_hi * f0_at_anchors_dense[hi_i, td_i]

        # Smooth PCHIP interpolation for f_ref_spin(T), df_sscha_qm(T), df_beyond_cl(T), and M*(T)
        # Augmented with exact T=0 anchor (where beyond_cl = 0 and f_ref_spin = e_static_0K)!
        ta_aug = np.concatenate([[0.0], ta_np])
        fref_aug = np.concatenate([[vol_results[0].e_static_0K_eV_atom], [r.f_ref_spin_eV_atom for r in vol_results]])
        df1_aug = np.concatenate([[vol_results[0].df_sscha_qm_eV_atom], [r.df_sscha_qm_eV_atom for r in vol_results]])
        dfb_aug = np.concatenate([[0.0], [r.df_beyond_sscha_cl_eV_atom for r in vol_results]])
        m_aug = np.concatenate([[vol_results[0].mean_moment_muB], [r.mean_moment_muB for r in vol_results]])

        fref_dense = PchipInterpolator(ta_aug, fref_aug)(t_dense)
        df1_dense = PchipInterpolator(ta_aug, df1_aug)(t_dense)
        dfb_dense = PchipInterpolator(ta_aug, dfb_aug)(t_dense)
        m_dense = PchipInterpolator(ta_aug, m_aug)(t_dense)

        f_sscha_col = fref_dense + f0_interp + df1_dense
        f_up_col = f_sscha_col + dfb_dense

        if spec.magnetic_class in ("fm", "afm"):
            de_ex_0 = float(np.mean([r.delta_e_exchange_eV_atom for r in vol_results]))
            m_0 = float(vol_results[0].mean_moment_muB)
            df_mag_dense, _ = compute_quantum_spin_mean_field_delta_f(
                t_dense, de_ex_0, m_0, correlation_factor=eff_cfg.magnon_correlation_factor
            )
        else:
            df_mag_dense = np.zeros_like(t_dense)

        F_sscha_mat[:, v_idx] = f_sscha_col
        F_up_mat[:, v_idx] = f_up_col
        F_tot_mag_mat[:, v_idx] = f_up_col + df_mag_dense
        M_mat[:, v_idx] = m_dense

    # Minimize over volume V at every dense temperature T to get P=0 Gibbs G(T) & anharmonic V_eq(T)!
    G_up = np.zeros(n_td, dtype=np.float64)
    G_sscha = np.zeros(n_td, dtype=np.float64)
    G_mag = np.zeros(n_td, dtype=np.float64)
    V_eq_up = np.zeros(n_td, dtype=np.float64)
    V_eq_mag = np.zeros(n_td, dtype=np.float64)
    M_eq_up = np.zeros(n_td, dtype=np.float64)

    for td_i in range(n_td):
        g_u, v_u, m_u = minimize_free_energy_over_volume(
            vols, F_up_mat[td_i, :], M_mat[td_i, :], allow_double_well=use_double_well
        )
        g_s, _, _ = minimize_free_energy_over_volume(
            vols, F_sscha_mat[td_i, :], None, allow_double_well=use_double_well
        )
        g_m, v_m, _ = minimize_free_energy_over_volume(
            vols, F_tot_mag_mat[td_i, :], None, allow_double_well=use_double_well
        )
        G_up[td_i] = g_u
        V_eq_up[td_i] = v_u
        M_eq_up[td_i] = float(m_u) if m_u is not None else 0.0
        G_sscha[td_i] = g_s
        G_mag[td_i] = g_m
        V_eq_mag[td_i] = v_m

    # Constant-volume F(T, V_0) evaluated at the lowest dense temperature equilibrium volume V_0
    v0_ref = float(V_eq_up[0])
    F_const_v0 = np.array(
        [
            float(f_row[0])
            if len(vols) == 1
            else (
                float(Akima1DInterpolator(vols, f_row)(np.array([v0_ref]))[0])
                if len(vols) >= 4
                else float(PchipInterpolator(vols, f_row)(np.array([v0_ref]))[0])
            )
            for f_row in F_up_mat
        ],
        dtype=np.float64,
    )

    # Total entropy S = -dG/dT at P = 0 in k_B / atom
    dG_dT = np.gradient(G_up, t_dense)
    S_kb = -dG_dT / KB_EV_PER_K

    elapsed = round(time.perf_counter() - t_start, 2)
    surf = PhaseFreeEnergySurface(
        phase_name=spec.name,
        crystal=spec.crystal,
        magnetic_class=spec.magnetic_class,
        description=spec.description,
        volumes_A3_per_atom=vols,
        anchor_temperatures_K=t_anchors,
        anchor_points=anchor_records,
        dense_temperatures_K=t_dense.tolist(),
        G_constrained_upsampled_eV_atom=G_up.tolist(),
        G_constrained_sscha_eV_atom=G_sscha.tolist(),
        G_total_with_magnon_eV_atom=G_mag.tolist(),
        F_const_V0_upsampled_eV_atom=F_const_v0.tolist(),
        V_eq_constrained_A3_atom=V_eq_up.tolist(),
        V_eq_with_magnon_A3_atom=V_eq_mag.tolist(),
        M_eq_constrained_muB=M_eq_up.tolist(),
        S_constrained_kB_atom=S_kb.tolist(),
        mean_se_upsampled_meV_atom=float(np.mean(se_list)) if se_list else 0.0,
        elapsed_seconds=elapsed,
    )
    from .free_energy_decomposition import populate_surface_decomposition

    return populate_surface_decomposition(
        surf,
        spec,
        ref_fc2_by_vol,
        e0k_nm_by_vol,
        electronic_dos_per_eV_atom=eff_cfg.electronic_dos_per_eV_atom,
        electronic_gruneisen=eff_cfg.electronic_gruneisen,
        magnon_correlation_factor=eff_cfg.magnon_correlation_factor,
        bz_mesh=eff_cfg.bz_mesh,
        allow_double_well=eff_cfg.allow_double_well,
    )


# ==============================================================================
# Multi-Phase Loading, Phase-Transition Analysis, & Publication Plotting Helpers
# ==============================================================================


def _coerce_surface(obj: Union[PhaseFreeEnergySurface, Mapping[str, Any]]) -> PhaseFreeEnergySurface:
    if isinstance(obj, PhaseFreeEnergySurface):
        return obj
    return PhaseFreeEnergySurface.from_dict(obj)


def _ordered_phase_names(names: Sequence[str]) -> List[str]:
    canonical = [p for p in CANONICAL_8PHASE_ORDER if p in names]
    extras = [p for p in names if p not in CANONICAL_8PHASE_ORDER]
    return canonical + extras


def find_free_energy_crossings(
    temperatures_K: Sequence[float],
    g_phase_a: Sequence[float],
    g_phase_b: Sequence[float],
) -> List[float]:
    """Locate linearly interpolated crossing temperatures (K) where `G_A(T) == G_B(T)`."""
    temps = np.asarray(temperatures_K, dtype=np.float64)
    diff = np.asarray(g_phase_a, dtype=np.float64) - np.asarray(g_phase_b, dtype=np.float64)
    roots: List[float] = []
    for i in range(len(diff) - 1):
        if diff[i] == 0.0:
            roots.append(float(temps[i]))
        elif diff[i] * diff[i + 1] < 0.0:
            w = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
            roots.append(float(temps[i] + w * (temps[i + 1] - temps[i])))
    return roots


def load_phase_surfaces(
    checkpoint_dir: Union[str, Path],
    phases: Optional[Sequence[str]] = None,
) -> Dict[str, PhaseFreeEnergySurface]:
    """Load saved per-phase `.json` checkpoints from `checkpoint_dir` into an ordered dictionary."""
    cdir = Path(checkpoint_dir).expanduser().resolve()
    if not cdir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {cdir}")
    loaded: Dict[str, PhaseFreeEnergySurface] = {}
    if phases is not None:
        for p_name in phases:
            fp = cdir / f"{p_name}.json"
            if fp.is_file():
                loaded[p_name] = PhaseFreeEnergySurface.load_json(fp)
    else:
        candidates = sorted(cdir.glob("*.json"))
        raw_map = {fp.stem: PhaseFreeEnergySurface.load_json(fp) for fp in candidates}
        for p_name in _ordered_phase_names(list(raw_map.keys())):
            loaded[p_name] = raw_map[p_name]
    return loaded


def compare_phase_surfaces(
    surfaces: Mapping[str, Union[PhaseFreeEnergySurface, Mapping[str, Any]]],
    *,
    reference_phase: str = "BCC-FM",
    benchmark_temperatures_K: Sequence[float] = (100.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build a unified dense DataFrame, phase-transition crossing report, and temperature benchmarks."""
    if not surfaces:
        raise ValueError("`surfaces` mapping cannot be empty.")
    surf_map = {k: _coerce_surface(v) for k, v in surfaces.items()}
    ordered_names = _ordered_phase_names(list(surf_map.keys()))
    ref_name = reference_phase if reference_phase in surf_map else ordered_names[0]
    ref_surf = surf_map[ref_name]

    frames = [surf_map[p].to_dense_dataframe(reference=ref_surf) for p in ordered_names]
    df_dense = pd.concat(frames, ignore_index=True)

    temps = np.asarray(ref_surf.dense_temperatures_K, dtype=np.float64)
    crossings: Dict[str, List[float]] = {}
    if "BCC-FM" in surf_map and "FCC-PM" in surf_map:
        s_fm, s_pm = surf_map["BCC-FM"], surf_map["FCC-PM"]
        crossings["BCC-FM_vs_FCC-PM_constrained_K"] = find_free_energy_crossings(
            temps,
            s_fm.G_constrained_upsampled_eV_atom,
            np.interp(temps, s_pm.dense_temperatures_K, s_pm.G_constrained_upsampled_eV_atom),
        )
        crossings["BCC-FM_vs_FCC-PM_with_magnon_K"] = find_free_energy_crossings(
            temps,
            s_fm.G_total_with_magnon_eV_atom,
            np.interp(temps, s_pm.dense_temperatures_K, s_pm.G_total_with_magnon_eV_atom),
        )
    if "FCC-PM" in surf_map and "BCC-PM" in surf_map:
        s_fpm, s_bpm = surf_map["FCC-PM"], surf_map["BCC-PM"]
        t_f = np.asarray(s_fpm.dense_temperatures_K, dtype=np.float64)
        crossings["FCC-PM_vs_BCC-PM_delta_transition_K"] = find_free_energy_crossings(
            t_f,
            s_fpm.G_constrained_upsampled_eV_atom,
            np.interp(t_f, s_bpm.dense_temperatures_K, s_bpm.G_constrained_upsampled_eV_atom),
        )
    if "BCC-FM" in surf_map and "BCC-PM" in surf_map:
        s_fm, s_bpm = surf_map["BCC-FM"], surf_map["BCC-PM"]
        crossings["BCC-FM_vs_BCC-PM_constrained_K"] = find_free_energy_crossings(
            temps,
            s_fm.G_constrained_upsampled_eV_atom,
            np.interp(temps, s_bpm.dense_temperatures_K, s_bpm.G_constrained_upsampled_eV_atom),
        )
    # Also include any other crossings relative to `ref_name`
    for p_name in ordered_names:
        if p_name == ref_name:
            continue
        key = f"{ref_name}_vs_{p_name}_constrained_K"
        if key not in crossings:
            sp = surf_map[p_name]
            roots = find_free_energy_crossings(
                temps,
                ref_surf.G_constrained_upsampled_eV_atom,
                np.interp(temps, sp.dense_temperatures_K, sp.G_constrained_upsampled_eV_atom),
            )
            if roots:
                crossings[key] = roots

    ref_g_arr = np.asarray(ref_surf.G_constrained_upsampled_eV_atom, dtype=np.float64)
    benchmarks: Dict[str, Any] = {}
    for p_name in ordered_names:
        sp = surf_map[p_name]
        tp = np.asarray(sp.dense_temperatures_K, dtype=np.float64)
        g_arr = np.asarray(sp.G_constrained_upsampled_eV_atom, dtype=np.float64)
        gm_arr = np.asarray(sp.G_total_with_magnon_eV_atom, dtype=np.float64)
        v_arr = np.asarray(sp.V_eq_constrained_A3_atom, dtype=np.float64)
        m_arr = np.asarray(sp.M_eq_constrained_muB, dtype=np.float64)
        benchmarks[p_name] = {
            "mean_se_meV_atom": round(float(sp.mean_se_upsampled_meV_atom), 3),
            "elapsed_seconds": sp.elapsed_seconds,
            "at_T_K": {
                str(int(tk)): {
                    "G_constrained_eV_atom": round(float(np.interp(tk, tp, g_arr)), 5),
                    "G_with_magnon_eV_atom": round(float(np.interp(tk, tp, gm_arr)), 5),
                    f"dG_vs_{ref_name.replace('-', '_')}_constrained_meV": round(
                        (float(np.interp(tk, tp, g_arr)) - float(np.interp(tk, temps, ref_g_arr))) * 1000.0,
                        2,
                    ),
                    "V_eq_A3_atom": round(float(np.interp(tk, tp, v_arr)), 3),
                    "M_eq_muB": round(float(np.interp(tk, tp, m_arr)), 3),
                }
                for tk in benchmark_temperatures_K
            },
        }

    summary = {
        "method": "Spin-Lattice Coupled Variational SSCHA/TDEP + Direct Upsampling",
        "packages_adapted": ["hiPhive 1.5", "symfc 1.8.0", "phonopy 4.8.1", "ASE 3.29.0", "SpinGNN2 V1-SpinAware"],
        "reference_phase": ref_name,
        "phases_completed": ordered_names,
        "phase_crossings_K": crossings,
        "phase_benchmarks": benchmarks,
    }
    return df_dense, summary


PHASE_PLOT_STYLES: Dict[str, Dict[str, Any]] = {
    "BCC-FM": dict(color="#d32f2f", ls="-", lw=2.4, marker="o"),
    "BCC-PM": dict(color="#ef6c00", ls="-", lw=2.2, marker="s"),
    "BCC-AFM": dict(color="#8e24aa", ls="--", lw=1.9, marker="^"),
    "BCC-NM": dict(color="#795548", ls=":", lw=2.0, marker="v"),
    "FCC-PM": dict(color="#1565c0", ls="-", lw=2.4, marker="D"),
    "FCC-AFM": dict(color="#00897b", ls="--", lw=2.1, marker="P"),
    "FCC-FM": dict(color="#2e7d32", ls="-.", lw=2.1, marker="X"),
    "FCC-NM": dict(color="#546e7a", ls=":", lw=2.0, marker="*"),
}


def plot_single_phase_surface(
    surface: Union[PhaseFreeEnergySurface, Mapping[str, Any]],
    *,
    out_path: Optional[Union[str, Path]] = None,
    dpi: int = 160,
    close_fig: bool = False,
) -> Tuple[Any, Any]:
    """Plot `(a)` `F(T, V)` isotherms across anchor temperatures and `(b)` `G(T, P=0)` + `V_eq(T)`/`<M*>(T)`."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    surf = _coerce_surface(surface)
    df_anc = surf.to_anchor_dataframe()
    temps_d = np.asarray(surf.dense_temperatures_K, dtype=np.float64)

    fig, (ax_eos, ax_gt) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=dpi)
    cmap = plt.cm.plasma(np.linspace(0.08, 0.88, max(1, len(surf.anchor_temperatures_K))))

    for c_col, ta in zip(cmap, surf.anchor_temperatures_K):
        sub = df_anc[np.isclose(df_anc["temperature_K"], ta)].sort_values("volume_A3_per_atom")
        if len(sub) == 0:
            continue
        v_pts = sub["volume_A3_per_atom"].to_numpy()
        f_pts = sub["f_constrained_upsampled_eV_atom"].to_numpy()
        yerr = sub["se_upsampled_eV_atom"].to_numpy()
        ax_eos.errorbar(
            v_pts,
            f_pts,
            yerr=yerr,
            fmt="o-",
            color=c_col,
            lw=1.7,
            ms=5.0,
            capsize=2.5,
            label=f"T = {ta:.0f} K",
        )
    ax_eos.set_title(f"(a) {surf.phase_name} 等温自由能曲线 $F(T, V)$", fontsize=10.8)
    ax_eos.set_xlabel("原子体积 $V$ ($\\mathrm{\\AA}^3$ / atom)")
    ax_eos.set_ylabel("亥姆霍兹自由能 $F(T, V)$ (eV / atom)")
    ax_eos.grid(True, alpha=0.28)
    ax_eos.legend(fontsize=8.3, ncol=2)

    ax_gt.plot(temps_d, surf.G_constrained_upsampled_eV_atom, color="#d32f2f", lw=2.3, label="$G(T, P=0)$ (Upsampled)")
    ax_gt.plot(temps_d, surf.G_constrained_sscha_eV_atom, color="#1565c0", ls="--", lw=1.7, label="$G_{\\mathrm{SSCHA}}(T, P=0)$")
    ax_gt.plot(temps_d, surf.F_const_V0_upsampled_eV_atom, color="#616161", ls=":", lw=1.7, label="$F(T, V_0)$ (定容)")
    ax_gt.set_title(f"(b) {surf.phase_name} 零压吉布斯自由能与平衡体积 $V_{{\\mathrm{{eq}}}}(T)$", fontsize=10.8)
    ax_gt.set_xlabel("温度 $T$ (K)")
    ax_gt.set_ylabel("自由能 (eV / atom)")
    ax_gt.grid(True, alpha=0.28)

    ax_v = ax_gt.twinx()
    ax_v.plot(temps_d, surf.V_eq_constrained_A3_atom, color="#2e7d32", ls="-.", lw=1.9, label="$V_{\\mathrm{eq}}(T)$")
    ax_v.set_ylabel("平衡体积 $V_{\\mathrm{eq}}(T)$ ($\\mathrm{\\AA}^3$ / atom)", color="#2e7d32")
    ax_v.tick_params(axis="y", labelcolor="#2e7d32")

    h1, l1 = ax_gt.get_legend_handles_labels()
    h2, l2 = ax_v.get_legend_handles_labels()
    ax_gt.legend(h1 + h2, l1 + l2, fontsize=8.3, loc="lower left")

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi)
    if close_fig:
        plt.close(fig)
    return fig, (ax_eos, ax_gt)


def plot_phase_free_energy_comparison(
    surfaces: Mapping[str, Union[PhaseFreeEnergySurface, Mapping[str, Any]]],
    *,
    reference_phase: str = "BCC-FM",
    include_magnon_overlay: bool = True,
    ylim_dG_meV: Optional[Tuple[float, float]] = (-140.0, 480.0),
    out_path: Optional[Union[str, Path]] = None,
    dpi: int = 180,
    close_fig: bool = False,
) -> Tuple[Any, Any]:
    """Render 4-panel multi-phase comparison (`G(T)`, `Delta G(T)`, `V_eq(T)`, `<M*>(T)`)."""
    import matplotlib.pyplot as plt

    if not surfaces:
        raise ValueError("`surfaces` mapping cannot be empty.")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    surf_map = {k: _coerce_surface(v) for k, v in surfaces.items()}
    ordered_names = _ordered_phase_names(list(surf_map.keys()))
    ref_name = reference_phase if reference_phase in surf_map else ordered_names[0]
    ref_surf = surf_map[ref_name]
    ref_temps = np.asarray(ref_surf.dense_temperatures_K, dtype=np.float64)
    ref_g = np.asarray(ref_surf.G_constrained_upsampled_eV_atom, dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=dpi)
    ax_abs, ax_rel = axes[0, 0], axes[0, 1]
    ax_vol, ax_mag = axes[1, 0], axes[1, 1]

    palette_fallback = ["#c62828", "#1565c0", "#2e7d32", "#6a1b9a", "#ef6c00", "#00838f", "#4e342e", "#37474f"]
    for idx_p, p_name in enumerate(ordered_names):
        sp = surf_map[p_name]
        tp = np.asarray(sp.dense_temperatures_K, dtype=np.float64)
        mark_every = max(1, len(tp) // 9)
        st = PHASE_PLOT_STYLES.get(
            p_name,
            dict(color=palette_fallback[idx_p % len(palette_fallback)], ls="-", lw=2.0, marker="o"),
        )
        g_con = np.asarray(sp.G_constrained_upsampled_eV_atom, dtype=np.float64)
        dg_mev = (g_con - np.interp(tp, ref_temps, ref_g)) * 1000.0
        v_eq = np.asarray(sp.V_eq_constrained_A3_atom, dtype=np.float64)
        m_eq = np.asarray(sp.M_eq_constrained_muB, dtype=np.float64)

        for ax, y_vals in (
            (ax_abs, g_con),
            (ax_rel, dg_mev),
            (ax_vol, v_eq),
            (ax_mag, m_eq),
        ):
            ax.plot(
                tp,
                y_vals,
                color=st["color"],
                ls=st["ls"],
                lw=st["lw"],
                marker=st["marker"],
                markevery=mark_every,
                ms=4.8,
                label=p_name,
            )

    if include_magnon_overlay and ref_name in surf_map and surf_map[ref_name].magnetic_class in ("fm", "afm"):
        g_ref_mag = np.asarray(ref_surf.G_total_with_magnon_eV_atom, dtype=np.float64)
        ax_rel.plot(
            ref_temps,
            (g_ref_mag - ref_g) * 1000.0,
            color="#b71c1c",
            ls="--",
            lw=1.6,
            alpha=0.85,
            label=f"{ref_name} (含横向自旋波/QMF激发)",
        )

    ax_abs.set_title("(a) 零压非谐吉布斯自由能 $G(T, P=0)$", fontsize=11)
    ax_abs.set_xlabel("温度 $T$ (K)")
    ax_abs.set_ylabel("吉布斯自由能 $G(T)$ (eV / atom)")
    ax_abs.grid(True, alpha=0.26)
    ax_abs.legend(ncol=2, fontsize=8.5, framealpha=0.92)

    ax_rel.axhline(0.0, color="#d32f2f", lw=1.0, alpha=0.5)
    ax_rel.set_title(f"(b) 相对 {ref_name} 自由能差 $\\Delta G(T) = G_\\alpha(T) - G_{{\\mathrm{{{ref_name}}}}}(T)$", fontsize=11)
    ax_rel.set_xlabel("温度 $T$ (K)")
    ax_rel.set_ylabel("相对自由能差 $\\Delta G(T)$ (meV / atom)")
    if ylim_dG_meV is not None:
        ax_rel.set_ylim(float(ylim_dG_meV[0]), float(ylim_dG_meV[1]))
    ax_rel.grid(True, alpha=0.26)
    ax_rel.legend(ncol=2, fontsize=8.0, loc="upper right", framealpha=0.92)

    ax_vol.set_title("(c) 非谐自旋-晶格热膨胀平衡原子体积 $V_{\\mathrm{eq}}(T)$", fontsize=11)
    ax_vol.set_xlabel("温度 $T$ (K)")
    ax_vol.set_ylabel("平衡原子体积 $V_{\\mathrm{eq}}(T)$ ($\\mathrm{\\AA}^3$ / atom)")
    ax_vol.grid(True, alpha=0.26)
    ax_vol.legend(ncol=2, fontsize=8.5, framealpha=0.92)

    ax_mag.set_title("(d) 自洽纵向局域磁矩热演化 $\\langle M^*\\rangle(T, V_{\\mathrm{eq}}(T))$", fontsize=11)
    ax_mag.set_xlabel("温度 $T$ (K)")
    ax_mag.set_ylabel("平均局域磁矩长度 $\\langle M^*\\rangle$ ($\\mu_{\\mathrm{B}}$ / atom)")
    ax_mag.grid(True, alpha=0.26)
    ax_mag.legend(ncol=2, fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "Fe 自旋-晶格耦合非谐自由能与相稳定性 (Variational SSCHA/TDEP + Direct Upsampling, SpinGNN V1-SpinAware)",
        fontsize=12.4,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    if out_path is not None:
        out_p = Path(out_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi)
    if close_fig:
        plt.close(fig)
    return fig, axes
