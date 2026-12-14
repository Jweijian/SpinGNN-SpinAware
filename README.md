# SpinGNN V1-SpinAware & Spin-Lattice Thermodynamics Toolkit

An integrated, self-contained repository containing:
1. **`source/` — SpinGNN V1-SpinAware Core (`spin_length_as_node: true`)**:
   Modified `SpinGNN2` (`nequip==0.5.6+spin`, `mir-allegro==0.2.0+spin`, `spingnn2==2.0.0`, and bundled `T-e3nn` `e3nn==0.5.0+spin`) where per-atom magnetic moments are decoupled into **3D unit spin directions** $\hat{\mathbf{s}}_i \in S^2$ and **continuous node scalar spin magnitudes** $M_i = \|\mathbf{M}_i\| \ge 0$ ($\mu_{\mathrm{B}}$), enabling exact energy, atomic force, virial stress, transverse spin torque, and longitudinal effective field $-\partial E/\partial M_i$ evaluation across arbitrary equilibrium and off-equilibrium spin states.
2. **`ase_spin_tool/` — ASE Predictor, Spin-Coupled Phonon Solver, & Non-QHA Anharmonic Free-Energy Engine**:
   - **Arbitrary Magnetic-Moment ASE Calculator (`SpinAwarePredictor`)**: Input 3D noncollinear vectors, collinear `+m/-m` scalars, `"nm"` (`M = 0`), or decoupled `(directions, spin_lengths)` directly in ASE.
   - **Spin-Coupled Phonon Engine (`compute_spin_phonons`)**: Supports adiabatic longitudinal moment relaxation (`adiabatic_m`), 2nd-order autograd Schur complement (`schur_m`), frozen-spin (`clamped`), high-temperature paramagnetic Disordered Local Moments (`paramagnetic_dlm`), and per-snapshot 3D optimal magnetic ensemble phonons.
   - **Non-QHA Spin-Lattice Anharmonic Free-Energy Engine (`spin_free_energy`)**: Combines **Variational SSCHA / TDEP** (`hiPhive` + `symfc` + `Phonopy`) with **Direct Free-Energy Upsampling**, overcoming QHA failures on dynamically unstable $0\text{ K}$ saddle phases (e.g. FCC Fe, BCC-NM, BCC-AFM) and double-well magnetovolume crossovers (e.g. Low-Spin / High-Spin FCC-FM).

---

## Key Benchmark Results Included

| Physical Property | V1-SpinAware + SSCHA/Upsampling | DFT / Experiment Reference |
| :--- | :--- | :--- |
| BCC-FM ($\alpha\text{-Fe}$) $0\text{ K}$ lattice constant & moment | $a_0 = 2.830\text{ \AA}$, $M_0 = 2.235\,\mu_{\mathrm{B}}$ | PBE DFT: $2.831\text{ \AA}$, $2.22\,\mu_{\mathrm{B}}$ |
| BCC-FM $300\text{ K}$ equilibrium volume $V_{\mathrm{eq}}(300\text{ K})$ | $11.45\text{ \AA}^3/\text{atom}$ | Exp.: $11.70\text{ \AA}^3/\text{atom}$ (PBE ~$-2\%$) |
| $\alpha\text{-Fe (BCC-FM)} \to \gamma\text{-Fe (FCC-PM)}$ $A_3$ transition $T_{A_3}$ | **$1082\text{ K}$** ($1102\text{ K}$ w/ QMF magnons) | Exp.: **$1185\text{ K}$** |
| Volume collapse $\Delta V_{\alpha\to\gamma} / V_\alpha$ at $T_{A_3}$ | **$-3.7\%$** | Exp. / PBE+DMFT: $-1.1\% \sim -3.2\%$ |
| FCC-PM ($\gamma\text{-Fe}$) thermally induced local moment | $1.47\,\mu_{\mathrm{B}}$ ($150\text{ K}$) $\to$ $1.97\,\mu_{\mathrm{B}}$ ($1800\text{ K}$) | Longitudinal spin fluctuation (LSF) theory |

![8-Phase Fe Spin-Lattice Anharmonic Free Energy](results_8phase_free_energy/fe_8phase_anharmonic_free_energy.png)

---

## 1. Installation (Out-of-the-Box on Linux, macOS, WSL, & Windows)

All custom spin-equivariant packages (`T-e3nn 0.5.0+spin`, `nequip 0.5.6+spin`, `mir-allegro 0.2.0+spin`, `spingnn2 2.0.0`, and `ase-spin-tool 1.0.0`) as well as pre-trained Fe model weights (`models/`) and sample structures (`examples/structures/`) are bundled directly in this repository — **no external private sub-repositories are required**.

### Recommended 3-Step Installation (Conda + PyTorch GPU/CPU)

```bash
# 0. Clone the repository
git clone https://github.com/Jweijian/SpinGNN-SpinAware.git
cd SpinGNN-SpinAware

# 1. Create and activate a clean Python 3.10 environment
conda create -n SpinGNN_V1 python=3.10 -y
conda activate SpinGNN_V1

# 2. Install PyTorch matching your CUDA driver (or CPU build)
#    Example for CUDA 12.8 (RTX 50/40/30 series, A100/H100):
pip install torch --index-url https://download.pytorch.org/whl/cu128
#    (For CUDA 12.4: use cu124; for CPU-only: pip install torch)

# 3. Install SpinGNN V1-SpinAware + ase_spin_tool + scientific dependencies & run self-test
python scripts/install_all.py
```

Platform convenience wrappers are also provided:
- **Linux / macOS / WSL**: `bash install.sh`
- **Windows PowerShell**: `.\install.ps1`
- **Verify an existing installation anytime**: `python scripts/install_all.py --verify-only`
- **Run full test suite**: `pytest`

---

## 2. Quick Start

### A. Command-Line Interface (`spingnn-ase`)

Installing the repository registers the `spingnn-ase` CLI (also callable via `python predict_spin_ase.py`):

```bash
# 1. Single-point prediction with collinear FM/AFM or noncollinear 3D moments (in mu_B)
spingnn-ase predict -s examples/structures/Fe-BCC-mp-13.vasp --magmoms "2.23,2.23" --longitudinal-grad
spingnn-ase predict -s examples/structures/Fe-BCC-mp-13.vasp --magmoms "0,0,2.2; 1.55,0,1.55"

# 2. Scan magnetic-moment magnitude M from 0.0 to 3.0 mu_B across FM and AFM orders
spingnn-ase scan -s examples/structures/Fe-BCC-mp-13.vasp --orders fm,afm --min 0.0 --max 3.0 --steps 16 --out-plot bcc_scan.png

# 3. Compute spin-coupled phonons (adiabatic_m | schur_m | clamped | paramagnetic_dlm)
spingnn-ase phonon -s examples/structures/Fe-BCC-mp-13.vasp --spin-mode adiabatic_m --directions fm --spin-lengths 2.235 --supercell 3,3,3 --out-plot bcc_phonon.png

# 4. Compute finite-temperature Spin-Lattice SSCHA/TDEP + Direct Upsampling free energy
spingnn-ase free-energy --phase BCC-FM --out-json bcc_fm_surface.json

# 5. Compile a raw best_model.pth + config.yaml into a standalone TorchScript .pth
spingnn-ase deploy --checkpoint models/best_model.pth --config config.yaml -o models/my_deployed.pth
```

---

### B. Python API — Arbitrary Magnetic Moments & ASE Integration

```python
from ase_spin_tool import SpinAwarePredictor

# Automatically loads models/Fe_8892_spin_length_node_deployed.pth (or models/best_model.pth)
predictor = SpinAwarePredictor()

# 1. Direct prediction with collinear scalars, 3D vectors, "nm", or decoupled (directions, spin_lengths)
res = predictor.predict(
    "examples/structures/Fe-BCC-mp-13.vasp",
    magmoms=[2.23, 2.23],
    compute_longitudinal_grad=True,
)
print(f"E = {res.energy_per_atom_eV:.6f} eV/atom | P = {res.pressure_GPa:.3f} GPa")
print("Longitudinal effective field -dE/dM (eV/mu_B):", res.longitudinal_field_eV_per_muB)

# 2. Standard ASE Calculator attachment
atoms = predictor.attach("examples/structures/Fe-BCC-mp-13.vasp", directions="fm", spin_lengths=2.23)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

---

### C. Python API — Spin-Coupled Phonons

```python
from ase_spin_tool import SpinAwarePredictor, compute_spin_phonons

predictor = SpinAwarePredictor()
bcc = predictor.load_structure("examples/structures/Fe-BCC-mp-13.vasp")

# Adiabatic longitudinal moment relaxation (`dE/dM_k = 0` at every displaced supercell)
ph_fm = compute_spin_phonons(
    predictor, bcc,
    directions="fm", spin_lengths=2.235,
    spin_mode="adiabatic_m",      # "adiabatic_m" | "schur_m" | "clamped" | "paramagnetic_dlm"
    supercell_matrix=(3, 3, 3),
)
print("Frequency range (THz):", ph_fm.min_frequency_THz, "to", ph_fm.max_frequency_THz)
```

See [`SPIN_PHONON_GUIDE.md`](SPIN_PHONON_GUIDE.md) for the complete theoretical derivation and 4-panel BCC Fe phonon benchmarks.

---

### D. Python API — Non-QHA Spin-Lattice Anharmonic Free Energy (`SSCHA/TDEP + Direct Upsampling`)

```python
from ase_spin_tool import (
    AnharmonicFreeEnergyConfig,
    SpinAwarePredictor,
    build_fe_8phase_specs,
    compute_phase_free_energy_surface,
    plot_single_phase_surface,
)

predictor = SpinAwarePredictor(model_path="models/best_model.pth", config_path="config.yaml")
specs = build_fe_8phase_specs(fcc_afm_variant="afmd")

# Use AnharmonicFreeEnergyConfig.production() for publication accuracy or .fast_demo() for quick tests
cfg = AnharmonicFreeEnergyConfig.fast_demo()
surface = compute_phase_free_energy_surface(predictor, specs["BCC-FM"], config=cfg, progress_callback=print)

print("300 K properties :", surface.at_temperature(300.0))
print("1200 K properties:", surface.at_temperature(1200.0))
plot_single_phase_surface(surface, out_path="bcc_fm_eos_and_gt.png")
```

---

### E. V1.1 Excitation Decomposition (`qh` / `ah` / `mag`), $C_P / \alpha_L / B_S$, & Phase-Transition Attribution

Following Jung *et al.*, *npj Comput. Mater.* **9**, 3 (2023) and extending to explicit spin-lattice coupling, every `PhaseFreeEnergySurface` automatically decomposes $F(V, T)$ without double counting into **pure structural non-magnetic energy** $E_{0\mathrm{K}}^{\mathrm{struct,NM}}(V)$, **$0\text{ K}$ static magnetic energy** $E_{0\mathrm{K}}^{\mathrm{mag}}(V)$, **effective quasiharmonic phonons** $F^{\mathrm{qh}}(V, T)$, **explicit anharmonicity** $F^{\mathrm{ah}}(V, T)$, and **thermal magnetic excitations** $F^{\mathrm{mag,th}}(V, T)$:

```python
from ase_spin_tool import (
    decompose_phase_transition,
    load_phase_surfaces,
    plot_jung_single_phase_decomposition,
    plot_jung_thermodynamic_properties,
    plot_phase_transition_attribution,
)

surfaces = load_phase_surfaces("results_8phase_free_energy/checkpoints")

# 1. Jung et al. Fig. 5 & Fig. 6 plots (G(T) ladders, F_ah(V,T), C_P(T), alpha_L(T), B_S(T))
plot_jung_single_phase_decomposition(surfaces["FCC-PM"], iso_temperature_K=1350.0, out_path="fcc_pm_jung_fig5.png")
plot_jung_thermodynamic_properties(surfaces["BCC-FM"], out_path="bcc_fm_jung_fig6.png")

# 2. Quantitative phase-transition mechanism attribution (magnetic vs structural/phonon driven)
tr_a3 = decompose_phase_transition(surfaces["BCC-FM"], surfaces["FCC-PM"])
print(tr_a3.summary_cn)
print("Driving-force shares (%):", tr_a3.thermal_driver_shares_pct)
plot_phase_transition_attribution(tr_a3, out_path="a3_transition_attribution.png")
```

Or directly from the CLI:
```bash
spingnn-ase decompose --phase-a BCC-FM --phase-b FCC-PM --out-plot a3_attribution.png --out-json a3_attribution.json
```

![Phase-Transition Mechanism Attribution](results_8phase_free_energy/fe_phase_transition_mechanism_attribution.png)

---

## 3. Interactive Jupyter Notebook Tutorials

Two pre-executed, self-contained Jupyter Notebooks (configured for the `Python (SpinGNN_V1)` / `spingnn_v1` kernel, using 100% portable relative paths) are provided at the repository root:

1. **[`SpinAware_ASE_Tutorial.ipynb`](SpinAware_ASE_Tutorial.ipynb)** — Model loading, collinear/noncollinear 3D magnetic moment input, longitudinal field $-\partial E/\partial M_i$, $E(M)$ amplitude scans, and spin-coupled phonon dispersions.
2. **[`SpinLattice_FreeEnergy_Tutorial.ipynb`](SpinLattice_FreeEnergy_Tutorial.ipynb)** — Complete 30-parameter reference table (`AnharmonicFreeEnergyConfig`), built-in 8-phase & custom `PhaseSpec` crystal/magnetic constructors, single `(T, V)` free-energy decomposition, live `(T, V) -> G(T, P=0)` anharmonic surface calculation, 8-phase transition analysis, and **V1.1 Jung-style `qh`/`ah`/`mag` excitation ladders, $C_P/\alpha_L/B_S$ thermodynamics, & phase-transition mechanism attribution**.

---

## 4. Training a New `V1-SpinAware` Model from DFT Data

1. Place your magnetic `extxyz` dataset (with 3D `initial_magmoms` and per-atom `spin_length` in $\mu_{\mathrm{B}}$) under `./data/` and review [`config.yaml`](config.yaml) (`spin_length_as_node: true`, `lpredict_spin_length: false`).
2. Start training via either the NequIP/SpinGNN CLI or the full audit+evaluation runner:
   ```bash
   # Standard training CLI
   spingnn-train config.yaml

   # Or full data-integrity audit + training + held-out test evaluation
   python source/tools/ci/source_python.py run_full_training.py
   ```
3. Deploy the trained session or `best_model.pth` to TorchScript:
   ```bash
   spingnn-ase deploy --checkpoint results/Fe_8892_spin_length_node/best_model.pth --config config.yaml -o models/deployed.pth
   ```

---

## 5. Repository Structure

```text
.
├── README.md                                  # Main documentation & quickstart guide
├── LICENSE                                    # MIT License
├── pyproject.toml                             # Top-level package (`ase-spin-tool` & `spingnn-ase` CLI)
├── environment.yml                            # Conda environment specification
├── install.sh / install.ps1                   # One-click installers (Linux/macOS/WSL & Windows)
├── scripts/install_all.py                     # Cross-platform installer & end-to-end verifier
│
├── source/                                    # [Part 1] SpinGNN V1-SpinAware Core (`spin_length_as_node`)
│   ├── README.md                              # Core architecture & modified files summary
│   ├── pyproject.toml                         # `spingnn2` (2.0.0) package metadata
│   ├── src/core/                              # `nequip` (0.5.6+spin)
│   ├── src/models/                            # `mir-allegro` (0.2.0+spin)
│   ├── src/spingnn2/                          # `spingnn2` symmetry, export, & runtime modules
│   └── third_party/T-e3nn/                    # Bundled `e3nn` (0.5.0+spin)
│
├── ase_spin_tool/                             # [Part 2] ASE Spin-Lattice & Free-Energy Toolkit (V1.1)
│   ├── predictor.py                           # SpinAwarePredictor & TorchScript deployment
│   ├── spin_phonon.py                         # Spin-coupled phonon methods (Adiabatic-M, Schur-M, DLM, ...)
│   ├── spin_free_energy.py                    # Variational SSCHA/TDEP + Direct Free-Energy Upsampling
│   ├── free_energy_decomposition.py           # V1.1 Jung-style qh/ah/mag ladders, Cp/alpha/Bs, & transition attribution
│   ├── cli.py                                 # `spingnn-ase` CLI implementation
│   └── test_*.py                              # Automated pytest verification suite
│
├── models/                                    # Pre-trained Fe Spin-Aware checkpoints (< 14 MB total)
│   ├── best_model.pth                         # Raw state_dict checkpoint (8892 Fe DFT frames)
│   └── Fe_8892_spin_length_node_deployed.pth  # Ready-to-use TorchScript deployed model
│
├── examples/structures/                       # Sample crystal structures (BCC, FCC, HCP Fe .vasp)
├── SpinAware_ASE_Tutorial.ipynb               # Notebook 1: ASE magnetic-moment & phonon tutorial
├── SpinLattice_FreeEnergy_Tutorial.ipynb      # Notebook 2: Full-parameter anharmonic free-energy tutorial
├── SPIN_PHONON_GUIDE.md                       # Detailed spin-coupled phonon methodology guide
├── config.yaml / run_full_training.py         # Model training configuration & runner
├── audit/                                     # Upstream patch (`source.patch`) & validation records
└── results_*/                                 # Benchmark scripts & pre-computed 8-phase checkpoints
```
