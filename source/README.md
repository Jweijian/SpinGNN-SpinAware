# SpinGNN2 Core Source (`V1-SpinAware` / `spin_length_as_node`)

This directory contains the complete, self-contained **SpinGNN2 (`V1-SpinAware`)** Python package stack:

| Package | Version | Path | Description |
| :--- | :--- | :--- | :--- |
| `e3nn` (`T-e3nn`) | `0.5.0+spin` | `source/third_party/T-e3nn` | Time-reversal / spin-equivariant `E(3)` tensor operations required by SpinGNN |
| `nequip` | `0.5.6+spin` | `source/src/core` | Modified NequIP core (`spin_length_as_node` embedding, deployment, & ASE calculator) |
| `mir-allegro` | `0.2.0+spin` | `source/src/models` | Modified Allegro NoSOC magnetic equivariant energy/force/stress model |
| `spingnn2` | `2.0.0` | `source` | SpinGNN2 symmetry, data pipeline, JIT/export utilities |

## Key `V1-SpinAware` Architectural Modification

Unlike standard SpinGNN architectures that either normalize magnetic moments purely to unit direction vectors $\hat{\mathbf{s}}_i = \mathbf{M}_i / \|\mathbf{M}_i\|$ or predict scalar spin lengths via an auxiliary loss, **`V1-SpinAware`** (`spin_length_as_node: true`, `lpredict_spin_length: false`) decouples each atom's magnetic moment into:

1. **Unit spin direction** $\hat{\mathbf{s}}_i \in S^2$ (`[0, 0, 0]` when $M_i = 0$), entering the Heisenberg and biquadratic two-body interaction branches;
2. **Continuous spin magnitude** $M_i = \|\mathbf{M}_i\| \ge 0$ (in $\mu_{\mathrm{B}}$), injected directly as an $O(3)$-invariant `0e` node scalar feature into the NoSOC Allegro energy branch (`src/core/nequip/nn/embedding/_one_hot.py` and `src/models/allegro/model/_allegro_nosoc.py`).

This enables exact evaluation of $E(\{\mathbf{R}_i, \hat{\mathbf{s}}_i, M_i\})$, atomic forces $\mathbf{F}_i = -\nabla_{\mathbf{R}_i} E$, virial stress, transverse spin torques, and longitudinal effective fields $-\partial E / \partial M_i$ across arbitrary off-equilibrium spin states (FM, AFM, NM, noncollinear DLM, Low-Spin/High-Spin crossovers).

See [`../audit/source.patch`](../audit/source.patch) for the exact diff against upstream SpinGNN2 (`commit 711e251c0327dac329ba3937c589d83b5452cb0a`).
