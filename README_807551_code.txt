SpinGNN2 training code for job 807551
====================================
Run: Fe_8892_spin_length_node (Fe 8892 frames, 7114 train / 889 val / 889 test)
Key non-upstream change: per-atom spin_length (muB) passed directly as a node scalar
feature into the energy branch (flag spin_length_as_node: true); spin_length is NOT
predicted and has NO loss term.

Contents
- source/            full modified SpinGNN2 source tree used by this training (396 files)
- audit/source.patch  diff of the 5 modified upstream files vs. the base SpinGNN2 checkout
- audit/preparation.json, audit/direct_spin_length_node_check.json
- config.yaml        training config (lr 0.002, batch_size 1, max_epochs 10000, r_max 7.0, l_max 2)
- run_full_training.py  entry point incl. data audit + independent test evaluation
- train.sbatch       Slurm submission script (gpu partition, 8 CPU, 48G, 120h)

Modified files (see audit/source.patch)
- src/core/nequip/nn/embedding/_one_hot.py
- src/models/allegro/model/_allegro_nosoc.py
- src/core/nequip/scripts/deploy.py
- src/core/nequip/utils/pt2_deploy.py
- src/core/nequip/ase/nequip_calculator.py
