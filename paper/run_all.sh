#!/usr/bin/env bash
# Regenerate every manuscript table/figure that does not need an EMIT scene.
# Stages cache their outputs under outputs/; delete a stage's outputs to redo it.
set -euo pipefail
cd "$(dirname "$0")"

python pipeline/s01_make_data.py        # sim test, forced-fraction set, SMA library   (~20 s)
python pipeline/s02_spectf.py           # SpecTf probabilities + sim-test thresholds           (~3 min)
python pipeline/s03_train_mlp.py        # MLP-NPV x 10 CV seeds, pick final             (~40 min)
python pipeline/s04_sma.py              # E(MC)^2 global / SpecTf / MLP, sim + OOD      (~30 min)

python table1.py; python table3.py; python table3b.py; python table4.py; python table5.py
for f in 2 3 4 5 5b 7 8 9 10; do python figure$f.py; done
python report.py

# Scene figures 1, 6, 11, 12 (Earthdata login; granules cached; a few hours): ./run_scenes.sh
