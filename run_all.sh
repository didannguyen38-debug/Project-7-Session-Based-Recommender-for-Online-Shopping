#!/usr/bin/env bash
# Reproduce everything (about 25 min per model on 1 CPU core; much faster with a GPU)
set -e
python src/train.py --model gru4rec --seed 0 --epochs 12 --dim 64 --batch 512 --lr 2e-3
python src/train.py --model sasrec  --seed 0 --epochs 12 --dim 64 --batch 512 --lr 2e-3
python src/analyze.py      # baselines, test table, bootstrap, error analysis, figures
python src/demo.py         # next-item demo on a simulated session
