#!/bin/bash
#SBATCH --job-name=sjx_analyze
#SBATCH --partition=grete:interactive
#SBATCH --account=kisski-l3s-llm4sci
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=ggpu192
#SBATCH --output=/mnt/vast-kisski/projects/kisski-l3s-llm4sci/gollam/Sci-JEPA-1.0-Explanation-github/logs/analyze_%j.log
# Step 2 of 2: analyses + figures + animations (CPU only; the partition only needs a GPU slice to admit the job).
set -euo pipefail
STORE=/mnt/vast-kisski/projects/kisski-l3s-llm4sci/gollam
REPO=$STORE/Sci-JEPA-1.0-Explanation-github
PY=$STORE/envs/Alex/bin/python
export OMP_NUM_THREADS=16
cd $REPO
[ "${SKIP_ANALYZE:-0}" = 1 ] || $PY src/analyze.py --data data --out results --fig figures
$PY src/animate.py --data data --results results --out animations
