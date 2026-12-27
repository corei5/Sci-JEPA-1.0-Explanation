#!/bin/bash
#SBATCH --job-name=sjx_export
#SBATCH --partition=grete:interactive
#SBATCH --account=kisski-l3s-llm4sci
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --exclude=ggpu192
#SBATCH --output=/mnt/vast-kisski/projects/kisski-l3s-llm4sci/gollam/Sci-JEPA-1.0-Explanation-github/logs/export_%j.log
# Step 1 of 2: export the representation space of Sci-JEPA 1.0 (released checkpoint = reference seed 2, best.safetensors).
set -euo pipefail
STORE=/mnt/vast-kisski/projects/kisski-l3s-llm4sci/gollam
REPO=$STORE/Sci-JEPA-1.0-Explanation-github
MODEL=${MODEL:-$STORE/SCI-JEPA-V3/full/full_study-022acb1434/model/full_study/reference_seed2}
CODE=${CODE:-/user/gollam.rabby/u14703/Alex/SCI-JEPA-V3/src}      # the training code (package sci_jepa_v3)
export PYTHONPATH=$CODE OMP_NUM_THREADS=8 HF_HOME=$STORE/hf_cache
nvidia-smi -L || true
$STORE/envs/Alex/bin/python $REPO/src/export_representations.py --model "$MODEL" --out $REPO/data \
    --n_papers ${N_PAPERS:-1000} --n_train_sample ${N_TRAIN:-20000} --batch 32
