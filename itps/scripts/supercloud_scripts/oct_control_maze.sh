#!/bin/bash
# oct_control_maze.sh
#
# THE OCTOBER CONTROL: 3 runs that reproduce the config which produced the <1% collision /
# high goal-progress large-maze numbers (maze_energy_ebm_pref_only_seeded.yaml, landed 2026-10-30),
# on TODAY's code. Old magnitude EBM base, no energy_mode key (so it defaults to magnitude, as in
# October), finetune_loss_weight 2, 500 steps. Only the seed list, wandb project and hydra dir
# differ from the original, so October's runs stay untouched.
#
# WHY FIRST: the distilled product runs sit at ~10% collision with collision tracking win rate on a
# line across every weight tried, so no weight separates them. Two explanations remain with equal
# standing -- the product energy parameterization, or something that regressed in the repo since
# 2026-10-30 (energy_mode / EBMWrapper ctor, the opt_energy restructure, timestep_support, the
# _auxiliary_loss rewrite, from_preloaded). Those were inspected and look behaviour-preserving on
# the magnitude path, but NONE was verified bit-for-bit.
#
#   collision < 1%  -> repo is clean; the parameterization is the live explanation.
#   collision ~10%  -> something regressed; no weight tuning or re-distillation addresses it.
#
# ~30 min against 5 h for the magnitude distill, and it gates what that distill is even testing.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/oct_control_maze.sh [1,2,5] -g volta:2
#     1 node x 2 processes x 5 threads (1 main + 4 workers; the pref loader is preloaded at
#     num_workers=0, so a pref-only finetune costs 1 + n, not 1 + 2n). 3 runs over 2 procs.
#
# Expect 3 run_*.yaml in the configs dir, and confirm the OCTOBER base checkpoint is present:
#   ls data/maze2d_dp/large/general/train/2026.10.16/14.35.10_maze2d_ebm_diffusion/checkpoints/last/pretrained_model

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_seeded/maze_energy_ebm_pref_only_oct_control_seeded"
SCRIPT="scripts/train.py"
ENV_NAME="maze2d"
# ──────────────────────────────────────────────────────────────────────────────

echo "======================================"
echo "My task rank:    $LLSUB_RANK"
echo "Number of tasks: $LLSUB_SIZE"
echo "Configs dir:     $CONFIGS_DIR"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir $CONFIGS_DIR \
    --script $SCRIPT \
    --env $ENV_NAME
