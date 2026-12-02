#!/bin/bash
# param_tune_dpo_forward_sweep_4.sh
#
# Supercloud LLsub submission for the forward-KL DPO parameter sweep on the LARGE maze,
# plain diffusion policy, preference pairs pooled as the base dataset.
# configs/policy/maze_param_tuning/DPO_forward_pref_only/sweep_4 -- 135 runs:
#   3 offline_steps [1000, 2000, 5000] x 3 rho x 3 mu x 5 b (lr, batch_size, train_only_FiLM pinned).
#   offline_steps 500 is omitted: sweep_3 already ran that exact grid at 500, so read it from there.
#
# All three methods (this, the other DPO variant, and the EBM arm) use the same
# goal_steer_rel pairs, the same base policy, and the same eval block, so the winners are
# comparable. eval_freq is 500, which divides every offline_steps in the grid.
#
# BEFORE submitting, expand the sweep once from the itps/ dir. The output path must match
# CONFIGS_DIR below, which is what run_job.py globs:
#   python scripts/generate_configs.py \
#       --config configs/policy/maze_param_tuning/DPO_forward_pref_only/sweep_4.yaml \
#       --out_dir configs/policy/maze_param_tuning/DPO_forward_pref_only/sweep_4/
# Then check that dir holds 135 run_*.yaml before submitting.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/param_tune_dpo_forward_sweep_4.sh [4,4,8] -g volta:2
#     4 nodes x 4 processes (two per GPU) x 8 threads = 16 slots, ~8-9 runs each.
# NTPP 8 covers 1 main + num_workers 4; the preference loader runs at num_workers=0
# (train.py), so a finetuning run needs 1 + num_workers threads, not 1 + 2*num_workers.

# Initialize the module command first
source /etc/profile

# Load the conda ML module
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_param_tuning/DPO_forward_pref_only/sweep_4"
SCRIPT="scripts/train.py"
ENV_NAME="maze2d"
# ──────────────────────────────────────────────────────────────────────────────

echo "======================================"
echo "My task rank:    $LLSUB_RANK"
echo "Number of tasks: $LLSUB_SIZE"
echo "Configs dir:     $CONFIGS_DIR"
echo "======================================"

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir $CONFIGS_DIR \
    --script $SCRIPT \
    --env $ENV_NAME
