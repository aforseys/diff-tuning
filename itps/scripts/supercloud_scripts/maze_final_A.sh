#!/bin/bash
# maze_final_A.sh
#
# FINAL 10-seed maze runs, SET A: preference-only (pairs pooled as the base dataset).
# configs/policy/maze_final_A/ -- 9 templates x 10 seeds = 90 runs:
#   {large_goal, sparse_center, sparse_bottom} x {dpo_forward, dpo_reverse, ebm}
# wandb project: maze-final-A-prefonly. Set B is the sibling script; the two never share a project or a run name.
#
# Expand every template first (from itps/), each into its own subdirectory -- run_job.py globs
# **/run_*.yaml recursively, so one CONFIGS_DIR picks up all 90:
#   for f in configs/policy/maze_final_A/*.yaml; do
#     python scripts/generate_configs.py --config $f --out_dir ${f%.yaml}/
#   done
#   find configs/policy/maze_final_A -name 'run_*.yaml' | wc -l    # expect 90
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/maze_final_A.sh [4,4,8] -g volta:2
#     4 nodes x 4 processes (two per GPU) x 8 threads = 16 slots.
# Budget ~1.5-2 h: the 30 forward runs are 5000 steps (~30 min each) and dominate; the ebm runs
# are 500 steps but eval with ['ired','ddim'] (~9 min), and the reverse runs are 1000 steps (~6 min).

source /etc/profile
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_final_A"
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
