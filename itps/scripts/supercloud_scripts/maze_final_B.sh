#!/bin/bash
# maze_final_B.sh
#
# FINAL 10-seed maze runs, SET B: base-regularized (anchor computed on the original demo hdf5).
# configs/policy/maze_final_B/ -- 6 templates x 10 seeds = 60 runs:
#   {large_goal, sparse_center, sparse_bottom} x {dpo_forward, ebm}
#
# REVERSE DPO IS DELIBERATELY ABSENT. _dpo_loss(tune_batch, ...) never receives the base
# batch -- traditional DPO anchors on the frozen reference model's denoising error on the
# preference pairs themselves -- so a `base:` entry cannot change it. Set B reverse runs
# would differ from set A's only by an RNG accident. Report set A's reverse numbers in
# both tables, noting that traditional DPO regularizes intrinsically.
# wandb project: maze-final-B-base. Set A is the sibling script; the two never share a project or a run name.
#
# Expand every template first (from itps/), each into its own subdirectory -- run_job.py globs
# **/run_*.yaml recursively, so one CONFIGS_DIR picks up all 90:
#   for f in configs/policy/maze_final_B/*.yaml; do
#     python scripts/generate_configs.py --config $f --out_dir ${f%.yaml}/
#   done
#   find configs/policy/maze_final_B -name 'run_*.yaml' | wc -l    # expect 90
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/maze_final_B.sh [4,4,8] -g volta:2
#     4 nodes x 4 processes (two per GPU) x 8 threads = 16 slots.
# Budget ~1.7 h: the 30 forward runs are 5000 steps (~30 min each) and dominate; the 30 ebm
# runs are 500 steps but eval with ['ired','ddim'] (~9 min each).

source /etc/profile
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_final_B"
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
