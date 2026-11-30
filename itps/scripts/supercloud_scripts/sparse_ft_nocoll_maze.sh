#!/bin/bash
# sparse_ft_nocoll_maze.sh
#
# The whole sparse magnitude-vs-product grid again, on preference pairs regenerated with
# --drop-collisions. 12 runs = 2 bases x 2 metrics x 3 anchor/timestep setups.
#
#   configs/policy/maze_sparse_ft_nocoll/
#     denoise/        denoising anchor, preference on all 100 timesteps
#     distill/        distill anchor,   preference on all 100 timesteps
#     distill_ddim/   distill anchor,   preference on the 10 DDIM timesteps
#
#   each holding r4_magnitude / r2_product x bottom_depth_rate / center_rate.
#
# run_job.py globs **/run_*.yaml recursively, so one submission covers all three subdirs.
#
# THE PAIRS: candidates that hit a wall are excluded BEFORE pairing, so no pair has a colliding
# winner or loser. Filtering the pool shrinks it quadratically, but counts fell only slightly
# (366->360, 354->353, 376->359, 480->434), i.e. wall hits were rare among the DP's candidates.
# Thresholds are unchanged: 0.25 for bottom_depth_rate, 0.2 for center_rate.
#
# WHY: a colliding trajectory can win its pair on goal progress or depth, since neither metric
# knows about walls. Training on those pairs teaches the policy to prefer a path through a wall.
# These 12 runs against their siblings in maze_sparse_ft{,_distill,_distill_ddim} isolate that,
# with the same bases, thresholds, trials file and hyperparameters on both sides.
#
# Same wandb project (maze-sparse-ft). Job names carry _nocoll:
#   sparse_ft_nocoll_*   sparse_ftda_nocoll_*   sparse_ftda_ddim_nocoll_*
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/sparse_ft_nocoll_maze.sh [3,2,5] -g volta:2
#     3 nodes x 2 processes x 5 threads (1 main + 4 workers). 12 runs over 6 slots, 2 each.
#
# 500-step runs, so minutes. The distill arms add ~10 no-grad teacher forwards per step and are
# slower than the denoising arm. Confirm the teacher is present; make_policy fails late if not:
#   ls -d data/maze2d_dp/sparse/gc/train/dp_sparse_gc/pretrained_model

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

ROOT="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_sparse_ft_nocoll"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir "$ROOT" \
    --script scripts/train.py \
    --env maze2d
