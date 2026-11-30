#!/bin/bash
# sparse_ft_distill_ddim_maze.sh
#
# Third arm of the sparse magnitude-vs-product test: distill anchor, preference term restricted
# to the 10 DDIM timesteps. 4 runs: 2 distilled sparse bases x 2 preference metrics.
#
#   configs/policy/maze_sparse_ft_distill_ddim/
#     run_r4_magnitude_bottom_depth.yaml   R4 (magnitude)  bottom_depth_rate
#     run_r2_product_bottom_depth.yaml     R2 (product)    bottom_depth_rate
#     run_r4_magnitude_center.yaml         R4 (magnitude)  center_rate
#     run_r2_product_center.yaml           R2 (product)    center_rate
#
# WHAT timestep_support: ddim ACTUALLY CHANGES HERE: the distill anchor is already DDIM-only --
# teacher_rollout_points draws from the inference grid and ignores timestep_support entirely. So
# this key moves only the PREFERENCE term onto the same 10 timesteps, making both halves of the
# loss act exactly where the sampler goes. Against maze_sparse_ft_distill/ (preference on all 100)
# that is a clean one-key comparison.
#
# Note the t-distribution barely changes: uniform over {0,10,...,90} has mean 45, uniform over
# {0..99} has mean 49.5. This subsamples the range rather than reweighting it, so it does NOT
# address the low separability at high t (the pair signal goes as sqrt(abar_t)*||a_w - a_l||).
#
# Everything else is identical to the other two arms: maze_seeded hyperparameters, 500 steps,
# lr 1e-5, batch 32, n_queries 100, drop_n_last_frames 62, finetune_loss_weight 2, eval_freq 50.
# Same wandb project (maze-sparse-ft); job names are prefixed sparse_ftda_ddim_.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/sparse_ft_distill_ddim_maze.sh [2,2,5] -g volta:2
#     2 nodes x 2 processes x 5 threads (1 main + 4 workers). 4 runs over 4 slots, one each.
#
# Confirm the teacher is present; make_policy fails late if not:
#   ls -d data/maze2d_dp/sparse/gc/train/dp_sparse_gc/pretrained_model

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

ROOT="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_sparse_ft_distill_ddim"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir "$ROOT" \
    --script scripts/train.py \
    --env maze2d
