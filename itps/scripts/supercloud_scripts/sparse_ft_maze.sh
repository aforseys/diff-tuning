#!/bin/bash
# sparse_ft_maze.sh
#
# Is MAGNITUDE the reason preference finetuning survives? 4 runs: 2 distilled sparse bases x
# 2 preference metrics.
#
#   configs/policy/maze_sparse_ft/
#     run_r4_magnitude_bottom_depth.yaml   R4 (magnitude)  bottom_depth_rate
#     run_r2_product_bottom_depth.yaml     R2 (product)    bottom_depth_rate
#     run_r4_magnitude_center.yaml         R4 (magnitude)  center_rate
#     run_r2_product_center.yaml           R2 (product)    center_rate
#
# WHY THIS PAIRING IS CLEAN: R4 and R2 were distilled from the same sparse DP teacher, both from
# scratch, both teacher_rollout/teacher_eps, landscape off in both. They differ in `energy_mode`
# and nothing else, so a magnitude-vs-product split here is not confounded with distilled-vs-not
# or landscape-vs-not the way the large-maze comparison is.
#
#   magnitude holds, product degrades  -> the parameterization is the variable; the robot distill
#                                         should go magnitude
#   both hold                          -> the large-maze failure is about THAT base, not the
#                                         parameterization; reopen the large question
#   both degrade                       -> distillation itself is what preference finetuning cannot
#                                         survive, in which case skip it for the robot
#
# Hyperparameters are maze_seeded's verbatim: 500 steps, lr 1e-5, batch 32, n_queries 100,
# drop_n_last_frames 62, finetune_loss_weight 2, timestep_support all, eval_freq 50.
#
# Pairs were generated 2026-11-29 from the sparse goal-conditioned DP at
#   data/maze2d_dp/sparse/gc/train/2026.10.15/23.08.49_maze2d_diffusion/checkpoints/last
# with --score-threshold 0.25 for bottom_depth_rate (366 train / 354 test) and 0.2 for
# center_rate (376 train / 480 test). The threshold is not in the filename; it is in each config.
#
# NOTE these runs are goal-conditioned, unlike the unconditional large-maze ones, so the numbers
# are internally comparable but not comparable to the large results.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/sparse_ft_maze.sh [2,2,5] -g volta:2
#     2 nodes x 2 processes x 5 threads (1 main + 4 workers). 4 runs over 4 slots, one each.
#
# 500-step runs, so this is minutes, not hours. Confirm the two bases exist first --
# make_policy fails late if not:
#   ls -d data/maze2d_dp/sparse/gc/distill/2026.11.24/01.57.0*_maze2d_r*_scratch_rollout

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

ROOT="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_sparse_ft"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir "$ROOT" \
    --script scripts/train.py \
    --env maze2d
