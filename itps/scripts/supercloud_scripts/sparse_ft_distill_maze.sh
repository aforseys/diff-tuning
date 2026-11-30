#!/bin/bash
# sparse_ft_distill_maze.sh
#
# The DISTILL-ANCHOR half of the sparse magnitude-vs-product test. 4 runs: 2 distilled sparse
# bases x 2 preference metrics.
#
#   configs/policy/maze_sparse_ft_distill/
#     run_r4_magnitude_bottom_depth.yaml   R4 (magnitude)  bottom_depth_rate
#     run_r2_product_bottom_depth.yaml     R2 (product)    bottom_depth_rate
#     run_r4_magnitude_center.yaml         R4 (magnitude)  center_rate
#     run_r2_product_center.yaml           R2 (product)    center_rate
#
# Identical to sparse_ft_maze.sh's four except the anchor: here the finetuning anchor is
# distillation against the frozen sparse DP teacher -- the exact term R4 and R2 were distilled
# with -- instead of the on-manifold denoising loss. Six keys differ in all: finetune_anchor,
# distill_sampler, distill_target, teacher_policy_path, and the job name / run dir.
#
# Same wandb project (maze-sparse-ft) as the denoising-anchor runs, so the two anchors sit on one
# chart. Job names are prefixed sparse_ftda_ against the others' sparse_ft_.
#
# On large maze F1 and F2 showed both anchors hold the base at preference weight 0, so the anchor
# is not expected to be the variable -- this arm checks that the same holds on sparse, and matches
# how these students were originally trained.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/sparse_ft_distill_maze.sh [2,2,5] -g volta:2
#     2 nodes x 2 processes x 5 threads (1 main + 4 workers). 4 runs over 4 slots, one each.
#
# The distill anchor adds ~10 no-grad teacher forwards per step, so these are slower than the
# denoising-anchor runs -- still minutes at 500 steps. Confirm the teacher is present;
# make_policy fails late if not:
#   ls -d data/maze2d_dp/sparse/gc/train/2026.10.15/23.08.49_maze2d_diffusion/checkpoints/last

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

ROOT="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_sparse_ft_distill"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir "$ROOT" \
    --script scripts/train.py \
    --env maze2d
