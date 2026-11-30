#!/bin/bash
# maze_distill_r7.sh
#
# ONE run: configs/policy/maze/distill/run_r7_magnitude_dp_rollout.yaml -- magnitude energy
# distilled from the sparse DP, initialized FROM that DP instead of from scratch.
#
# Can a magnitude EBM be warm-started from a DP? R4 (magnitude, scratch, same teacher, same
# teacher_rollout/teacher_eps) is the control and has already run, so this is a one-key comparison
# on loss_distill and eval.field_match. Under magnitude, eps_hat = 2 J^T out, so the copied weights
# do not reproduce the teacher's field at step 0 -- the bet is that the UNet features are worth more
# than the wrong initial output map costs.
#
# Invoked directly rather than through run_job.py: maze_distill.sh globs the whole distill/ dir and
# would re-run R1-R6.
#
# 100k steps at batch 256, same as the rest of the R-series.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/maze_distill_r7.sh [1,1,9] -g volta:1
#     1 node x 1 process x 9 threads (1 main + 8 dataloader workers).
#
# Confirm the teacher is present; make_policy fails late if not:
#   ls -d data/maze2d_dp/sparse/gc/train/dp_sparse_gc/pretrained_model

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

CONFIG="maze/distill/run_r7_magnitude_dp_rollout"

echo "======================================"
echo "My task rank: $LLSUB_RANK  config: $CONFIG"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/train.py env=maze2d policy=$CONFIG.yaml config_name=$(basename $CONFIG)
