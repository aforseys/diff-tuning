#!/bin/bash
# anchor_f3_maze.sh
#
# F3: the real preference sweep, run with the DISTILLATION anchor. 36 runs =
#   seed(0,1,2) x offline_steps(500, 2000) x timestep_support(all|ddim) x finetune_loss_weight(0.5, 2, 5)
# over configs/policy/maze_anchor/f3_distill_anchor_sweep/.
#
# ONLY MEANINGFUL IF F2 SHOWS THE DISTILL ANCHOR HOLDS THE BASE. If F1 and F2 both climb, the anchor
# is not the story and this sweep inherits the same floor the earlier ones did.
#
# Weights go back UP to the October range -- 2 was the tuned value on this task, and the 0.05-0.5
# range in maze_param_tuning/.../sweep_4 was damage control against the MSE anchor, not a finding.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/anchor_f3_maze.sh [2,2,5] -g volta:2
#     2 nodes x 2 processes x 5 threads = 4 procs, 9 runs each.
# Each step pays ~10 extra no-grad teacher forwards for the anchor, so size from F2's step time
# rather than from the earlier pref-only sweeps.

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_anchor/f3_distill_anchor_sweep"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "Configs dir:     $CONFIGS_DIR"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir $CONFIGS_DIR \
    --script scripts/train.py \
    --env maze2d
