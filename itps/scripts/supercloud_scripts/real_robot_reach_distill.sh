#!/bin/bash
# real_robot_reach_distill.sh
#
# Supercloud LLsub submission for the REACH magnitude-energy distillation:
# configs/policy/real_robot/reach_distill/ -- one config, COPY-NOTHING init (scratch):
#   run_distill_magnitude_reach_cmd_scratch        400k steps, ~48 h
# The DP-init config was moved to reach_distill_dpinit/ after sparse R7 showed DP init finetunes
# far worse despite distilling as well -- loss_distill does not predict finetuning quality.
# No half-budget twin: save_freq 40000 writes a checkpoint every ~5 h, and checkpoints hold the
# EMA weights, so an earlier checkpoint is the fallback if 48 h does not fit the schedule.
# The cup distills live in configs/policy/real_robot/distill/ and are NOT picked up here
# (real_robot_distill.sh globs that folder).
#
# Before submitting:
#   * the reach pretrain must have written the teacher checkpoint this config points at,
#     data/real_robot/reach/train/2026.12.01/01.17.46_.../checkpoints/400000/pretrained_model
#     (the final checkpoint -- the pretrain must have RUN TO COMPLETION, not just be in progress);
#   * reach_multi_shelf_cmd.hdf5 must be in data/real_robot/ and have passed check_dataset.py.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/real_robot_reach_distill.sh [1,1,9] -g volta:1
#     1 node x 1 process x 9 threads (1 main + 8 dataloader workers) for the single run.
# Memory: the run holds all images in RAM; at ~9.6 GB per core, NTPP 9 gives ~87 GB per process.
# Rough time: teacher_rollout adds ~10 no-grad teacher forwards per step, so budget overnight.
#
# AT LAUNCH, check rank 0's log for `initialized ['rgb_encoder', 'unet'] from teacher ...`.
# Its absence means the teacher path did not resolve and the student is training from scratch --
# the one failure here that produces a plausible-looking loss curve instead of an error.

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/real_robot/reach_distill"
SCRIPT="scripts/train.py"
ENV_NAME="real_robot"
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
