#!/bin/bash
# real_robot_reach_pretrain.sh
#
# Supercloud LLsub submission for the real-robot REACH base-policy batch: the 2 configs in
# configs/policy/real_robot/reach_pretrain/ --
#   run_dp_visual_reach      (measured joint labels)
#   run_dp_visual_reach_cmd  (commanded joint labels, cmd/joint_pos)
# Both are trained exactly like the cup_multi_shelf base (pretrain/run_dp_visual.yaml): 400k steps,
# batch 128, lr 1e-4 cosine, EMA, DDIM-10, eval_freq 0. The cup configs are in different folders and
# are NOT picked up here.
#
# Before submitting:
#   * fill in `dataset_root` in BOTH configs -- they ship as Hydra `???`, so a run launched before that
#     dies immediately with MissingMandatoryValue instead of training on the wrong file;
#   * check_dataset.py passed on both reach hdf5 files WITH images.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/real_robot_reach_pretrain.sh [1,2,9] -g volta:2
#     1 node x 2 processes (one run per GPU) x 9 threads (1 main + 8 dataloader workers) = 2 slots for 2 runs.
# Memory: each run holds all images in RAM; at ~9.6 GB per core, NTPP 9 gives ~87 GB per process.
# Rough time per run (V100 + AMP, +-2x): ~8 h for a DP run at cup's demo count; scale by the reach demo count.

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/real_robot/reach_pretrain"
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
