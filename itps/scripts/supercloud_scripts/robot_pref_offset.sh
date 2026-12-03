#!/bin/bash
# robot_pref_offset.sh
#
# 4 runs under configs/policy/real_robot/pref/offset/
#   elf/   2  the best sweep cell (beta 0.01, w 2, FiLM-only) x pref_offset_mode {end, alternate}
#   fkpd/  2  the best sweep cell (rho 250, mu 0.05, FiLM-only) x the same two modes
# Everything else is identical to the 2026-12-03 sweep, chunking included (15 x 16 = 240 rows), so
# these are directly comparable to it. Only where the shared offset s sits changes.
#
# The question: the best ELF cell reached the bottom shelf on the robot and then would not release the
# cup. `release` is the final 36 frames of a demo and the sweep's offsets put only 1 of 15 chunk
# observations inside it, so pref_offset_mode pushes the window to the end of the trajectory.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/robot_pref_offset.sh [2,2,20] -g volta:2
#     2 nodes x 2 processes x 20 threads, 2 GPUs per node -- 4 processes, one config each. Do NOT set
#     CUDA_VISIBLE_DEVICES; the triple assigns the devices.
#
# Same pair files as the sweep, which must already exist:
#   data/real_robot/pairs/cup_pref_{train,heldout}_{winners,losers}.hdf5
#   data/real_robot/pairs/cup_pref_heldout_manifest.json
#
# Regenerate the run configs after editing either joint yaml -- run_job.py reads the EXPANDED files:
#   for a in elf fkpd; do
#     python scripts/generate_configs.py \
#       --config configs/policy/real_robot/pref/offset/$a.yaml \
#       --out_dir configs/policy/real_robot/pref/offset/$a/
#   done
#
# Timing: ~15-25 min a run as in the sweep (0.38 s/step at batch 16, eval dominates at ~56 s a call).
# One config per rank, so budget well under an hour. Eval now also runs the release_* metrics, which
# add one extra sampled batch per call.
#
# AT LAUNCH, check a log for the `pref loader:` line: K=15, stride=16, item action shape (15, 16, 8).
# run_job.py CATCHES a failed run and continues, so confirm before trusting the set:
#   grep -c "End of training" <logfile>    # want 1 per rank

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/real_robot/pref/offset"
SCRIPT="scripts/train.py"
ENV_NAME="real_robot"
# ──────────────────────────────────────────────────────────────────────────────

echo "======================================"
echo "My task rank:    $LLSUB_RANK"
echo "Number of tasks: $LLSUB_SIZE"
echo "Configs dir:     $CONFIGS_DIR"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g | head -2
echo "======================================"

python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
    --configs_dir $CONFIGS_DIR \
    --script $SCRIPT \
    --env $ENV_NAME
