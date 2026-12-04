#!/bin/bash
# robot_pref_pastend.sh
#
# 2 runs under configs/policy/real_robot/pref/pastend/
#   elf/   1  the best sweep cell (beta 0.01, w 2, FiLM-only) x pref_offset_mode=past_end
#   fkpd/  1  the best sweep cell (rho 250, mu 0.05, FiLM-only) x the same
# Identical to the 2026-12-03 offset runs except pref_offset_mode and save_freq (verified by a
# resolved-config diff: exactly those two keys).
#
# WHY: `end` pins s = max_offset, and max_offset is by definition the largest s that keeps all K
# chunks fully inside the episode -- so its last chunk starts at row L - 16 and NO chunk start ever
# lands in the final 16 rows. The cup release lives in those rows, so it could only appear in a
# chunk's LATE horizon steps, and `n_action_steps: 8` discards the late half at execution. On the
# robot: the plan opens the gripper past 0.8 s, the controller replans every 7 ticks, the opening is
# never commanded. past_end draws s from [max_offset, max_offset + chunk_stride - 1], so chunk starts
# reach row L - 1 and the release lands in the EARLY steps -- the half that executes. Rows past the
# end are padded with the episode's LAST frame (gripper open), flagged in `<key>_is_pad`.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/robot_pref_pastend.sh [1,2,20] -g volta:2
#     1 node x 2 processes x 20 threads, 2 GPUs -- one config each. Do NOT set CUDA_VISIBLE_DEVICES.
#
# save_freq is 100 here, not 1000, so a checkpoint exists at every eval step. The offset runs saved
# the final model only, which is why their degraded step-1000 weights were the only ones on disk.
#
# Same pair files as the sweep, which must already exist:
#   data/real_robot/pairs/cup_pref_{train,heldout}_{winners,losers}.hdf5
#   data/real_robot/pairs/cup_pref_heldout_manifest.json
#
# Regenerate the run configs after editing either joint yaml -- run_job.py reads the EXPANDED files:
#   for a in elf fkpd; do
#     python scripts/generate_configs.py \
#       --config configs/policy/real_robot/pref/pastend/$a.yaml \
#       --out_dir configs/policy/real_robot/pref/pastend/$a/
#   done
#
# WHAT TO READ, per shelf (release metrics now log a MATCHED pair of windows):
#   release_width_max/<name>  vs  release_width_demo_exec   the 8 steps execution commands
#   release_width_full/<name> vs  release_width_demo        all 16 horizon steps
# full high + max low = the policy plans the opening but plans it too late to be executed, which is
# the failure past_end targets. Both high = it opens inside the executed window.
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
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/real_robot/pref/pastend"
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
