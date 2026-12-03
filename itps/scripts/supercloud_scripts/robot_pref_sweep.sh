#!/bin/bash
# robot_pref_sweep.sh
#
# The cup preference-tuning sweep: 38 runs under configs/policy/real_robot/pref/sweep/
#   elf/      18  3 energy_beta x 3 finetune_loss_weight x 2 train_only_FiLM
#   fkpd/     18  3 dpo rho     x 3 mu                   x 2 train_only_FiLM
#   control/   2  ELF with the preference term OFF, both FiLM settings
# The two method arms are deliberately the same size, so neither is better explored.
#
# EVERY run gets offline_steps 1000 at batch_size 16 over n_queries 100 = 160 pair-epochs, which
# is what maze's tuned winner saw (32 x 500 / 100). Steps are NOT swept: lr_scheduler is cosine,
# which is not prefix-consistent -- step 500 of a 1000-step run is not step 500 of a 500-step run
# -- so a steps axis costs a full extra run per cell rather than a checkpoint read.
# Both method arms carry their maze-tuned value on the swept axis (ELF w = 2, FKPD rho = 500)
# alongside the calibrated cells, so neither is judged only against a number this repo has
# never run.
# Parameter values come from the step-0 calibration (data/real_robot/pairs/calibration.json);
# each sweep yaml documents which number set which axis.
#
# BEFORE SUBMITTING, the pair files must exist (scripts/supercloud_scripts/calibrate_pref.sh
# builds them, or STAGE=pairs for generation alone):
#   data/real_robot/pairs/cup_pref_{train,heldout}_{winners,losers}.hdf5
#   data/real_robot/pairs/cup_pref_heldout_manifest.json   (eval splits accuracy by pair type)
#
# Regenerate the run configs after editing any sweep yaml -- run_job.py reads the EXPANDED files,
# not the joint ones, so an edit that is not expanded changes nothing:
#   for a in elf fkpd control; do
#     python scripts/generate_configs.py \
#       --config configs/policy/real_robot/pref/sweep/$a.yaml \
#       --out_dir configs/policy/real_robot/pref/sweep/$a/
#   done
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/robot_pref_sweep.sh [3,2,20] -g volta:2
#     3 nodes x 2 processes x 20 threads, 2 GPUs per node -- one GPU per process. Do NOT set
#     CUDA_VISIBLE_DEVICES; the triple assigns the devices.
# Threads: 1 main + 8 base-loader workers + 8 pref-loader workers = 17 of 20. The pref loader takes
# workers only in chunked mode (K > 1), where there is no item cache and each item reads K image
# windows per side.
# Memory: ~9.6 GB per core, so NTPP 20 gives ~192 GB per process against ~20 GB needed (13 GB base
# demos + ~7 GB held-out eval pairs).
#
# Timing, measured on a 20-step smoke run: 0.38 s/step at batch 16, so 1000 steps is ~6 min, and
# eval dominates at ~56 s a call (eval_freq 100 -> 10 calls -> ~9 min). Call it ~15-25 min a run.
# run_job.py gives each of the 6 ranks 6-7 configs SEQUENTIALLY, so budget ~2.5-3 h wall clock.
#
# run_job.py CATCHES a failed run and continues to the next config, so a crashed arm appears only
# as a WARNING in its rank's log. Check before trusting a full set of results:
#   grep -l Traceback *.log-*   # or: grep -c "End of training" <logfile>   (want 6-7 per rank)
#
# AT LAUNCH, check rank 0's log for the `pref loader:` line. It must read K=15 and an item action
# shape of (15, 16, 8). K=1 there means the chunk settings did not reach the dataset and every run
# is comparing the first 16 frames of two demonstrations that are identical there.

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIGS_DIR="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/real_robot/pref/sweep"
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
