#!/bin/bash
# calibrate_pref.sh
#
# Builds the cup preference pairs (if absent) and runs the step-0 calibration that sets the
# sweep's logit scale. Trains nothing.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/calibrate_pref.sh [1,1,8] -g volta:1
#
# NTPP=8 is bought for RAM, not threads: _load_real_robot_hdf5 concatenates every image into one
# in-memory array, so the two cup base files cost ~13 GB and peak is ~35 GB with the
# np.concatenate transient. At ~9.6 GB per core, 8 cores gives ~77 GB.
#
#   STAGE=fast   skip the base set entirely (~6 GB, ~4 min). Still prints beta0/rho0, which is
#                what gates the sweep; only the w0/mu0 gradient ratio needs the base demos.
#   STAGE=pairs  generate the pair files and stop.
#
# Pair generation writes ~12 GB to data/real_robot/pairs and takes ~6 min.
# Calibration prints, per method: median |S- - S+| -> beta0 / rho0, the saturation fraction at
# 0.25x/1x/4x that scale, the preference-vs-anchor gradient ratio, and peak GB + s/step per
# batch size. Batch size is in PAIRS and each pair costs K=15 chunks, so maze's 32 will not fit.

# Initialize the module command first
source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
cd /home/gridsan/aforsey/diff-tuning/itps

# Flat under data/real_robot/ on the cluster, as the distill configs reference them.
BASE="data/real_robot/cup_multi_shelf_cmd.hdf5 data/real_robot/cup_shifted_middle_cmd.hdf5"
PAIRS=data/real_robot/pairs
ELF=data/real_robot/distill/2026.11.30/02.19.59_real_robot_distill_magnitude_scratch_ft_cmd/checkpoints/400000/pretrained_model
DP=data/real_robot/finetune/2026.11.26/20.29.06_real_robot_diffusion_demos120_cmd/checkpoints/020000/pretrained_model

echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g | head -2
echo "======================================"

if [ ! -f "$PAIRS/cup_pref_train_winners.hdf5" ]; then
    echo "--- generating pairs"
    python scripts/real_robot/gen_cup_pairs.py --sources $BASE --out-dir $PAIRS || exit 1
else
    echo "--- pairs already present in $PAIRS"
fi
[ "${STAGE:-full}" = "pairs" ] && exit 0

ARGS="--elf-ckpt $ELF --dp-ckpt $DP \
      --pos $PAIRS/cup_pref_train_winners.hdf5 \
      --neg $PAIRS/cup_pref_train_losers.hdf5 \
      --batch-sizes 4 8 16 32"

OUT=$PAIRS/calibration.json

echo "--- calibration (STAGE=${STAGE:-full})"
if [ "${STAGE:-full}" = "fast" ]; then
    python scripts/real_robot/calibrate_pref.py $ARGS --skip-grad-ratio --out $OUT
else
    python scripts/real_robot/calibrate_pref.py $ARGS --base $BASE --out $OUT
fi

# The job log interleaves tqdm carriage returns with every rank's stdout and is near-unreadable.
# Everything that matters is in this file, written incrementally, so a crash still leaves whatever
# completed. Read it with:  cat itps/data/real_robot/pairs/calibration.json
echo "======== $OUT ========"
cat $OUT
