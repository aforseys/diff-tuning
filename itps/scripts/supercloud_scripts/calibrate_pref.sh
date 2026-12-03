#!/bin/bash
# Step-0 calibration for robot preference fine-tuning. One GPU, no training.
#
#   LLsub ./scripts/supercloud_scripts/calibrate_pref.sh [1,1,8] -g volta:1
#
# NTPP=8 is for RAM, not threads: _load_real_robot_hdf5 concatenates every image into one
# in-memory array, so the two cup base files cost ~13 GB and peak is ~35 GB with the
# np.concatenate transient. At ~9.6 GB/core, 8 cores covers it with headroom.
# Set STAGE=fast to skip the base load entirely (~6 GB, ~4 min) -- that still gives beta0/rho0,
# which is what gates the sweep; only the w0/mu0 gradient ratio needs the base set.

source /etc/profile
module load anaconda/2023a
export PYTHONPATH=$(cd "$(dirname "$0")/../.." && pwd):$PYTHONPATH
cd "$(dirname "$0")/../.."

ELF=data/real_robot/distill/2026.11.30/02.19.59_real_robot_distill_magnitude_scratch_ft_cmd/checkpoints/400000/pretrained_model
DP=data/real_robot/finetune/2026.11.26/20.29.06_real_robot_diffusion_demos120_cmd/checkpoints/020000/pretrained_model
PAIRS=data/real_robot/pairs
BASE="data/real_robot/cup_cmd_demos/cup_multi_shelf_cmd.hdf5 data/real_robot/cup_cmd_demos/cup_shifted_middle_cmd.hdf5"

ARGS="--elf-ckpt $ELF --dp-ckpt $DP \
      --pos $PAIRS/cup_pref_train_winners.hdf5 \
      --neg $PAIRS/cup_pref_train_losers.hdf5 \
      --batch-sizes 4 8 16 32"

if [ "${STAGE:-full}" = "fast" ]; then
  python scripts/real_robot/calibrate_pref.py $ARGS --skip-grad-ratio
else
  python scripts/real_robot/calibrate_pref.py $ARGS --base $BASE
fi
