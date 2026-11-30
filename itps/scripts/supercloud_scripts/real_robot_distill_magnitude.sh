#!/bin/bash
# real_robot_distill_magnitude.sh
#
# Three MAGNITUDE robot distills, as an A/B/C on INITIALIZATION ONLY. All three distil the same
# demo-finetuned commanded-joint cup DP with the same recipe (teacher_rollout states, teacher_eps
# targets, landscape off) and differ only in which weights are copied from the teacher at step 0:
#
#   rank 0: ..._cmd_scratch   nothing copied    400k   <- control; depends on no init claim
#   rank 1: ..._cmd           encoder only      320k   <- faithful R4; the one to beat
#   rank 2: ..._cmd_dpinit    encoder + UNet    200k
#
# All three are CMD-label arms: they inherit real_robot/cmd_labels/run_ebm_visual_cmd, train on the
# *_cmd.hdf5 demo files (cmd/joint_pos) with action_labels: commanded, and distil a CMD teacher.
# At rollout these models need action_anchor: measured with sag compensation off.
#
# WHY THESE THREE: a DP weight copy transfers the teacher's field under product (eps_hat is LINEAR
# in the net output, so the copy reproduces it at every t) but not under magnitude (eps_hat is
# QUADRATIC in it, and the rescale that would fix that tracks the denoiser's t-varying gain, so no
# single factor works). The ENCODER is exempt from all of this -- it maps observations to global_cond
# identically in both modes -- so rank 1 vs rank 2 isolates exactly one thing: are the DP UNet's
# learned features worth more than its wrong initial field costs? Rank 0 then bounds what the encoder
# copy itself bought, and is the fallback if anything about the copy turns out to be wrong.
#
# Rank 1 is the faithful translation of maze R4. Maze is state-only, so R4's "scratch init" only ever
# meant the UNet; copying nothing (rank 0) is R4 plus a handicap the maze never had.
#
# WHY THE BUDGETS DIFFER -- THE LADDER IS THE EXPERIMENT, NOT AN OVERSIGHT.
# A warm start is only worth anything if it needs FEWER STEPS, so every arm is sized to what it
# actually has to learn, and the budget shrinks monotonically as more is copied:
#   400k  nothing copied   the from-scratch budget run_ebm_visual.yaml uses for this same job
#   320k  encoder          0.8x, matching the share the copy removes: two ResNet-18s are ~22M
#                          against a [256,512,1024] UNet well north of 100M, so about a fifth --
#                          NOT the half that the product distill's 200k would assume
#   200k  encoder + UNet   the product-distill convention, and the only arm in that config's
#                          position (everything copied)
# Sizing rank 1 at 200k would under-run it and risk concluding the encoder copy is worthless when
# it was merely starved; sizing it at 400k would give the warm-start benefit away entirely.
#
# IDENTICAL EVERYWHERE: lr 1e-4, cosine, and lr_warmup_steps 500 -- all inherited, none overridden.
# Warmup is passed independently of run length (train.py: num_warmup_steps from the key,
# num_training_steps from offline_steps), so only the DECAY length differs between arms.
#
# HOW TO COMPARE, GIVEN THAT: the cosine schedule is sized by offline_steps, so no two arms share a
# schedule and none of them are comparable mid-run. Compare FINAL losses -- which is the right
# question anyway: which init gives the best model for the budget that init needs?
#
# READING IT: there is no robot eval (get_env registers gmm/maze2d/robosuite only, so eval_freq must
# stay 0) and distill_anchor_weight is 0, so loss_mse is pinned at its -1 sentinel and loss_distill
# is the only real scalar, and with no shared schedule the honest read is at completion. The one
# early signal worth watching is a FLAT or diverging loss_distill in the first few thousand steps,
# which means an arm is broken rather than slow. save_freq leaves 10 checkpoints per arm.
#
# TIMING at batch 128, scaling real_robot_distill.sh's 8-12 h estimate for 200k: rank 2 ~8-12 h,
# rank 1 ~13-19 h, rank 0 ~16-24 h. Rank 2 finishes first, so if its final loss is competitive it is
# the earliest fully annealed model to start preference finetuning on. Rank 0 is insurance, wanted
# only in the branch where both warm starts fail; giving it the full budget up front avoids a
# restart then.
# Early-checkpoint shortcut (R1 on maze was converged by 20-30% of budget): reasonable on rank 2,
# weaker the longer the arm, and not on rank 0 -- at 40k of a 400k cosine the LR is still near peak.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/real_robot_distill_magnitude.sh [2,2,9] -g volta:2
#     2 nodes x 2 processes x 9 threads (1 main + 8 dataloader workers). Rank 3 exits immediately.
#
# If you would rather not hold a 4th slot for a rank that exits, run ranks 1-2 with [1,2,9] and
# submit rank 0 separately -- it is on its own clock anyway.
#
# >>> teacher_policy_path is ??? in all three configs and MUST be set before submitting. omegaconf
# raises on access, so a run launched without it fails immediately rather than distilling against
# the wrong teacher for 10+ hours. The product CMD arm used step 020000, not `last`.

source /etc/profile

# Load the conda ML module ONLY -- no `module load cuda/...` (breaks cuDNN, see real_robot_overfit.sh).
module load conda/Python-ML-2026a-pytorch

export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

case "$LLSUB_RANK" in
    0) CONFIG="real_robot/distill/run_distill_magnitude_cmd_scratch" ;;
    1) CONFIG="real_robot/distill/run_distill_magnitude_cmd" ;;
    2) CONFIG="real_robot/distill/run_distill_magnitude_cmd_dpinit" ;;
    *) echo "rank $LLSUB_RANK: nothing to run"; exit 0 ;;
esac

echo "======================================"
echo "My task rank: $LLSUB_RANK  config: $CONFIG"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/train.py env=real_robot policy=$CONFIG.yaml config_name=$(basename $CONFIG)
