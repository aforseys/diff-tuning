#!/bin/bash
# anchor_f12_maze.sh
#
# F1 + F2: does the FINETUNING ANCHOR undo the distillation? 12 runs, preference weight 0 in both,
# so nothing but the anchor is active and anything that moves is the anchor's doing.
#
#   F1  configs/policy/maze_anchor/f1_mse_anchor_w0/       6 runs  anchor = ordinary denoising loss
#   F2  configs/policy/maze_anchor/f2_distill_anchor_w0/   6 runs  anchor = distillation vs frozen DP
#
# Both: distilled product base, 3 seeds x offline_steps {500, 2000}, timestep_support `all`,
# October finetuning hyperparameters otherwise (lr 1e-5, batch 32, n_queries 100).
#
# THE HYPOTHESIS: a distilled student is not a fixed point of the on-manifold denoising loss --
# distillation deliberately put it where q(x_t|x_0) never looks. Anchoring with that loss should
# walk it back off the distilled solution and erode the off-manifold field that bought <1%
# collision, no matter what finetune_loss_weight is. That is a floor tuning cannot move, which is
# what the product runs show.
#
# F1 and F2 take their CONDITIONING from the same preference batch, so they cover the same ~200
# start states and differ ONLY in where the anchor's query points sit -- the on-manifold tube vs
# the teacher's rollout states. That is R1-vs-R5 reproduced at finetune time.
#
#   F1 climbs, F2 flat  -> hypothesis confirmed; F3 is the follow-up and the magnitude distill is
#                          the WRONG fix (an on-manifold anchor erodes a magnitude student too).
#   both flat           -> the anchor is innocent; the preference term is doing the damage.
#   both climb          -> neither anchor holds the base; look at the base or the repo (see F0).
#
# Run F0 (oct_control_maze.sh) alongside this: it checks today's code still reproduces October at
# all, which neither F1 nor F2 can tell you.
#
# Submit from the itps/ dir:
#   LLsub ./scripts/supercloud_scripts/anchor_f12_maze.sh [1,2,5] -g volta:2
#     1 node x 2 processes x 5 threads (1 main + 4 workers; the pref loader is preloaded at
#     num_workers=0, so a pref-only finetune costs 1 + n). 12 runs over 2 procs.
#
# F2's anchor adds ~10 no-grad teacher forwards per step, so its runs are slower than F1's.
# Confirm the teacher is present -- make_policy fails late if not:
#   ls data/maze2d_dp/large/general/train/pretrained_maze_dp

source /etc/profile
module load conda/Python-ML-2026a-pytorch
export PYTHONPATH="/home/gridsan/aforsey/diff-tuning:$PYTHONPATH"
export WANDB_MODE=offline

ROOT="/home/gridsan/aforsey/diff-tuning/itps/configs/policy/maze_anchor"

echo "======================================"
echo "My task rank:    $LLSUB_RANK / $LLSUB_SIZE"
echo "======================================"
nvidia-smi --query-gpu=name,memory.total --format=csv

for EXP in f1_mse_anchor_w0 f2_distill_anchor_w0; do
    echo "---- $EXP ----"
    python scripts/supercloud_scripts/run_job.py $LLSUB_RANK $LLSUB_SIZE \
        --configs_dir "$ROOT/$EXP" \
        --script scripts/train.py \
        --env maze2d
done
