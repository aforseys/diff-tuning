#!/usr/bin/env python

# Alexandra Forsey-Smerek
"""The real-robot environment: offline evaluation only, since the cup task has no simulator.

Registering this is what makes a robot run visible while it trains. Before it, `is_registered`
returned False for "real_robot", `eval_freq` had to be 0, and a run logged exactly one real scalar
(`loss`) for its whole duration -- so a bad arm looked identical to a good one until the robot was
in front of it. Nothing here rolls a policy out; see itps.envs.real_robot.eval for what is measured
and why each number is a proxy.
"""
from itps.envs.base_env import Environment
from itps.envs.real_robot.eval import eval_real_robot


class RealRobotEnv(Environment):
    name = "real_robot"

    def evaluate(self, policy, cfg, seed=None, ref_policy=None, **kwargs):
        """
        Score `policy` on the held-out preference pairs `cfg.eval.heldout_pos` / `heldout_neg` name.

        `ref_policy` is accepted and ignored: on this task it is the DISTILLATION teacher (the DP
        base), not the preference run's own starting point, so it is the wrong reference for drift.
        Drift is measured against this policy's own samples at the first eval instead, cached then.
        """
        return eval_real_robot(policy, cfg, seed=seed)
