#!/usr/bin/env python
"""Does the magnitude energy overflow fp16 at initialization?

EBMWrapper computes `energy_per_state = out.pow(2)` on the raw UNet output. Under
torch.autocast that square is evaluated in fp16, whose max finite value is 65504, so any
|out| > sqrt(65504) = 255.94 overflows to inf. `energy` is then inf, and
torch.autograd.grad of an inf is NaN -- loss and grad NaN on the very first step, with no
training required. Product mode (0.5 * x * out) is LINEAR in `out` and tolerates ~1e4, which
is why it has never shown this.

This builds the student exactly as scripts/train.py does -- same config, same dataset stats,
same teacher copy, honouring init_from_teacher / init_encoder_from_teacher -- then reports
max |out| over the DDIM grid, so the three init arms can be compared directly.

Usage (from itps/, with the repo root on PYTHONPATH):
  python scripts/check_amp_overflow.py --config real_robot/distill/run_distill_magnitude_cmd
  python scripts/check_amp_overflow.py --config real_robot/distill/run_distill_magnitude_cmd_dpinit
  python scripts/check_amp_overflow.py --config real_robot/distill/run_distill_magnitude_cmd_scratch

Reads nothing but the config and the dataset; trains nothing and writes nothing.
"""
import argparse
import os

import torch
from hydra import compose, initialize_config_dir

from itps.common.datasets.factory import make_dataset
from itps.common.policies.factory import make_policy
from itps.common.utils.utils import init_hydra_config

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs")

FP16_MAX = 65504.0
THRESH = FP16_MAX ** 0.5  # 255.94: |out| above this makes out.pow(2) inf in fp16


def build_policy(cfg, stats, device):
    """scripts/train.py's construction path, including the teacher copy."""
    policy = make_policy(hydra_cfg=cfg, dataset_stats=stats)
    policy.to(device)

    teacher_path = cfg.get("teacher_policy_path")
    if not teacher_path:
        print("  (no teacher_policy_path -- nothing copied)")
        return policy, None

    teacher_cfg = init_hydra_config(str(os.path.join(teacher_path, "config.yaml")), [f"device={cfg.device}"])
    ref_policy = make_policy(hydra_cfg=teacher_cfg, pretrained_policy_name_or_path=teacher_path)
    ref_policy.to(device)

    for mod in ("normalize_inputs", "normalize_targets", "unnormalize_outputs"):
        getattr(policy, mod).load_state_dict(getattr(ref_policy, mod).state_dict())

    copied = set()
    if hasattr(policy.diffusion, "rgb_encoder") and cfg.get("init_encoder_from_teacher", True):
        copied |= {"rgb_encoder"}
    if cfg.get("init_from_teacher"):
        copied |= {"unet"}
    for name in copied:
        getattr(policy.diffusion, name).load_state_dict(getattr(ref_policy.diffusion, name).state_dict())
    print(f"  copied from teacher: {sorted(copied) if copied else 'nothing'}")
    return policy, ref_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="policy config path, e.g. real_robot/distill/run_distill_magnitude_cmd")
    ap.add_argument("--env", default="real_robot")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=100000)
    args = ap.parse_args()

    with initialize_config_dir(config_dir=os.path.abspath(CONFIG_DIR), version_base=None):
        cfg = compose("default", overrides=[f"env={args.env}", f"policy={args.config}"])

    device = torch.device(cfg.device)
    torch.manual_seed(args.seed)

    print(f"config      : {args.config}")
    print(f"energy_mode : {cfg.policy.get('energy_mode')}")
    print(f"use_amp     : {cfg.use_amp}")

    ds = make_dataset(cfg)
    policy, _ = build_policy(cfg, ds.stats, device)
    policy.train()  # training uses random crop; eval would center-crop and give a different scale

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in next(iter(loader)).items()}

    diff = policy.diffusion
    unet = diff.unet  # EBMWrapper.model aliases this; policy.diffusion.model is the wrapper

    with torch.no_grad():
        # _prepare_batch does BOTH normalize calls AND adds the stacked `observation.images`
        # key that _prepare_global_conditioning requires on an image policy. Doing the two
        # normalize calls by hand omits the stack and raises KeyError: 'observation.images'.
        nb = policy._prepare_batch(dict(batch))
        global_cond = diff._prepare_global_conditioning(nb)
        traj = nb["action"]  # (B, horizon, action_dim)

        print(f"\n  global_cond: shape {tuple(global_cond.shape)}  |cond|max {global_cond.abs().max():.3f}")
        print(f"  {'t':>5} {'|out|max':>12} {'dtype':>9}   out^2 in fp16")
        worst = 0.0
        n_train_t = cfg.policy.num_train_timesteps
        n_inf = cfg.policy.num_inference_steps
        grid = list(range(n_train_t - 1, -1, -max(1, n_train_t // n_inf)))
        for t in grid:
            ts = torch.full((traj.shape[0],), t, device=device, dtype=torch.long)
            noise = torch.randn_like(traj)
            x = diff.noise_scheduler.add_noise(traj, noise, ts)
            with torch.autocast(device_type=device.type) if cfg.use_amp else torch.autocast(device.type, enabled=False):
                out = unet(x, ts, global_cond)
            m = out.abs().max().item()
            worst = max(worst, m)
            sq = out.pow(2)
            flag = "OVERFLOW -> inf" if not torch.isfinite(sq).all() else "ok"
            print(f"  {t:>5} {m:>12.3f} {str(out.dtype).replace('torch.',''):>9}   {flag}")

    print(f"\n  worst |out| over the grid: {worst:.3f}   fp16 overflow threshold: {THRESH:.2f}")
    print("  VERDICT:", "OVERFLOWS -- this is the NaN" if worst > THRESH else "no fp16 overflow from out.pow(2)")


if __name__ == "__main__":
    main()
