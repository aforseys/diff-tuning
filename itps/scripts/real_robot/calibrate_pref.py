#!/usr/bin/env python
"""Step-0 calibration for robot preference fine-tuning. Trains nothing, writes nothing.

Reports, for ELF (energy) and FKPD (denoising error) on the same 100 pairs:

  beta0 / rho0   The logit scale. Both losses are -log sigmoid(scale * (S- - S+)) with S summed
                 over K chunks, so `scale` sets where each pair lands on the sigmoid. Outside
                 |z| <~ 3 the sigmoid saturates and the gradient vanishes -- and the weight OUTSIDE
                 the sigmoid (finetune_loss_weight) cannot fix that, since it multiplies an already
                 dead gradient. Set so the median |z| is ~2: scale = 2 / median|S- - S+|.
                 FKPD already has this knob (rho); ELF needs config.energy_beta to match it.

  w0 / mu0       The preference-vs-anchor gradient ratio at step 0. For ELF the two terms are
                 separate (lambda*l_mse + w*l_pref), so the ratio is measured directly. For FKPD mu
                 sits INSIDE the sigmoid, where it multiplies the same sigma' factor as the
                 preference term, so mu IS the ratio exactly.

  batch ceiling  max_memory_allocated and s/step at each batch size. B is in PAIRS now, and each
                 pair costs K times what a maze item did, so maze's batch_size does not transfer.

Run on a machine that has the checkpoints. Example:

  python scripts/real_robot/calibrate_pref.py \
    --elf-ckpt data/real_robot/distill/2026.11.30/02.19.59_real_robot_distill_magnitude_scratch_ft_cmd/checkpoints/400000/pretrained_model \
    --dp-ckpt  data/real_robot/finetune/2026.11.26/20.29.06_real_robot_diffusion_demos120_cmd/checkpoints/020000/pretrained_model \
    --pos data/real_robot/pairs/cup_pref_train_winners.hdf5 \
    --neg data/real_robot/pairs/cup_pref_train_losers.hdf5 \
    --base data/real_robot/cup_cmd_demos/cup_multi_shelf_cmd.hdf5 data/real_robot/cup_cmd_demos/cup_shifted_middle_cmd.hdf5
"""
import argparse, collections, json, time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from itps.common.datasets.factory import make_dataset
from itps.common.datasets.utils import PreferencePairDataset
from itps.common.policies.factory import make_policy
from itps.common.utils.utils import init_hydra_config


def build(ckpt, pos, neg, base, device, k, stride, n_queries):
    """Policy + pair dataset (+ base dataset only if `base` is given).

    The loader concatenates every image into one in-memory array -- it does not stream -- so the
    base set costs ~13 GB of RAM for the two cup files and is the dominant cost of this script.
    It is only needed for the preference-vs-anchor gradient ratio; --skip-grad-ratio omits it.
    """
    cfg = init_hydra_config(str(Path(ckpt) / "config.yaml"), [f"device={device}"])
    roots = {"pos": str(pos), "neg": str(neg)}
    if base:
        roots["base"] = [str(b) for b in base]
    cfg.dataset_root = OmegaConf.create(roots)
    t0 = time.perf_counter()
    ds = make_dataset(cfg)
    print(f"    datasets loaded in {time.perf_counter()-t0:.0f}s")
    policy = make_policy(hydra_cfg=cfg, pretrained_policy_name_or_path=str(ckpt))
    policy.to(device)
    policy.eval()                      # center crop: deterministic conditioning, as at inference.
                                       # main() flips to train() before anything that needs grads.
    pairs = PreferencePairDataset(ds["pos"], ds["neg"], n_queries=n_queries,
                                  n_chunks=k, chunk_stride=stride, random_offset=True)
    return cfg, policy, pairs, ds.get("base")


def fold(side, device):
    """(B, K, ...) -> (B*K, ...), returning K."""
    kdim = next(iter(side.values())).shape[1]
    return {kk: vv.flatten(0, 1).to(device, non_blocking=True) for kk, vv in side.items()}, kdim


def pair_scores(policy, batch, device, energy):
    """(S+, S-) summed over the K chunks of each pair, with one timestep per pair."""
    diff = policy.diffusion
    pos, K = fold(batch["pos"], device)
    neg, _ = fold(batch["neg"], device)
    B = batch["pos"]["action"].shape[0]

    t_pair = torch.randint(0, diff.noise_scheduler.config.num_train_timesteps, (B,), device=device)
    t = t_pair.repeat_interleave(K)

    out = []
    for side in (pos, neg):
        nb = policy._prepare_batch(dict(side))       # normalizes AND stacks observation.images
        gc = diff._prepare_global_conditioning(nb)
        traj = nb["action"]
        eps = torch.randn_like(traj)
        x = diff.noise_scheduler.add_noise(traj, eps, t)
        if energy:
            per_chunk = diff.model(x, t, global_cond=gc, return_energy=True)          # (B*K, 1)
        else:
            pred = diff.model(x, t, global_cond=gc)
            per_chunk = F.mse_loss(pred, eps, reduction="none").flatten(1).mean(1, keepdim=True)
        out.append(per_chunk.view(B, K).sum(1))                                       # (B,)
    return out[0], out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf-ckpt", required=True)
    ap.add_argument("--dp-ckpt", required=True)
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", required=True)
    ap.add_argument("--base", nargs="+", default=[],
                    help="base demo file(s) for the gradient ratio; ~13 GB RAM for both cup files")
    ap.add_argument("--skip-grad-ratio", action="store_true",
                    help="skip w0/mu0; avoids loading the base set entirely")
    ap.add_argument("--only", choices=["elf", "dp", "both"], default="both",
                    help="run one method per invocation to halve peak RAM")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--n-queries", type=int, default=100)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    # Supercloud's job log interleaves tqdm carriage returns with every rank's stdout and is close
    # to unreadable. Everything printed below is also written here, as one small JSON per method.
    ap.add_argument("--out", default="data/real_robot/pairs/calibration.json")
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}

    def save():
        out_path.write_text(json.dumps(results, indent=2))

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    todo = [("ELF  (energy)", args.elf_ckpt, True), ("FKPD (denoise)", args.dp_ckpt, False)]
    if args.only != "both":
        todo = [todo[0]] if args.only == "elf" else [todo[1]]
    want_base = args.base and not args.skip_grad_ratio
    for tag, ckpt, energy in todo:
        # Re-seed PER METHOD, not once at startup. Otherwise the second method inherits whatever RNG
        # state the first left behind, so its numbers depend on whether --skip-grad-ratio was passed:
        # rho0 read 652 on the full run and 1089 on the fast one, purely from that. ELF runs first
        # and was bit-identical across both, which is what localized it.
        torch.manual_seed(args.seed)
        print(f"\n=== {tag}\n    {ckpt}")
        cfg, policy, pairs, base = build(ckpt, args.pos, args.neg,
                                         args.base if want_base else [], dev,
                                         args.k, args.stride, args.n_queries)
        print(f"    pairs {len(pairs)}  K={args.k}  horizon={cfg.policy.horizon}  "
              f"energy_mode={cfg.policy.get('energy_mode')}")

        # ---- logit scale over every pair
        dl = torch.utils.data.DataLoader(pairs, batch_size=args.batch_sizes[0], shuffle=False)
        deltas = []
        with torch.no_grad():
            for b in dl:
                sp, sn = pair_scores(policy, b, dev, energy)
                deltas.append((sn - sp).float().cpu())
        d = torch.cat(deltas)
        med = d.abs().median().item()
        scale = 2.0 / max(med, 1e-12)
        name = "beta0" if energy else "rho0"
        key = "elf" if energy else "fkpd"
        results[key] = {
            "checkpoint": str(ckpt),
            "n_pairs": len(pairs), "k": args.k, "horizon": cfg.policy.horizon,
            "energy_mode": cfg.policy.get("energy_mode"),
            "median_abs_delta": med, "mean_delta": d.mean().item(),
            "frac_correctly_ordered": (d > 0).float().mean().item(),
            name: scale,
            "saturation": {str(mult): {"median_abs_z": (scale * mult * d).abs().median().item(),
                                       "frac_gt_6": ((scale * mult * d).abs() > 6).float().mean().item()}
                           for mult in (0.25, 1.0, 4.0)},
            "batch": {},
        }
        save()
        print(f"    S- - S+ : median|.| {med:.6g}   mean {d.mean():+.6g}   "
              f"frac correctly ordered {(d > 0).float().mean():.2f}")

        # Per pair TYPE. The aggregate alone cannot tell "the base has no preference" (0.5) from
        # "the base is anti-correlated with ours" (<0.5) from "the base reads trajectory LENGTH":
        # e1 runs ~40 frames longer than e3 with zero overlap, and both sides of a pair are
        # truncated to min(T), so in an e3>e1 pair the loser is cut off mid-carry while the winner
        # completes. `e3>e2` is the only type with no duration difference -- if the three types
        # disagree, the aggregate is measuring duration, not shelf.
        # Never let the manifest take the run down: it is a diagnostic, and by the time we read it
        # the expensive part (every pair scored on a GPU) is already done. A `--pos` that does not
        # follow the `_winners.hdf5` naming makes this path resolve to the hdf5 itself, which
        # exists and is not JSON -- which is exactly how this crashed in testing.
        man_path = Path(str(args.pos).replace("_winners.hdf5", "_manifest.json"))
        manifest = None
        if man_path.suffix == ".json" and man_path.exists():
            try:
                manifest = json.loads(man_path.read_text())
            except (json.JSONDecodeError, OSError) as exc:
                print(f"    (manifest {man_path} unreadable: {exc}; per-type breakdown skipped)")
        else:
            print(f"    (no manifest at {man_path}; per-type breakdown skipped)")
        if manifest is not None:
            kinds = [m["type"] for m in manifest[: len(d)]]
            by_type = collections.defaultdict(list)
            for kind, val in zip(kinds, d.tolist(), strict=True):
                by_type[kind].append(val)
            results_types = {}
            for kind in sorted(by_type):
                v = torch.tensor(by_type[kind])
                results_types[kind] = {"n": len(v), "frac_correctly_ordered": float((v > 0).float().mean()),
                                       "median_abs_delta": float(v.abs().median()),
                                       "mean_delta": float(v.mean())}
                print(f"      {kind:8s} n={len(v):3d}  ordered {(v > 0).float().mean():.2f}  "
                      f"median|.| {v.abs().median():.6g}  mean {v.mean():+.6g}")
            results[key]["by_type"] = results_types
            save()
        print(f"    {name} = 2 / median|.| = {scale:.6g}      (maze rho = 500)")
        for m in (0.25, 1.0, 4.0):
            z = (scale * m) * d
            print(f"      x{m:<5g} -> median|z| {z.abs().median():5.2f}   "
                  f"saturated(|z|>6) {(z.abs() > 6).float().mean():.2f}")

        # Everything below is a step-0 TRAINING quantity, so measure it in train mode.
        # Required, not cosmetic: EBMWrapper takes eps_hat with `create_graph=self.training`, so in
        # eval mode the anchor's denoising error is detached from the parameters and
        # torch.autograd.grad raises "element 0 of tensors does not require grad". Train mode also
        # means random crop, exactly as training does. The beta0/rho0 block above deliberately
        # stayed in eval: that one wants deterministic conditioning.
        policy.train()

        # ---- preference vs anchor gradient ratio
        if base is None:
            print("    (gradient ratio skipped: no --base)")
        else:
            b = next(iter(torch.utils.data.DataLoader(pairs, batch_size=args.batch_sizes[0], shuffle=True)))
            sp, sn = pair_scores(policy, b, dev, energy)
            l_pref = -F.logsigmoid(scale * (sn - sp)).mean()
            g_pref = torch.autograd.grad(l_pref, [p for p in policy.parameters() if p.requires_grad],
                                       allow_unused=True, retain_graph=False)
            n_pref = torch.sqrt(sum((g**2).sum() for g in g_pref if g is not None)).item()

            bl = next(iter(torch.utils.data.DataLoader(base, batch_size=args.batch_sizes[0], shuffle=True)))
            bl = {k: v.to(dev) for k, v in bl.items() if torch.is_tensor(v)}
            nb = policy._prepare_batch(dict(bl))
            tb = torch.randint(0, policy.diffusion.noise_scheduler.config.num_train_timesteps,
                             (nb["action"].shape[0],), device=dev)
            l_anchor = policy.diffusion._compute_denoising_sq_error(
              nb, tb, torch.randn_like(nb["action"])).mean()
            g_anc = torch.autograd.grad(l_anchor, [p for p in policy.parameters() if p.requires_grad],
                                      allow_unused=True)
            n_anc = torch.sqrt(sum((g**2).sum() for g in g_anc if g is not None)).item()
            knob = "w0" if energy else "mu0"
            print(f"    |grad pref| {n_pref:.4g}   |grad anchor| {n_anc:.4g}   "
                f"{knob} = anchor/pref = {n_anc / max(n_pref, 1e-12):.4g}")
            results[key].update({"grad_norm_pref": n_pref, "grad_norm_anchor": n_anc,
                                 knob: n_anc / max(n_pref, 1e-12)})
            save()

        # ---- batch ceiling and s/step
        print(f"    {'B':>4} {'pairs*K':>8} {'peak GB':>9} {'s/step':>8}   2000 steps")
        for B in args.batch_sizes:
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                dlb = torch.utils.data.DataLoader(pairs, batch_size=B, shuffle=True)
                it = iter(dlb)
                for i in range(3):
                    bb = next(it)
                    sp, sn = pair_scores(policy, bb, dev, energy)
                    loss = -F.logsigmoid(scale * (sn - sp)).mean()
                    loss.backward()
                    policy.zero_grad(set_to_none=True)
                    if i == 0:
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / 2
                gb = torch.cuda.max_memory_allocated() / 2**30
                print(f"    {B:>4} {B*args.k:>8} {gb:>9.2f} {dt:>8.3f}   {dt*2000/3600:.1f} h")
                results[key]["batch"][str(B)] = {"peak_gb": gb, "s_per_step": dt}
                save()
            except torch.cuda.OutOfMemoryError:
                print(f"    {B:>4} {B*args.k:>8}      OOM")
                results[key]["batch"][str(B)] = "OOM"
                save()
                torch.cuda.empty_cache()
                break
        del policy
        torch.cuda.empty_cache()

    print(f"\n=== wrote {out_path}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
