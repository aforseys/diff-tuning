#!/usr/bin/env python
"""
Is preference finetuning applying a near-constant SHIFT to the field, aimed away from the losers?

Computes d = eps_hat_finetuned - eps_hat_base at fixed query points -- one policy's own rollout
states, all `num_inference_steps` of them -- and decomposes d per observation.

Two flags pick the query states, and both matter:

  --query-path  whose chain to follow. At the first step the state is pure randn, so both policies
                genuinely visit it and that row is on-distribution either way. Below it the chains
                diverge, so the base's path probes the finetuned field where it may never go.
  --sampler     which chain. `ddim` is conditional_sample. `ired` is opt_energy with the FINETUNED
                run's eval.opt_params -- a DIFFERENT state sequence, not a variant of the same
                one: it reprojects to a clamped x0 estimate at every timestep and rescales between
                them, with no DDIM step and no re-noising, so below t = T its states sit at the
                sqrt(abar_t) scale rather than the sqrt(abar) x0 + sqrt(1-abar) eps of a real x_t.
                Match this to the metric you are reading off wandb.

The decomposition:

    d = m_o + r      m_o = mean of d over (samples, timesteps) for observation o
                     r   = the residual

  * If ||m_o|| dominates, the change is essentially the same vector at every action and timestep
    within an observation: a constant shift, not a reshaped landscape.
  * Then the direction test: cos(m_o, mean(winner - loser)) over that observation's preference
    pairs. MIND THE SIGN. x0_pred = (x_t - sqrt(1-abar) eps_hat)/sqrt(abar), so d x0 / d eps_hat is
    negative: a shift in eps_hat moves the SAMPLE the opposite way. A strongly NEGATIVE cosine here
    therefore means the samples move winner-ward, i.e. the preference term is steering correctly.
  * Two controls are printed beside it, because a cosine alone proves nothing in 128-D:
      - cos against a random direction (chance level, ~0 +- 1/sqrt(D))
      - cos(m_o, eps_hat_base) -- if the shift lies along the field itself it is a rescale,
        not a sideways move.

Run on the cluster (needs both checkpoints and the preference npz):

  python scripts/eval/preference_shift.py \
      --base      data/maze2d_dp/large/general/distill/.../checkpoints/last/pretrained_model \
      --finetuned data/maze2d_dp/large/general/anchor/f3_distill_anchor_sweep/.../checkpoints/000500/pretrained_model \
      --winners   data/maze_comparisons/large_maze_goal_steer_train_rel_maze_20261023_144250_shuffled_winners.npz \
      --losers    data/maze_comparisons/large_maze_goal_steer_train_rel_maze_20261023_144250_shuffled_losers.npz \
      --plot      preference_shift.png
"""

import argparse
import json

import numpy as np
import torch

from itps.scripts.eval.compare_fields import eps_at, load_policy


def load_pairs(winners_npz, losers_npz, horizon, n_obs, device):
    """
    Start states and the winner/loser trajectories that begin there, straight from the preference
    npz -- the same anchors the finetuning run used.

    Maze npz actions are next-position (common/datasets/utils.py), so for an episode starting at
    row i: state = obs[i, :2] and the trajectory is obs[i+1 : i+1+horizon, :2]. `drop_n_last_frames`
    keeps only anchor 0 in these runs, so row i is exactly each episode's first frame.
    """
    w, l = np.load(winners_npz), np.load(losers_npz)
    ow, ol = w["observations"].astype(np.float32), l["observations"].astype(np.float32)
    tw = w["timeouts"]
    starts = np.concatenate([[0], np.flatnonzero(tw) + 1])
    starts = starts[starts + horizon + 1 <= len(ow)][:n_obs]
    assert len(starts), "no episode long enough for one full horizon"

    state = np.stack([ow[i, :2] for i in starts])
    win = np.stack([ow[i + 1: i + 1 + horizon, :2] for i in starts])
    los = np.stack([ol[i + 1: i + 1 + horizon, :2] for i in starts])
    sl = np.stack([ol[i, :2] for i in starts])
    if not np.allclose(state, sl, atol=1e-5):
        print(f"NOTE winner/loser start states differ (max {np.abs(state - sl).max():.3e}); "
              "using the winner's. Pairs were assumed to share a start state.")
    t = lambda a: torch.tensor(a, device=device)  # noqa: E731
    return t(state), t(win), t(los)


def obs_dict(state, policy, n_samples):
    """Repeat each start state n_samples times, in the shape _prepare_global_conditioning wants."""
    s = state.repeat_interleave(n_samples, dim=0)
    n = policy.config.n_obs_steps
    return {
        "observation.state": s.unsqueeze(1).expand(-1, n, -1).clone(),
        "observation.environment_state": s.unsqueeze(1).expand(-1, n, -1).clone(),
    }


def cos_rows(a, b):
    """Row-wise cosine between two (N, D) tensors."""
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="pretrained_model dir of the pre-finetuning policy")
    p.add_argument("--finetuned", required=True, help="pretrained_model dir of the finetuned policy")
    p.add_argument("--winners", required=True)
    p.add_argument("--losers", required=True)
    p.add_argument("--n-obs", type=int, default=20, help="preference episodes (= observations) to use")
    p.add_argument("--n-samples", type=int, default=16, help="rollouts per observation")
    p.add_argument("--query-path", default="base", choices=["base", "finetuned", "both"],
                   help="whose rollout states to measure d at; see the module docstring")
    p.add_argument("--sampler", default="auto", choices=["auto", "ddim", "ired"],
                   help="which chain generates the query states AND the plotted trajectories. "
                        "auto = ired whenever the policy supports it, since that is what the maze "
                        "configs evaluate with")
    p.add_argument("--opt-params", default=None,
                   help='IRED settings as JSON, e.g. \'{"n_opt": 1, "t_subset": 5, "denoise": true}\'. '
                        "Default: the finetuned run's eval.opt_params, else the base's -- a distilled "
                        "base is evaluated with ddim only and has an empty list")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", default=None, help="write an overlay of both models' trajectories here")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    base, cfg = load_policy(args.base, args.device)
    tuned, tuned_cfg = load_policy(args.finetuned, args.device)

    # A field difference is meaningless if the two normalize differently.
    for mod in ("normalize_inputs", "unnormalize_outputs"):
        sa, sb = getattr(base, mod).state_dict(), getattr(tuned, mod).state_dict()
        for k in sa:
            assert torch.allclose(sa[k], sb[k]), f"{mod} differs at {k}"
    assert base.config.num_inference_steps == tuned.config.num_inference_steps
    H, A = base.config.horizon, base.config.output_shapes["action"][0]
    D = H * A

    state, win, los = load_pairs(args.winners, args.losers, H, args.n_obs, args.device)
    n_obs, S = len(state), args.n_samples
    print(f"{n_obs} observations x {S} rollouts, horizon {H}, action_dim {A} (D = {D})")

    obs = obs_dict(state, base, S)
    nobs = base.normalize_inputs({k: v.clone() for k, v in obs.items()})
    gc_base = base.diffusion._prepare_global_conditioning(nobs)
    gc_tuned = tuned.diffusion._prepare_global_conditioning(
        tuned.normalize_inputs({k: v.clone() for k, v in obs.items()})
    )
    B = gc_base.shape[0]

    nw = base.normalize_targets({"action": win})["action"].flatten(1)
    nl = base.normalize_targets({"action": los})["action"].flatten(1)
    pref = nl - nw                                     # (obs, D); samples move winner-ward along +pref

    sampler = args.sampler
    if sampler == "auto":
        sampler = "ired" if hasattr(base.diffusion, "opt_energy") else "ddim"
    opt_params = None
    if sampler == "ired":
        if args.opt_params:
            opt_params = json.loads(args.opt_params)
        else:
            # The FINETUNED run's settings first: it is the eval being reproduced. A distilled base
            # is evaluated with ddim only, so its own eval.opt_params is an empty list.
            for c, src in ((tuned_cfg, "finetuned"), (cfg, "base")):
                lst = c.eval.get("opt_params") or []
                if len(lst):
                    opt_params, origin = dict(lst[0]), f"{src} config"
                    break
            assert opt_params is not None, (
                "neither config sets eval.opt_params; pass --opt-params or --sampler ddim")
        origin = "--opt-params" if args.opt_params else origin
        assert not opt_params.get("langevin", False), \
            "langevin injects noise outside `generator`, so the two chains would not share it"
        print(f"sampler: ired, opt_params {opt_params} (from {origin}); "
              f"energy steps only at the last {opt_params['t_subset']} timesteps")
    else:
        print(f"sampler: {sampler}")

    def sample_path(owner, gc_owner):
        """(x0, [(t, x_t), ...]) along `owner`'s own chain, for the configured sampler."""
        gen = torch.Generator(device=args.device).manual_seed(args.seed)
        if sampler == "ddim":
            return owner.diffusion.conditional_sample(B, global_cond=gc_owner, generator=gen,
                                                      return_path=True)
        # opt_energy keeps `sample` at the sqrt(abar_t) scale, so grad_history's first entry per
        # timestep -- the state BEFORE that timestep's reprojection, stored divided by sqrt(abar_t)
        # -- is the query point once that scaling is undone.
        x0, hist = owner.diffusion.opt_energy(
            B, global_cond=gc_owner, generator=gen, steps_per_timestep=opt_params["n_opt"],
            opt_subset=opt_params["t_subset"], denoise=opt_params["denoise"],
            langevin=False, return_grad_steps=True)
        abar = owner.diffusion.noise_scheduler.alphas_cumprod.to(x0.device)
        return x0, [(t, hist[t][0]["pos"] * abar[t].sqrt()) for t in sorted(hist, reverse=True)
                    if hist[t]]

    def report(owner, gc_owner, label):
        """The whole decomposition, on `owner`'s sampling path. Returns (cos_pref, frac)."""
        _, path = sample_path(owner, gc_owner)

        # --- per-timestep shift, and the field it is a shift of ---
        print(f"\n### d = eps_hat_finetuned - eps_hat_base on the {label.upper()} policy's path ###")
        print(f"{'t':>5}{'|d|':>10}{'|eps_base|':>12}{'|eps_tuned|':>13}{'|d|/|eps|':>11}"
              f"{'cos(d, eps_base)':>18}")
        deltas, eps_bases = [], []
        for t, xt in path:
            eb = eps_at(base, xt, t, gc_base).flatten(1)
            et = eps_at(tuned, xt, t, gc_tuned).flatten(1)
            d = et - eb
            deltas.append(d)
            eps_bases.append(eb)
            nd, ne = d.norm(dim=1).mean().item(), eb.norm(dim=1).mean().item()
            print(f"{t:>5}{nd:>10.3f}{ne:>12.3f}{et.norm(dim=1).mean().item():>13.3f}"
                  f"{nd / max(ne, 1e-9):>11.3f}{cos_rows(d, eb).mean().item():>18.4f}")

        T = len(deltas)
        d_all = torch.stack(deltas, 1).reshape(n_obs, S * T, D)   # (obs, samples*timesteps, D)
        eps_all = torch.stack(eps_bases, 1).reshape(n_obs, S * T, D)

        # --- mean / residual split, per observation ---
        # NOTE this pools timesteps, and d varies strongly with t, so a low fraction is NOT
        # evidence of noise -- most of the residual is t-structure. Read it with the table above.
        m = d_all.mean(dim=1)                                     # (obs, D)
        r = d_all - m.unsqueeze(1)
        pow_m = (m ** 2).sum(dim=1)                               # energy in the constant part
        pow_r = (r ** 2).sum(dim=2).mean(dim=1)                   # mean energy in the residual
        frac = pow_m / (pow_m + pow_r)

        print("\n### variance split within each observation ###")
        print("fraction of ||d||^2 carried by the per-observation MEAN (1.0 = a pure constant shift)")
        q = torch.quantile(frac, torch.tensor([0.05, 0.5, 0.95], device=frac.device))
        print(f"  mean {frac.mean().item():.4f}   p5 {q[0]:.4f}   median {q[1]:.4f}   p95 {q[2]:.4f}")
        print(f"  ||m_o|| mean {pow_m.sqrt().mean().item():.4f}   "
              f"rms residual {pow_r.sqrt().mean().item():.4f}")
        print("  (a shift that were pure noise across samples/timesteps would put ~"
              f"{1.0 / (S * T):.4f} here by chance)")

        # --- direction: where does the shift move the SAMPLE? ---
        cos_pref = cos_rows(m, -pref)        # see the docstring: NEGATIVE => samples move winner-ward
        cos_rand = cos_rows(m, torch.randn_like(m))
        cos_eps = cos_rows(m, eps_all.mean(dim=1))

        print("\n### direction of the per-observation mean shift ###")
        for name, c in (("vs (winner - loser)", cos_pref),
                        ("vs random  [control]", cos_rand),
                        ("vs eps_base [rescale?]", cos_eps)):
            qq = torch.quantile(c, torch.tensor([0.05, 0.5, 0.95], device=c.device))
            print(f"  {name:24s} mean {c.mean().item():+.4f}   "
                  f"p5 {qq[0]:+.4f}   median {qq[1]:+.4f}   p95 {qq[2]:+.4f}")
        print("  NEGATIVE vs (winner - loser) => the samples move TOWARD the winner.")
        print("  A large |vs eps_base| means the mean shift is itself partly a rescale of the field,"
              "\n  so the winner-loser number is contaminated and is not a clean sideways offset.")
        print(f"  chance level for cosine in {D}-D is ~0 +- {1 / np.sqrt(D):.4f}")
        print(f"  shift as a fraction of the winner-loser gap: "
              f"{(pow_m.sqrt() / pref.norm(dim=1)).mean().item():.4f}")
        return cos_pref, frac

    owners = {"base": (base, gc_base), "finetuned": (tuned, gc_tuned)}
    which = list(owners) if args.query_path == "both" else [args.query_path]
    cos_pref, frac = None, None
    for name in which:
        c, f = report(*owners[name], name)
        if cos_pref is None:          # plot titles use the first path reported
            cos_pref, frac = c, f

    # --- visual: same noise, both models ---
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xy = {}
        for lab, (pol, gc) in owners.items():   # same seed => same starting noise for both
            x0, _ = sample_path(pol, gc)        # same sampler as the tables above
            xy[lab] = pol.unnormalize_outputs({"action": x0})["action"].cpu().numpy()
        k = min(6, n_obs)
        fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.4), squeeze=False)
        for o in range(k):
            ax = axes[0][o]
            sl = slice(o * S, (o + 1) * S)
            for lab, col in (("base", "tab:blue"), ("finetuned", "tab:red")):
                for j in range(S):
                    ax.plot(xy[lab][sl][j, :, 0], xy[lab][sl][j, :, 1], color=col, alpha=0.35, lw=0.8)
            w = win[o].cpu().numpy(); l = los[o].cpu().numpy()
            ax.plot(w[:, 0], w[:, 1], color="k", lw=1.8, label="winner")
            ax.plot(l[:, 0], l[:, 1], color="k", lw=1.2, ls="--", label="loser")
            ax.set_title(f"obs {o}  cos={cos_pref[o]:+.2f}  frac={frac[o]:.2f}", fontsize=9)
            ax.set_aspect("equal"); ax.tick_params(labelsize=7)
            if o == 0:
                ax.legend(fontsize=7)
        # Blue = base, red = finetuned. A uniform sideways offset between the two clouds is the
        # constant-shift signature; a dip dug at the winner looks like red bending toward the solid
        # black line instead.
        fig.suptitle("blue = base, red = finetuned, same noise", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=140)
        print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    main()
