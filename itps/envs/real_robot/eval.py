#!/usr/bin/env python

# Alexandra Forsey-Smerek
"""Offline evaluation of a preference-tuned cup policy, on held-out preference pairs.

There is no simulator for this task, so none of this is a rollout: every number below is computed
from held-out demonstrations and from what the policy predicts when conditioned on them. The point
is that a 22-run sweep is otherwise BLIND -- `loss` is the only real scalar a robot run logs, and
`run_job.py` reports a crashed arm as a WARNING rather than a failed job.

The five metrics, and what each is for:

  shelf_share_e3/<s>  PRIMARY SELECTOR, one per sampler <s> (ired_0, ddim). Conditioned on
                      held-out observations from the window where
                      the three shelves are actually separable (>= `branch_frame`), sample a chunk
                      and classify it against the per-shelf centroids of the held-out demos. The
                      observations are balanced across e1/e2/e3, so a policy that has absorbed the
                      preference pulls a larger share of them toward the bottom shelf. This is a
                      PROXY: a 16-step chunk cannot show a shelf choice made over 150 frames, so it
                      measures "does the field lean toward e3 here", not "would the robot go there".

  drift               Mean L2 between this checkpoint's samples and the SAME policy's samples at
                      the FIRST evaluation, on the same observations with the same seed. It is a
                      Delta, which is the point: it separates "moved toward the preference" from
                      "moved at all". Guardrail, not an objective.
                      Read the baseline honestly: train.py evaluates after the step counter
                      advances, so the reference is step `eval_freq`, not step 0, and the first
                      logged value is 0 by construction rather than by merit. Every arm shares one
                      eval_freq, so the comparison between arms is still fair.

  pre_branch_mse      Denoising error on held-out winner rows BEFORE the branch (< `branch_frame`),
                      where no preference signal exists and the policy should be unchanged. Rising
                      here means the preference term is eating the base behaviour.

  pref_accuracy       DIAGNOSTIC ONLY, not a selector. The offset loophole games exactly this
                      metric, which is why shelf share leads. Split by pair type, because `e3>e2`
                      is the only type with no duration difference and so the only one that
                      distinguishes a learned shelf preference from a learned duration detector.

  pref_saturated      Fraction of held-out pairs with |z| > 6, plus the median |z|. This is the
                      calibration check: a run whose logits have saturated has a dead gradient and
                      its final weights say nothing about whether the hyperparameters were good.

  release_*           Does the policy still OPEN THE GRIPPER at the end of the trajectory? Added
                      2026-12-03 after a robot rollout of the best ELF cell went to the bottom shelf
                      every time, smoothly, and then held the cup instead of releasing it.
                      Two independent halves, because they fail for different reasons:
                        release_width_max/<s>, release_rate/<s>  BEHAVIOUR. Condition on rows inside
                          the demos' own `release` phase, sample a plan, and read its gripper-width
                          channel. `release_width_demo` is the same statistic on the demonstrated
                          chunk, so it is the target to read the other two against; a policy that
                          never opens sits at the holding width (~0.019 m) against a demo ~0.084 m.
                        release_margin  ENERGY. Score the demonstrated releasing chunk against a
                          counterfactual copy of itself with the width HELD at its first value --
                          i.e. "sits there" -- at the same observation, same timestep, same noise.
                          Positive means the landscape still prefers releasing.
                      The split is the point. Margin good + rate bad means the energy still knows and
                      the SAMPLER is not finding it, which `opt_params` fixes at inference for free.
                      Margin bad means the preference term really did bury the release, and only
                      training changes it. Measured on the cup demos, `release` is a 36-frame phase
                      ending at the episode end, and the K=15 x stride-16 training window covers only
                      53-63% of it at offset 0 (97% at max offset), which is the suspected cause.

                      Every key is also broken out per shelf (`..._e1`, `_e2`, `_e3`), over rows taken
                      from BOTH sides of each pair -- e1 is never a winner, so it appears only as a
                      loser. `release_width_demo_<s>` is what makes the e1 column readable: see
                      _release_metrics for why a loser's tail can be the truncation point rather than
                      a release, and how that shows up in the demonstrated width.

Determinism matters more than coverage here, since the numbers are compared ACROSS checkpoints:
`random_offset=False` pins every pair's window to s = 0, and every noise draw is seeded.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from itps.common.datasets.factory import make_dataset
from itps.common.datasets.utils import PreferencePairDataset
from itps.envs.real_robot.execution import N_JOINTS, OPEN_ABOVE_M

# `train.py` calls `get_env(cfg.env.name).evaluate(...)`, constructing a FRESH env object every
# eval, so an instance attribute cannot cache anything between calls. The held-out pair set costs
# minutes to load and ~7 GB of RAM, and the step-0 samples that `drift` is measured against exist
# only at the first call -- both have to outlive the env object, hence module scope.
_DATA_CACHE: dict = {}
_STEP0_CACHE: dict = {}

SHELVES = ("e1", "e2", "e3")


def _load_pairs(cfg, pos_path, neg_path, n_pairs, k, stride):
    """(PreferencePairDataset, manifest) for the held-out set, loaded once per process."""
    key = (str(pos_path), str(neg_path), n_pairs, k, stride)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]

    # Reuse make_dataset rather than calling LeRobotDataset directly: delta_timestamps,
    # action_anchor, action_labels and goal_horizon all have to match training exactly, and they
    # are assembled in one place in factory.py. Only dataset_root differs.
    eval_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    eval_cfg.dataset_root = OmegaConf.create({"pos": str(pos_path), "neg": str(neg_path)})
    ds = make_dataset(eval_cfg)

    pairs = PreferencePairDataset(ds["pos"], ds["neg"], n_queries=n_pairs,
                                  n_chunks=k, chunk_stride=stride, random_offset=False)
    manifest_path = Path(str(pos_path).replace("_winners.hdf5", "_manifest.json"))
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    _DATA_CACHE[key] = (pairs, ds, manifest)
    return _DATA_CACHE[key]


def _fold(side, device):
    """(B, K, ...) -> (B*K, ...) on `device`, returning K. Mirrors DiffusionModel._fold_chunks."""
    k = next(iter(side.values())).shape[1]
    return {key: v.flatten(0, 1).to(device, non_blocking=True) for key, v in side.items()}, k


@torch.no_grad()
def _pair_logits(policy, pairs, device, use_energy, scale, batch_size, seed):
    """
    (z, ) over every held-out pair: z > 0 means the policy ranks the WINNER better.

    z is the quantity inside the training sigmoid, so `pref_saturated` below reads off exactly the
    gradient the run was getting. The timestep is drawn per pair and shared by its K chunks, as in
    training; `mu` and `b` are excluded, since both shift the FKPD logit without changing its order.
    """
    diff = policy.diffusion
    gen = torch.Generator(device="cpu").manual_seed(seed)
    loader = torch.utils.data.DataLoader(pairs, batch_size=batch_size, shuffle=False)
    out = []
    for batch in loader:
        pos, k = _fold(batch["pos"], device)
        neg, _ = _fold(batch["neg"], device)
        b = batch["pos"]["action"].shape[0]
        t_pair = torch.randint(0, diff.noise_scheduler.config.num_train_timesteps, (b,), generator=gen)
        t = t_pair.to(device).repeat_interleave(k)

        scores = []
        for side in (pos, neg):
            nb = policy._prepare_batch(dict(side))
            traj = nb["action"]
            eps = torch.randn(traj.shape, generator=gen).to(device)
            if use_energy:
                gc = diff._prepare_global_conditioning(nb)
                x = diff.noise_scheduler.add_noise(traj, eps, t)
                per_chunk = diff.model(x, t, global_cond=gc, return_energy=True)
            else:
                per_chunk = diff._compute_denoising_sq_error(nb, t, eps, mask=diff._padding_mask(nb))
            scores.append(diff._unfold_sum(per_chunk, k).squeeze(-1))
        out.append((scale * (scores[1] - scores[0])).float().cpu())
    return torch.cat(out)


def _window_rows(ds, n_pairs, lo, hi):
    """[(row, pair_index)] for rows whose frame index falls in [lo, hi) of their own episode."""
    start = ds.episode_data_index["from"]
    end = ds.episode_data_index["to"]
    rows = []
    for i in range(min(n_pairs, len(start))):
        a, b = int(start[i]), int(end[i])
        for row in range(a + lo, min(a + hi, b)):
            rows.append((row, i))
    return rows


def _tail_rows(ds, n_pairs, lo_from_end, hi_from_end):
    """[(row, pair_index)] for rows in [end - lo_from_end, end - hi_from_end) of their own episode.

    Counted from the END rather than the start, because that is where the behaviour of interest is and
    because episode lengths vary (249-261 after truncation to min(T+, T-)); an absolute frame index
    would land in a different phase in different demos. `hi_from_end` keeps the whole `horizon`-length
    action window inside the episode, so nothing scored here is copy-padding.
    """
    start, end = ds.episode_data_index["from"], ds.episode_data_index["to"]
    rows = []
    for i in range(min(n_pairs, len(start))):
        a, b = int(start[i]), int(end[i])
        for row in range(max(a, b - lo_from_end), max(a, b - hi_from_end)):
            rows.append((row, i))
    return rows


def _collate(ds, rows, device):
    """Stack dataset rows into one batch on `device`."""
    items = [ds[r] for r, _ in rows]
    return {key: torch.stack([it[key] for it in items]).to(device)
            for key in items[0] if torch.is_tensor(items[0][key])}


def _shelf_of(manifest, pair_index, side):
    """'e1'|'e2'|'e3' for one side of a pair, from the manifest's 'e3>e2'-style type string."""
    kind = manifest[pair_index]["type"]
    return kind.split(">")[0 if side == "pos" else 1]


@torch.no_grad()
def _shelf_centroids(ds_by_side, manifest, n_pairs, lo, hi, device):
    """Mean action chunk per shelf, over held-out demo rows in the window. (3, horizon, action_dim)."""
    sums = {s: None for s in SHELVES}
    counts = {s: 0 for s in SHELVES}
    for side, ds in ds_by_side.items():
        rows = _window_rows(ds, n_pairs, lo, hi)
        if not rows:
            continue
        batch = _collate(ds, rows, device)
        for (a, (_, pair_index)) in zip(batch["action"], rows, strict=True):
            shelf = _shelf_of(manifest, pair_index, side)
            sums[shelf] = a.clone() if sums[shelf] is None else sums[shelf] + a
            counts[shelf] += 1
    missing = [s for s in SHELVES if counts[s] == 0]
    assert not missing, f"no held-out rows for shelf(s) {missing}; widen the eval window"
    return torch.stack([sums[s] / counts[s] for s in SHELVES]), counts


@torch.no_grad()
def _chunk_score(policy, raw_batch, t, eps, use_energy):
    """(B,) energy or denoising error for one batch of RAW (unnormalized) action chunks.

    Mirrors the two branches of `_pair_logits`, so the margin below is read on exactly the scalar the
    run was trained on: the energy for ELF, the denoising error for both DPO objectives.
    """
    diff = policy.diffusion
    nb = policy._prepare_batch({k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw_batch.items()})
    if use_energy:
        gc = diff._prepare_global_conditioning(nb)
        x = diff.noise_scheduler.add_noise(nb["action"], eps, t)
        # .detach(): EBMWrapper.forward re-enables grad internally (it needs dE/dx), so the energy
        # comes back attached to a graph even under @torch.no_grad.
        return diff.model(x, t, global_cond=gc, return_energy=True).squeeze(-1).detach()
    return diff._compute_denoising_sq_error(nb, t, eps, mask=diff._padding_mask(nb)).squeeze(-1).detach()


def _release_metrics(policy, ds_by_side, manifest, n_pairs, ev, device, use_energy, methods,
                     opt_params, names, seed):
    """Does the policy still open the gripper at the end of the trajectory? See the module docstring.

    BOTH sides, because e1 is never a winner (the order is e3 > e2 > e1) and so appears only as a
    loser. Read `release_width_demo_e1` before reading anything else about e1: a loser's tail is the
    TRUNCATION point, not necessarily a release. Pairs are cut to min(T+, T-), and e1 runs 289-300
    frames against e2's 249-257 and e3's 253-261, so in e?>e1 pairs e1 is cut at ~250-260 while its
    own release starts at 252-264 -- i.e. mostly before it opens at all. Where that has happened
    `release_width_demo_e1` sits near the holding width (~0.019 m) instead of ~0.084 m, which makes
    `release_rate_e1` a question about a mid-lower observation rather than about letting go. That is
    worth measuring -- it says whether the policy opens on a top-shelf terminal observation at all --
    but it is NOT the same question as e2/e3, and the per-shelf demo width is what tells them apart.
    """
    lo = int(ev.get("release_lo_from_end", 35))
    hi = int(ev.get("release_hi_from_end", 14))
    half = int(ev.get("n_release", 128)) // 2
    batches, shelf_list = [], []
    for side, ds in ds_by_side.items():
        rows = _tail_rows(ds, n_pairs, lo, hi)
        # Stride, do NOT truncate. _tail_rows emits all of pair 0's rows, then all of pair 1's, so
        # rows[:half] would draw the whole budget from the first two or three pairs and the per-shelf
        # breakdown would silently report only whichever shelves those happen to carry. A uniform
        # stride spans every pair and stays deterministic across checkpoints.
        rows = rows[:: max(1, len(rows) // half)][:half] if rows else rows
        if not rows:
            continue
        batches.append(_collate(ds, rows, device))
        shelf_list += [_shelf_of(manifest, i, side) if manifest else None for _, i in rows]
    if not batches:
        return {}
    batch = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    shelves = np.array(shelf_list) if manifest else None
    w = N_JOINTS   # the gripper-width channel; joints are 0..6 and are chunk-relative, width is absolute

    def _by_shelf(prefix, values):
        """Write `prefix` over all rows, and `prefix_e1/e2/e3` over each shelf's rows."""
        out[prefix] = float(values.mean())
        if shelves is None:
            return
        for s in SHELVES:
            sel = shelves == s
            if sel.any():
                stem, _, suffix = prefix.partition("/")
                key = f"{stem}_{s}" + (f"/{suffix}" if suffix else "")
                out[key] = float(values[torch.from_numpy(sel).to(values.device)].mean())

    out = {"release_rows": len(shelf_list)}
    if shelves is not None:
        for s in SHELVES:
            out[f"release_rows_{s}"] = int((shelves == s).sum())
    # The target the other numbers are read against, per shelf -- and the e1 truncation tell.
    _by_shelf("release_width_demo", batch["action"][..., w].amax(dim=-1))
    # ...and the SAME demo chunk restricted to the steps the robot actually commands.
    # run_inference returns actions[:, n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps]
    # (modeling_diffusion.generate_actions), i.e. 8 of the 16 horizon steps, so a plan's width can
    # only be read against the demo's width over those same steps. Comparing it to the full-16 max
    # above is apples to oranges: the release sits at the END of the chunk, which execution discards.
    # That is the whole point of pref_offset_mode=past_end -- move the release into THIS window.
    _exec = slice(policy.config.n_obs_steps - 1,
                  policy.config.n_obs_steps - 1 + policy.config.n_action_steps)
    _by_shelf("release_width_demo_exec", batch["action"][:, _exec, w].amax(dim=-1))

    # ---- behaviour: sample a plan here and read its width channel
    torch.manual_seed(seed)
    obs = {k: v for k, v in batch.items() if k.startswith("observation")}
    samples, full = policy.run_inference(obs, methods=methods, opt_params=opt_params,
                                         return_full=True)
    for name, actions, traj in zip(names, samples, full, strict=False):
        plan_open = actions[..., w].amax(dim=-1).detach()
        # Executed window (compare with release_width_demo_exec).
        _by_shelf(f"release_width_max/{name}", plan_open)
        # Whole horizon (compare with release_width_demo). A gap between the two says the policy
        # plans the opening but plans it too late for n_action_steps to reach.
        _by_shelf(f"release_width_full/{name}", traj[..., w].amax(dim=-1).detach())
        # OPEN_ABOVE_M is the threshold the robot's own hysteresis opens on, so this is "would the
        # gripper actually let go". Checked as a plain crossing rather than through
        # execution.hysteresis_events, which starts from the OPEN state; here the gripper is closed.
        _by_shelf(f"release_rate/{name}", (plan_open > OPEN_ABOVE_M).float())

    # ---- energy: the demonstrated release against "sits there", same obs / timestep / noise
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randint(0, policy.diffusion.noise_scheduler.config.num_train_timesteps,
                      (batch["action"].shape[0],), generator=gen).to(device)
    eps = torch.randn(batch["action"].shape, generator=gen).to(device)
    held = {k: v for k, v in batch.items()}
    a_held = batch["action"].clone()
    a_held[..., w] = a_held[..., :1, w]        # hold the first step's width for the whole chunk
    held["action"] = a_held
    real_score = _chunk_score(policy, batch, t, eps, use_energy)
    held_score = _chunk_score(policy, held, t, eps, use_energy)
    margin = (held_score - real_score).float()
    _by_shelf("release_margin", margin)
    _by_shelf("release_margin_frac_positive", (margin > 0).float())
    return out


def eval_real_robot(policy, cfg, seed=None):
    """{"aggregated": {metric: value}} -- see the module docstring for what each metric means."""
    device = next(policy.parameters()).device
    ev = cfg.eval
    k = int(cfg.training.get("pref_n_chunks", 1))
    stride = int(cfg.training.get("pref_chunk_stride", cfg.policy.horizon))
    n_pairs = int(ev.get("n_pairs", 100))
    seed = int(seed if seed is not None else 0)
    lo, hi = int(ev.get("branch_frame", 158)), int(ev.get("branch_frame_end", 174))
    batch_size = int(ev.get("batch_size", 4))

    pairs, ds, manifest = _load_pairs(cfg, ev.heldout_pos, ev.heldout_neg, n_pairs, k, stride)

    # Which scalar the preference was trained on decides which one ranks a held-out pair. Energy for
    # ELF; the denoising error for both DPO objectives, whose reward is -(error) up to a constant.
    use_energy = bool(cfg.policy.get("finetune_energy_landscape"))
    scale = float(cfg.policy.get("energy_beta", 1.0) if use_energy
                  else cfg.policy.get("dpo_params", {}).get("rho", 1.0))

    z = _pair_logits(policy, pairs, device, use_energy, scale, batch_size, seed)
    agg = {
        "pref_accuracy": float((z > 0).float().mean()),
        "pref_logit_abs_median": float(z.abs().median()),
        "pref_saturated": float((z.abs() > 6).float().mean()),
    }
    # `e3>e2` is the control: same durations on both sides, so it alone separates a learned shelf
    # preference from a policy that has merely learned to spot the longer trajectory.
    if manifest:
        kinds = np.array([m["type"] for m in manifest[: len(z)]])
        for kind in ("e3>e2", "e3>e1", "e2>e1"):
            sel = kinds == kind
            if sel.any():
                agg[f"pref_accuracy_{kind.replace('>', '')}"] = float((z.numpy()[sel] > 0).mean())

    # ---- shelf share and drift, on a balanced set of post-branch observations
    ds_by_side = {"pos": ds["pos"], "neg": ds["neg"]}
    centroids, counts = _shelf_centroids(ds_by_side, manifest, n_pairs, lo, hi, device)
    agg.update({f"heldout_rows_{s}": counts[s] for s in SHELVES})

    # Half the observations from each side, so the evaluated set spans all three shelves rather
    # than whichever one the winners happen to be. Deterministic slice: same rows every checkpoint.
    half = int(ev.get("n_obs", 128)) // 2
    obs_pos = _collate(ds["pos"], _window_rows(ds["pos"], n_pairs, lo, hi)[:half], device)
    obs_neg = _collate(ds["neg"], _window_rows(ds["neg"], n_pairs, lo, hi)[:half], device)
    obs = {key: torch.cat([obs_pos[key], obs_neg[key]]) for key in obs_pos}

    methods = list(ev.methods)
    opt_params = [dict(p) for p in ev.opt_params] if ev.get("opt_params") else None
    torch.manual_seed(seed)  # run_inference draws its own noise; pin it so drift is a real Delta
    samples = policy.run_inference({key: v for key, v in obs.items() if key.startswith("observation")},
                                   methods=methods, opt_params=opt_params)
    names = ([f"ired_{i}" for i in range(len(opt_params))] if opt_params and "ired" in methods else []) \
        + (["ddim"] if "ddim" in methods else [])

    for name, actions in zip(names, samples, strict=False):
        # Classify the generated chunk against the per-shelf centroids. actions is
        # (B, n_action_steps, action_dim); compare over the steps the centroids cover.
        n = min(actions.shape[1], centroids.shape[1])
        d = ((actions[:, None, :n] - centroids[None, :, :n]) ** 2).flatten(2).mean(-1)   # (B, 3)
        pick = d.argmin(-1)
        for j, s in enumerate(SHELVES):
            agg[f"shelf_share_{s}/{name}"] = float((pick == j).float().mean())

        key0 = (str(ev.heldout_pos), name)
        if key0 not in _STEP0_CACHE:
            _STEP0_CACHE[key0] = actions.detach().clone()
        agg[f"drift/{name}"] = float((actions - _STEP0_CACHE[key0]).pow(2).sum(-1).sqrt().mean())

    # NO flat `shelf_share_e3` / `drift` keys, deliberately. Every sampled metric is suffixed with
    # the sampler that produced it, because the two arms do not run the same ones: ELF reports
    # ired_0 AND ddim, FKPD reports ddim only (its run_inference rejects anything else). A flat key
    # would have to pick one per policy, and picking "the first" silently means IRED for ELF and
    # DDIM for FKPD -- a cross-method comparison of two different samplers, which looks like a
    # result and is not. Compare arms on `.../ddim`, which both report; read `.../ired_0` as ELF's
    # own sampler of interest against ELF's ddim.

    # ---- does it still let go? Both sides, so all three shelves are covered: e1 is never a winner.
    agg.update(_release_metrics(policy, ds_by_side, manifest, n_pairs, ev, device, use_energy,
                                methods, opt_params, names, seed))

    # ---- pre-branch guardrail: frames the preference says nothing about
    pre_rows = _window_rows(ds["pos"], n_pairs, 0, int(ev.get("pre_branch_end", 150)))
    pre_rows = pre_rows[: int(ev.get("n_pre_branch", 256))]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        nb = policy._prepare_batch(_collate(ds["pos"], pre_rows, device))
        t = torch.randint(0, policy.diffusion.noise_scheduler.config.num_train_timesteps,
                          (nb["action"].shape[0],), generator=gen).to(device)
        eps = torch.randn(nb["action"].shape, generator=gen).to(device)
        agg["pre_branch_mse"] = float(policy.diffusion._compute_denoising_sq_error(
            nb, t, eps, mask=policy.diffusion._padding_mask(nb)).mean())

    return {"aggregated": agg}
