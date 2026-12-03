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
