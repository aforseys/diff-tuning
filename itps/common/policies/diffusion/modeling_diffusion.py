#!/usr/bin/env python

# Copyright 2024 Columbia Artificial Intelligence, Robotics Lab,
# and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Diffusion Policy as per "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"

TODO(alexander-soare):
  - Remove reliance on diffusers for DDPMScheduler and LR scheduler.
"""

import math
from typing import Callable

import einops
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from huggingface_hub import PyTorchModelHubMixin
from torch import Tensor, nn

from itps.common.policies.diffusion.configuration_diffusion import DiffusionConfig
from itps.common.policies.normalize import Normalize, Unnormalize
from itps.common.policies.utils import (
    get_device_from_parameters,
    get_dtype_from_parameters,
)

# Default number of noise draws a trajectory's energy is averaged over, and the
# default seed those draws are generated from.
DEFAULT_ENERGY_N_NOISE = 10
DEFAULT_ENERGY_SEED = 0

class DiffusionPolicy(nn.Module, PyTorchModelHubMixin):
    """
    Diffusion Policy as per "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"
    (paper: https://arxiv.org/abs/2303.04137, code: https://github.com/real-stanford/diffusion_policy).

    Extends LeRobot's implementation with goal conditioning, batched trajectory sampling (`run_inference`),
    fine-tuning batches in `forward`, and FiLM-only fine-tuning (`freeze_nonFiLM`). These work with or
    without the energy-based model; `EBMDiffusionPolicy` below adds the energy-specific parts.
    """

    name = "diffusion"

    def __init__(
        self,
        config: DiffusionConfig | None = None,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__()
        if config is None:
            config = DiffusionConfig()
        self.config = config
        # Goal observations ("episode_goal") can reuse the observation.state normalization statistics.
        self.normalize_inputs = Normalize(
            config.input_shapes,
            config.input_normalization_modes,
            dataset_stats,
            stats_mapping={"episode_goal": "observation.state"} if config.use_stats_mapping else {},
        )
        self.normalize_targets = Normalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )
        self.unnormalize_outputs = Unnormalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )

        self.diffusion = self._make_diffusion_model(config)

        self.expected_image_keys = [k for k in config.input_shapes if k.startswith("observation.image")]
        self.use_env_state = "observation.environment_state" in config.input_shapes
        self.use_goal_cond = "episode_goal" in config.input_shapes

    def _make_diffusion_model(self, config: DiffusionConfig) -> "DiffusionModel":
        """Build the underlying diffusion model. Subclasses override this to use a different model."""
        return DiffusionModel(config)

    @property
    def n_obs_steps(self) -> int:
        return self.config.n_obs_steps

    @property
    def input_keys(self) -> set[str]:
        return set(self.config.input_shapes)

    @torch.no_grad
    def run_inference(self, observation_batch: dict[str, Tensor], return_full: bool = False,
                      methods=("ddim",), opt_params=None):
        """
        Sample one action trajectory per observation with the configured noise scheduler (DDPM/DDIM).

        Returns a one-entry list of unnormalized `n_action_steps` actions starting at the current
        observation, and with `return_full=True` also a list of the full `horizon`-length trajectories.
        Lists (rather than bare tensors) so callers work with any policy, including ones that sample with
        several methods at once. `opt_params` is accepted and ignored here; it configures the
        optimization-based samplers that subclasses add.
        """
        if set(methods) - {"ddim"}:
            raise ValueError(f"{type(self).__name__} samples with 'ddim' only; got {list(methods)}.")
        observation_batch = self.normalize_inputs(observation_batch)
        if len(self.expected_image_keys) > 0:
            observation_batch["observation.images"] = torch.stack(
                [observation_batch[k] for k in self.expected_image_keys], dim=-4
            )
        generated = self.diffusion.generate_actions(observation_batch, return_full=return_full)
        actions = [self.unnormalize_outputs({"action": generated["actions"]})["action"]]
        if return_full:
            full_traj = [self.unnormalize_outputs({"action": generated["full_traj"]})["action"]]
            return actions, full_traj
        return actions

    def forward(self, batch: dict[str, Tensor], tune_batch: dict | None = None, ref_model: None = None) -> dict[str, Tensor]:
        """
        Run the batch through the model and compute the loss for training or validation.

        `tune_batch` optionally carries fine-tuning data, {"pref": (pos_batch, neg_batch)} or
        {"demo": demo_batch}, normalized the same way as `batch`. Returns the loss and its logged components.
        """
        batch = self._prepare_batch(batch)
        if tune_batch is not None:
            tune_batch = dict(tune_batch)  # shallow copy so the caller's tune_batch isn't modified
            if "demo" in tune_batch:
                tune_batch["demo"] = self._prepare_batch(tune_batch["demo"])
            if "pref" in tune_batch:
                pos_batch, neg_batch = tune_batch["pref"]
                tune_batch["pref"] = (self._prepare_batch(pos_batch), self._prepare_batch(neg_batch))
        loss, loss_components = self.diffusion.compute_loss(batch, tune_batch, ref_model)
        return {"loss": loss, **loss_components}

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """
        Normalize a batch and add the stacked `observation.images` key the conditioning expects.

        EVERY batch that reaches `_prepare_global_conditioning` needs this, not just the base one:
        the demo and preference batches go through the same observation encoder. Stacking only the
        base batch left the demo and preference paths raising KeyError on any policy with image
        inputs -- invisible until now because every demo/preference run had been state-only (GMM,
        maze2d), where `expected_image_keys` is empty and this is just the two normalize calls.
        """
        batch = self.normalize_inputs(batch)
        if len(self.expected_image_keys) > 0:
            batch = dict(batch)  # shallow copy so that adding a key doesn't modify the original
            batch["observation.images"] = torch.stack([batch[k] for k in self.expected_image_keys], dim=-4)
        return self.normalize_targets(batch)

    def predict_noise(self, action_batch: dict[str, Tensor], t: int, observation_batch: dict[str, Tensor],
                      mask: Tensor | None = None):
        """
        Noise prediction at timestep t, with the actions rescaled to t but no noise added (as get_energy does
        with deterministic=True). For EBMDiffusionPolicy this is dE/dx_t.
        """
        observation_batch = self.normalize_inputs(observation_batch)
        trajectory = self.normalize_targets(action_batch)["action"]
        timesteps = torch.full((trajectory.shape[0],), t, device=trajectory.device).long()
        global_cond = self.diffusion._prepare_global_conditioning(observation_batch)
        eps = torch.zeros(trajectory.shape, device=trajectory.device)
        noisy_trajectory = self.diffusion.noise_scheduler.add_noise(trajectory, eps, timesteps)
        out = self.diffusion.model(noisy_trajectory, timesteps, global_cond=global_cond, mask=mask)
        return out if torch.is_grad_enabled() else out.detach()

    def freeze_nonFiLM(self):
        """Freeze every parameter except the UNet's FiLM conditioning layers; returns the trainable parameters."""

        # Freeze all parameters
        for p in self.parameters():
            p.requires_grad = False

        # Unfreeze FiLM layers
        trainable_params = []
        for module in self.modules():
            if isinstance(module, DiffusionConditionalResidualBlock1d):
                for p in module.cond_encoder.parameters():
                    p.requires_grad = True
                    trainable_params.append(p)

        return trainable_params


def _make_noise_scheduler(name: str, **kwargs: dict) -> DDPMScheduler | DDIMScheduler:
    """
    Factory for noise scheduler instances of the requested type. All kwargs are passed
    to the scheduler.
    """
    if name == "DDPM":
        return DDPMScheduler(**kwargs)
    elif name == "DDIM":
        return DDIMScheduler(**kwargs)
    else:
        raise ValueError(f"Unsupported noise scheduler type {name}")


class DiffusionModel(nn.Module):
    # Loss terms reported by `compute_loss` for logging (-1 when a term isn't used).
    loss_component_names = ("loss_mse", "loss_dpo_finetune", "loss_demo_finetune",
                            "loss_distill", "loss_anchor")

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config

        # Build observation encoders (depending on which observations are provided).
        global_cond_dim = config.input_shapes["observation.state"][0]
        num_images = len([k for k in config.input_shapes if k.startswith("observation.image")])
        self._use_images = False
        self._use_env_state = False
        if num_images > 0:
            self._use_images = True
            if config.use_separate_rgb_encoder_per_camera:
                # One encoder per camera, indexed in the order the camera images are stacked
                # (DiffusionPolicy.expected_image_keys).
                self.rgb_encoder = nn.ModuleList([DiffusionRgbEncoder(config) for _ in range(num_images)])
                global_cond_dim += self.rgb_encoder[0].feature_dim * num_images
            else:
                self.rgb_encoder = DiffusionRgbEncoder(config)
                global_cond_dim += self.rgb_encoder.feature_dim * num_images
        if "observation.environment_state" in config.input_shapes:
            self._use_env_state = True
            global_cond_dim += config.input_shapes["observation.environment_state"][0]
        global_cond_dim *= config.n_obs_steps

        # Goal conditioning: the goal is given once per sample (not once per observation step), so its
        # dimension is added after scaling by n_obs_steps.
        self._use_goal_cond = "episode_goal" in config.input_shapes
        if self._use_goal_cond:
            global_cond_dim += config.input_shapes["episode_goal"][0]

        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim)
        # Noise predictor used for sampling and training. Here it is the UNet itself; EBMDiffusionModel
        # replaces it with the gradient of an energy computed from the UNet.
        self.model = self.unet

        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )

        # DEAD BUFFER, DELIBERATELY KEPT. Nothing reads it. It fed a per-timestep loss weight
        # (`_timestep_weight`, removed 2026-12) that was `torch.ones(...)` in every run ever done --
        # an identity multiply whose only effect was to obscure which weights sit INSIDE the
        # preference sigmoid and which sit outside it. The buffer itself cannot be deleted: it is in
        # the state_dict of every existing checkpoint and `from_pretrained` loads safetensors with
        # strict=True, so dropping it makes every base policy (robot ELF/DP, every maze EBM) fail to
        # load on an unexpected key. To reinstate SNR weighting, see git history for this block.
        self.register_buffer("loss_weight", torch.ones(config.num_train_timesteps, dtype=torch.float32))

        if config.num_inference_steps is None:
            self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        else:
            self.num_inference_steps = config.num_inference_steps

        # The timesteps inference actually visits -- a strided subset of the training timesteps
        # (e.g. {0, 10, ..., 90} for 10 steps over 100). Derived, not configured. Used by
        # config.timestep_support="ddim" to restrict the shared draw to where sampling can look.
        # persistent=False keeps it out of state_dict, so existing checkpoints still load strictly.
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        self.register_buffer("_ddim_timesteps", self.noise_scheduler.timesteps.clone().long(),
                             persistent=False)

    # ========= inference  ============
    def conditional_sample(
        self, batch_size: int, global_cond: Tensor | None = None, generator: torch.Generator | None = None,
        return_path: bool = False,
    ) -> Tensor:
        """
        With return_path, also returns the list of (t, x_t) the sampler visited, x_t BEFORE the
        model was evaluated at it. These are the points the field is actually queried at during
        inference -- almost none of which are draws from q(x_t | x_0) for a real x_0, which is the
        only place the denoising loss ever looks. For scripts/eval/compare_fields.py.
        """
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        # Sample prior.
        sample = torch.randn(
            size=(batch_size, self.config.horizon, self.config.output_shapes["action"][0]),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        path = [] if return_path else None
        for t in self.noise_scheduler.timesteps:
            if return_path:
                path.append((int(t), sample.detach().clone()))
            # Predict model output (noise estimate).
            model_output = self.model(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=global_cond,
            )
            # Compute previous image: x_t -> x_t-1
            sample = self.noise_scheduler.step(model_output, t, sample, generator=generator).prev_sample

        if return_path:
            return sample, path
        return sample

    def teacher_rollout_points(self, batch: dict[str, Tensor], batch_size: int):
        """
        Training points from THIS model's own DDIM sampler, for distillation
        (config.distill_sampler "teacher_rollout"). Call it on the frozen teacher, under no_grad.

        Returns (x_t, timesteps, eps_teacher): per batch element, a state the sampler visited at a
        uniformly chosen one of its `num_inference_steps` steps, that state's timestep, and this model's
        eps there -- which is the regression target. Almost none of these are draws from q(x_t | x_0), so
        they are exactly where the denoising objective never looks.

        Each element LEAVES the batch once captured, so reaching step k costs that element k+1 forwards
        rather than the whole chain: 5.5x batch_size forward-rows for a 10-step grid instead of 11x. Note
        the cost rises with the step index, i.e. as the noise level FALLS -- low-t states are the ones
        that require running the chain to the end.

        Sound only for a single-step solver (DDPM/DDIM, enforced in DiffusionConfig.__post_init__):
        `noise_scheduler.step` keeps no history, so dropping finished rows cannot perturb the rows still
        going, and DDIM's default eta=0 adds no noise.
        """
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        sched = self.noise_scheduler
        sched.set_timesteps(self.num_inference_steps)
        grid = [int(t) for t in sched.timesteps]

        global_cond = self._prepare_global_conditioning(batch)
        assert global_cond.shape[0] == batch_size, (
            f"conditioning has {global_cond.shape[0]} rows for batch_size {batch_size}"
        )

        # Each element's capture step, uniform over the inference grid. One point per element, so
        # batch size stays matched against the demo_noise sampler.
        #
        # The whole batch rides every step, and each row is only READ OFF at its own step. Shrinking
        # the batch as rows are captured saves ~20% of the forward FLOPs but makes the batch shape
        # differ on every call, which defeats cuDNN's per-shape algorithm cache and churns the
        # allocator -- measured at ~1.0 s/step against ~0.25 s for this constant-shape version.
        # Do not "optimize" this back into a shrinking batch.
        k = torch.randint(0, len(grid), (batch_size,))
        n_steps = int(k.max()) + 1  # the deepest draw; later steps would be read by nobody
        hit = [(k == i).nonzero(as_tuple=True)[0].to(device) for i in range(n_steps)]

        x = torch.randn(
            size=(batch_size, self.config.horizon, self.config.output_shapes["action"][0]),
            dtype=dtype,
            device=device,
        )
        x_t = torch.empty_like(x)
        target = torch.empty_like(x)
        timesteps = torch.empty(batch_size, dtype=torch.long, device=device)

        for i in range(n_steps):
            t = grid[i]
            # .to(dtype) because under AMP the forward returns fp16 while x/x_t/target are allocated at the
            # parameters' dtype. `target[rows] = eps_t[rows]` is an in-place index_put, which cannot promote,
            # so a half source into a float destination raises. Casting here also keeps the scheduler step and
            # the regression targets in fp32 -- the ordinary AMP pattern: compute in half, accumulate in full.
            eps_t = self.model(
                x,
                torch.full((batch_size,), t, dtype=torch.long, device=device),
                global_cond=global_cond,
            ).detach().to(dtype)
            # Rows captured here: the eps just computed at this state IS their target, so no
            # separate target pass is needed.
            rows = hit[i]
            if len(rows):
                x_t[rows] = x[rows]
                timesteps[rows] = t
                target[rows] = eps_t[rows]
            x = sched.step(eps_t, t, x).prev_sample

        return x_t, timesteps, target

    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        """Encode image features and concatenate them all together along with the state vector."""
        batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        global_cond_feats = [batch["observation.state"]]
        # Extract image feature (first combine batch, sequence, and camera index dims).
        if self._use_images:
            if self.config.use_separate_rgb_encoder_per_camera:
                # Camera index first, so each camera's images go through its own encoder.
                images_per_camera = einops.rearrange(batch["observation.images"], "b s n ... -> n (b s) ...")
                img_features = torch.cat(
                    [encoder(images) for encoder, images in zip(self.rgb_encoder, images_per_camera, strict=True)]
                )
                # Same layout as the shared-encoder branch: camera features concatenated per obs step.
                img_features = einops.rearrange(
                    img_features, "(n b s) ... -> b s (n ...)", b=batch_size, s=n_obs_steps
                )
            else:
                img_features = self.rgb_encoder(
                    einops.rearrange(batch["observation.images"], "b s n ... -> (b s n) ...")
                )
                # Separate batch dim and sequence dim back out. The camera index dim gets absorbed into the
                # feature dim (effectively concatenating the camera features).
                img_features = einops.rearrange(
                    img_features, "(b s n) ... -> b s (n ...)", b=batch_size, s=n_obs_steps
                )
            global_cond_feats.append(img_features)

        if self._use_env_state:
            global_cond_feats.append(batch["observation.environment_state"])

        # Concatenate features then flatten to (B, global_cond_dim).
        global_cond = torch.cat(global_cond_feats, dim=-1).flatten(start_dim=1)

        # If goal conditioned, flatten the goal separately and append it.
        if self._use_goal_cond:
            flat_goal = batch["episode_goal"].flatten(start_dim=1)
            return torch.cat([global_cond, flat_goal], dim=-1)

        return global_cond

    def generate_actions(self, batch: dict[str, Tensor], return_full: bool = False) -> dict[str, Tensor]:
        """
        This function expects `batch` to have:
        {
            "observation.state": (B, n_obs_steps, state_dim)

            "observation.images": (B, n_obs_steps, num_cameras, C, H, W)
                AND/OR
            "observation.environment_state": (B, environment_dim)
        }

        Returns {"actions": (B, n_action_steps, action_dim)}, plus "full_traj": (B, horizon, action_dim)
        when `return_full=True`.
        """
        action_dict = {}
        batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        assert n_obs_steps == self.config.n_obs_steps

        # Encode image features and concatenate them all together along with the state vector.
        global_cond = self._prepare_global_conditioning(batch)  # (B, global_cond_dim)

        # run sampling
        actions = self.conditional_sample(batch_size, global_cond=global_cond)
        if return_full:
            action_dict["full_traj"] = actions

        # Extract `n_action_steps` steps worth of actions (from the current observation).
        start = n_obs_steps - 1
        end = start + self.config.n_action_steps
        action_dict["actions"] = actions[:, start:end]

        return action_dict

    # ========= training  ============
    def compute_loss(
        self, batch: dict[str, Tensor], tune_batch: dict | None = None, ref_model: DiffusionPolicy | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        This function expects `batch` to have (at least):
        {
            "observation.state": (B, n_obs_steps, state_dim)

            "observation.images": (B, n_obs_steps, num_cameras, C, H, W)
                AND/OR
            "observation.environment_state": (B, environment_dim)

            "action": (B, horizon, action_dim)
            "action_is_pad": (B, horizon)
        }

        `tune_batch` optionally holds fine-tuning data, {"pref": (pos_batch, neg_batch)} or
        {"demo": demo_batch}; the objective is chosen by the config (see `_finetune_loss`).
        Returns the scalar loss and a dict of its components for logging.
        """
        self._validate_batches(batch, tune_batch)

        # Sample a random noising timestep for each item in the batch, shared by every loss term --
        # the denoising loss, the energy landscape term, and on a finetune run the preference pairs,
        # which all reuse this one tensor. config.timestep_support picks what it is drawn from:
        # uniform over all training timesteps, or only the ones inference visits.
        trajectory = batch["action"]
        if self.config.timestep_support == "ddim":
            idx = torch.randint(0, len(self._ddim_timesteps), (trajectory.shape[0],), device=trajectory.device)
            timesteps = self._ddim_timesteps[idx]
        else:
            timesteps = torch.randint(
                low=0,
                high=self.noise_scheduler.config.num_train_timesteps,
                size=(trajectory.shape[0],),
                device=trajectory.device,
            ).long()

        components = {name: torch.tensor(-1, dtype=torch.float32) for name in self.loss_component_names}

        # The anchor is the ORDINARY training loss (denoising + energy landscape). It is scaled by
        # distill_anchor_weight only when there is a distillation term for it to anchor; 1.0 otherwise,
        # which is every pretrain and finetune config that does not set distill_target.
        # Gated on tune_batch too: distillation is pretraining-shaped, so a finetune run that
        # inherited distill_target (e.g. from a distilled student's config) must not have its
        # landscape term silently scaled by lambda.
        distilling = tune_batch is None and self.config.distill_target == "teacher_eps"
        anchor_weight = self.config.distill_anchor_weight if distilling else 1.0

        if tune_batch is None:
            loss = 0.0
            if distilling:
                x_t, timesteps_distill, target, mask = self._distillation_points(batch, timesteps, ref_model)
                loss_distill = self._compute_denoising_sq_error(
                    batch, timesteps_distill, None, mask=mask, noisy_trajectory=x_t, target=target
                )
                loss = loss + self.config.gradient_loss_weight * loss_distill
                components["loss_distill"] = loss_distill.mean()

            # anchor_weight is 1.0 whenever we are not distilling, so this is the ordinary loss.
            if anchor_weight > 0:
                eps = torch.randn(trajectory.shape, device=trajectory.device)
                loss_mse = self._compute_denoising_sq_error(
                    batch, timesteps, eps, mask=self._padding_mask(batch)
                )
                loss = loss + anchor_weight * self.config.gradient_loss_weight * loss_mse
                components["loss_anchor" if distilling else "loss_mse"] = loss_mse.mean()
        else:
            loss, finetune_components = self._finetune_loss(batch, tune_batch, timesteps, ref_model=ref_model)
            components.update(finetune_components)

        auxiliary_loss, auxiliary_components = self._auxiliary_loss(batch, timesteps)
        loss = loss + anchor_weight * auxiliary_loss
        components.update(auxiliary_components)

        return loss.mean(), components

    def _finetune_loss(self, batch: dict[str, Tensor], tune_batch: dict, timesteps: Tensor, ref_model: DiffusionPolicy | None = None):
        """Loss for the fine-tuning objective selected in the config. Returns (per-sample loss, components)."""
        if self.config.finetune_dpo:
            return self._dpo_loss(tune_batch, timesteps, ref_model=ref_model)
        elif self.config.finetune_dpo_forward_kl:
            return self._dpo_forward_kl_loss(batch, tune_batch, timesteps)
        elif self.config.finetune_demos:
            return self._demo_loss(batch, tune_batch, timesteps)
        raise ValueError("A tune_batch was given, but no fine-tuning objective this model supports is enabled.")

    def _dpo_loss(self, tune_batch: dict, timesteps: Tensor, ref_model: DiffusionPolicy):
        """Traditional DPO on preference pairs: the frozen reference model's denoising error is the KL anchor."""
        assert "pref" in tune_batch, "Tuning batch must contain pairwise preferences"
        assert ref_model is not None, "finetune_dpo requires a frozen reference policy"
        pos_batch, neg_batch = tune_batch["pref"]
        # K chunks per pair fold into the batch dimension; timesteps are drawn per PAIR and repeated
        # so every chunk of a pair is read at the same noise level (otherwise the sum mixes scales).
        pos_batch, k = self._fold_chunks(pos_batch)
        neg_batch, _ = self._fold_chunks(neg_batch)
        t = timesteps.repeat_interleave(k)
        device = pos_batch["action"].device

        # Draw eps^+ and eps^- independently.
        eps_pos = torch.randn(pos_batch["action"].shape, device=device)
        eps_neg = torch.randn(neg_batch["action"].shape, device=device)

        # Masks are a no-op wherever the pair set is full-horizon (every maze/GMM run, and the robot
        # pairs, which are built to fit K*horizon rows). Threaded anyway so a short pair cannot
        # quietly contribute copy-padded actions to the comparison.
        mask_pos, mask_neg = self._padding_mask(pos_batch), self._padding_mask(neg_batch)
        pos_mse_loss = self._compute_denoising_sq_error(pos_batch, t, eps_pos, mask=mask_pos)
        neg_mse_loss = self._compute_denoising_sq_error(neg_batch, t, eps_neg, mask=mask_neg)
        # Reference terms reuse the same noise and timesteps, so each difference below isolates
        # how far this policy has moved from the reference on that trajectory.
        with torch.no_grad():
            ref_pos_mse_loss = ref_model.diffusion._compute_denoising_sq_error(pos_batch, t, eps_pos, mask=mask_pos)
            ref_neg_mse_loss = ref_model.diffusion._compute_denoising_sq_error(neg_batch, t, eps_neg, mask=mask_neg)

        dpo = self.config.dpo_params

        loss_mse_raw = self._unfold_sum(0.5 * (pos_mse_loss + neg_mse_loss), k)
        loss_dpo_finetune = -self._unfold_sum(
            pos_mse_loss - ref_pos_mse_loss - (neg_mse_loss - ref_neg_mse_loss), k
        )
        loss = -F.logsigmoid(dpo["B"] * loss_dpo_finetune)

        return loss, {"loss_mse": loss_mse_raw.mean(), "loss_dpo_finetune": loss_dpo_finetune.mean()}


    def _dpo_forward_kl_loss(self, batch: dict[str, Tensor], tune_batch: dict, timesteps: Tensor):
        """DPO fine-tuning on preference pairs, with the denoising error on `batch` as a regularizer."""
        assert "pref" in tune_batch, "Tuning batch must contain pairwise preferences"
        pos_batch, neg_batch = tune_batch["pref"]
        trajectory = batch["action"]

        # K chunks per pair fold into the batch dimension; the base batch stays (B, ...), so both
        # terms of the logit below are (B, 1) after _unfold_sum.
        pos_batch, k = self._fold_chunks(pos_batch)
        neg_batch, _ = self._fold_chunks(neg_batch)
        assert pos_batch["action"].shape == neg_batch["action"].shape
        assert pos_batch["action"].shape[0] == trajectory.shape[0] * k
        assert pos_batch["action"].device == trajectory.device
        t = timesteps.repeat_interleave(k)

        eps = torch.randn(trajectory.shape, device=trajectory.device)
        loss_mse_raw = self._compute_denoising_sq_error(batch, timesteps, eps, mask=self._padding_mask(batch))

        # Draw eps^+ and eps^- independently.
        eps_pos = torch.randn(pos_batch["action"].shape, device=trajectory.device)
        eps_neg = torch.randn(neg_batch["action"].shape, device=trajectory.device)
        mask_pos, mask_neg = self._padding_mask(pos_batch), self._padding_mask(neg_batch)
        pos_mse_loss = self._compute_denoising_sq_error(pos_batch, t, eps_pos, mask=mask_pos)
        neg_mse_loss = self._compute_denoising_sq_error(neg_batch, t, eps_neg, mask=mask_neg)

        # One term per preference pair, (B, 1): the K chunks are summed BEFORE the sigmoid.
        loss_dpo_finetune = self._unfold_sum(pos_mse_loss - neg_mse_loss, k)
        dpo = self.config.dpo_params
        loss = -F.logsigmoid(-dpo["rho"] * (loss_dpo_finetune + dpo["mu"] * loss_mse_raw - dpo["b"]))

        return loss, {"loss_mse": loss_mse_raw.mean(), "loss_dpo_finetune": loss_dpo_finetune.mean()}

    def _demo_loss(self, batch: dict[str, Tensor], tune_batch: dict, timesteps: Tensor):
        """
        Fine-tuning on new demonstrations: denoising loss on `batch` plus denoising loss on the demos.

        The two terms draw their timesteps and noise INDEPENDENTLY, so with equal batch sizes and
        equal weights the sum is exactly the loss of one pooled half-and-half batch. Sharing the
        base batch's timesteps would be common random numbers -- same expectation, lower variance --
        but it pairs the two halves, which is not what mixing two datasets means.
        """
        assert "demo" in tune_batch, "Tuning batch must contain new demonstrations"
        demo_batch = tune_batch["demo"]
        trajectory = batch["action"]

        # Both loaders read cfg.training.batch_size, so this is a config sanity check rather than a
        # requirement of the loss -- the terms no longer share anything that forces equal sizes.
        assert demo_batch["action"].shape == trajectory.shape
        assert demo_batch["action"].device == trajectory.device

        eps = torch.randn(trajectory.shape, device=trajectory.device)
        loss_mse = self._compute_denoising_sq_error(
            batch, timesteps, eps, mask=self._padding_mask(batch)
        )

        demo_timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(demo_batch["action"].shape[0],),
            device=trajectory.device,
        ).long()
        demo_eps = torch.randn(demo_batch["action"].shape, device=trajectory.device)
        loss_demo_finetune = self._compute_denoising_sq_error(
            demo_batch, demo_timesteps, demo_eps, mask=self._padding_mask(demo_batch)
        )

        loss = self.config.gradient_loss_weight * loss_mse + self.config.demo_finetune_loss_weight * loss_demo_finetune
        return loss, {"loss_mse": loss_mse.mean(), "loss_demo_finetune": loss_demo_finetune.mean()}

    def _auxiliary_loss(self, batch: dict[str, Tensor], timesteps: Tensor):
        """Optional additional loss component. None for the base model (see EBMDiffusionModel)."""
        return 0.0, {}

    def _validate_batches(self, batch: dict[str, Tensor], tune_batch: dict | None):
        # Validate main batch input
        assert set(batch).issuperset({"observation.state", "action"})
        assert "observation.images" in batch or "observation.environment_state" in batch or "observation.state" in batch
        assert batch["action"].shape[1] == self.config.horizon
        assert batch["observation.state"].shape[1] == self.config.n_obs_steps

        # Validate tune batch input
        if tune_batch is not None:
            if "pref" in tune_batch:
                pos_batch, neg_batch = tune_batch["pref"]
                for b in (pos_batch, neg_batch):
                    assert set(b).issuperset({"observation.state", "action"})
                    assert "observation.images" in b or "observation.environment_state" in b or "observation.state" in b
                    # shape[-2], not shape[1]: a chunked pair item is (B, K, horizon, action_dim).
                    assert b["action"].shape[-2] == self.config.horizon
                    assert b["observation.state"].shape[-2] == self.config.n_obs_steps
            if "demo" in tune_batch:
                demo_batch = tune_batch["demo"]
                assert set(demo_batch).issuperset({"observation.state", "action"})
                assert "observation.images" in demo_batch or "observation.environment_state" in demo_batch or "observation.state" in demo_batch
                assert demo_batch["action"].shape[1] == self.config.horizon
                assert demo_batch["observation.state"].shape[1] == self.config.n_obs_steps

    @staticmethod
    def _fold_chunks(side: dict[str, Tensor]) -> tuple[dict[str, Tensor], int]:
        """
        (B, K, ...) -> (B*K, ...) for every tensor in a preference side, returning K.

        A pair item is K consecutive horizon-length chunks of one demonstration (see
        PreferencePairDataset). Folding them into the batch dimension is what lets every existing
        loss stay unchanged: the model scores B*K ordinary windows and `_unfold_sum` puts the K
        back together afterwards. A non-chunked batch passes through untouched with K = 1, so every
        maze and GMM config is bit-identical.
        """
        if side["action"].dim() != 4:
            return side, 1
        k = side["action"].shape[1]
        return {key: (v.flatten(0, 1) if torch.is_tensor(v) else v) for key, v in side.items()}, k

    @staticmethod
    def _unfold_sum(x: Tensor, k: int) -> Tensor:
        """
        (B*K, 1) -> (B, 1), SUMMING the K chunks of each pair.

        Sum, not mean, and it has to happen BEFORE the -log sigmoid: the preference is a statement
        about whole trajectories, so one comparison per pair. A mean would make the comparison
        scale-free and discard the fact that a longer disagreement is stronger evidence; averaging
        after the nonlinearity would instead make it K independent per-chunk comparisons, which is
        a different (and much weaker) claim about the data. The price is that the logit grows with
        K -- between sqrt(K) if the chunks are independent and K if they agree -- which is exactly
        what config.energy_beta / dpo_params["rho"] are recalibrated against.
        """
        return x.view(-1, k).sum(dim=1, keepdim=True) if k > 1 else x

    def _padding_mask(self, batch: dict[str, Tensor]) -> Tensor | None:
        """(B, horizon) mask of real (non-padded) actions, or None if config.do_mask_loss_for_padding is off."""
        if not self.config.do_mask_loss_for_padding:
            return None
        if "action_is_pad" not in batch:
            raise ValueError(
                "You need to provide 'action_is_pad' in the batch when "
                f"{self.config.do_mask_loss_for_padding=}."
            )
        return ~batch["action_is_pad"]

    def _distillation_points(self, batch: dict[str, Tensor], timesteps: Tensor, ref_model):
        """
        (x_t, timesteps, target, mask) for a distillation step: query points plus the frozen teacher's eps
        there. config.distill_sampler decides where the query points come from.

        "teacher_rollout" uses states the teacher's own DDIM sampler visits -- the region the denoising
        objective never looks at. mask is None there: that x_t is a generated trajectory with no padded
        slots, and batch["action_is_pad"] describes the conditioning window, not this trajectory. Its
        timesteps come from the sampler grid, so the batch's shared draw does not apply.

        "demo_noise" noises the batch's real trajectory in place, so the usual padding mask applies and
        the shared timesteps are reused as drawn -- restricting them to the inference grid is
        config.timestep_support's job, applied upstream in compute_loss.
        """
        assert ref_model is not None, (
            "distill_target 'teacher_eps' needs a frozen teacher; set cfg.teacher_policy_path"
        )
        trajectory = batch["action"]
        batch_size = trajectory.shape[0]

        if self.config.distill_sampler == "teacher_rollout":
            with torch.no_grad():
                x_t, timesteps, target = ref_model.diffusion.teacher_rollout_points(batch, batch_size)
            return x_t, timesteps, target, None

        eps = torch.randn(trajectory.shape, device=trajectory.device)
        x_t = self.noise_scheduler.add_noise(trajectory, eps, timesteps)
        with torch.no_grad():
            target = ref_model.diffusion.model(
                x_t,
                timesteps,
                global_cond=ref_model.diffusion._prepare_global_conditioning(batch),
            ).detach()
        return x_t, timesteps, target, self._padding_mask(batch)

    def _compute_denoising_sq_error(self, batch, timesteps, eps, mask=None, noisy_trajectory=None, target=None):
        """
        Squared error between the model's prediction at (x_t, timesteps) and a target.

        By default x_t is a draw from q(x_t | x_0) for the batch's own trajectory and the target is the
        noise that produced it -- the ordinary denoising loss. Distillation overrides both:
        `noisy_trajectory` supplies query points the loss would never otherwise see (teacher DDIM states),
        and `target` supplies a teacher's eps in place of the drawn noise. `eps` is then unused.
        """

        # Assuming noise prediction
        assert self.config.prediction_type == "epsilon", "Assumes target prediction is noise."
        target = eps if target is None else target

        # Forward diffusion
        global_cond = self._prepare_global_conditioning(batch)
        trajectory = batch["action"]
        if noisy_trajectory is None:
            noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)

        # Predict noise and compare to target
        pred = self.model(noisy_trajectory, timesteps, global_cond=global_cond, mask=mask)
        loss = F.mse_loss(pred, target, reduction="none")

        # Mask loss wherever the action is padded with copies (edges of the dataset trajectory).
        if mask is not None:
            loss = loss * mask.unsqueeze(-1)

        # Reduce to one item per trajectory: the MEAN over the horizon x action_dim
        # entries, i.e. ||eps - eps_theta||^2 / D with D = horizon * action_dim.
        # NOTE on units: any hyperparameter multiplying this is in "mean units".
        # Against the squared L2 norm the DPO objective specifies: rho_L2 = rho / D.
        loss = einops.reduce(loss, "b ... -> b 1", "mean")
        return loss


# ================================================================================================
# Energy-based diffusion model: EBMWrapper, EBMDiffusionModel, EBMDiffusionPolicy
# ================================================================================================


class EBMWrapper(nn.Module):
    """
    Turns the UNet into an energy-based model: a scalar energy is built from the UNet output and the noise
    prediction is the gradient of that energy w.r.t. the input.

    Two energy forms, selected by config.energy_mode. Either way eps_hat = dE/dx is what the denoising loss
    regresses against eps, so after training both have ||eps_hat|| ~ ||eps|| -- the FIELD scale does not
    depend on the mode. What differs is the energy VALUE: magnitude is bounded below by 0, product is not.
    Every consumer of the value compares differences (softplus(E_pos - E_neg) in
    _energy_cross_entropy, ranking in preference_scoring.policy_win_rate), so both work, but the
    typical size of those differences differs and loss_energy is not comparable across modes.
    """

    def __init__(self, ebm, energy_mode: str = "magnitude"):
        super(EBMWrapper, self).__init__()
        self.model = ebm
        self.energy_mode = energy_mode

    def forward(self, x: Tensor, timestep: Tensor | int, global_cond=None, return_energy=False, return_both=False, mask=None):

        x.requires_grad_(True)

        with torch.enable_grad(): #need to enable grad to take energy grad wrt x

            assert torch.is_grad_enabled(), "torch.enable_grad() failed"

            out = self.model(x, timestep, global_cond)

            # Check differentiability
            assert out.requires_grad, "model output is not differentiable — autograd graph broken!"

            if self.energy_mode == "product":
                # Inner-product energy (Du et al. 2023 Table A1; Guth et al. 2025 Eq. 10), giving
                # eps_hat = 0.5 * (s + J^T x). The 0.5 is load-bearing under teacher-weight init:
                # where the field is near-linear, J^T x ~ s and eps_hat starts near the teacher's
                # eps rather than near 2x it.
                energy_per_state = 0.5 * x * out
            else:
                # .float() is load-bearing under torch.autocast: fp16 maxes out at 65504, so a bare
                # out.pow(2) overflows to inf once |out| > sqrt(65504) = 255.94, and torch.autograd.grad
                # of an inf is NaN -- loss and grad NaN on the step it first happens, with no warning.
                # The product branch above is LINEAR in `out` and tolerates ~1e4, which is why it has
                # never shown this. Upcasting here also keeps the sum below in fp32.
                energy_per_state = out.float().pow(2)

            # Don't use padding actions in energy calculation
            if mask is not None:
                energy_per_state = (energy_per_state * mask.unsqueeze(-1))

            energy = energy_per_state.sum(dim=1).sum(dim=1)[:, None] #(B, 1)

            if return_energy:
                return energy

            opt_grad = torch.autograd.grad([energy.sum()], [x], create_graph=self.training)[0]

            if return_both:
                return energy, opt_grad
            else:
                return opt_grad


class EBMDiffusionModel(DiffusionModel):
    """
    DiffusionModel parameterized as an energy-based model (see EBMWrapper). Adds IRED-style sampling by
    gradient descent on the energy (`opt_energy`), trajectory energy evaluation (`get_traj_energies`),
    energy-landscape supervision, and energy-based preference fine-tuning. Sampling with the noise scheduler
    (DDIM/DDPM) and the DPO / demonstration losses are inherited, using the energy gradient as the noise.
    """

    loss_component_names = DiffusionModel.loss_component_names + ("loss_energy", "loss_energy_finetune")

    def __init__(self, config: DiffusionConfig):
        super().__init__(config)
        self.model = EBMWrapper(self.unet, config.energy_mode)

    # ========= inference  ============
    def opt_energy(self, batch_size: int, global_cond: Tensor | None = None, generator: torch.Generator | None = None, *, steps_per_timestep: int, opt_subset: int | None, denoise: bool, return_grad_steps: bool = False,
                   langevin: bool = False,
    ) -> Tensor:
        """
        IRED-style energy optimization during sampling. `langevin=True` restores the scheme that was
        live from 2026-09-30 (5286892) to 2026-10-23 (1bab10a) and produced the GMM seeded results;
        False is the current scheme and the default, so every other config is unaffected.

        Verified bit-identical to the 1bab10a^ (2026-10-22) module run with the same weights and
        seed, rather than reconstructed from the commented block below -- that block's step is
        faithful, but it leaves both clamps live, so uncommenting it is a third configuration.

        The two differ in FOUR places, all restored together -- a partial restore is a scheme that
        never ran:
          1. gradient step    x - eta*grad        (langevin)  vs  x - eta*grad*2   (current)
          2. injected noise   + sqrt(2*beta_t)*eps            vs  none
          3. denoise re-projection  unclamped                 vs  clamped to +-sqrt(alpha_bar_t)
          4. post-step clamp  none                            vs  clamped to +-sqrt(alpha_bar_t)
        eta = beta_t / sqrt(1 - alpha_bar_t) in both. NOTE the noise is sqrt(2*beta_t), NOT
        sqrt(2*eta) -- that was the 2026-09-24 version, superseded five days before the GMM configs
        landed. `eps` deliberately does not take `generator`, matching the original; it still follows
        the global torch seed train.py sets.
        """
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        # Sample prior.
        sample = torch.randn(
            size=(batch_size, self.config.horizon, self.config.output_shapes["action"][0]),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        total_timesteps = self.config.num_inference_steps
        self.noise_scheduler.set_timesteps(total_timesteps)

        grad_history = {} if return_grad_steps else None

        for t in self.noise_scheduler.timesteps:
            batched_t = torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device)
            beta_t = self.noise_scheduler.betas[t].to(sample.device)
            alpha_bar_t = self.noise_scheduler.alphas_cumprod[t].to(sample.device)
            max_val = torch.sqrt(alpha_bar_t)

            if return_grad_steps:
                grad_history[t.item()]=[]

            # Repredict sample from denoised estimate
            if denoise:
                pred_noise = self.model(sample, batched_t, global_cond=global_cond)
                x0_hat = (sample - torch.sqrt(1-alpha_bar_t)*pred_noise)/torch.sqrt(alpha_bar_t)
                sample_new = (torch.sqrt(alpha_bar_t) * x0_hat).detach()
                if not langevin:  # difference 3
                    sample_new = torch.clamp(torch.sqrt(alpha_bar_t) * x0_hat, -max_val, max_val).detach()

                if return_grad_steps:
                    # Undo the timestep scaling so callers only need to unnormalize.
                    grad_history[t.item()].append({
                        'pos': (sample / torch.sqrt(alpha_bar_t)).detach().clone(),
                        'next_pos': (sample_new / torch.sqrt(alpha_bar_t)).detach().clone()
                    })
                sample=sample_new

            t_idx = (self.noise_scheduler.timesteps == t).nonzero().item()                                                                      
            if opt_subset is None or t_idx >= (total_timesteps - opt_subset): #skip optimization in landscapes if specified 
                for _ in range(steps_per_timestep):
                    # compute energy gradient
                    energy, grad = self.model(sample, batched_t, global_cond=global_cond, return_both=True)

                    # IRED-style step size: beta_t / sqrt(1 - alpha_bar_t)
                    opt_step_size = beta_t / torch.sqrt(1 - alpha_bar_t)
                    if langevin:
                        # Differences 1, 2 and 4: single-strength gradient step, injected noise, and
                        # no clamp. See the docstring.
                        eps = torch.randn(sample.shape, device=sample.device)
                        sample_new = sample - opt_step_size * grad + torch.sqrt(2 * beta_t) * eps
                    else:
                        sample_new = sample - opt_step_size * grad * 2
                        # clamp to expected scale at this noise level
                        sample_new = torch.clamp(sample_new, -max_val, max_val)

                    if return_grad_steps:
                        # Undo the timestep scaling so callers only need to unnormalize.
                        grad_history[t.item()].append({
                            'pos': (sample / torch.sqrt(alpha_bar_t)).detach().clone(),
                            'next_pos': (sample_new / torch.sqrt(alpha_bar_t)).detach().clone()
                        })
                    
                    sample = sample_new.detach()
            
            if t>0:
                t_prev_idx = (self.noise_scheduler.timesteps == t).nonzero().item() + 1
                t_prev = self.noise_scheduler.timesteps[t_prev_idx]
                alpha_bar_t_prev = self.noise_scheduler.alphas_cumprod[t_prev]
                x0_est = sample / torch.sqrt(alpha_bar_t)
                sample = torch.sqrt(alpha_bar_t_prev) * x0_est

        if return_grad_steps:
            return sample, grad_history
        
        return sample

    def generate_actions(self, batch: dict[str, Tensor], return_full=False, opt_energy=True, steps_per_timestep=None, opt_subset: int | None = None, denoise=None, return_grad_steps=False, langevin: bool = False) -> dict[str, Tensor]:
        """
        Same as DiffusionModel.generate_actions, but samples with `opt_energy` (IRED) by default. Pass
        opt_energy=False to sample with the noise scheduler instead. With return_grad_steps, the IRED
        gradient-step history is returned under "grad_history".
        """
        if not opt_energy:
            return super().generate_actions(batch, return_full=return_full)
        if steps_per_timestep is None or denoise is None:
            raise ValueError("IRED sampling requires steps_per_timestep, opt_subset (None = all timesteps) and denoise.")

        action_dict = {}
        batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        assert n_obs_steps == self.config.n_obs_steps, f"{n_obs_steps=} {self.config.n_obs_steps=}"

        # Encode image features and concatenate them all together along with the state vector.
        global_cond = self._prepare_global_conditioning(batch)  # (B, global_cond_dim)

        # run sampling
        result = self.opt_energy(batch_size, global_cond=global_cond, steps_per_timestep=steps_per_timestep, opt_subset=opt_subset, denoise=denoise, return_grad_steps=return_grad_steps, langevin=langevin)
        if return_grad_steps:
            actions, action_dict["grad_history"] = result
        else:
            actions = result
        if return_full:
            action_dict["full_traj"] = actions

        # Extract `n_action_steps` steps worth of actions (from the current observation).
        start = n_obs_steps - 1
        end = start + self.config.n_action_steps
        action_dict["actions"] = actions[:, start:end]

        return action_dict

    def get_traj_energies(self, trajectories: Tensor, t: int, observation_batch: dict[str, Tensor], mask: Tensor | None = None,
                          n_noise: int = DEFAULT_ENERGY_N_NOISE, deterministic: bool = False,
                          seed: int | None = DEFAULT_ENERGY_SEED, return_grad: bool = False):
        """
            trajectory: (B, horizon, action_dim)
            mask gives trajectory padding mask.
            t: energy landscape timestep
            n_noise: number of noise draws to average the energy over. Each draw adds
                a fresh eps ~ N(0, I) at timestep t, so the returned value estimates
                E_eps[energy(x_t)] rather than the energy of a single point.
                Ignored when deterministic=True.
            deterministic: if True, add no noise (eps=0) so trajectories are only
                rescaled to timestep t, giving one exact energy per trajectory.
            seed: seed for the noise draws, so the estimate is stochastic but
                reproducible across runs. Pass None to draw from the global RNG
                instead.
            return_grad: also return dE/dx_t, the gradient of the model output. 
                Returns (energy, grad) instead of energy, and costs
                one backward pass on top of the forward the energy alone needs. The
                gradient is with respect to the noised, normalized trajectory -- the field
                IRED descends.

        Every trajectory in the batch is noised with the SAME n_noise vectors
        (common random numbers), and since the generator is re-seeded on each call,
        so is every other batch and timestep. Each energy is still an unbiased
        estimate of E_eps[energy(x_t)] on its own, but sharing the draws means the
        *differences* between trajectories are far less sensitive to which vectors
        came up -- which is what ranking trajectories against each other depends on.
        }
        """

        timesteps = torch.full((trajectories.shape[0],), t, device=trajectories.device).long()
        global_cond = self._prepare_global_conditioning(observation_batch)

        if deterministic:
            # Transform trajectories to correct timestep (don't add noise for exact energy calc)
            eps = torch.zeros(trajectories.shape, device=trajectories.device)
            noisy_trajectories = self.noise_scheduler.add_noise(trajectories, eps, timesteps)
            out = self.model(noisy_trajectories, timesteps, global_cond=global_cond,
                             return_energy=not return_grad, return_both=return_grad, mask=mask)
            if not torch.is_grad_enabled():
                out = tuple(o.detach() for o in out) if return_grad else out.detach()
            return out
        assert n_noise >= 1, f"n_noise must be >= 1, got {n_noise}"

        generator = None
        if seed is not None:
            generator = torch.Generator(device=trajectories.device)
            generator.manual_seed(seed)

        # One forward pass per noise draw, accumulating the sum, so peak memory
        # matches the deterministic path instead of scaling with n_noise.
        # eps is drawn once per pass and broadcast over the batch, so every
        # trajectory is compared under the same noise (see docstring).
        shared_noise_shape = (1, *trajectories.shape[1:])
        energy_sum = None
        grad_sum = None
        for _ in range(n_noise):
            eps = torch.randn(shared_noise_shape, device=trajectories.device,
                              generator=generator).expand_as(trajectories)
            noisy_trajectories = self.noise_scheduler.add_noise(trajectories, eps, timesteps)
            out = self.model(noisy_trajectories, timesteps, global_cond=global_cond,
                             return_energy=not return_grad, return_both=return_grad, mask=mask)
            energy, grad = out if return_grad else (out, None)
            if not torch.is_grad_enabled():
                # EBMWrapper.forward always builds a graph; drop it when scoring so
                # we don't retain n_noise graphs at once.
                energy = energy.detach()
                grad = grad.detach() if grad is not None else None
            energy_sum = energy if energy_sum is None else energy_sum + energy
            if return_grad:
                grad_sum = grad if grad_sum is None else grad_sum + grad

        if return_grad:
            return energy_sum / n_noise, grad_sum / n_noise
        return energy_sum / n_noise

    # ========= training  ============
    def _finetune_loss(self, batch: dict[str, Tensor], tune_batch: dict, timesteps: Tensor, ref_model: DiffusionPolicy | None = None):
        if self.config.finetune_energy_landscape:
            return self._energy_preference_loss(batch, tune_batch, timesteps, ref_model=ref_model)
        if self.config.finetune_dpo or self.config.finetune_dpo_forward_kl:
            assert not self.config.supervise_energy_landscape, "DPO does not assume access to energy landscape"
        if self.config.finetune_demos:
            assert not self.config.supervise_energy_landscape, "Demonstration finetuning does not assume access to energy landscape"
        return super()._finetune_loss(batch, tune_batch, timesteps, ref_model)

    def _energy_preference_loss(self, batch: dict[str, Tensor], tune_batch: dict, timesteps: Tensor,
                                ref_model: DiffusionPolicy | None = None):
        """
        Preference fine-tuning on the energy landscape: an anchor term on `batch` plus a contrastive loss
        pushing each preferred trajectory's energy below its dispreferred pair's.

        config.finetune_anchor picks the anchor. "denoising" is the ordinary loss on the batch's own
        trajectories -- the on-manifold tube q(x_t|x_0). "distill" regresses onto a frozen teacher's eps
        at config.distill_sampler's points instead. Both take their CONDITIONING from `batch`, so the two
        anchors cover the same observations and differ only in where the query points sit.
        """
        assert "pref" in tune_batch, "Tuning batch must contain pairwise preferences"
        pos_batch, neg_batch = tune_batch["pref"]
        trajectory = batch["action"]

        # K chunks per pair fold into the batch dimension; timesteps are drawn per PAIR and repeated
        # across its chunks, so the K energies summed below are all read at the same noise level.
        pos_batch, k = self._fold_chunks(pos_batch)
        neg_batch, _ = self._fold_chunks(neg_batch)
        assert pos_batch["action"].shape == neg_batch["action"].shape
        assert pos_batch["action"].shape[0] == trajectory.shape[0] * k
        assert pos_batch["action"].device == trajectory.device
        t_pref = timesteps.repeat_interleave(k)

        if self.config.finetune_anchor == "distill":
            # _distillation_points asserts ref_model is not None, so a missing teacher fails loudly here.
            x_t, t_anchor, target, mask = self._distillation_points(batch, timesteps, ref_model)
            loss_mse = self._compute_denoising_sq_error(
                batch, t_anchor, None, mask=mask, noisy_trajectory=x_t, target=target
            )
        else:
            eps = torch.randn(trajectory.shape, device=trajectory.device)
            loss_mse = self._compute_denoising_sq_error(batch, timesteps, eps, mask=self._padding_mask(batch))

        # Draw the positive and negative noise INDEPENDENTLY, matching the DPO loss
        # so both methods are compared under the same noise protocol.
        eps_pos = torch.randn(pos_batch["action"].shape, device=trajectory.device)
        eps_neg = torch.randn(neg_batch["action"].shape, device=trajectory.device)
        energy_pos, energy_neg = self._pair_energies(pos_batch, neg_batch, eps_pos, eps_neg, t_pref)
        # Sum the chunks BEFORE the cross entropy: one comparison per pair, between whole
        # trajectories, not K independent comparisons between windows.
        loss_energy_finetune = self._energy_cross_entropy(
            self._unfold_sum(energy_pos, k), self._unfold_sum(energy_neg, k)
        )

        loss = self.config.gradient_loss_weight * loss_mse + self.config.finetune_loss_weight * loss_energy_finetune
        return loss, {"loss_mse": loss_mse.mean(), "loss_energy_finetune": loss_energy_finetune.mean()}

    def _auxiliary_loss(self, batch: dict[str, Tensor], timesteps: Tensor):
        """
        Energy-landscape supervision (config.supervise_energy_landscape): each trajectory noised at its
        sampled timestep should have lower energy than the same trajectory with twice the noise.
        """
        if not self.config.supervise_energy_landscape:
            return 0.0, {}

        # Resample trajectory noise, keep same timesteps (same as in IRED)
        trajectory = batch["action"]
        eps = torch.randn(trajectory.shape, device=trajectory.device)

        # Use existing batch mask
        mask = self._padding_mask(batch)
        mask_concat = torch.cat([mask, mask], dim=0) if mask is not None else None

        # NOTE: deliberately NOT multiplied by the timestep weight -- unlike every other loss
        # term. This follows IRED, where the landscape supervision is applied uniformly across
        # timesteps. Consequence: its weight relative to gradient_loss_weight rises at high t,
        # where the timestep weight -> 0.
        # The shared eps is also load-bearing: with the fixed negative below, the "negative" IS
        # this same trajectory at higher noise, so the draws must match.
        neg_eps_weight = self.config.neg_eps_weight
        if self.config.hard_negative:
            # IRED's model-adaptive negative: descend on the current energy to find where the model
            # wrongly scores low, then re-noise that point with the SAME eps at the SAME timestep.
            neg_batch = dict(batch)
            neg_batch["action"] = self._hard_negative_x0(batch, eps, timesteps, neg_eps_weight)
            loss_energy = self._compute_comparison_energy_loss(batch, neg_batch, eps, eps, timesteps, mask=mask_concat)
        else:
            # Fixed negative: this same trajectory at neg_eps_weight x noise.
            loss_energy = self._compute_comparison_energy_loss(batch, batch, eps, eps * neg_eps_weight, timesteps, mask=mask_concat)

        return self.config.energy_landscape_loss_weight * loss_energy, {"loss_energy": loss_energy.mean()}

    def _hard_negative_x0(self, batch: dict[str, Tensor], eps: Tensor, timesteps: Tensor, neg_eps_weight: float) -> Tensor:
        """
        IRED's model-adaptive negative, returned in x0 space (p_losses in IRED's
        denoising_diffusion_pytorch_1d.py): noise the trajectory by neg_eps_weight, descend on the
        CURRENT energy at the same timestep, then rescale back to x0. The caller re-noises it with
        the original eps.

        The point of this over the fixed over-noised negative: descending the current energy lands
        wherever the model wrongly thinks energy is low, so the contrastive term supervises the
        model's own errors instead of one fixed, data-independent direction.

        Everything about the descent is pinned to IRED's p_losses call, opt_step(..., step=2,
        sf=1.0), on a continuous-valued dataset (self.continuous True, as here) -- deliberately
        not configurable:
          - 2 steps, gradient scales 1.0 then 2.0. opt_step shadows its own `sf` argument, so the
            passed 1.0 applies only to the first step and 2.0 thereafter.
          - sample clamped to +/- 2*sqrt(alpha_bar_t) on BOTH steps, because that reassignment
            happens before the clamp, so even step 0's clamp already uses 2.0.
          - x0 estimate clamped to +/- 2, as p_losses does.
        opt_energy's hardcoded `* 2` belongs to that sampler and is not reused here; it applies
        from its first step, which is the one place this still differs from IRED's continuous path.
        """
        trajectory = batch["action"]
        global_cond = self._prepare_global_conditioning(batch)
        mask = self._padding_mask(batch)

        alpha_bar = self.noise_scheduler.alphas_cumprod.to(trajectory.device)[timesteps].view(-1, 1, 1)
        beta = self.noise_scheduler.betas.to(trajectory.device)[timesteps].view(-1, 1, 1)
        step_size = beta / torch.sqrt(1 - alpha_bar)
        bound = 2.0 * torch.sqrt(alpha_bar)

        neg = self.noise_scheduler.add_noise(trajectory, eps * neg_eps_weight, timesteps)
        with torch.enable_grad():
            for scale in (1.0, 2.0):
                grad = self.model(neg, timesteps, global_cond=global_cond, mask=mask)
                # Detached each step, as in IRED's opt_step(eval=True): the negative is a target,
                # not something to backprop the descent through.
                neg = torch.clamp(neg - step_size * grad * scale, -bound, bound).detach()

        return torch.clamp(neg / torch.sqrt(alpha_bar), -2.0, 2.0)

    def _random_crop_in_use(self) -> bool:
        """True when the image conditioning is stochastic: training with a random crop smaller than the image."""
        config = self.config
        if not (self._use_images and self.training and config.crop_is_random and config.crop_shape is not None):
            return False
        image_hw = [tuple(shape[1:]) for key, shape in config.input_shapes.items() if key.startswith("observation.image")]
        return any(hw != tuple(config.crop_shape) for hw in image_hw)

    def _compute_comparison_energy_loss(self, pos_batch, neg_batch, eps_pos, eps_neg, timesteps, mask=None):
        """Pair energies, then the cross entropy. The K = 1 path; preference finetuning calls the
        two halves separately so it can sum over chunks in between."""
        return self._energy_cross_entropy(
            *self._pair_energies(pos_batch, neg_batch, eps_pos, eps_neg, timesteps, mask=mask)
        )

    def _energy_cross_entropy(self, energy_positive: Tensor, energy_negative: Tensor) -> Tensor:
        """
        (B, 1) of -log sigmoid(beta * (E^- - E^+)), written as a 2-way cross entropy.

        `beta` (config.energy_beta) is INSIDE the sigmoid and is the only knob that can move a
        saturated pair back into the graded band |z| <~ 3: config.finetune_loss_weight multiplies
        the result, so once sigma'(z) has collapsed it is scaling an already-dead gradient. ELF
        needed this knob added; the DPO branch has always had it as dpo_params["rho"]. It matters
        now because _unfold_sum multiplies the logit by between sqrt(K) and K, so the beta = 1 that
        happened to be right at K = 1 is off by up to 15x at K = 15.
        """
        energy_stack = torch.cat([energy_positive, energy_negative], dim=-1)
        target = torch.zeros(energy_positive.size(0), device=energy_stack.device, dtype=torch.long)
        beta = self.config.energy_beta
        return F.cross_entropy(-beta * energy_stack, target, reduction='none')[:, None]

    def _pair_energies(self, pos_batch, neg_batch, eps_pos, eps_neg, timesteps, mask=None):
        """
        (E^+, E^-), each (B, 1): the energy of the noised winner and loser at the SAME timesteps.

        eps_pos / eps_neg are passed explicitly rather than derived from one draw, so the
        caller decides the relationship between them:
          - preference finetuning draws them INDEPENDENTLY (matching the DPO branch, so the
            two methods are compared under the same noise protocol);
          - landscape supervision passes `eps` and `eps * neg_eps_weight` from the SAME
            draw, because there the "negative" is definitionally this trajectory at
            higher noise -- independent draws would make it a different sample entirely.

        `mask` is the already-concatenated (2B, horizon) mask. Left None, it is derived from the two
        batches, which is a no-op wherever nothing is copy-padded (every current pair set) and stops
        padded actions entering the energy sum where something is.
        """
        global_cond_pos = self._prepare_global_conditioning(pos_batch)
        global_cond_neg = self._prepare_global_conditioning(neg_batch)
        # The match check assumes deterministic conditioning. With a random crop smaller than the image (the
        # real-robot configs), every encoder call in training draws its own crop, so the two differ by design and
        # the check is skipped. Robosuite's crop equals its image (a no-op crop), so it is still checked there.
        if not self._random_crop_in_use():
            assert torch.equal(global_cond_pos, global_cond_neg), "Global conditions of pref comparisons must match"

        if mask is None:
            mask_pos, mask_neg = self._padding_mask(pos_batch), self._padding_mask(neg_batch)
            mask = None if mask_pos is None else torch.cat([mask_pos, mask_neg], dim=0)

        positive_trajs = pos_batch["action"]
        negative_trajs = neg_batch["action"]

        positive_sample = self.noise_scheduler.add_noise(positive_trajs, eps_pos, timesteps)
        negative_sample = self.noise_scheduler.add_noise(negative_trajs, eps_neg, timesteps)

        # Compute energy of both samples 
        global_cond_concat = torch.cat([global_cond_pos, global_cond_neg], dim=0) #comparisons must have same global cond
        traj_concat = torch.cat([positive_sample, negative_sample], dim=0)
        timesteps_concat = torch.cat([timesteps, timesteps], dim=0)
        energy = self.model(traj_concat, timesteps_concat, global_cond=global_cond_concat, return_energy=True, mask=mask)

        return torch.chunk(energy, 2, 0)


class EBMDiffusionPolicy(DiffusionPolicy):
    """DiffusionPolicy backed by EBMDiffusionModel: adds IRED sampling to `run_inference` and `get_energy`."""

    name = "ebm_diffusion"

    def _make_diffusion_model(self, config: DiffusionConfig) -> EBMDiffusionModel:
        return EBMDiffusionModel(config)

    @torch.no_grad
    def run_inference(self, observation_batch: dict[str, Tensor], return_full=False, methods=("ired", "ddim"), opt_params=None, return_grad_steps=False):
        """
        Sample trajectories with each requested method: one result per `opt_params` entry for "ired"
        (gradient descent on the energy), then one for "ddim" (the noise scheduler). Returns a list of
        unnormalized action tensors in that order; with `return_full`, also the list of full trajectories;
        with `return_grad_steps`, the IRED gradient-step histories instead.

        `opt_params` is required for "ired": a list with one dict per IRED variant, e.g.
        [{"n_opt": <int>, "t_subset": <int, or None for all timesteps>, "denoise": <bool>,
          "langevin": <bool, optional, default False -- see EBMDiffusionModel.opt_energy>}].
        """
        if "ired" in methods and opt_params is None:
            raise ValueError("IRED sampling requires `opt_params` (one dict per IRED variant).")
        observation_batch = self.normalize_inputs(observation_batch)
        if len(self.expected_image_keys) > 0:
            observation_batch["observation.images"] = torch.stack(
                [observation_batch[k] for k in self.expected_image_keys], dim=-4
            )

        # default: use optimization-based sampling
        gen_actions = []
        if 'ired' in methods:
            for p in opt_params: 
                n, subset, denoise = (p["n_opt"], p["t_subset"], p["denoise"])
                # Optional; absent means the current scheme, so existing opt_params are unchanged.
                langevin = p.get("langevin", False)
                gen_actions.append(self.diffusion.generate_actions(observation_batch, return_full=return_full, steps_per_timestep=n, opt_subset=subset, denoise = denoise, return_grad_steps=return_grad_steps, langevin=langevin))
        
        # if returning both, use denoising-based sampling as well
        if 'ddim' in methods: 
            gen_actions_denoise = self.diffusion.generate_actions(observation_batch, return_full=return_full, opt_energy=False)
            gen_actions.append(gen_actions_denoise)

        # Energies are deliberately NOT computed here. Callers that want them call
        # `get_energy` explicitly on the array they intend to score, which forces them
        # to name the timestep, the noise settings (n_noise/deterministic/seed) and the
        # window. This used to be a `return_energy` flag that hardcoded t=0, silently
        # took the noise defaults, and picked the window implicitly from `return_full` --
        # and the UNet is convolutional over time with two stride-2 downsamples, so
        # per-step outputs depend on window length: full-traj and actions-only energies
        # are each self-consistent but are NOT comparable to each other.

        if return_grad_steps:
            grad_histories = []
            for ga in gen_actions[:len(opt_params)]:
                if 'grad_history' in ga:
                    unnorm_hist={}
                    for t_key, steps in ga['grad_history'].items():
                        unnorm_hist[t_key]=[
                            {'pos': self.unnormalize_outputs({"action":s['pos']})["action"].detach(),                                                     
                             'next_pos': self.unnormalize_outputs({"action":s['next_pos']})["action"].detach(),                                        
                            }                                                          
                          for s in steps
                        ]
                    grad_histories.append(unnorm_hist)
                        
        actions = [self.unnormalize_outputs({"action": a['actions']})["action"] for a in gen_actions]
        if return_grad_steps:
            return actions, grad_histories
        if return_full:
            full_traj = [self.unnormalize_outputs({"action": a['full_traj']})["action"] for a in gen_actions]
            return actions, full_traj

        return actions

    def get_energy(self, action_batch: dict[str, Tensor], t: int, observation_batch: dict[str, Tensor],
                   mask: Tensor | None = None,
                   n_noise: int = DEFAULT_ENERGY_N_NOISE, deterministic: bool = False,
                   seed: int | None = DEFAULT_ENERGY_SEED, return_grad: bool = False):
        observation_batch = self.normalize_inputs(observation_batch)
        action_batch = self.normalize_targets(action_batch)
        # Stack the per-camera keys into observation.images, exactly as run_inference and
        # _prepare_batch do. _prepare_global_conditioning reads that key and nothing else, so
        # without this an image-conditioned policy raised KeyError: 'observation.images' and
        # energy scoring was maze/GMM-only.
        if len(self.expected_image_keys) > 0:
            observation_batch["observation.images"] = torch.stack(
                [observation_batch[k] for k in self.expected_image_keys], dim=-4
            )
        # get_traj_energies(self, trajectories: Tensor, t: int, global_cond: Tensor | None = None, mask: Tensor | None = None):
        trajectory = action_batch["action"]
        return self.diffusion.get_traj_energies(trajectory, t, observation_batch, mask=mask,
                                                n_noise=n_noise, deterministic=deterministic, seed=seed,
                                                return_grad=return_grad)


class SpatialSoftmax(nn.Module):
    """
    Spatial Soft Argmax operation described in "Deep Spatial Autoencoders for Visuomotor Learning" by Finn et al.
    (https://arxiv.org/pdf/1509.06113). A minimal port of the robomimic implementation.

    At a high level, this takes 2D feature maps (from a convnet/ViT) and returns the "center of mass"
    of activations of each channel, i.e., keypoints in the image space for the policy to focus on.

    Example: take feature maps of size (512x10x12). We generate a grid of normalized coordinates (10x12x2):
    -----------------------------------------------------
    | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
    | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
    | ...          | ...            | ... | ...         |
    | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
    -----------------------------------------------------
    This is achieved by applying channel-wise softmax over the activations (512x120) and computing the dot
    product with the coordinates (120x2) to get expected points of maximal activation (512x2).

    The example above results in 512 keypoints (corresponding to the 512 input channels). We can optionally
    provide num_kp != None to control the number of keypoints. This is achieved by a first applying a learnable
    linear mapping (in_channels, H, W) -> (num_kp, H, W).
    """

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # we could use torch.linspace directly but that seems to behave slightly differently than numpy
        # and causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # register as buffer so it's moved to the correct device.
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = F.softmax(features, dim=-1)
        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] for spatial coordinate mean in x and y dimensions
        expected_xy = attention @ self.pos_grid
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints


class DiffusionRgbEncoder(nn.Module):
    """Encoder an RGB image into a 1D feature vector.

    Includes the ability to normalize and crop the image first.
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        # Set up optional preprocessing.
        if config.crop_shape is not None:
            self.do_crop = True
            # Always use center crop for eval
            self.center_crop = torchvision.transforms.CenterCrop(config.crop_shape)
            # A frozen encoder gets the center crop in training too: with no gradient reaching it,
            # a random crop only adds variance to the conditioning that the preference comparison
            # has to see through. config.crop_is_random is left alone, because it also gates the
            # global_cond equality assert in _pair_energies -- which must stay OFF for robot pairs,
            # whose two sides are different demonstrations and so differ by design, frozen or not.
            if config.crop_is_random and not config.freeze_rgb_encoder:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(config.crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        # Set up backbone.
        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            weights=config.pretrained_backbone_weights
        )
        # Note: This assumes that the layer4 feature map is children()[-3]
        # TODO(alexander-soare): Use a safer alternative.
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))
        if config.use_group_norm:
            if config.pretrained_backbone_weights:
                raise ValueError(
                    "You can't replace BatchNorm in a pretrained model without ruining the weights!"
                )
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features // 16, num_channels=x.num_features),
            )
        elif config.freeze_backbone_batch_norm:
            # Keep each BatchNorm's (e.g. ImageNet) statistics and affine exactly, as fixed buffers.
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=_frozen_batch_norm_from,
            )

        # Optional ImageNet input normalization (registered only when used, so other checkpoints' state
        # dicts are unchanged).
        self.imagenet_norm = config.imagenet_norm
        if self.imagenet_norm:
            self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
            self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

        # Set up pooling and final layers.
        # Use a dry run to get the feature map shape.
        # The dummy input should take the number of image channels from `config.input_shapes` and it should
        # use the height and width from `config.crop_shape` if it is provided, otherwise it should use the
        # height and width from `config.input_shapes`.
        image_keys = [k for k in config.input_shapes if k.startswith("observation.image")]
        # Note: we have a check in the config class to make sure all images have the same shape.
        image_key = image_keys[0]
        dummy_input_h_w = (
            config.crop_shape if config.crop_shape is not None else config.input_shapes[image_key][1:]
        )
        dummy_input = torch.zeros(size=(1, config.input_shapes[image_key][0], *dummy_input_h_w))
        with torch.inference_mode():
            dummy_feature_map = self.backbone(dummy_input)
        feature_map_shape = tuple(dummy_feature_map.shape[1:])
        self.pool = SpatialSoftmax(feature_map_shape, num_kp=config.spatial_softmax_num_keypoints)
        self.feature_dim = config.spatial_softmax_num_keypoints * 2
        self.out = nn.Linear(config.spatial_softmax_num_keypoints * 2, self.feature_dim)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, H, W) image tensor with pixel values in [0, 1].
        Returns:
            (B, D) image feature.
        """
        # Preprocess: maybe crop (if it was set up in the __init__).
        if self.do_crop:
            if self.training:  # noqa: SIM108
                x = self.maybe_random_crop(x)
            else:
                # Always use center crop for eval.
                x = self.center_crop(x)
        if self.imagenet_norm:
            # Images arrive min-max normalized to [-1, 1]; back to [0, 1], then ImageNet mean/std.
            x = ((x + 1) / 2 - self.imagenet_mean) / self.imagenet_std
        # Extract backbone feature.
        x = torch.flatten(self.pool(self.backbone(x)), start_dim=1)
        # Final linear layer with non-linearity.
        x = self.relu(self.out(x))
        return x


def _frozen_batch_norm_from(bn: nn.BatchNorm2d) -> torchvision.ops.misc.FrozenBatchNorm2d:
    """A FrozenBatchNorm2d computing exactly what `bn` computes in eval mode, with everything as buffers."""
    frozen = torchvision.ops.misc.FrozenBatchNorm2d(bn.num_features, eps=bn.eps)
    frozen.weight.copy_(bn.weight.detach())
    frozen.bias.copy_(bn.bias.detach())
    frozen.running_mean.copy_(bn.running_mean)
    frozen.running_var.copy_(bn.running_var)
    return frozen


def _replace_submodules(
    root_module: nn.Module, predicate: Callable[[nn.Module], bool], func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Args:
        root_module: The module for which the submodules need to be replaced
        predicate: Takes a module as an argument and must return True if the that module is to be replaced.
        func: Takes a module as an argument and returns a new module to replace it with.
    Returns:
        The root module with its submodules replaced.
    """
    if predicate(root_module):
        return func(root_module)

    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    # verify that all BN are replaced
    assert not any(predicate(m) for _, m in root_module.named_modules(remove_duplicate=True))
    return root_module


class DiffusionSinusoidalPosEmb(nn.Module):
    """1D sinusoidal positional embeddings as in Attention is All You Need."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiffusionConv1dBlock(nn.Module):
    """Conv1d --> GroupNorm --> Mish"""

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class DiffusionConditionalUnet1d(nn.Module):
    """A 1D convolutional UNet with FiLM modulation for conditioning.

    Note: this removes local conditioning as compared to the original diffusion policy code.
    """

    def __init__(self, config: DiffusionConfig, global_cond_dim: int):
        super().__init__()

        self.config = config

        # Encoder for the diffusion timestep.
        self.diffusion_step_encoder = nn.Sequential(
            DiffusionSinusoidalPosEmb(config.diffusion_step_embed_dim),
            nn.Linear(config.diffusion_step_embed_dim, config.diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(config.diffusion_step_embed_dim * 4, config.diffusion_step_embed_dim),
        )

        # The FiLM conditioning dimension.
        cond_dim = config.diffusion_step_embed_dim + global_cond_dim

        # In channels / out channels for each downsampling block in the Unet's encoder. For the decoder, we
        # just reverse these.
        in_out = [(config.output_shapes["action"][0], config.down_dims[0])] + list(
            zip(config.down_dims[:-1], config.down_dims[1:], strict=True)
        )

        # Added for GMM: a horizon-1 trajectory has no time axis to resample, and any kernel wider than 1
        # would only ever see padding outside its center tap.
        single_step = config.horizon == 1
        kernel_size = 1 if single_step else config.kernel_size

        # Unet encoder.
        common_res_block_kwargs = {
            "cond_dim": cond_dim,
            "kernel_size": kernel_size,
            "n_groups": config.n_groups,
            "use_film_scale_modulation": config.use_film_scale_modulation,
        }
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(
                nn.ModuleList(
                    [
                        DiffusionConditionalResidualBlock1d(dim_in, dim_out, **common_res_block_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                        # Downsample as long as it is not the last block.
                        nn.Identity() if is_last or single_step else nn.Conv1d(dim_out, dim_out, 3, 2, 1),
                    ]
                )
            )

        # Processing in the middle of the auto-encoder.
        self.mid_modules = nn.ModuleList(
            [
                DiffusionConditionalResidualBlock1d(
                    config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs
                ),
                DiffusionConditionalResidualBlock1d(
                    config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs
                ),
            ]
        )

        # Unet decoder.
        self.up_modules = nn.ModuleList([])
        for ind, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            self.up_modules.append(
                nn.ModuleList(
                    [
                        # dim_in * 2, because it takes the encoder's skip connection as well
                        DiffusionConditionalResidualBlock1d(dim_in * 2, dim_out, **common_res_block_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                        # Upsample as long as it is not the last block.
                        nn.Identity() if is_last or single_step else nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            DiffusionConv1dBlock(config.down_dims[0], config.down_dims[0], kernel_size=kernel_size),
            nn.Conv1d(config.down_dims[0], config.output_shapes["action"][0], 1),
        )

    def forward(self, x: Tensor, timestep: Tensor | int, global_cond=None, mask=None) -> Tensor:
        """
        Args:
            x: (B, T, input_dim) tensor for input to the Unet.
            timestep: (B,) tensor of (timestep_we_are_denoising_from - 1).
            global_cond: (B, global_cond_dim)
            mask: unused; accepted so the UNet can be called like EBMWrapper (see DiffusionModel.model).
            output: (B, T, input_dim)
        Returns:
            (B, T, input_dim) diffusion model prediction.
        """
        # For 1D convolutions we'll need feature dimension first.
        x = einops.rearrange(x, "b t d -> b d t")

        timesteps_embed = self.diffusion_step_encoder(timestep)

        # If there is a global conditioning feature, concatenate it to the timestep embedding.
        if global_cond is not None:
            global_feature = torch.cat([timesteps_embed, global_cond], axis=-1)
        else:
            global_feature = timesteps_embed

        # Run encoder, keeping track of skip features to pass to the decoder.
        encoder_skip_features: list[Tensor] = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            encoder_skip_features.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        # Run decoder, using the skip features from the encoder.
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, encoder_skip_features.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)

        x = einops.rearrange(x, "b d t -> b t d")

        return x


class DiffusionConditionalResidualBlock1d(nn.Module):
    """ResNet style 1D convolutional block with FiLM modulation for conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
        # Set to True to do scale modulation with FiLM as well as bias modulation (defaults to False meaning
        # FiLM just modulates bias).
        use_film_scale_modulation: bool = False,
    ):
        super().__init__()

        self.use_film_scale_modulation = use_film_scale_modulation
        self.out_channels = out_channels

        self.conv1 = DiffusionConv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups)

        # FiLM modulation (https://arxiv.org/abs/1709.07871) outputs per-channel bias and (maybe) scale.
        cond_channels = out_channels * 2 if use_film_scale_modulation else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))

        self.conv2 = DiffusionConv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups)

        # A final convolution for dimension matching the residual (if needed).
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """
        Args:
            x: (B, in_channels, T)
            cond: (B, cond_dim)
        Returns:
            (B, out_channels, T)
        """
        out = self.conv1(x)

        # Get condition embedding. Unsqueeze for broadcasting to `out`, resulting in (B, out_channels, 1).
        cond_embed = self.cond_encoder(cond).unsqueeze(-1)
        if self.use_film_scale_modulation:
            # Treat the embedding as a list of scales and biases.
            scale = cond_embed[:, : self.out_channels]
            bias = cond_embed[:, self.out_channels :]
            out = scale * out + bias
        else:
            # Treat the embedding as biases.
            out = out + cond_embed

        out = self.conv2(out)
        out = out + self.residual_conv(x)
        return out
