#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from pprint import pformat
from threading import Lock

import hydra
import numpy as np
import torch
from deepdiff import DeepDiff
from omegaconf import DictConfig, ListConfig, OmegaConf
from termcolor import colored
from torch import nn
from torch.cuda.amp import GradScaler
from torch.nn.modules.batchnorm import _BatchNorm

from itps.common.datasets.factory import make_dataset, resolve_delta_timestamps
from itps.common.datasets.lerobot_dataset import MultiLeRobotDataset
from itps.common.datasets.online_buffer import OnlineBuffer, compute_sampler_weights
from itps.common.datasets.sampler import EpisodeAwareSampler
from itps.common.datasets.utils import cycle, PreferencePairDataset, concat_pairs_as_base
from itps.common.envs.factory import make_env
from itps.common.logger import Logger, log_output_dir
from itps.common.policies.ema_model import EMAModel
from itps.common.policies.factory import make_policy
from itps.common.policies.policy_protocol import PolicyWithUpdate
from itps.common.policies.utils import get_device_from_parameters
from itps.common.utils.utils import (
    format_big_number,
    get_safe_torch_device,
    init_hydra_config,
    init_logging,
    set_global_seed,
)
from itps.scripts.eval.eval import eval_policy
from itps.envs import get_env, is_registered

def make_optimizer_and_scheduler(cfg, policy, train_FiLM_only=False):
    if cfg.policy.name == "act":
        optimizer_params_dicts = [
            {
                "params": [
                    p
                    for n, p in policy.named_parameters()
                    if not n.startswith("model.backbone") and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in policy.named_parameters()
                    if n.startswith("model.backbone") and p.requires_grad
                ],
                "lr": cfg.training.lr_backbone,
            },
        ]
        optimizer = torch.optim.AdamW(
            optimizer_params_dicts, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
        )
        lr_scheduler = None
    elif cfg.policy.name in ("diffusion", "ebm_diffusion"):
        if train_FiLM_only:
            trainable_params = policy.freeze_nonFiLM()
        else:
            # Filter on requires_grad so freeze_rgb_encoder actually removes the encoder from the
            # optimizer. Adam already skips a param whose .grad is None, so this is a no-op for every
            # config that freezes nothing -- which, before freeze_rgb_encoder, was all of them.
            trainable_params = [p for p in policy.diffusion.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(
                    trainable_params,
                    cfg.training.lr,
                    cfg.training.adam_betas,
                    cfg.training.adam_eps,
                    cfg.training.adam_weight_decay,
                )

        from diffusers.optimization import get_scheduler

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=cfg.training.offline_steps,
        )
    elif policy.name == "tdmpc":
        optimizer = torch.optim.Adam(policy.parameters(), cfg.training.lr)
        lr_scheduler = None
    elif cfg.policy.name == "vqbet":
        from itps.common.policies.vqbet.modeling_vqbet import VQBeTOptimizer, VQBeTScheduler

        optimizer = VQBeTOptimizer(policy, cfg)
        lr_scheduler = VQBeTScheduler(optimizer, cfg)
    else:
        raise NotImplementedError()

    return optimizer, lr_scheduler


def update_policy(
    policy,
    batch,
    optimizer,
    grad_clip_norm,
    grad_scaler: GradScaler,
    lr_scheduler=None,
    use_amp: bool = False,
    lock=None,
    tune_batch = None, 
    ref_model = None
):
    """Returns a dictionary of items for logging."""
    start_time = time.perf_counter()
    device = get_device_from_parameters(policy)
    policy.train()
    with torch.autocast(device_type=device.type) if use_amp else nullcontext():
        output_dict = policy.forward(batch, tune_batch=tune_batch, ref_model=ref_model)
        # TODO(rcadene): policy.unnormalize_outputs(out_dict)
        loss = output_dict["loss"]
    grad_scaler.scale(loss).backward()

    # Unscale the gradient of the optimzer's assigned params in-place **prior to gradient clipping**.
    grad_scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(),
        grad_clip_norm,
        error_if_nonfinite=False,
    )

    # Optimizer's gradients are already unscaled, so scaler.step does not unscale them,
    # although it still skips optimizer.step() if the gradients contain infs or NaNs.
    with lock if lock is not None else nullcontext():
        grad_scaler.step(optimizer)
    # Updates the scale for next iteration.
    grad_scaler.update()

    optimizer.zero_grad()

    if lr_scheduler is not None:
        lr_scheduler.step()

    if isinstance(policy, PolicyWithUpdate):
        # To possibly update an internal buffer (for instance an Exponential Moving Average like in TDMPC).
        policy.update()

    info = {
        "loss": loss.item(),
        "grad_norm": float(grad_norm),
        "lr": optimizer.param_groups[0]["lr"],
        "update_s": time.perf_counter() - start_time,
        **{k: v.item() for k, v in output_dict.items() if k != "loss"},
    }

    return info


def log_train_info(logger: Logger, info, step, cfg, dataset, is_online):
    loss = info["loss"]
    grad_norm = info["grad_norm"]
    lr = info["lr"]
    update_s = info["update_s"]
    dataloading_s = info["dataloading_s"]

    # A sample is an (observation,action) pair, where observation and action
    # can be on multiple timestamps. In a batch, we have `batch_size`` number of samples.
    num_samples = (step + 1) * cfg.training.batch_size
    avg_samples_per_ep = dataset.num_samples / dataset.num_episodes
    num_episodes = num_samples / avg_samples_per_ep
    num_epochs = num_samples / dataset.num_samples
    log_items = [
        f"step:{format_big_number(step)}",
        # number of samples seen during training
        f"smpl:{format_big_number(num_samples)}",
        # number of episodes seen during training
        f"ep:{format_big_number(num_episodes)}",
        # number of time all unique samples are seen
        f"epch:{num_epochs:.2f}",
        f"loss:{loss:.3f}",
        f"grdn:{grad_norm:.3f}",
        f"lr:{lr:0.1e}",
        # in seconds
        f"updt_s:{update_s:.3f}",
        f"data_s:{dataloading_s:.3f}",  # if not ~0, you are bottlenecked by cpu or io
    ]
    if "tune_dataloading_s" in info:
        log_items.append(f"tune_data_s:{info['tune_dataloading_s']:.3f}")
    logging.info(" ".join(log_items))

    info["step"] = step
    info["num_samples"] = num_samples
    info["num_episodes"] = num_episodes
    info["num_epochs"] = num_epochs
    info["is_online"] = is_online

    logger.log_dict(info, step, mode="train")


def log_eval_info(logger, info, step, cfg, dataset, is_online):

    # A sample is an (observation,action) pair, where observation and action
    # can be on multiple timestamps. In a batch, we have `batch_size`` number of samples.
    num_samples = (step + 1) * cfg.training.batch_size
    avg_samples_per_ep = dataset.num_samples / dataset.num_episodes
    num_episodes = num_samples / avg_samples_per_ep
    num_epochs = num_samples / dataset.num_samples
    log_items = [
        f"step:{format_big_number(step)}",
        # number of samples seen during training
        f"smpl:{format_big_number(num_samples)}",
        # number of episodes seen during training
        f"ep:{format_big_number(num_episodes)}",
        # number of time all unique samples are seen
        f"epch:{num_epochs:.2f}"]
    
    # Log environment-specific evaluation information 
    if not is_registered(cfg.env.name):
        eval_s = info["eval_s"]
        avg_sum_reward = info["avg_sum_reward"]
        pc_success = info["pc_success"]
        log_items = log_items + [f"∑rwrd:{avg_sum_reward:.3f}",
                            f"success:{pc_success:.1f}%",
                            f"eval_s:{eval_s:.3f}",
                            ]
    else:
        # Every registered env returns its own metric names, so print whatever came back rather
        # than naming any. Without this a real_robot eval logs a bare step line and the numbers are
        # visible only in wandb -- useless for a smoke run, which is exactly when they matter most.
        log_items += [f"{k}:{v:.4g}" for k, v in sorted(info.items())
                      if isinstance(v, (int, float)) and not isinstance(v, bool)]

    logging.info(" ".join(log_items))

    info["step"] = step
    info["num_samples"] = num_samples
    info["num_episodes"] = num_episodes
    info["num_epochs"] = num_epochs
    info["is_online"] = is_online

    logger.log_dict(info, step, mode="eval")


def train(cfg: DictConfig, out_dir: str | None = None, job_name: str | None = None):
    if out_dir is None:
        raise NotImplementedError()
    if job_name is None:
        raise NotImplementedError()

    init_logging()

    if cfg.training.online_steps > 0 and isinstance(cfg.dataset_repo_id, ListConfig):
        raise NotImplementedError("Online training with LeRobotMultiDataset is not implemented.")

    # If we are resuming a run, we need to check that a checkpoint exists in the log directory, and we need
    # to check for any differences between the provided config and the checkpoint's config.
    if cfg.resume:
        if not Logger.get_last_checkpoint_dir(out_dir).exists():
            raise RuntimeError(
                "You have set resume=True, but there is no model checkpoint in "
                f"{Logger.get_last_checkpoint_dir(out_dir)}"
            )
        checkpoint_cfg_path = str(Logger.get_last_pretrained_model_dir(out_dir) / "config.yaml")
        logging.info(
            colored(
                "You have set resume=True, indicating that you wish to resume a run",
                color="yellow",
                attrs=["bold"],
            )
        )
        # Get the configuration file from the last checkpoint.
        checkpoint_cfg = init_hydra_config(checkpoint_cfg_path)
        # Check for differences between the checkpoint configuration and provided configuration.
        # Hack to resolve the delta_timestamps ahead of time in order to properly diff.
        resolve_delta_timestamps(cfg)
        diff = DeepDiff(OmegaConf.to_container(checkpoint_cfg), OmegaConf.to_container(cfg))
        # Ignore the `resume` and parameters.
        if "values_changed" in diff and "root['resume']" in diff["values_changed"]:
            del diff["values_changed"]["root['resume']"]
        # Log a warning about differences between the checkpoint configuration and the provided
        # configuration.
        if len(diff) > 0:
            logging.warning(
                "At least one difference was detected between the checkpoint configuration and "
                f"the provided configuration: \n{pformat(diff)}\nNote that the checkpoint configuration "
                "takes precedence.",
            )
        # Use the checkpoint config instead of the provided config (but keep `resume` parameter).
        cfg = checkpoint_cfg
        cfg.resume = True
    elif Logger.get_last_checkpoint_dir(out_dir).exists():
        raise RuntimeError(
            f"The configured output directory {Logger.get_last_checkpoint_dir(out_dir)} already exists. If "
            "you meant to resume training, please use `resume=true` in your command or yaml configuration."
        )

    # log metrics to terminal and wandb
    logger = Logger(cfg, out_dir, wandb_job_name=job_name)

    set_global_seed(cfg.seed)

    # Check device is available
    device = get_safe_torch_device(cfg.device, log=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Establish finetuning type
    finetune = isinstance(cfg.dataset_root, DictConfig)
    finetune_type = None
    if finetune:
        finetune_config_flags = ["finetune_energy_landscape", "finetune_dpo", "finetune_dpo_forward_kl",  "finetune_demos"]
        finetune_flags = [cfg.policy.get(flag, False) for flag in finetune_config_flags]
        assert sum(finetune_flags) == 1, f"Exactly one of {finetune_config_flags} must be True when finetuning."
        finetune_type = finetune_config_flags[finetune_flags.index(True)]

    logging.info("make_dataset")
    offline_dataset = make_dataset(cfg) # If dictionary, makes dataset for each item in dictionary

    #If finetuning, multiple datasets will be returned
    pref_tune_dataset = None
    demo_tune_dataset = None
    if finetune:
        n_queries = cfg.training.get('n_queries', None)
        if finetune_type in ["finetune_energy_landscape", "finetune_dpo", "finetune_dpo_forward_kl"]:
            # n_chunks > 1 (or random_offset) splits each preference trajectory into K
            # consecutive horizon-length windows at a shared random start. Needed wherever the
            # horizon is a small fraction of an episode: on maze a 64-step horizon WAS the
            # episode, on the robot a 16-step horizon is 6% of one, so K=1 would compare the
            # first 16 frames of two demos that are still identical there. Defaults reproduce
            # the old call exactly, so every maze/GMM config is unchanged.
            pref_tune_dataset = PreferencePairDataset(
                offline_dataset['pos'], offline_dataset['neg'], n_queries=n_queries,
                n_chunks=cfg.training.get('pref_n_chunks', 1),
                chunk_stride=cfg.training.get('pref_chunk_stride', cfg.policy.horizon),
                random_offset=cfg.training.get('pref_random_offset', False),
                offset_mode=cfg.training.get('pref_offset_mode', None),
            )
        elif finetune_type == 'finetune_demos':
            demo_tune_dataset = offline_dataset['demo']

        if 'base' in offline_dataset:
            offline_dataset = offline_dataset['base']
        elif pref_tune_dataset is not None:
            # No base dataset configured: use the preference samples themselves as the base
            # distribution, winners and losers pooled.
            offline_dataset = concat_pairs_as_base(
                offline_dataset['pos'], offline_dataset['neg'], n_queries=n_queries,
            )
            logging.info(
                f"No 'base' dataset_root given; using the {len(offline_dataset)} pooled preference "
                f"samples as the base dataset."
            )
        else:
            raise NotImplementedError(
                f"finetune_type='{finetune_type}' has no 'base' dataset_root, and pooling a base "
                f"dataset is only implemented for preference fine-tuning."
            )

    if isinstance(offline_dataset, MultiLeRobotDataset):
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(offline_dataset.repo_id_to_index , indent=2)}"
        )

    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,
    # using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None
    if cfg.training.eval_freq > 0:
        if not is_registered(cfg.env.name):
            logging.info("make_env")
            eval_env = make_env(cfg)

    logging.info("make_policy")
    pretrained_path = None
    if cfg.resume:
        pretrained_path = str(logger.last_pretrained_model_dir)
    elif finetune:
        pretrained_path = str(cfg.pretrained_policy_path)

    # Init with original dataset statistics unless loading pretrained policy (to resume or finetune)
    policy = make_policy(
        hydra_cfg=cfg,
        dataset_stats=offline_dataset.stats if not (cfg.resume or finetune) else None,
        pretrained_policy_name_or_path=pretrained_path,
    )
    assert isinstance(policy, nn.Module)

    # Traditional DPO measures how far the policy has moved from where it started, so keep a
    # frozen copy of the freshly loaded policy as the reference. Never trained, so it needs no
    # optimizer or scheduler.
    ref_policy = None
    if finetune_type == "finetune_dpo":
        ref_policy = deepcopy(policy)
        ref_policy.eval()
        ref_policy.requires_grad_(False)

    # Distillation: the teacher is a separately trained policy loaded from disk and frozen, threaded
    # through the same `ref_model` argument DPO's reference uses. Distillation runs are pretrain-shaped
    # (dataset_root stays a string, so `finetune` is False), so this never collides with that branch.
    if cfg.get("teacher_policy_path"):
        assert ref_policy is None, "teacher_policy_path and finetune_dpo are mutually exclusive"
        teacher_path = str(cfg.teacher_policy_path)
        teacher_cfg = init_hydra_config(str(Path(teacher_path) / "config.yaml"), [f"device={cfg.device}"])
        ref_policy = make_policy(hydra_cfg=teacher_cfg, pretrained_policy_name_or_path=teacher_path)
        ref_policy.eval()
        ref_policy.requires_grad_(False)
        assert ref_policy.diffusion.num_inference_steps == policy.diffusion.num_inference_steps, (
            "teacher and student must share num_inference_steps: the teacher's sampler grid is where "
            "the training points come from, and the student's is what timestep_support reads."
        )

        # Distillation targets are the teacher's eps in the TEACHER's normalized action space, so the
        # student has to normalize identically. make_policy fits these from the dataset, so they already
        # agree whenever dataset_root matches -- copy anyway so that stops being load-bearing.
        for mod in ("normalize_inputs", "normalize_targets", "unnormalize_outputs"):
            getattr(policy, mod).load_state_dict(getattr(ref_policy, mod).state_dict())

        # Weights only. This is not the resume path, so the optimizer, LR schedule, step counter,
        # grad scaler and RNG all stay freshly initialized.
        # Copy named submodules rather than the whole state_dict: `diffusion.model` aliases the UNet
        # (EBMWrapper wraps it and adds no parameters of its own) and the two policy classes store
        # that alias under different names, so a whole-policy strict load would not line up.
        #
        # The encoder is copied whenever a teacher is present, independent of init_from_teacher: it
        # maps observations to global_cond identically in both energy modes, so the copy is always
        # correct. Only the UNet's OUTPUT MAP is mode-dependent -- eps_hat is linear in it under
        # product (a copy transfers the teacher's field) and quadratic under magnitude (it does not,
        # for any weight rescale, since the required factor tracks the denoiser's t-varying gain).
        # So init_from_teacher gates the UNet alone, and on a visual policy it reads as:
        #   false -> encoder only      true -> encoder + UNet
        # with init_encoder_from_teacher: false available to suppress the encoder copy too.
        # No-op for every pre-existing config: maze/GMM have no rgb_encoder, and the only configs
        # with both a teacher and an encoder (the robot product distills) set init_from_teacher true.
        # `init_encoder_from_teacher` defaults to true, i.e. an encoder transfers unless a config
        # opts out. The opt-out exists only to run a true copy-nothing control.
        copied = set()
        if cfg.resume:
            # Enforces the claim above. A resumed run already carries its own trained weights, and
            # make_policy has just loaded them; copying the teacher here would silently overwrite the
            # encoder -- and the UNet too under init_from_teacher -- discarding the run's progress.
            # No script sets resume today, so this is a guard rather than a fix to observed behaviour.
            logging.info("resume: keeping checkpoint weights, skipping teacher init")
        else:
            if hasattr(policy.diffusion, "rgb_encoder") and cfg.get("init_encoder_from_teacher", True):
                copied |= {"rgb_encoder"}
            if cfg.get("init_from_teacher"):
                copied |= {"unet"}
            for name in copied:
                getattr(policy.diffusion, name).load_state_dict(
                    getattr(ref_policy.diffusion, name).state_dict()
                )
            if cfg.get("init_from_teacher"):
                # Only meaningful when a FULL init is intended; with the UNet deliberately left random
                # it would fire on the UNet itself.
                leftover = {n.split(".")[0] for n, _ in policy.diffusion.named_parameters()} - copied - {"model"}
                assert not leftover, f"teacher init would skip learnable submodules: {leftover}"
            if copied:
                logging.info(f"initialized {sorted(copied)} from teacher {teacher_path}")

    # EMA of the policy weights, wired exactly as in Diffusion Policy's train workspace: a deepcopy taken
    # here, `ema.step(policy)` after every optimizer/scheduler step, and the EMA copy is what gets evaluated
    # and saved as pretrained_model/. Off unless `training.ema.enable` is set.
    ema, ema_policy = None, None
    ema_cfg = cfg.training.get("ema")
    if ema_cfg is not None and ema_cfg.get("enable", False):
        assert cfg.training.online_steps == 0, "EMA is only wired into the offline training loop."
        # EMAModel copies BatchNorm affine params instead of averaging them and never touches buffers, so a
        # BatchNorm's running stats in the EMA copy would stay at their initial values. Require none
        # (GroupNorm, or FrozenBatchNorm2d whose stats are fixed buffers, are fine).
        batch_norms = [n for n, m in policy.named_modules() if isinstance(m, _BatchNorm)]
        assert not batch_norms, f"EMA with trainable BatchNorm (stale running stats in the EMA copy): {batch_norms}"
        ema_policy = deepcopy(policy)
        ema = EMAModel(
            ema_policy,
            update_after_step=ema_cfg.update_after_step,
            inv_gamma=ema_cfg.inv_gamma,
            power=ema_cfg.power,
            min_value=ema_cfg.min_value,
            max_value=ema_cfg.max_value,
        )

    # Create optimizer and scheduler
    # Check to see if only finetuning FiLM layers:
    train_FiLM_only = False
    if finetune: 
        # if finetune_type == "finetune_energy_landscape": # Only finetune FiLM layers for energy finetuning
        #     train_FiLM_only = True
        # elif finetune_type in ['finetune_dpo', 'finetune_demos']:
        train_FiLM_only = cfg.training.get("train_only_FiLM", None)
        if train_FiLM_only is None:
            raise ValueError(
                f"finetune_type='{finetune_type}' requires 'train_only_FiLM' to be explicitly set in the config."
            )

    # Before make_optimizer_and_scheduler, so the frozen params never enter the optimizer at all.
    # The encoder also switches to a center crop (DiffusionRgbEncoder.__init__), so its conditioning
    # is deterministic -- see configuration_diffusion.freeze_rgb_encoder for why both halves matter.
    if cfg.policy.get("freeze_rgb_encoder", False):
        assert hasattr(policy.diffusion, "rgb_encoder"), \
            "freeze_rgb_encoder is set, but this policy has no rgb_encoder (no image inputs)"
        policy.diffusion.rgb_encoder.requires_grad_(False)
        logging.info("froze rgb_encoder: no gradient, center crop in training")

    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy, train_FiLM_only=train_FiLM_only)
    grad_scaler = GradScaler(enabled=cfg.use_amp)

    step = 0  # number of policy updates (forward + backward + optim)

    if cfg.resume:
        step = logger.load_last_training_state(optimizer, lr_scheduler)
        if ema is not None:
            # make_policy loaded pretrained_model/ (= the EMA weights) into both copies; restore the online
            # weights. As in DP, the EMAModel itself is not checkpointed, so its warmup restarts on resume.
            policy.load_state_dict(logger.load_last_online_state_dict())

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())

    log_output_dir(out_dir)
    logging.info(f"{cfg.env.task=}")
    logging.info(f"{cfg.training.offline_steps=} ({format_big_number(cfg.training.offline_steps)})")
    logging.info(f"{cfg.training.online_steps=}")
    logging.info(f"{offline_dataset.num_samples=} ({format_big_number(offline_dataset.num_samples)})")
    logging.info(f"{offline_dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # Note: this helper will be used in offline and online training loops.
    def evaluate_and_checkpoint_if_needed(step, is_online):
        _num_digits = max(6, len(str(cfg.training.offline_steps + cfg.training.online_steps)))
        step_identifier = f"{step:0{_num_digits}d}"
        if cfg.training.eval_freq > 0 and step % cfg.training.eval_freq == 0:
            logging.info(f"Eval policy at step {step}")
            # As in DP, rollouts use the EMA weights when EMA is on.
            eval_target = ema_policy if ema_policy is not None else policy
            eval_target.eval()
            with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.use_amp else nullcontext():
                if is_registered(cfg.env.name):
                    eval_info = get_env(cfg.env.name).evaluate(eval_target, cfg, seed=cfg.seed, ref_policy=ref_policy)

                else:
                    assert eval_env is not None
                    eval_info = eval_policy(
                        eval_env,
                        eval_target,
                        cfg.eval.n_episodes,
                        videos_dir=Path(out_dir) / "eval" / f"videos_step_{step_identifier}",
                        max_episodes_rendered=4,
                        start_seed=cfg.seed,
                    )
            policy.train()
            log_eval_info(logger, eval_info["aggregated"], step, cfg, offline_dataset, is_online=is_online)
            if cfg.wandb.enable:
                if not is_registered(cfg.env.name):
                    logger.log_video(eval_info["video_paths"][0], step, mode="eval")
            logging.info("Resume training")

        if cfg.training.save_checkpoint and (
            step % cfg.training.save_freq == 0
            or step == cfg.training.offline_steps + cfg.training.online_steps
        ):
            logging.info(f"Checkpoint policy after step {step}")
            # Note: Save with step as the identifier, and format it to have at least 6 digits but more if
            # needed (choose 6 as a minimum for consistency without being overkill).
            logger.save_checkpont(
                step,
                policy,
                optimizer,
                lr_scheduler,
                identifier=step_identifier,
                ema_policy=ema_policy,
            )
            logging.info("Resume training")

    # Create dataloaders for offline training

    # Make base dataset
    if cfg.training.get("drop_n_last_frames"):
        shuffle = False
        sampler = EpisodeAwareSampler(
            offline_dataset.episode_data_index,
            drop_n_last_frames=cfg.training.drop_n_last_frames,
            shuffle=True,
        )
    else:
        shuffle = True
        sampler = None
    dataloader = torch.utils.data.DataLoader(
        offline_dataset,
        num_workers=cfg.training.num_workers,
        batch_size=cfg.training.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )
    # An empty loader is not an error torch reports: with drop_last=True a dataset
    # shorter than batch_size yields zero batches, and cycle() re-iterates on
    # StopIteration forever -- so the run hangs with no traceback. Fail here instead.
    assert len(dataloader) > 0, (
        f"Base loader yields 0 batches: {len(offline_dataset)} frames "
        f"(the sampler yields fewer when drop_n_last_frames is set) < "
        f"training.batch_size {cfg.training.batch_size} with drop_last=True. "
        f"Lower training.batch_size."
    )
    dl_iter = cycle(dataloader)

    # Make finetuning datasets.
    # Create same dataloader for demo tuning or pref training:
    if demo_tune_dataset is not None:
        if cfg.training.get("drop_n_last_frames"):
            shuffle = False
            sampler = EpisodeAwareSampler(
                demo_tune_dataset.episode_data_index,
                drop_n_last_frames=cfg.training.drop_n_last_frames,
                shuffle=True,
            )
        else:
            shuffle = True
            sampler = None
        demo_tune_dataloader = torch.utils.data.DataLoader(
            demo_tune_dataset,
            num_workers=cfg.training.num_workers,
            batch_size=cfg.training.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            pin_memory=device.type != "cpu",
            drop_last=True,
        )
        # Same hang as the base loader above, and more likely here: the demo dataset is
        # not capped by n_queries, so its size is whatever the data gives, and
        # EpisodeAwareSampler yields fewer indices than len(dataset) when
        # drop_n_last_frames is set. Unlike the pref loader below, this one has no
        # whole-run sampler to decouple batch count from dataset size.
        assert len(demo_tune_dataloader) > 0, (
            f"Demo loader yields 0 batches: {len(demo_tune_dataset)} frames "
            f"(the sampler yields fewer when drop_n_last_frames is set) < "
            f"training.batch_size {cfg.training.batch_size} with drop_last=True. "
            f"Lower training.batch_size."
        )
        dt_dl_iter = cycle(demo_tune_dataloader)

    elif pref_tune_dataset is not None:
        # PreferencePairDataset.__len__ counts PAIRS, not frames, so with a small
        # n_queries a natural epoch is only 1-3 batches. cycle() would then rebuild the
        # loader almost every step, and a 1-batch epoch makes prefetching structurally
        # impossible (the workers can never run ahead), which is what pins tune_data_s
        # well above updt_s.
        #
        # Fix: one "epoch" spans the whole run, so cycle() never re-iterates. Draws are
        # repeated shuffled passes over the pair set (replacement=False), so every pair
        # is seen equally often and batches are always full cfg.training.batch_size --
        # keeping batch size decoupled from n_queries, which the DPO/energy losses
        # require anyway (they assert the pref batch is the base batch's size times K).
        pref_sampler = torch.utils.data.RandomSampler(
            pref_tune_dataset,
            replacement=False,
            num_samples=cfg.training.batch_size * cfg.training.offline_steps,
        )
        # At K=1 PreferencePairDataset assembles every item in __init__, so workers would only
        # pickle a fixed cache across a process boundary: collating inline costs a few ms a step
        # and frees processes for the base loader, the binding constraint under Supercloud's NTPP
        # budget. In chunked mode there is no cache -- the offset is redrawn every __getitem__ and
        # each item reads K image windows per side -- so that I/O lands inside the training step
        # unless workers run ahead of it.
        pref_workers = cfg.training.num_workers if pref_tune_dataset._chunked else 0
        pref_tune_dataloader = torch.utils.data.DataLoader(
            pref_tune_dataset,
            num_workers=pref_workers,
            persistent_workers=pref_workers > 0,
            batch_size=cfg.training.batch_size,
            sampler=pref_sampler,
            pin_memory=device.type != "cpu",
            drop_last=True,
        )
        pt_dl_iter = cycle(pref_tune_dataloader)
        # K is the difference between "comparing whole trajectories" and "comparing the first
        # `horizon` frames of two demos that are still identical there", and it is set from config
        # keys that silently default to 1. Print what the loader actually built, and the shape it
        # actually emits, so a K=1 run can never be mistaken for a K=15 one.
        _probe = pref_tune_dataset[0]["pos"]["action"].shape
        logging.info(
            f"pref loader: {len(pref_tune_dataset)} pairs  K={pref_tune_dataset.n_chunks}  "
            f"stride={pref_tune_dataset.chunk_stride}  random_offset={pref_tune_dataset.random_offset}  "
            f"chunked={pref_tune_dataset._chunked}  workers={pref_workers}  item action shape={tuple(_probe)}"
        )

    # Ensure non-film parameters are frozen if desired
    if train_FiLM_only: 
        non_cond_encoder_trainable = [ n for n, p in policy.named_parameters() if p.requires_grad and "cond_encoder" not in n ] 
        assert len(non_cond_encoder_trainable) == 0, f"Unexpected trainable params: {non_cond_encoder_trainable}" 
        
        cond_encoders = [ n for n, p in policy.named_parameters() if p.requires_grad ] 
        logging.info(f"Training {len(cond_encoders)} cond_encoder param tensors")

    policy.train()
    offline_step = 0
    for _ in range(step, cfg.training.offline_steps):

        if offline_step == 0:
            logging.info("Start offline training on a fixed dataset")

        start_time = time.perf_counter()
        batch = next(dl_iter)
        dataloading_s = time.perf_counter() - start_time

        for key in batch:
            batch[key] = batch[key].to(device, non_blocking=True)

        # handle possibility of finetuning
        tune_batch = None
        tune_dataloading_s = 0.0

        if finetune:
            start_time = time.perf_counter()
            if demo_tune_dataset is not None:
                demo_batch = next(dt_dl_iter)
                for key in demo_batch:
                    demo_batch[key] = demo_batch[key].to(device, non_blocking=True)
                tune_batch = {"demo": demo_batch}

            elif pref_tune_dataset is not None:
                pref_batch = next(pt_dl_iter)
                pos_batch = {k: v.to(device, non_blocking=True) for k, v in pref_batch["pos"].items()}
                neg_batch = {k: v.to(device, non_blocking=True) for k, v in pref_batch["neg"].items()}
                tune_batch = {"pref": (pos_batch, neg_batch)}
            tune_dataloading_s = time.perf_counter() - start_time

        train_info = update_policy(
            policy,
            batch,
            optimizer,
            cfg.training.grad_clip_norm,
            grad_scaler=grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.use_amp,
            tune_batch = tune_batch,
            ref_model = ref_policy
        )
        if ema is not None:
            ema.step(policy)  # DP order: after optimizer.step() and lr_scheduler.step()

        train_info["dataloading_s"] = dataloading_s
        train_info["tune_dataloading_s"] = tune_dataloading_s

        if step % cfg.training.log_freq == 0:
            log_train_info(logger, train_info, step, cfg, offline_dataset, is_online=False)

        # Note: evaluate_and_checkpoint_if_needed happens **after** the `step`th training update has completed,
        # so we pass in step + 1.
        evaluate_and_checkpoint_if_needed(step + 1, is_online=False)

        step += 1
        offline_step += 1  # noqa: SIM113

    if cfg.training.online_steps == 0:
        if eval_env:
            eval_env.close()
        logging.info("End of training")
        return



    #### ONLINE TRAINING ####

    # Create an env dedicated to online episodes collection from policy rollout.
    online_env = make_env(cfg, n_envs=cfg.training.online_rollout_batch_size)
    resolve_delta_timestamps(cfg)
    online_buffer_path = logger.log_dir / "online_buffer"
    if cfg.resume and not online_buffer_path.exists():
        # If we are resuming a run, we default to the data shapes and buffer capacity from the saved online
        # buffer.
        logging.warning(
            "When online training is resumed, we load the latest online buffer from the prior run, "
            "and this might not coincide with the state of the buffer as it was at the moment the checkpoint "
            "was made. This is because the online buffer is updated on disk during training, independently "
            "of our explicit checkpointing mechanisms."
        )
    online_dataset = OnlineBuffer(
        online_buffer_path,
        data_spec={
            **{k: {"shape": v, "dtype": np.dtype("float32")} for k, v in policy.config.input_shapes.items()},
            **{k: {"shape": v, "dtype": np.dtype("float32")} for k, v in policy.config.output_shapes.items()},
            "next.reward": {"shape": (), "dtype": np.dtype("float32")},
            "next.done": {"shape": (), "dtype": np.dtype("?")},
            "next.success": {"shape": (), "dtype": np.dtype("?")},
        },
        buffer_capacity=cfg.training.online_buffer_capacity,
        fps=online_env.unwrapped.metadata["render_fps"],
        delta_timestamps=cfg.training.delta_timestamps,
    )

    # If we are doing online rollouts asynchronously, deepcopy the policy to use for online rollouts (this
    # makes it possible to do online rollouts in parallel with training updates).
    online_rollout_policy = deepcopy(policy) if cfg.training.do_online_rollout_async else policy

    # Create dataloader for online training.
    concat_dataset = torch.utils.data.ConcatDataset([offline_dataset, online_dataset])
    sampler_weights = compute_sampler_weights(
        offline_dataset,
        offline_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0),
        online_dataset=online_dataset,
        # +1 because online rollouts return an extra frame for the "final observation". Note: we don't have
        # this final observation in the offline datasets, but we might add them in future.
        online_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0) + 1,
        online_sampling_ratio=cfg.training.online_sampling_ratio,
    )
    sampler = torch.utils.data.WeightedRandomSampler(
        sampler_weights,
        num_samples=len(concat_dataset),
        replacement=True,
    )
    dataloader = torch.utils.data.DataLoader(
        concat_dataset,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        sampler=sampler,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )
    dl_iter = cycle(dataloader)

    # Lock and thread pool executor for asynchronous online rollouts. When asynchronous mode is disabled,
    # these are still used but effectively do nothing.
    lock = Lock()
    # Note: 1 worker because we only ever want to run one set of online rollouts at a time. Batch
    # parallelization of rollouts is handled within the job.
    executor = ThreadPoolExecutor(max_workers=1)

    online_step = 0
    online_rollout_s = 0  # time take to do online rollout
    update_online_buffer_s = 0  # time taken to update the online buffer with the online rollout data
    # Time taken waiting for the online buffer to finish being updated. This is relevant when using the async
    # online rollout option.
    await_update_online_buffer_s = 0
    rollout_start_seed = cfg.training.online_env_seed

    while True:
        if online_step == cfg.training.online_steps:
            break

        if online_step == 0:
            logging.info("Start online training by interacting with environment")

        def sample_trajectory_and_update_buffer():
            nonlocal rollout_start_seed
            with lock:
                online_rollout_policy.load_state_dict(policy.state_dict())
            online_rollout_policy.eval()
            start_rollout_time = time.perf_counter()
            with torch.no_grad():
                eval_info = eval_policy(
                    online_env,
                    online_rollout_policy,
                    n_episodes=cfg.training.online_rollout_n_episodes,
                    max_episodes_rendered=min(10, cfg.training.online_rollout_n_episodes),
                    videos_dir=logger.log_dir / "online_rollout_videos",
                    return_episode_data=True,
                    start_seed=(
                        rollout_start_seed := (rollout_start_seed + cfg.training.batch_size) % 1000000
                    ),
                )
            online_rollout_s = time.perf_counter() - start_rollout_time

            with lock:
                start_update_buffer_time = time.perf_counter()
                online_dataset.add_data(eval_info["episodes"])

                # Update the concatenated dataset length used during sampling.
                concat_dataset.cumulative_sizes = concat_dataset.cumsum(concat_dataset.datasets)

                # Update the sampling weights.
                sampler.weights = compute_sampler_weights(
                    offline_dataset,
                    offline_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0),
                    online_dataset=online_dataset,
                    # +1 because online rollouts return an extra frame for the "final observation". Note: we don't have
                    # this final observation in the offline datasets, but we might add them in future.
                    online_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0) + 1,
                    online_sampling_ratio=cfg.training.online_sampling_ratio,
                )
                sampler.num_samples = len(concat_dataset)

                update_online_buffer_s = time.perf_counter() - start_update_buffer_time

            return online_rollout_s, update_online_buffer_s

        future = executor.submit(sample_trajectory_and_update_buffer)
        # If we aren't doing async rollouts, or if we haven't yet gotten enough examples in our buffer, wait
        # here until the rollout and buffer update is done, before proceeding to the policy update steps.
        if (
            not cfg.training.do_online_rollout_async
            or len(online_dataset) <= cfg.training.online_buffer_seed_size
        ):
            online_rollout_s, update_online_buffer_s = future.result()

        if len(online_dataset) <= cfg.training.online_buffer_seed_size:
            logging.info(
                f"Seeding online buffer: {len(online_dataset)}/{cfg.training.online_buffer_seed_size}"
            )
            continue

        policy.train()
        for _ in range(cfg.training.online_steps_between_rollouts):
            with lock:
                start_time = time.perf_counter()
                batch = next(dl_iter)
                dataloading_s = time.perf_counter() - start_time

            for key in batch:
                batch[key] = batch[key].to(cfg.device, non_blocking=True)

            train_info = update_policy(
                policy,
                batch,
                optimizer,
                cfg.training.grad_clip_norm,
                grad_scaler=grad_scaler,
                lr_scheduler=lr_scheduler,
                use_amp=cfg.use_amp,
                lock=lock,
            )

            train_info["dataloading_s"] = dataloading_s
            train_info["online_rollout_s"] = online_rollout_s
            train_info["update_online_buffer_s"] = update_online_buffer_s
            train_info["await_update_online_buffer_s"] = await_update_online_buffer_s
            with lock:
                train_info["online_buffer_size"] = len(online_dataset)

            if step % cfg.training.log_freq == 0:
                log_train_info(logger, train_info, step, cfg, online_dataset, is_online=True)

            # Note: evaluate_and_checkpoint_if_needed happens **after** the `step`th training update has completed,
            # so we pass in step + 1.
            evaluate_and_checkpoint_if_needed(step + 1, is_online=True)

            step += 1
            online_step += 1

        # If we're doing async rollouts, we should now wait until we've completed them before proceeding
        # to do the next batch of rollouts.
        if future.running():
            start = time.perf_counter()
            online_rollout_s, update_online_buffer_s = future.result()
            await_update_online_buffer_s = time.perf_counter() - start

        if online_step >= cfg.training.online_steps:
            break

    if eval_env:
        eval_env.close()
    logging.info("End of training")


@hydra.main(version_base="1.2", config_name="default", config_path="../configs")
def train_cli(cfg: dict):
    train(
        cfg,
        out_dir=hydra.core.hydra_config.HydraConfig.get().run.dir,
        job_name=hydra.core.hydra_config.HydraConfig.get().job.name,
    )


def train_notebook(out_dir=None, job_name=None, config_name="default", config_path="../configs"):
    from hydra import compose, initialize

    hydra.core.global_hydra.GlobalHydra.instance().clear()
    initialize(config_path=config_path)
    cfg = compose(config_name=config_name)
    train(cfg, out_dir=out_dir, job_name=job_name)


if __name__ == "__main__":
    train_cli()
