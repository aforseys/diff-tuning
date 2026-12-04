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
import json
import re
import warnings
from functools import cache
from pathlib import Path
from typing import Dict

import datasets
import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import DatasetCard, HfApi, hf_hub_download, snapshot_download
from PIL import Image as PILImage
from safetensors.torch import load_file
from torchvision import transforms

DATASET_CARD_TEMPLATE = """
---
# Metadata will go there
---
This dataset was created using [🤗 LeRobot](https://github.com/huggingface/lerobot).

"""


def flatten_dict(d, parent_key="", sep="/"):
    """Flatten a nested dictionary structure by collapsing nested keys into one key with a separator.

    For example:
    ```
    >>> dct = {"a": {"b": 1, "c": {"d": 2}}, "e": 3}`
    >>> print(flatten_dict(dct))
    {"a/b": 1, "a/c/d": 2, "e": 3}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d, sep="/"):
    outdict = {}
    for key, value in d.items():
        parts = key.split(sep)
        d = outdict
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return outdict


def hf_transform_to_torch(items_dict: dict[torch.Tensor | None]):
    """Get a transform function that convert items from Hugging Face dataset (pyarrow)
    to torch tensors. Importantly, images are converted from PIL, which corresponds to
    a channel last representation (h w c) of uint8 type, to a torch image representation
    with channel first (c h w) of float32 type in range [0,1].
    """
    for key in items_dict:
        first_item = items_dict[key][0]
        if isinstance(first_item, PILImage.Image):
            to_tensor = transforms.ToTensor()
            items_dict[key] = [to_tensor(img) for img in items_dict[key]]
        elif isinstance(first_item, dict) and "path" in first_item and "timestamp" in first_item:
            # video frame will be processed downstream
            pass
        elif first_item is None:
            pass
        else:
            items_dict[key] = [torch.tensor(x) for x in items_dict[key]]
    return items_dict


@cache
def get_hf_dataset_safe_version(repo_id: str, version: str) -> str:
    api = HfApi()
    dataset_info = api.list_repo_refs(repo_id, repo_type="dataset")
    branches = [b.name for b in dataset_info.branches]
    if version not in branches:
        warnings.warn(
            f"""You are trying to load a dataset from {repo_id} created with a previous version of the
            codebase. The following versions are available: {branches}.
            The requested version ('{version}') is not found. You should be fine since
            backward compatibility is maintained. If you encounter a problem, contact LeRobot maintainers on
            Discord ('https://discord.com/invite/s3KuuzsPFb') or open an issue on github.""",
            stacklevel=1,
        )
        if "main" not in branches:
            raise ValueError(f"Version 'main' not found on {repo_id}")
        return "main"
    else:
        return version


def _load_real_robot_hdf5(root, past_action_visible: bool = False, load_images: bool = True,
                          action_labels: str = "measured") -> datasets.Dataset:
    """Real-robot demos converted by itps/envs/real_robot/convert_cup_demos.py (one 10 Hz grid per demo).

    Built per episode -- nothing is shifted across episode boundaries. For a demo with T frames, row k (k < T-1):
        observation.state = [q[k], width[k]]          measured joint positions + measured gripper width (8,)
        action            = [q[k+1], width[k+1]]      ABSOLUTE next joints + next width (8,)
    The joint actions are made chunk-relative per window (q[k+1] - q[t] for the window's anchor t) in
    LeRobotDataset.__getitem__ when `action_anchor: chunk` -- that depends on the window, so it can't be stored.
    Images (uint8, N x 3 x H x W) are kept outside the HF dataset, keyed by policy input name
    ('observation.image.<cam>'), as `hf_dataset._images`.

    action_labels: "measured" (default) takes the action joints from obs/joint_pos, as above. "commanded" takes them
    from cmd/joint_pos -- the joint targets the robot was COMMANDED at each frame, added to a converted file by
    SimpleTrajectoryRecorder's scripts/cup_demos/build_cmd_labels.py: action = [q_cmd[k+1], width[k+1]], so the
    chunk-relative label is q_cmd[t+i] - q_meas[t]. The state (the model's input) and the gripper label stay measured.

    `root` is one converted file, or a LIST of them concatenated into a single dataset -- demo sets recorded
    separately (the base demos plus a perturbed set, say) with their episode and row indices renumbered to run
    continuously, so episode boundaries still hold and nothing is shifted across files. Sampling is then
    PROPORTIONAL to each file's row count, not balanced: a list widens the state coverage, it does not reweight
    it. The files must agree on `cameras`, since one image array per camera is concatenated across all of them.
    """
    import h5py
    import numpy as np

    if past_action_visible:
        raise NotImplementedError("past_action_visible is not supported for real_robot data")
    if action_labels not in ("measured", "commanded"):
        raise ValueError(f"action_labels must be 'measured' or 'commanded', got {action_labels!r}")

    # One file, or several concatenated. A str/Path is a single file; anything else is a sequence of them
    # (a hydra ListConfig is not a `list`, hence the test on the scalar types rather than on the sequence).
    roots = [root] if isinstance(root, (str, Path)) else [str(r) for r in root]

    states, actions, episode_indices, frame_indices, timestamps, global_indices = [], [], [], [], [], []
    cams, images = None, None
    ep_idx, global_idx = 0, 0          # both run across files, so episodes and rows stay globally unique
    for file_root in roots:
        with h5py.File(file_root, "r") as f:
            file_cams = f.attrs["cameras"].split(",")
            if cams is None:
                cams = file_cams
                images = {f"observation.image.{cam}": [] for cam in cams}
            elif file_cams != cams:
                raise ValueError(f"{file_root}: cameras {file_cams} != {cams} from {roots[0]}")
            demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
            for key in demo_keys:
                g = f["data"][key]
                q = g["obs/joint_pos"][:]           # (T, 7)
                w = g["obs/gripper_width"][:]       # (T,)
                n = len(q) - 1                      # rows that have a next frame
                if action_labels == "commanded":
                    if "cmd/joint_pos" not in g:
                        raise ValueError(f"{file_root}: {key} has no cmd/joint_pos -- action_labels: commanded "
                                         f"needs a file built by build_cmd_labels.py")
                    q_label = g["cmd/joint_pos"][:]  # (T, 7) commanded joint targets at the same frames
                    if q_label.shape != q.shape:
                        raise ValueError(f"{file_root}: {key} cmd/joint_pos {q_label.shape} != obs/joint_pos {q.shape}")
                else:
                    q_label = q
                states.append(np.concatenate([q[:n], w[:n, None]], axis=1).astype(np.float32))
                actions.append(np.concatenate([q_label[1:], w[1:, None]], axis=1).astype(np.float32))
                if load_images:
                    for cam in cams:
                        images[f"observation.image.{cam}"].append(g[f"obs/{cam}_image"][:n].transpose(0, 3, 1, 2))
                episode_indices.append(np.full(n, ep_idx, dtype=np.int64))
                frame_indices.append(np.arange(n, dtype=np.int64))
                timestamps.append(np.arange(n, dtype=np.float32) / 10.0)  # frames are on an exact 10 Hz grid
                global_indices.append(np.arange(global_idx, global_idx + n, dtype=np.int64))
                ep_idx += 1
                global_idx += n

    hf_dataset = datasets.Dataset.from_dict({
        "observation.state": np.concatenate(states, axis=0),
        "action": np.concatenate(actions, axis=0),
        "episode_index": np.concatenate(episode_indices, axis=0),
        "frame_index": np.concatenate(frame_indices, axis=0),
        "timestamp": np.concatenate(timestamps, axis=0),
        "index": np.concatenate(global_indices, axis=0),
    })
    hf_dataset._images = (
        {k: np.concatenate(v, axis=0) for k, v in images.items()} if load_images else None
    )
    return hf_dataset


def load_hf_dataset(repo_id: str, version: str, root: Path, split: str, goal_horizon: int=60, past_action_visible: bool=False, load_images: bool=True, action_labels: str = "measured") -> datasets.Dataset:
    """hf_dataset contains all the observations, states, actions, rewards, etc."""
    if action_labels != "measured" and not (root is not None and 'real_robot' in repo_id):
        raise ValueError(f"action_labels {action_labels!r} is only supported for real_robot data")
    if root is not None:
        if 'real_robot' in repo_id:  # real-robot demos from itps/envs/real_robot/convert_cup_demos.py
            hf_dataset = _load_real_robot_hdf5(root, past_action_visible=past_action_visible, load_images=load_images,
                                               action_labels=action_labels)
        elif 'robosuite' in repo_id:  # robosuite demos from collect_demos.py
            import h5py
            import numpy as np

            obs_states, images, actions, goals = [], [], [], []
            episode_indices, frame_indices, timestamps, global_indices = [], [], [], []
            global_idx = 0

            with h5py.File(root, 'r') as f:
                demo_keys = sorted(f['data'].keys(), key=lambda k: int(k.split('_')[1]))
                for ep_idx, key in enumerate(demo_keys):
                    dg = f['data'][key]
                    joint_pos   = dg['obs/joint_pos'][:]           # (T+1, 7)
                    agentview   = dg['obs/agentview_image'][:]     # (T+1, H, W, 3) uint8
                    delta_joint = dg['action/delta_joint'][:]      # (T, 8)
                    T = len(delta_joint)

                    # observation.state: absolute joint_pos + gripper command (= delta_joint[:, -1])
                    # Optionally append previous action for past_action_visible mode (8 → 16 dims)
                    obs_state = np.concatenate(
                        [joint_pos[:T], delta_joint[:, -1:]], axis=1
                    ).astype(np.float32)  # (T, 8)
                    if past_action_visible:
                        prev_action = np.zeros_like(delta_joint)   # (T, 8)
                        prev_action[1:] = delta_joint[:-1]
                        obs_state = np.concatenate([obs_state, prev_action], axis=1)  # (T, 16)

                    if load_images:
                        imgs = agentview[:T].transpose(0, 3, 1, 2)  # (T, 3, H, W) uint8
                        images.append(imgs)

                    goal_onehot = np.zeros(4, dtype=np.float32)
                    goal_onehot[int(dg.attrs['bin_idx'])] = 1.0

                    obs_states.append(obs_state)
                    actions.append(delta_joint.astype(np.float32))
                    goals.append(np.tile(goal_onehot, (T, 1)))
                    episode_indices.append(np.full(T, ep_idx, dtype=np.int64))
                    frame_indices.append(np.arange(T, dtype=np.int64))
                    timestamps.append(np.arange(T, dtype=np.float32) / 10.0)
                    global_indices.append(np.arange(global_idx, global_idx + T, dtype=np.int64))
                    global_idx += T

            data_dict = {
                'observation.state':           np.concatenate(obs_states, axis=0),
                'action':                      np.concatenate(actions, axis=0),
                'episode_goal':                np.concatenate(goals,     axis=0),
                'episode_index':               np.concatenate(episode_indices, axis=0),
                'frame_index':                 np.concatenate(frame_indices, axis=0),
                'timestamp':                   np.concatenate(timestamps, axis=0),
                'index':                       np.concatenate(global_indices, axis=0),
            }
            hf_dataset = datasets.Dataset.from_dict(data_dict)
            # Images stored separately to avoid PyArrow int32 offset overflow on large datasets.
            # Attached as hf_dataset._images (uint8, shape N x C x H x W); fetched by global index in __getitem__.
            if load_images:
                hf_dataset._images = np.concatenate(images, axis=0)  # (N, 3, H, W) uint8
            else:
                hf_dataset._images = None

        elif 'hdf5' in root or "maze" in root: # maze2d dataset
            import numpy as np
            saved_goals = None
            if 'hdf5' in root:
                import h5py
                with h5py.File(root, 'r') as hdf5_file:
                    # skip every 4th frame to match the original dataset
                    observations = np.array(hdf5_file['observations'])
                    timeouts = np.array(hdf5_file['timeouts'])
                if len(observations)>1000000:
                    state_index = 1000000
                else:
                    state_index = len(observations)
                observations = observations[:state_index][::4]
                timeouts = timeouts[:state_index-4][::4]

            else: #Otherwise preference dataset, don't downsample. Assume exact horizon length (Generated from rollouts)
                np_file = np.load(root)
                observations = np.array(np_file['observations'])
                timeouts = np.array(np_file['timeouts'])
                timeouts = timeouts[:len(observations)-1]
                saved_goals = np.array(np_file['goals']) if 'goals' in np_file else None

            def create_episode_and_frame_indices(timeouts, observations, goal_horizon):
                episode_endings = np.where(timeouts)[0]  # Indices where episodes end
                episode_lengths = np.diff(np.concatenate(([0], episode_endings + 1)))  # Lengths of episodes

                # Add the length of the last episode (from the last timeout to the end)
                last_episode_length = len(timeouts) - episode_endings[-1] - 1
                episode_lengths = np.append(episode_lengths, last_episode_length)

                #Recalculate episode endings from episode lengths (now including the last episode)
                episode_endings = np.cumsum(episode_lengths) - 1 
                # Generate episode indices by repeating the episode number for each episode length
                episode_index = np.repeat(np.arange(len(episode_lengths)), episode_lengths)
                # Generate frame indices by concatenating ranges for each episode, restarting from 0
                frame_index = np.concatenate([np.arange(length) for length in episode_lengths])
                index = np.arange(len(timeouts))

                # Set observation goal using 20 step horizon
                episode_end_per_step = episode_endings[episode_index]
                steps_to_end = episode_end_per_step-index
                goal_indices = np.where(steps_to_end <= goal_horizon, episode_end_per_step, index+goal_horizon)
                episode_goal = observations[goal_indices, :2]

                return episode_index, frame_index, index, episode_goal

            episode_index, frame_index, index, episode_goal = create_episode_and_frame_indices(timeouts, observations, goal_horizon)
            if saved_goals is not None:
                episode_goal = saved_goals[:-1, :2]
            state = observations[:-1, :2]
            action = observations[1:, :2]
            if 'hdf5' not in root:
                # Drop each episode's last row: `action` is a global shift, so its target is
                # the next episode's first observation. hdf5 demos chain continuously, so
                # they are excluded.
                keep = ~timeouts
                state, action, episode_goal = state[keep], action[keep], episode_goal[keep]
                episode_index, frame_index = episode_index[keep], frame_index[keep]
                index = np.arange(len(frame_index))
            data_dict = {
                'observation.state': state,
                'observation.environment_state': state,
                'action': action,
                'episode_index': episode_index,
                'frame_index': frame_index,
                'timestamp': np.copy(frame_index)/10.0,
                'index': index,
                'episode_goal': episode_goal,
            }
            hf_dataset = datasets.Dataset.from_dict(data_dict)

        elif 'npy' in root: # GMM datset
            import numpy as np
            observations = np.load(root)
            data_dict = {
                'observation.state': observations[:, 0][:, None],
                'observation.environment_state': observations[:, 0][:, None],
                'action': observations[:, 1:],
                'episode_index': np.arange(len(observations)),
                'frame_index': np.zeros(len(observations)),
                'timestamp': np.zeros(len(observations)),
                'index': np.arange(len(observations))
            }

            hf_dataset = datasets.Dataset.from_dict(data_dict)
        elif 'zarr' in root: # diffusion policy repo data format
            import numpy as np
            # Imported here, not at module scope: it pulls in zarr, which imports cupy, which
            # fails to load libcublasLt on some clusters. Only this branch needs it.
            from itps.common.datasets.push_dataset_to_hub._diffusion_policy_replay_buffer import (
                ReplayBuffer as DiffusionPolicyReplayBuffer,
            )

            def create_episode_and_frame_indices_from_episode_ends(episode_ends):
                episode_lengths = np.diff(np.concatenate(([0], episode_ends)))  # Lengths of episodes
                # Generate episode indices by repeating the episode number for each episode length
                episode_index = np.repeat(np.arange(len(episode_lengths)), episode_lengths)
                # Generate frame indices by concatenating ranges for each episode, restarting from 0
                frame_index = np.concatenate([np.arange(length) for length in episode_lengths])
                index = np.arange(episode_ends[-1])
                return episode_index, frame_index, index   

            zarr_data = DiffusionPolicyReplayBuffer.copy_from_path(zarr_path=root)
            action = zarr_data['action']
            state = zarr_data['state']
            episode_ends = zarr_data.meta['episode_ends']
            episode_index, frame_index, index = create_episode_and_frame_indices_from_episode_ends(episode_ends)
            data_dict = {
                'observation.state': state,
                'observation.environment_state': state,
                'action': action,
                'episode_index': episode_index,
                'frame_index': frame_index,
                'timestamp': np.copy(frame_index)/10.0,
                'index': index
            }
            hf_dataset = datasets.Dataset.from_dict(data_dict)

        else:
            hf_dataset = load_from_disk(str(Path(root) / repo_id / "train"))
            # TODO(rcadene): clean this which enables getting a subset of dataset
            if split != "train":
                if "%" in split:
                    raise NotImplementedError(f"We dont support splitting based on percentage for now ({split}).")
                match_from = re.search(r"train\[(\d+):\]", split)
                match_to = re.search(r"train\[:(\d+)\]", split)
                if match_from:
                    from_frame_index = int(match_from.group(1))
                    hf_dataset = hf_dataset.select(range(from_frame_index, len(hf_dataset)))
                elif match_to:
                    to_frame_index = int(match_to.group(1))
                    hf_dataset = hf_dataset.select(range(to_frame_index))
                else:
                    raise ValueError(
                        f'`split` ({split}) should either be "train", "train[INT:]", or "train[:INT]"'
                    )   
    else:
        safe_version = get_hf_dataset_safe_version(repo_id, version)
        hf_dataset = load_dataset(repo_id, revision=safe_version, split=split)

    hf_dataset.set_transform(hf_transform_to_torch)
    return hf_dataset


def load_episode_data_index(repo_id, version, root) -> dict[str, torch.Tensor]:
    """episode_data_index contains the range of indices for each episode

    Example:
    ```python
    from_id = episode_data_index["from"][episode_id].item()
    to_id = episode_data_index["to"][episode_id].item()
    episode_frames = [dataset[i] for i in range(from_id, to_id)]
    ```
    """
    if root is not None:
        path = Path(root) / repo_id / "meta_data" / "episode_data_index.safetensors"
    else:
        safe_version = get_hf_dataset_safe_version(repo_id, version)
        path = hf_hub_download(
            repo_id, "meta_data/episode_data_index.safetensors", repo_type="dataset", revision=safe_version
        )

    return load_file(path)


def load_stats(repo_id, version, root) -> dict[str, dict[str, torch.Tensor]]:
    """stats contains the statistics per modality computed over the full dataset, such as max, min, mean, std

    Example:
    ```python
    normalized_action = (action - stats["action"]["mean"]) / stats["action"]["std"]
    ```
    """
    if root is not None:
        path = Path(root) / repo_id / "meta_data" / "stats.safetensors"
    else:
        safe_version = get_hf_dataset_safe_version(repo_id, version)
        path = hf_hub_download(
            repo_id, "meta_data/stats.safetensors", repo_type="dataset", revision=safe_version
        )

    stats = load_file(path)
    return unflatten_dict(stats)


def load_info(repo_id, version, root) -> dict:
    """info contains useful information regarding the dataset that are not stored elsewhere

    Example:
    ```python
    print("frame per second used to collect the video", info["fps"])
    ```
    """
    if root is not None:
        path = Path(root) / repo_id / "meta_data" / "info.json"
    else:
        safe_version = get_hf_dataset_safe_version(repo_id, version)
        path = hf_hub_download(repo_id, "meta_data/info.json", repo_type="dataset", revision=safe_version)

    with open(path) as f:
        info = json.load(f)
    return info


def load_videos(repo_id, version, root) -> Path:
    if root is not None:
        path = Path(root) / repo_id / "videos"
    else:
        # TODO(rcadene): we download the whole repo here. see if we can avoid this
        safe_version = get_hf_dataset_safe_version(repo_id, version)
        repo_dir = snapshot_download(repo_id, repo_type="dataset", revision=safe_version)
        path = Path(repo_dir) / "videos"

    return path


def load_previous_and_future_frames(
    item: dict[str, torch.Tensor],
    hf_dataset: datasets.Dataset,
    episode_data_index: dict[str, torch.Tensor],
    delta_timestamps: dict[str, list[float]],
    tolerance_s: float,
) -> dict[torch.Tensor]:
    """
    Given a current item in the dataset containing a timestamp (e.g. 0.6 seconds), and a list of time differences of
    some modalities (e.g. delta_timestamps={"observation.image": [-0.8, -0.2, 0, 0.2]}), this function computes for each
    given modality (e.g. "observation.image") a list of query timestamps (e.g. [-0.2, 0.4, 0.6, 0.8]) and loads the closest
    frames in the dataset.

    Importantly, when no frame can be found around a query timestamp within a specified tolerance window, this function
    raises an AssertionError. When a timestamp is queried before the first available timestamp of the episode or after
    the last available timestamp, the violation of the tolerance doesnt raise an AssertionError, and the function
    populates a boolean array indicating which frames are outside of the episode range. For instance, this boolean array
    is useful during batched training to not supervise actions associated to timestamps coming after the end of the
    episode, or to pad the observations in a specific way. Note that by default the observation frames before the start
    of the episode are the same as the first frame of the episode.

    Parameters:
    - item (dict): A dictionary containing all the data related to a frame. It is the result of `dataset[idx]`. Each key
      corresponds to a different modality (e.g., "timestamp", "observation.image", "action").
    - hf_dataset (datasets.Dataset): A dictionary containing the full dataset. Each key corresponds to a different
      modality (e.g., "timestamp", "observation.image", "action").
    - episode_data_index (dict): A dictionary containing two keys ("from" and "to") associated to dataset indices.
      They indicate the start index and end index of each episode in the dataset.
    - delta_timestamps (dict): A dictionary containing lists of delta timestamps for each possible modality to be
      retrieved. These deltas are added to the item timestamp to form the query timestamps.
    - tolerance_s (float, optional): The tolerance level (in seconds) used to determine if a data point is close enough to the query
      timestamp by asserting `tol > difference`. It is suggested to set `tol` to a smaller value than the
      smallest expected inter-frame period, but large enough to account for jitter.

    Returns:
    - The same item with the queried frames for each modality specified in delta_timestamps, with an additional key for
      each modality (e.g. "observation.image_is_pad").

    Raises:
    - AssertionError: If any of the frames unexpectedly violate the tolerance level. This could indicate synchronization
      issues with timestamps during data collection.
    """
    # get indices of the frames associated to the episode, and their timestamps
    ep_id = item["episode_index"].item()
    ep_data_id_from = episode_data_index["from"][ep_id].item()
    ep_data_id_to = episode_data_index["to"][ep_id].item()
    ep_data_ids = torch.arange(ep_data_id_from, ep_data_id_to, 1)

    # load timestamps
    ep_timestamps = hf_dataset.select_columns("timestamp")[ep_data_id_from:ep_data_id_to]["timestamp"]
    ep_timestamps = torch.stack(ep_timestamps)

    # we make the assumption that the timestamps are sorted
    ep_first_ts = ep_timestamps[0]
    ep_last_ts = ep_timestamps[-1]
    current_ts = item["timestamp"].item()

    for key in delta_timestamps:
        # get timestamps used as query to retrieve data of previous/future frames
        delta_ts = delta_timestamps[key]
        query_ts = current_ts + torch.tensor(delta_ts)

        # compute distances between each query timestamp and all timestamps of all the frames belonging to the episode
        dist = torch.cdist(query_ts[:, None], ep_timestamps[:, None], p=1)
        min_, argmin_ = dist.min(1)

        # TODO(rcadene): synchronize timestamps + interpolation if needed

        is_pad = min_ > tolerance_s

        # check violated query timestamps are all outside the episode range
        assert ((query_ts[is_pad] < ep_first_ts) | (ep_last_ts < query_ts[is_pad])).all(), (
            f"One or several timestamps unexpectedly violate the tolerance ({min_} > {tolerance_s=}) inside episode range."
            "This might be due to synchronization issues with timestamps during data collection."
        )

        # get dataset indices corresponding to frames to be loaded
        data_ids = ep_data_ids[argmin_]

        # load frames modality
        item[key] = hf_dataset.select_columns(key)[data_ids][key]

        if isinstance(item[key][0], dict) and "path" in item[key][0]:
            # video mode where frame are expressed as dict of path and timestamp
            item[key] = item[key]
        else:
            item[key] = torch.stack(item[key])

        item[f"{key}_is_pad"] = is_pad

    return item


def calculate_episode_data_index(hf_dataset: datasets.Dataset) -> Dict[str, torch.Tensor]:
    """
    Calculate episode data index for the provided HuggingFace Dataset. Relies on episode_index column of hf_dataset.

    Parameters:
    - hf_dataset (datasets.Dataset): A HuggingFace dataset containing the episode index.

    Returns:
    - episode_data_index: A dictionary containing the data index for each episode. The dictionary has two keys:
        - "from": A tensor containing the starting index of each episode.
        - "to": A tensor containing the ending index of each episode.
    """
    episode_data_index = {"from": [], "to": []}

    current_episode = None
    """
    The episode_index is a list of integers, each representing the episode index of the corresponding example.
    For instance, the following is a valid episode_index:
      [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]

    Below, we iterate through the episode_index and populate the episode_data_index dictionary with the starting and
    ending index of each episode. For the episode_index above, the episode_data_index dictionary will look like this:
        {
            "from": [0, 3, 7],
            "to": [3, 7, 12]
        }
    """
    if len(hf_dataset) == 0:
        episode_data_index = {
            "from": torch.tensor([]),
            "to": torch.tensor([]),
        }
        return episode_data_index
    for idx, episode_idx in enumerate(hf_dataset["episode_index"]):
        if episode_idx != current_episode:
            # We encountered a new episode, so we append its starting location to the "from" list
            episode_data_index["from"].append(idx)
            # If this is not the first episode, we append the ending location of the previous episode to the "to" list
            if current_episode is not None:
                episode_data_index["to"].append(idx)
            # Let's keep track of the current episode index
            current_episode = episode_idx
        else:
            # We are still in the same episode, so there is nothing for us to do here
            pass
    # We have reached the end of the dataset, so we append the ending location of the last episode to the "to" list
    episode_data_index["to"].append(idx + 1)

    for k in ["from", "to"]:
        episode_data_index[k] = torch.tensor(episode_data_index[k])

    return episode_data_index


def reset_episode_index(hf_dataset: datasets.Dataset) -> datasets.Dataset:
    """Reset the `episode_index` of the provided HuggingFace Dataset.

    `episode_data_index` (and related functionality such as `load_previous_and_future_frames`) requires the
    `episode_index` to be sorted, continuous (1,1,1 and not 1,2,1) and start at 0.

    This brings the `episode_index` to the required format.
    """
    if len(hf_dataset) == 0:
        return hf_dataset
    unique_episode_idxs = torch.stack(hf_dataset["episode_index"]).unique().tolist()
    episode_idx_to_reset_idx_mapping = {
        ep_id: reset_ep_id for reset_ep_id, ep_id in enumerate(unique_episode_idxs)
    }

    def modify_ep_idx_func(example):
        example["episode_index"] = episode_idx_to_reset_idx_mapping[example["episode_index"].item()]
        return example

    hf_dataset = hf_dataset.map(modify_ep_idx_func)

    return hf_dataset


def cycle(iterable):
    """The equivalent of itertools.cycle, but safe for Pytorch dataloaders.

    See https://github.com/pytorch/pytorch/issues/23900 for information on why itertools.cycle is not safe.
    """
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)


def create_branch(repo_id, *, branch: str, repo_type: str | None = None):
    """Create a branch on a existing Hugging Face repo. Delete the branch if it already
    exists before creating it.
    """
    api = HfApi()

    branches = api.list_repo_refs(repo_id, repo_type=repo_type).branches
    refs = [branch.ref for branch in branches]
    ref = f"refs/heads/{branch}"
    if ref in refs:
        api.delete_branch(repo_id, repo_type=repo_type, branch=branch)

    api.create_branch(repo_id, repo_type=repo_type, branch=branch)


def create_lerobot_dataset_card(tags: list | None = None, text: str | None = None) -> DatasetCard:
    card = DatasetCard(DATASET_CARD_TEMPLATE)
    card.data.task_categories = ["robotics"]
    card.data.tags = ["LeRobot"]
    if tags is not None:
        card.data.tags += tags
    if text is not None:
        card.text += text
    return card

class PreferencePairDataset(torch.utils.data.Dataset):
    """One item per preference pair.

    Two modes, selected by `n_chunks`/`random_offset`:

    K = 1, no offset (the default, and every maze/GMM run): one `horizon`-length window at each
    episode start, assembled once and cached. Bit-identical to the original implementation.

    K > 1 or random_offset: the item is K CONSECUTIVE windows of `chunk_stride` rows starting at a
    shared offset s, stacked to (K, ...) per key. Needed when horizon << episode length -- on maze a
    64-step horizon was the whole episode, on the robot a 16-step horizon is 6% of one. s is drawn
    per __getitem__ and SHARED by winner and loser, so chunk k is the same wall-clock frame in both;
    that matters because the two trajectories are behaviourally identical before the branch, and
    aligned identical chunks cancel in the energy/error difference while misaligned ones do not.
    Caching is impossible in this mode (s is redrawn every call), which is also why it would be
    unaffordable: K windows of images per side.
    """

    def __init__(self, pos_ds, neg_ds, n_queries=None, n_chunks=1, chunk_stride=None,
                 random_offset=False, offset_mode=None):
        assert len(pos_ds) == len(neg_ds), \
            f"Positive ({len(pos_ds)}) and negative ({len(neg_ds)}) datasets must be same length."
        self.pos_ds = pos_ds
        self.neg_ds = neg_ds

        # ensure datasets have identical episode boundaries
        assert torch.equal(pos_ds.episode_data_index["from"], neg_ds.episode_data_index["from"])
        assert torch.equal(pos_ds.episode_data_index["to"], neg_ds.episode_data_index["to"])

        # start index of each episode (one entry per preference pair / "query")
        self.start_indices = pos_ds.episode_data_index["from"].clone()

        # Optionally cap how many preference pairs are used for training, to study how
        # DPO / energy-landscape finetuning behaves with less data. Keeps the first
        # `n_queries` pairs; None uses all. Slicing is clamp-safe if n_queries exceeds
        # the number of available pairs.
        if n_queries is not None:
            assert n_queries >= 1, f"n_queries must be >= 1, got {n_queries}"
            self.start_indices = self.start_indices[:n_queries]

        # expose episode boundaries in the same "dataset-level" convention
        # one dataset item == one episode start
        n = len(self.start_indices)
        self.episode_data_index = {
            "from": torch.arange(n, dtype=torch.long),
            "to": torch.arange(1, n + 1, dtype=torch.long),
        }

        self.n_chunks = int(n_chunks)
        self.chunk_stride = int(chunk_stride) if chunk_stride is not None else 0
        self.random_offset = bool(random_offset)
        # Where the shared offset s sits. None = the original behaviour (uniform over [0, max_offset]
        # if random_offset, else 0). "end" pins s = max_offset so the window ends on the episode's
        # last row; "alternate" picks 0 or max_offset per item, so half the comparisons include the
        # end of the trajectory and half the start.
        #
        # "past_end" draws s uniformly from [max_offset, max_offset + chunk_stride - 1], the ONLY
        # mode whose chunk start rows reach the final `chunk_stride` rows of the episode. Every other
        # mode caps the last chunk's row at `L - chunk_stride` (see max_offsets below), because
        # max_offset is defined as the largest s that keeps all K chunks fully in-episode. A behaviour
        # that happens in the last few frames -- the cup release -- therefore only ever lands in a
        # chunk's LATE steps, which is exactly the half of the horizon `n_action_steps` discards at
        # execution. Here it lands in the EARLY steps instead. The windows past the end are padded by
        # load_previous_and_future_frames, which takes the nearest in-episode frame, so the pad
        # repeats the episode's LAST frame (gripper open) rather than zeros, and flags it in
        # `<key>_is_pad`. At the extreme (s = max_offset + chunk_stride - 1) the last chunk's row is
        # exactly L - 1 and only 2 of its horizon steps are real, which is why s is sampled across the
        # range rather than pinned to it.
        assert offset_mode in (None, "start", "end", "alternate", "past_end"), \
            f"bad offset_mode {offset_mode!r}"
        self.offset_mode = offset_mode
        self._chunked = self.n_chunks > 1 or self.random_offset or offset_mode is not None

        if self._chunked:
            assert self.chunk_stride > 0, \
                "chunk_stride (the policy horizon) is required when n_chunks > 1 or random_offset"
            span = self.chunk_stride * self.n_chunks
            lengths = pos_ds.episode_data_index["to"] - pos_ds.episode_data_index["from"]
            self.max_offsets = (lengths[: len(self.start_indices)] - span).tolist()
            short = [i for i, m in enumerate(self.max_offsets) if m < 0]
            assert not short, (
                f"{len(short)} pair(s) have fewer than {span} rows, so {self.n_chunks} chunks of "
                f"{self.chunk_stride} do not fit; shortest is "
                f"{span + min(self.max_offsets)} rows. Lower n_chunks or regenerate the pairs."
            )
            self._items = None
            return

        # One item per pair, so the dataset is `n` windows total and they never change,
        # while the loader redraws batch_size of them every step. Assemble each once here:
        # load_previous_and_future_frames costs ~2.8 ms a call and otherwise dominates
        # tune_dataloading_s. Sound only while __getitem__ is deterministic, which rules
        # out per-call image augmentation.
        assert pos_ds.image_transforms is None and neg_ds.image_transforms is None, \
            "Cached items would freeze per-call image augmentation."
        self._items = []
        for s in self.start_indices:
            start_idx = int(s.item())

            pos_sample = self.pos_ds[start_idx]
            neg_sample = self.neg_ds[start_idx]

            # these should now always be aligned and at frame_index == 0
            if "episode_index" in pos_sample and "episode_index" in neg_sample:
                assert pos_sample["episode_index"].item() == neg_sample["episode_index"].item()
                assert pos_sample["frame_index"].item() == neg_sample["frame_index"].item()
                assert pos_sample["frame_index"].item() == 0, (
                    f"Expected only episode starts, got frame_index={pos_sample['frame_index'].item()}"
                )

            self._items.append({"pos": pos_sample, "neg": neg_sample})

    def __len__(self):
        # one item per episode, not per frame
        return len(self.start_indices)

    @staticmethod
    def _stack(samples):
        """K per-chunk sample dicts -> one dict of (K, ...) tensors."""
        return {k: torch.stack([smp[k] for smp in samples]) for k in samples[0]}

    def __getitem__(self, idx):
        if not self._chunked:
            return self._items[idx]
        start_idx = int(self.start_indices[idx].item())
        # torch's RNG is reseeded per DataLoader worker, so workers draw different offsets.
        max_off = self.max_offsets[idx]
        if self.offset_mode == "end":
            s = max_off
        elif self.offset_mode == "past_end":
            # [max_off, max_off + chunk_stride - 1]. The upper end puts the last chunk's row at
            # exactly L - 1, so no row ever crosses into the next episode.
            s = max_off + int(torch.randint(0, self.chunk_stride, (1,)).item())
        elif self.offset_mode == "alternate":
            s = max_off if int(torch.randint(0, 2, (1,)).item()) else 0
        elif self.offset_mode == "start":
            s = 0
        else:
            s = int(torch.randint(0, max_off + 1, (1,)).item()) if self.random_offset else 0
        pos, neg = [], []
        for k in range(self.n_chunks):
            row = start_idx + s + k * self.chunk_stride
            pos.append(self.pos_ds[row])
            neg.append(self.neg_ds[row])
        return {"pos": self._stack(pos), "neg": self._stack(neg)}


def concat_pairs_as_base(pos_ds, neg_ds, n_queries=None):
    """
    Pool the preference winners and losers into one dataset, for fine-tuning runs with no separate
    base dataset -- the preference samples themselves become the base distribution.

    `pos_ds` and `neg_ds` label their episodes identically, which is what pairs them off (see
    PreferencePairDataset). Pooled as-is, two rows would share an `episode_index`, and
    `load_previous_and_future_frames` resolves an episode by that value -- so every loser would load
    its winner's frames. The losers' episode indices are shifted past the winners' to keep them
    distinct. Both inputs are left untouched, since PreferencePairDataset reads them in the same run
    and depends on their labels agreeing.

    `n_queries` keeps only the first that many pairs, matching PreferencePairDataset's own cap, so the
    base distribution holds exactly the pairs the preference loss sees. The returned `stats` aggregate
    the full datasets regardless; they go unused when fine-tuning, where normalization comes from the
    pretrained checkpoint.
    """
    from itps.common.datasets.lerobot_dataset import LeRobotDataset

    if pos_ds._images is not None or neg_ds._images is not None:
        raise NotImplementedError(
            "Pooling preference pairs does not carry the separately stored image array "
            "(hf_dataset._images); state-based datasets only."
        )
    assert len(pos_ds) == len(neg_ds), \
        f"Positive ({len(pos_ds)}) and negative ({len(neg_ds)}) datasets must be same length."
    for key in ("from", "to"):
        assert torch.equal(pos_ds.episode_data_index[key], neg_ds.episode_data_index[key]), \
            f"Positive and negative datasets must share episode boundaries (differ in '{key}')."

    n_episodes = pos_ds.num_episodes if n_queries is None else min(n_queries, pos_ds.num_episodes)

    def rows(ds):
        """Raw (pre-torch-transform) columns of the first `n_episodes` episodes."""
        n_rows = int(ds.episode_data_index["to"][n_episodes - 1].item())
        return ds.hf_dataset.with_format(None)[:n_rows]

    pos_rows, neg_rows = rows(pos_ds), rows(neg_ds)
    data = {k: pos_rows[k] + neg_rows[k] for k in pos_rows}
    data["episode_index"] = pos_rows["episode_index"] + [e + n_episodes for e in neg_rows["episode_index"]]
    data["index"] = list(range(len(data["episode_index"])))

    hf_dataset = datasets.Dataset.from_dict(data)
    episode_data_index = calculate_episode_data_index(hf_dataset)
    hf_dataset.set_transform(hf_transform_to_torch)

    dataset = LeRobotDataset.from_preloaded(
        repo_id=pos_ds.repo_id,
        split=pos_ds.split,
        delta_timestamps=pos_ds.delta_timestamps,
        hf_dataset=hf_dataset,
        episode_data_index=episode_data_index,
        # No stats. They are only read to initialise a policy's normalisation
        # (train.py passes dataset_stats=None when finetuning, which is the only time
        # this function runs), so computing them here would be storing an unused value --
        # and aggregate_stats cannot do it anyway: the maze loader always emits an
        # `episode_goal` column, for which calc_stats_from_hf_dataset reports only
        # min/max, while aggregate_stats requires a "mean" for every key.
        stats=None,
        info=pos_ds.info,
        # Carried from the source so the pooled dataset reads items identically. `_images` is
        # None by the guard above. from_preloaded bypasses __init__, so these do not default
        # themselves.
        goal_horizon=pos_ds.goal_horizon,
        action_anchor=pos_ds.action_anchor,
        action_labels=pos_ds.action_labels,
        images=None,
    )
    return dataset
