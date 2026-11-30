import sys
import os
import argparse
import json
import time
import numpy as np
import pygame
from collections import deque

from itps.envs.maze.interact_maze2d import MazeGUI
from itps.envs.maze.maze_maps import MAZE_MAPS
from itps.envs.maze.maze_scoring import (
    score_center,
    score_bottom_half,
    score_bottom_depth,
    score_goal_progress,
    score_goal_dist_relative,
    DEFAULT_SCORE_THRESHOLDS,
)


def pick_start_positions(maze_type='large', n_positions=None, savepath=None):
    """
    Display the maze and let the user click valid (non-collision) starting
    positions. Each accepted click is printed and saved.

    Controls
    --------
    Left-click  : accept position (skipped silently if in collision)
    U (undo)    : remove last accepted position
    Q / Enter   : finish and return

    Parameters
    ----------
    maze_type   : 'open' | 'sparse' | 'large'
    n_positions : stop automatically after this many valid picks (None = unlimited)
    savepath    : directory to save JSON file

    Returns
    -------
    list of [x, y] positions in maze XY space
    """
    env = MazeGUI(maze_type)
    pygame.font.init()
    font = pygame.font.SysFont(None, 30)
    positions = []
    running = True

    while running:
        mouse_pos = np.array(pygame.mouse.get_pos())
        mouse_xy = env.gui2xy(mouse_pos)
        in_collision = env.check_collision(mouse_xy.reshape(1, 1, 2))[0]

        env.draw_maze_background()

        for xy in positions:
            gui = env.xy2gui(np.array(xy))
            pygame.draw.circle(env.screen, env.GREEN, (int(gui[0]), int(gui[1])), 12)
            pygame.draw.circle(env.screen, (0, 180, 0), (int(gui[0]), int(gui[1])), 12, 2)

        cursor_color = (180, 180, 180) if in_collision else env.BLUE
        pygame.draw.circle(env.screen, cursor_color,
                           (int(mouse_pos[0]), int(mouse_pos[1])), 12)

        status = "COLLISION — move away" if in_collision else "valid"
        caption = (f"Picked: {len(positions)}"
                   + (f"/{n_positions}" if n_positions else "")
                   + f"   [{status}]   U=undo  Q=done")
        surf = font.render(caption, True, (30, 30, 30), (220, 220, 220))
        env.screen.blit(surf, (8, 8))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if in_collision:
                    print(f"  x ({mouse_xy[0]:.2f}, {mouse_xy[1]:.2f}) — in collision, skipped")
                else:
                    positions.append(mouse_xy.tolist())
                    print(f"  #{len(positions):02d}  xy = {mouse_xy.round(3).tolist()}")
                    if n_positions and len(positions) >= n_positions:
                        running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_RETURN, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_u and positions:
                    removed = positions.pop()
                    print(f"  removed {removed}")

        env.clock.tick(30)

    pygame.quit()

    print(f"\nCollected {len(positions)} start positions:")
    for i, p in enumerate(positions):
        print(f"  [{i:02d}]  {p}")

    filename = f"set_obs_{len(positions)}_" + time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(savepath, filename), "w") as f:
        json.dump(positions, f, indent=2)
    print(f"Saved to {os.path.join(savepath, filename)}")

    return positions


def _bfs_distance_map(maze, start_cell):
    """Return dict mapping (r, c) -> BFS path distance from start_cell."""
    rows, cols = maze.shape
    start = (int(start_cell[0]), int(start_cell[1]))
    dist_map = {start: 0}
    queue = deque([(start[0], start[1], 0)])
    while queue:
        r, c, d = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not maze[nr, nc] and (nr, nc) not in dist_map:
                dist_map[(nr, nc)] = d + 1
                queue.append((nr, nc, d + 1))
    return dist_map


def _build_candidate_pool(env, clearance=0.8, grid_spacing=0.1):
    """Precompute all positions on a fine grid that pass collision and clearance checks."""
    wall_cells = np.argwhere(env.maze).astype(float)
    xs = np.arange(0.0, env.maze.shape[0], grid_spacing)
    ys = np.arange(0.0, env.maze.shape[1], grid_spacing)
    grid = np.array([[x, y] for x in xs for y in ys])
    collisions = env.check_collision(grid.reshape(-1, 1, 2))
    grid = grid[~collisions]
    dists = np.min(np.linalg.norm(grid[:, None, :] - wall_cells[None, :, :], axis=2), axis=1)
    grid = grid[dists >= clearance]
    return grid


def _sample_free(env, rng, candidates, existing=None, min_sep=1.5):
    """Sample a position from the candidate pool, at least `min_sep` from all existing positions."""
    if existing is not None and len(existing) > 0:
        existing_arr = np.array(existing)
        dists = np.min(np.linalg.norm(candidates[:, None, :] - existing_arr[None, :, :], axis=2), axis=1)
        valid = candidates[dists >= min_sep]
    else:
        valid = candidates
    if len(valid) == 0:
        print(f"  Warning: no position found with min_sep={min_sep}, relaxing to min_sep=1.0")
        dists = np.min(np.linalg.norm(candidates[:, None, :] - existing_arr[None, :, :], axis=2), axis=1)
        valid = candidates[dists >= 1.0]
    if len(valid) == 0:
        print(f"  Warning: still no position found, using full candidate pool")
        valid = candidates
    return valid[rng.integers(len(valid))]


def generate_random_observations(maze_type='large', n=10, include_goals=False,
                                  min_goal_dist=5, max_goal_dist=7,
                                  savepath=None, seed=0, split=None):
    """
    Generate N random legal observations in the maze, optionally with goals.

    Parameters
    ----------
    maze_type      : 'open' | 'sparse' | 'large'
    n              : number of observations to generate
    include_goals  : if True, also generate a goal for each obs (each entry is [x, y, goal_x, goal_y])
    min_goal_dist  : minimum BFS path distance (in cells) from obs to goal (default 5)
    max_goal_dist  : maximum BFS path distance (in cells) from obs to goal (default 7)
    savepath       : directory to save JSON file
    seed           : random seed for reproducibility (default 0)
    split          : if provided (e.g. 0.8), fraction used for train; saves separate train/test files

    Returns
    -------
    list of [x, y] or [x, y, goal_x, goal_y], or (train_list, test_list) if split is set
    """
    env = MazeGUI(maze_type)
    rng = np.random.default_rng(seed)
    candidates = _build_candidate_pool(env)

    positions = []
    starts_so_far = []
    for _ in range(n):
        start = _sample_free(env, rng, candidates, existing=starts_so_far)
        starts_so_far.append(start)
        if include_goals:
            start_cell = tuple(np.round(start).astype(int))
            dist_map = _bfs_distance_map(env.maze, start_cell)
            for _ in range(10000):
                goal = _sample_free(env, rng, candidates)
                goal_cell = tuple(np.round(goal).astype(int))
                d = dist_map.get(goal_cell)
                if d is not None and min_goal_dist <= d <= max_goal_dist:
                    break
            else:
                print(f"  Warning: no goal found in path distance [{min_goal_dist}, {max_goal_dist}] from {start.tolist()}, using random free position")
                goal = _sample_free(env, rng, candidates)
            positions.append(start.tolist() + goal.tolist())
        else:
            positions.append(start.tolist())

    prefix = 'set_obs_gc' if include_goals else 'set_obs'
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if include_goals:
        base_filename = f"{prefix}_{n}_min{min_goal_dist}_max{max_goal_dist}_seed{seed}_{timestamp}"
    else:
        base_filename = f"{prefix}_{n}_seed{seed}_{timestamp}"

    if split is not None:
        rng.shuffle(positions)
        n_train = int(len(positions) * split)
        train, test = positions[:n_train], positions[n_train:]
        for subset, tag in [(train, 'train'), (test, 'test')]:
            fname = f"{base_filename}_{tag}"
            with open(os.path.join(savepath, fname), 'w') as f:
                json.dump(subset, f, indent=2)
            print(f"Saved {len(subset)} {tag} observations to {os.path.join(savepath, fname)}")
        return train, test
    else:
        with open(os.path.join(savepath, base_filename), 'w') as f:
            json.dump(positions, f, indent=2)
        print(f"Saved {n} observations{'  (with goals)' if include_goals else ''} to {os.path.join(savepath, base_filename)}")
        return positions


def visualize_observations(positions, maze_type='large'):
    """
    Visualize observation (and goal) positions on the maze.

    Parameters
    ----------
    positions  : list of [x, y] or [x, y, goal_x, goal_y]
    maze_type  : 'open' | 'sparse' | 'large'
    """
    env = MazeGUI(maze_type)
    pygame.font.init()
    font = pygame.font.SysFont(None, 28)
    has_goals = len(positions[0]) == 4
    running = True

    while running:
        env.draw_maze_background()

        for i, pos in enumerate(positions):
            start_gui = env.xy2gui(np.array(pos[:2]))
            pygame.draw.circle(env.screen, env.agent_color,
                               (int(start_gui[0]), int(start_gui[1])), 12)
            if has_goals:
                goal_gui = env.xy2gui(np.array(pos[2:]))
                pygame.draw.circle(env.screen, env.goal_color,
                                   (int(goal_gui[0]), int(goal_gui[1])), 12)
                pygame.draw.line(env.screen, (180, 180, 180),
                                 (int(start_gui[0]), int(start_gui[1])),
                                 (int(goal_gui[0]), int(goal_gui[1])), 1)

        caption = f"{len(positions)} obs" + (" + goals" if has_goals else "") + "   Q=quit"
        surf = font.render(caption, True, (30, 30, 30), (220, 220, 220))
        env.screen.blit(surf, (8, 8))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_RETURN, pygame.K_ESCAPE):
                    running = False
        env.clock.tick(30)

    pygame.quit()


def _subsample_xy_path(xy_points, threshold):
    """Greedy subsampling: keep a point only if it's >= threshold from the last kept point."""
    if len(xy_points) == 0:
        return np.array(xy_points)
    kept = [xy_points[0]]
    for pt in xy_points[1:]:
        if np.linalg.norm(np.array(pt) - np.array(kept[-1])) >= threshold:
            kept.append(pt)
    return np.array(kept)


def extract_preference_pairs(loadpath, savepath, maze_type='large', score_threshold=None, metric='similarity_score', metric_kwargs=None, viz=False, prefix=None, shuffle=False, shuffle_seed=None, drop_collisions=False):
    prefix = (prefix + '_' if prefix else '') + 'maze_' + time.strftime("%Y%m%d_%H%M%S")
    if shuffle:
        # Mark shuffled datasets in the filename so it's obvious a subset (e.g. an
        # n_queries cap) draws from a mix of observations rather than the first few.
        prefix += '_shuffled'
    if drop_collisions:
        # Same reason as _shuffled: the candidate pool is narrower than the trials file
        # implies, and nothing else in the filename records it.
        prefix += '_nocoll'

    if score_threshold is None:
        score_threshold = DEFAULT_SCORE_THRESHOLDS[metric]

    maze_env = MazeGUI(maze_type)
    metric_kwargs = metric_kwargs or {}

    pairs = []
    with open(loadpath, "r") as f:
        trials = [json.loads(line) for line in f]

    for trial in trials:
        # goal for gc policies: trial["obs"] is [x, y, goal_x, goal_y] in maze XY space
        trial_goal = trial["obs"][2:] if "obs" in trial and len(trial["obs"]) >= 4 else None

        if metric == 'similarity_score':
            guide = np.array(trial["guide"])
            if len(guide) == 0:
                continue
            pred_traj = np.asarray(trial["pred_traj"], dtype=float)
            samples, scores = maze_env.similarity_score(pred_traj, guide)
        elif metric == 'collision_rate':
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            collisions = maze_env.check_collision(xy_traj)
            scores = (~collisions).astype(float)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'center_rate':
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_center(xy_traj, maze_env.maze)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'bottom_half_rate':
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_bottom_half(xy_traj, maze_env.maze)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'bottom_depth_rate':
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_bottom_depth(xy_traj, maze_env.maze)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'obs_goal_dist':
            # Percentage-to-goal toward the trial's own (goal-conditioned) goal.
            # Same calc as eval_maze's obs_goal_dist_pct: (ref_dist - endpoint_dist)/ref_dist,
            # where ref_dist is the start->goal distance. Higher = endpoint got closer.
            assert trial_goal is not None, (
                "'obs_goal_dist' requires a goal-conditioned trial (trial['obs'] of length 4)"
            )
            start_xy = np.asarray(trial["obs"][:2], dtype=float)
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_goal_progress(xy_traj, trial_goal, start_xy)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'finetune_goal_dist':
            # Percentage-to-goal toward a fixed goal (metric_kwargs={'goal': [x, y]} in maze XY,
            # matching cfg.eval.goal). Same calc as eval_maze's finetune_goal_dist_pct.
            goal_xy = metric_kwargs.get("goal")
            assert goal_xy is not None, (
                "'finetune_goal_dist' requires metric_kwargs={'goal': [x, y]} (maze XY space)"
            )
            start_xy = np.asarray(trial["obs"][:2], dtype=float)
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_goal_progress(xy_traj, goal_xy, start_xy)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'finetune_goal_dist_relative':
            # The original `endpoint_distance` selection rule against the fixed eval
            # goal: 1 - dist/max(dist), normalized within the trial's own batch and
            # NOT clipped. Same goal source as 'finetune_goal_dist' (so eval, which
            # still reports finetune_goal_dist, is unchanged) -- only the selection
            # rule differs. Generate both from the same trials file to A/B the rule
            # with the candidate trajectories, starts and goal all held fixed.
            goal_xy = metric_kwargs.get("goal")
            assert goal_xy is not None, (
                "'finetune_goal_dist_relative' requires metric_kwargs={'goal': [x, y]} (maze XY space)"
            )
            xy_traj = np.array([[maze_env.gui2xy(p) for p in traj] for traj in trial["pred_traj"]])
            scores = score_goal_dist_relative(xy_traj, goal_xy)
            samples = np.asarray(trial["pred_traj"], dtype=float)
            guide = None
        elif metric == 'endpoint_distance':
            guide = np.array(trial["guide"])
            if len(guide) == 0:
                continue
            goal_gui = guide[0]  # GUI space, consistent with similarity_score
            pred_traj = np.asarray(trial["pred_traj"], dtype=float)  # (B, T, 2) GUI space
            dists = np.linalg.norm(pred_traj[:, -1, :] - goal_gui, axis=1)
            scores = 1.0 - dists / (dists.max() + 1e-6)  # closer endpoint = higher score
            samples = pred_traj
        else:
            raise NotImplementedError(f"Metric '{metric}' is not implemented.")

        # Candidates that hit a wall. `trial["collisions"]` is check_maze_collision over the
        # raw xy_pred at collection time -- the same definition eval_maze uses, computed before
        # the GUI integer rounding, so it is stricter than recomputing from `pred_traj` here.
        # NaN steps already count as collisions there.
        keep = None
        if drop_collisions:
            assert "collisions" in trial, (
                f"trial {trial.get('trial_idx')} has no 'collisions' field; it predates "
                "collision recording, so --drop-collisions cannot be applied to this file."
            )
            keep = ~np.asarray(trial["collisions"], dtype=bool)
            assert len(keep) == len(scores), (
                f"collisions has {len(keep)} entries for {len(scores)} candidates"
            )

        trial_pairs = []
        for i in range(len(scores)):
            if keep is not None and not keep[i]:
                continue
            for j in range(i + 1, len(scores)):
                if keep is not None and not keep[j]:
                    continue
                if abs(scores[i] - scores[j]) >= score_threshold:
                    winner, loser = (i, j) if scores[i] > scores[j] else (j, i)
                    trial_pairs.append({
                        "metric": metric,
                        "metric_kwargs": metric_kwargs,
                        "obs_idx": trial["trial_idx"],
                        "agent_pos": trial["agent_pos"],
                        "winner_traj": samples[winner].tolist(),
                        "loser_traj": samples[loser].tolist(),
                        "winner_score": float(scores[winner]),
                        "loser_score": float(scores[loser]),
                        **({"guide": guide.tolist()} if guide is not None else {}),
                        **({"goal": trial_goal} if trial_goal is not None else {}),
                    })
        pairs.extend(trial_pairs)

    print(f"Generated {len(pairs)} total preference pairs.")

    if viz and len(pairs) > 0:
        pair_idx = 0
        running = True
        while running and pair_idx < len(pairs):
            pair = pairs[pair_idx]
            print(f"Visualizing pair {pair_idx + 1}/{len(pairs)}")
            winner_traj = np.asarray(pair["winner_traj"], dtype=float)[None]
            loser_traj = np.asarray(pair["loser_traj"], dtype=float)[None]
            viz_traj = np.concatenate([winner_traj, loser_traj], axis=0)
            maze_env.draw_traj = np.asarray(pair["guide"], dtype=float) if "guide" in pair else []
            maze_env.agent_gui_pos = np.asarray(pair["agent_pos"], dtype=float)
            maze_env.update_screen(
                xy_pred=viz_traj,
                collisions=np.array([False, True]),
                keep_drawing=("guide" in pair),
                traj_in_gui_space=True,
            )
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        waiting = False
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_n:
                            pair_idx += 1
                            waiting = False
                        elif event.key == pygame.K_q:
                            waiting = False
                            running = False
                maze_env.clock.tick(10)
        pygame.quit()

    if not pairs:
        print("No pairs to save.")
        return []

    # Pairs are generated grouped by trial (all pairs from one observation are
    # contiguous). Optionally shuffle so that indexing a subset (e.g. an n_queries
    # cap, which keeps the first pairs) draws from a mix of observations. The
    # winners/losers arrays and _meta.json are all built from `pairs` below, so
    # shuffling the list here keeps them aligned.
    if shuffle:
        rng = np.random.default_rng(shuffle_seed)
        rng.shuffle(pairs)

    # Episode layout: ONE agent row + T trajectory rows. `load_hf_dataset` builds
    # action = observations[1:], and the t=-1 obs slot comes from clamping the
    # delta_timestamps query to the episode's first frame, so a single agent row already
    # yields obs.state == [agent, agent], exactly as a real episode-start frame does in
    # the base hdf5. The training window is then the sampled trajectory as drawn:
    #   [pred_traj[0], pred_traj[0], pred_traj[1] ... pred_traj[T-1]].
    #
    # Datasets generated before 2026-10 used TWO agent rows, which cost one step of phase:
    # an extra dwell frame at the start, and the trajectory's last waypoint never reached
    # the model -- including the endpoint the goal metrics (score_goal_dist /
    # score_goal_progress) ranked the pair on. Files written since carry n_agent_rows=1;
    # readers treat its absence as the old 2-row layout. The two are NOT comparable, so
    # pair and demo datasets must be regenerated together.
    #
    # This all assumes T == horizon - 1 (63), which holds because interact_maze2d sets
    # n_action_steps = horizon - n_obs_steps + 1 before collecting trials. If trials are
    # ever collected WITHOUT that override, T drops to the config default (8) and the
    # deviation stops being small: 1 lost waypoint of 8 instead of 63, 2 stall slots out
    # of 10 real ones, and ~54 of the 64 action slots become edge padding that the
    # preference branches of compute_loss do NOT mask (they pass mask=None). Check T in
    # the printout below before trusting a new pair set.
    T = len(pairs[0]['winner_traj'])
    N = len(pairs)
    winners = np.zeros((N, 1 + T, 2), dtype=np.float32)
    losers = np.zeros((N, 1 + T, 2), dtype=np.float32)
    has_goals = all('goal' in p for p in pairs)
    goals = np.zeros((N, 1 + T, 2), dtype=np.float32) if has_goals else None
    meta = []

    for i, pair in enumerate(pairs):
        agent_xy = maze_env.gui2xy(np.array(pair['agent_pos'], dtype=float))
        w_xy = np.array([maze_env.gui2xy(np.array(p, dtype=float))
                         for p in pair['winner_traj']], dtype=np.float32)
        l_xy = np.array([maze_env.gui2xy(np.array(p, dtype=float))
                         for p in pair['loser_traj']], dtype=np.float32)
        winners[i, 0] = agent_xy
        winners[i, 1:] = w_xy
        losers[i, 0] = agent_xy
        losers[i, 1:] = l_xy
        if has_goals:
            goals[i, :] = np.array(pair['goal'], dtype=np.float32)
        entry = {
            'obs_idx': pair['obs_idx'],
            'winner_score': float(pair['winner_score']),
            'loser_score': float(pair['loser_score']),
        }
        if 'guide' in pair:
            entry['guide'] = [maze_env.gui2xy(np.array(p, dtype=float)).tolist()
                              for p in pair['guide']]
        meta.append(entry)

    step_size = 1 + T
    timeouts = np.zeros(N * step_size, dtype=bool)
    timeouts[np.arange(1, N) * step_size - 1] = True

    assert np.all(losers[:, 0] == winners[:, 0])

    npz_extra = {"goals": goals.reshape(-1, 2)} if has_goals else {}
    np.savez(os.path.join(savepath, f"{prefix}_winners.npz"),
             observations=winners.reshape(-1, 2), timeouts=timeouts, **npz_extra)
    np.savez(os.path.join(savepath, f"{prefix}_losers.npz"),
             observations=losers.reshape(-1, 2), timeouts=timeouts, **npz_extra)
    with open(os.path.join(savepath, f"{prefix}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {N} pairs → {prefix}_{{winners,losers}}.npz + _meta.json")
    print(f"  observations shape: {winners.reshape(-1, 2).shape}  (N*(1+T)={N}*{step_size}, 2)")

    return pairs


def visualize_preference_pairs(winners_path, losers_path, meta_path=None, maze_type='large', goal=None):
    """
    Load saved preference pair .npz files and replay them in a pygame window.

    Winner trajectory is shown in full color; loser is tinted white (same as
    the collision rendering used elsewhere).  The guide sketch is drawn in gray
    when a meta .json file is provided.

    Controls: N = next pair,  P = previous pair,  Q / Esc = quit
    """
    winners_obs = np.load(winners_path)['observations']   # (N*(1+T), 2)
    losers_obs  = np.load(losers_path)['observations']

    meta = None
    if meta_path is not None:
        with open(meta_path) as f:
            meta = json.load(f)

    # Infer N and step_size (step_size = 1 agent row + T action steps). Pair sets written
    # before 2026-10 used two agent rows; this will mis-slice them by one frame.
    if meta is not None:
        N = len(meta)
        step_size = len(winners_obs) // N
    else:
        timeouts = np.load(winners_path)['timeouts']
        if timeouts.any():
            step_size = int(np.argmax(timeouts)) + 1
        else:
            step_size = len(winners_obs)   # single pair
        N = len(winners_obs) // step_size

    T = step_size - 1
    print(f"Loaded {N} pairs  (T={T} trajectory steps each)")

    winners_eps = winners_obs.reshape(N, step_size, 2)
    losers_eps  = losers_obs.reshape(N, step_size, 2)

    env = MazeGUI(maze_type)
    pygame.font.init()
    font = pygame.font.SysFont(None, 28)

    pair_idx = 0
    running  = True

    while running:
        pair_idx = max(0, min(pair_idx, N - 1))

        agent_xy    = winners_eps[pair_idx, 0]          # maze XY
        winner_traj = winners_eps[pair_idx, 1:]         # (T, 2) maze XY
        loser_traj  = losers_eps[pair_idx, 1:]          # (T, 2) maze XY

        env.agent_gui_pos = env.xy2gui(agent_xy)

        # Stack into (2, T, 2); winner first so it's drawn on top
        combined   = np.stack([loser_traj, winner_traj], axis=0)
        collisions = np.array([True, False])   # loser tinted, winner full color

        # Guide from meta (stored as XY, convert to GUI for draw_traj)
        goal_dist_winner = goal_dist_loser = None
        if meta is not None and meta[pair_idx].get('guide'):
            guide_xy = np.array(meta[pair_idx]['guide'])
            env.draw_traj = [env.xy2gui(p) for p in guide_xy]
            keep_drawing  = True
        else:
            env.draw_traj = []
            keep_drawing  = False

        # finetune_goal_dist: L2 from trajectory endpoint to goal (maze XY)
        # --goal takes priority (matches cfg.eval.goal exactly); falls back to guide endpoint
        if goal is not None:
            goal_xy = goal
            goal_dist_winner = float(np.linalg.norm(winner_traj[-1] - goal_xy))
            goal_dist_loser  = float(np.linalg.norm(loser_traj[-1]  - goal_xy))
            print(f"Pair {pair_idx + 1}/{N}  |  goal_dist  winner={goal_dist_winner:.4f}  loser={goal_dist_loser:.4f}  (eval goal)")
        elif meta is not None and meta[pair_idx].get('guide'):
            goal_xy = np.array(meta[pair_idx]['guide'])[-1]
            goal_dist_winner = float(np.linalg.norm(winner_traj[-1] - goal_xy))
            goal_dist_loser  = float(np.linalg.norm(loser_traj[-1]  - goal_xy))
            print(f"Pair {pair_idx + 1}/{N}  |  goal_dist  winner={goal_dist_winner:.4f}  loser={goal_dist_loser:.4f}  (guide endpoint)")

        env.update_screen(combined, collisions, keep_drawing=keep_drawing)

        # HUD
        caption = f"Pair {pair_idx + 1}/{N}"
        if meta is not None:
            caption += (f"  |  winner={meta[pair_idx]['winner_score']:.3f}"
                        f"  loser={meta[pair_idx]['loser_score']:.3f}")
        if goal_dist_winner is not None:
            caption += f"  |  goal_dist W={goal_dist_winner:.3f} L={goal_dist_loser:.3f}"
        caption += "   N=next  P=prev  Q=quit"
        surf = font.render(caption, True, (30, 30, 30), (220, 220, 220))
        env.screen.blit(surf, (8, 8))
        pygame.display.flip()

        # Block until a navigation key is pressed
        waiting = True
        while waiting and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_n:
                        pair_idx += 1
                        waiting = False
                    elif event.key == pygame.K_p:
                        pair_idx -= 1
                        waiting = False
                    elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                        waiting = running = False
            env.clock.tick(10)

    pygame.quit()


def extract_demo_dataset(loadpath, savepath, maze_type='large', step_threshold=0.15, prefix=None):
    """
    Convert saved trial JSONL into a demonstration dataset npz.

    Each trial's drawn guide is subsampled and prepended with the agent start
    position to form one training episode.

    Asserts all trials have a non-empty guide. Short guides are kept as-is.
    The output filename automatically contains 'maze' so the dataloader routes
    it through the correct npz branch.
    """
    file_prefix = (prefix + '_' if prefix else '') + 'maze_demos_' + time.strftime("%Y%m%d_%H%M%S")
    save_file = os.path.join(savepath, f"{file_prefix}.npz")
    assert 'maze' in os.path.basename(save_file), \
        f"Output filename must contain 'maze' for the dataloader; got '{os.path.basename(save_file)}'"

    maze_env = MazeGUI(maze_type)

    with open(loadpath, 'r') as f:
        trials = [json.loads(line) for line in f]

    for i, trial in enumerate(trials):
        assert len(trial.get('guide', [])) > 0, \
            f"Trial {i} (trial_idx={trial.get('trial_idx')}) has an empty guide — all trials must have a guide."

    episodes = []
    trial_goals = []
    for trial in trials:
        agent_xy = maze_env.gui2xy(np.array(trial['agent_pos'], dtype=float))
        guide_xy = np.array([maze_env.gui2xy(np.array(p, dtype=float)) for p in trial['guide']])
        subsampled = _subsample_xy_path(guide_xy, step_threshold)
        # One agent row, matching `extract_preference_pairs` -- the loader's t=-1 clamp
        # turns it into obs.state == [agent, agent], so the guide keeps all its points.
        episode = np.vstack([agent_xy[None], subsampled]).astype(np.float32)
        episodes.append(episode)
        goal = trial["obs"][2:] if "obs" in trial and len(trial["obs"]) >= 4 else None
        trial_goals.append(goal)

    has_goals = all(g is not None for g in trial_goals)
    assert has_goals or all(g is None for g in trial_goals), \
        "Inconsistent goals: some trials have goals and some do not."

    observations = np.concatenate(episodes, axis=0)
    ep_lengths = [len(ep) for ep in episodes]

    n_pairs = len(observations) - 1
    timeouts = np.zeros(n_pairs, dtype=bool)
    cumulative = 0
    for ep_len in ep_lengths[:-1]:
        cumulative += ep_len
        timeouts[cumulative - 1] = True

    npz_extra = {}
    if has_goals:
        goals = np.concatenate([
            np.tile(np.array(g, dtype=np.float32), (ep_len, 1))
            for g, ep_len in zip(trial_goals, ep_lengths)
        ], axis=0)
        npz_extra['goals'] = goals

    np.savez(save_file, observations=observations, timeouts=timeouts, **npz_extra)

    print(f"Saved {len(trials)} demo episodes → {save_file}")
    print(f"  observations: {observations.shape}")
    print(f"  ep lengths:   min={min(ep_lengths)}  max={max(ep_lengths)}  mean={np.mean(ep_lengths):.1f}")

    return trials


def visualize_postsampled(dataset_path, maze_type='large', n_episodes=20, seed=0):
    """
    Visualize post-downsampled dataset points on the maze.
    Loads via load_hf_dataset (applies 4x downsampling for hdf5) and scatter-plots
    each episode's observation.state points — showing actual sampled density.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import torch
    from itps.common.datasets.utils import load_hf_dataset

    maze = MAZE_MAPS[maze_type]
    rows, cols = maze.shape

    hf_dataset = load_hf_dataset('maze2d', 'v1.6', dataset_path, 'train')

    all_obs = torch.stack(hf_dataset['observation.state']).numpy()
    all_eps = torch.stack(hf_dataset['episode_index']).numpy()

    unique_eps = np.unique(all_eps)
    rng = np.random.default_rng(seed)
    if len(unique_eps) > n_episodes:
        unique_eps = rng.choice(unique_eps, size=n_episodes, replace=False)
        unique_eps.sort()

    fig, ax = plt.subplots(figsize=(max(6, cols), max(5, rows)))

    for r in range(rows):
        for c in range(cols):
            if maze[r, c]:
                ax.add_patch(patches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    facecolor='#333333', edgecolor='none'))

    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_eps)))
    for ep, color in zip(unique_eps, colors):
        traj = all_obs[all_eps == ep]
        ax.scatter(traj[:, 1], traj[:, 0], s=4, color=color, alpha=0.7)
        ax.plot(traj[0, 1], traj[0, 0], 'o', color=color, ms=6, zorder=5)
        ax.plot(traj[-1, 1], traj[-1, 0], 's', color=color, ms=6, zorder=5)

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_aspect('equal')
    ax.set_title(f"{len(unique_eps)} episodes from {os.path.basename(dataset_path)}  (○ start, □ end)")
    ax.set_xlabel("y (column)")
    ax.set_ylabel("x (row)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-mt', '--maze_type', default='large', type=str, help="Maze type: open | sparse | large")
    parser.add_argument('-s', '--savepath', type=str, default=None, help="Directory to save output files")
    parser.add_argument('--pick-obs', action='store_true', help="Manually pick start positions")
    parser.add_argument('--gen-obs', action='store_true', help="Generate random observations")
    parser.add_argument('--n-obs', type=int, default=10, help="Number of observations to generate")
    parser.add_argument('--include-goals', action='store_true', help="Generate goal for each observation")
    parser.add_argument('--min-goal-dist', type=int, default=5, help="Min BFS path distance (cells) from obs to goal")
    parser.add_argument('--max-goal-dist', type=int, default=7, help="Max BFS path distance (cells) from obs to goal")
    parser.add_argument('--viz-obs', action='store_true', help="Visualize observations from file")
    parser.add_argument('--obs-file', type=str, default=None, help="Path to obs JSON file for visualization")
    parser.add_argument('--gen-pref', action='store_true', help="Generate preference pairs from saved trials")
    parser.add_argument('-l', '--loadpath', type=str, default=None, help="Path to trials file for preference generation")
    parser.add_argument('--score-threshold', type=float, default=None, help="Score threshold for preference pairs (default: metric-specific)")
    parser.add_argument('--metric', type=str, default='similarity_score',
                        help="One of: similarity_score, endpoint_distance, collision_rate, "
                             "center_rate, bottom_half_rate, bottom_depth_rate, obs_goal_dist, finetune_goal_dist, "
                             "finetune_goal_dist_relative")
    parser.add_argument('--viz-pref', action='store_true', help="Visualize preference pairs during generation")
    parser.add_argument('--prefix', type=str, default=None, help="Optional prefix to prepend to output filenames")
    parser.add_argument('--shuffle', action='store_true', help="Shuffle saved preference pairs (adds '_shuffled' to the filename) so a subset isn't all from the same observations")
    parser.add_argument('--shuffle-seed', type=int, default=0, help="Seed for --shuffle, for reproducible shuffles (default: 0)")
    parser.add_argument('--drop-collisions', action='store_true', help="Exclude candidate trajectories that hit a wall before pairing (adds '_nocoll' to the filename), so no pair has a colliding winner OR loser")
    parser.add_argument('--seed', type=int, default=0, help="Random seed for reproducibility (used by --gen-obs)")
    parser.add_argument('--split', type=float, default=None, help="Train fraction for train/test split (e.g. 0.8 for 80/20)")
    parser.add_argument('--viz-pairs', action='store_true', help="Visualize saved preference pairs from .npz files")
    parser.add_argument('--winners-file', type=str, default=None, help="Path to winners .npz file")
    parser.add_argument('--losers-file', type=str, default=None, help="Path to losers .npz file")
    parser.add_argument('--meta-file', type=str, default=None, help="Path to meta .json file (optional, enables guide overlay)")
    parser.add_argument('--viz-postsampled', action='store_true', help="Visualize post-downsampled observation points from a dataset file")
    parser.add_argument('--dataset-file', type=str, default=None, help="Path to dataset file for --viz-postsampled")
    parser.add_argument('--n-episodes', type=int, default=20, help="Number of episodes to show in --viz-postsampled")
    parser.add_argument('--gen-demo', action='store_true', help="Generate demo dataset from saved trials")
    parser.add_argument('--step-threshold', type=float, default=0.15, help="Min distance between subsampled guide points (default: 0.15)")
    parser.add_argument('--goal', type=float, nargs=2, default=None, metavar=('X', 'Y'),
                        help="Fixed eval goal in maze XY space (matches cfg.eval.goal). "
                             "If omitted, falls back to the guide's last point.")
    args = parser.parse_args()

    if args.viz_postsampled:
        assert args.dataset_file is not None, "Pass --dataset-file to visualize"
        visualize_postsampled(
            dataset_path=args.dataset_file,
            maze_type=args.maze_type,
            n_episodes=args.n_episodes,
            seed=args.seed,
        )
        sys.exit(0)

    if args.viz_pairs:
        assert args.winners_file is not None and args.losers_file is not None, \
            "Pass --winners-file and --losers-file to visualize pairs"
        visualize_preference_pairs(
            winners_path=args.winners_file,
            losers_path=args.losers_file,
            meta_path=args.meta_file,
            maze_type=args.maze_type,
            goal=np.array(args.goal, dtype=np.float32) if args.goal is not None else None,
        )
        sys.exit(0)

    if args.pick_obs:
        positions = pick_start_positions(maze_type=args.maze_type, savepath=args.savepath)
        if args.viz_obs:
            visualize_observations(positions, maze_type=args.maze_type)
        sys.exit(0)

    if args.gen_obs:
        assert args.savepath is not None, "Pass --savepath to save generated observations"
        positions = generate_random_observations(
            maze_type=args.maze_type,
            n=args.n_obs,
            include_goals=args.include_goals,
            min_goal_dist=args.min_goal_dist if args.include_goals else None,
            max_goal_dist=args.max_goal_dist if args.include_goals else None,
            savepath=args.savepath,
            seed=args.seed,
            split=args.split,
        )
        if args.viz_obs:
            all_positions = positions[0] + positions[1] if args.split is not None else positions
            visualize_observations(all_positions, maze_type=args.maze_type)
        sys.exit(0)

    if args.viz_obs:
        assert args.obs_file is not None, "Pass --obs-file to visualize existing observations"
        with open(args.obs_file) as f:
            positions = json.load(f)
        visualize_observations(positions, maze_type=args.maze_type)
        sys.exit(0)

    if args.gen_demo:
        assert args.loadpath is not None, "Pass --loadpath to generate demo dataset"
        assert args.savepath is not None, "Pass --savepath to save demo dataset"
        extract_demo_dataset(
            loadpath=args.loadpath,
            savepath=args.savepath,
            maze_type=args.maze_type,
            step_threshold=args.step_threshold,
            prefix=args.prefix,
        )
        sys.exit(0)

    if args.gen_pref:
        assert args.loadpath is not None, "Pass --loadpath to generate preference pairs"
        extract_preference_pairs(
            loadpath=args.loadpath,
            savepath=args.savepath,
            maze_type=args.maze_type,
            score_threshold=args.score_threshold,
            metric=args.metric,
            metric_kwargs={'goal': args.goal} if args.goal is not None else None,
            viz=args.viz_pref,
            prefix=args.prefix,
            shuffle=args.shuffle,
            shuffle_seed=args.shuffle_seed,
            drop_collisions=args.drop_collisions,
        )
        sys.exit(0)
