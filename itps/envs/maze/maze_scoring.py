"""
Pygame-free maze trajectory scoring functions.

Shared between offline training evaluation (`eval_maze`, called repeatedly
during training and must not depend on pygame/MazeGUI) and preference-pair
generation (`extract_preference_pairs`, which does depend on MazeGUI for
GUI<->XY conversion but delegates scoring here).

All functions operate on trajectories in maze XY coordinate space (not GUI
pixel space) and take the raw boolean maze grid (True = wall) as an argument.
"""

import numpy as np


def maze_collision_steps(xy_traj, maze):
    """
    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    maze: 2D boolean array where True = wall
    Returns: (batch, steps) boolean array, True where that step is in a wall (or is NaN).
    `check_maze_collision` is this reduced over steps; kept separate so callers can ask WHERE
    along the horizon a trajectory leaves the free space.
    """
    batch_size, num_steps, _ = xy_traj.shape
    xy_flat = xy_traj.reshape(-1, 2)
    nan_mask = np.any(np.isnan(xy_flat), axis=1)
    xy_flat = np.nan_to_num(xy_flat, nan=0.0)
    xy_flat = np.clip(xy_flat, [0, 0], [maze.shape[0] - 1, maze.shape[1] - 1])
    mx = np.round(xy_flat[:, 0]).astype(int)
    my = np.round(xy_flat[:, 1]).astype(int)
    collisions = maze[mx, my].reshape(batch_size, num_steps)
    collisions |= nan_mask.reshape(batch_size, num_steps)
    return collisions


def check_maze_collision(xy_traj, maze):
    """
    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    maze: 2D boolean array where True = wall
    Returns: (batch,) boolean array, True if trajectory has any collision
    """
    return np.any(maze_collision_steps(xy_traj, maze), axis=1)


def score_center(xy_traj, maze):
    """
    Center preference -- 1 minus the trajectory's mean distance from the maze
    center, normalized by the farthest a trajectory can get from the center
    WITHOUT LEAVING THE FREE SPACE. Higher is better.

    Reads as: on average, how close to the center does this trajectory sit, as a
    fraction of the way out to the most off-center cell the maze allows.
    1.0 = parked on the center point; 0.0 = parked in the most distant free cell.

    The normalizer is the max over free cells, not the corner distance
    sqrt(x_center**2 + y_center**2) this used to divide by. Every maze here has a
    solid wall border, so the corner is unreachable and normalizing by it left the
    score with a floor it could never attain (0.205 on both sparse and large),
    compressing the whole range into the top two thirds of [0, 1].

    Both sparse and large give max_dist = 5.408 -- the free cell at (1, 1) -- against
    a corner distance of 6.801, so the new score is the old one stretched by
    6.801 / 5.408 = 1.2575 about the fixed point 1.0. That is a monotone affine map:
    every ranking, every minted pair and every win rate is unchanged, and because the
    factor is the same on both mazes a single rescaled
    DEFAULT_SCORE_THRESHOLDS['center_rate'] stays exact for both.

    DELIBERATELY NOT CLIPPED. A step inside a wall can exceed max_dist and score below
    0; clamping it to [0, 1] would make the map piecewise-constant there and break the
    exact affine equivalence above, which several suites depend on -- the pair sets used
    by maze_sparse_ft/ and maze_sparse_ft_distill/ keep colliding trajectories
    (the `nocoll` sets are the ones that drop them), so wall excursions really are
    present in the scored data. An out-of-range value is also the more honest report:
    the trajectory left the maze. Collisions are measured separately by
    `maze_collision_steps`.

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    maze: 2D boolean array where True = wall (shape AND free cells are both used)
    Returns: (batch,) float array
    """
    rows, cols = maze.shape
    x_center = (rows - 1) / 2.0
    y_center = (cols - 1) / 2.0
    free_x, free_y = np.nonzero(~maze)
    max_dist = np.sqrt((free_x - x_center) ** 2 + (free_y - y_center) ** 2).max()
    dx = xy_traj[:, :, 0] - x_center
    dy = xy_traj[:, :, 1] - y_center
    return (1 - np.sqrt(dx**2 + dy**2) / max_dist).mean(axis=1)


def score_bottom_half(xy_traj, maze):
    """
    Bottom-half preference — fraction of trajectory steps with x > x_mid
    (higher row index = bottom of maze). Higher is better.

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    maze: 2D boolean array (used only for its shape)
    Returns: (batch,) float array
    """
    rows, cols = maze.shape
    x_mid = (rows - 1) / 2.0
    return (xy_traj[:, :, 0] > x_mid).astype(float).mean(axis=1)


def score_bottom_depth(xy_traj, maze):
    """
    Continuous bottom preference -- mean normalized row position over all trajectory
    steps, 0 at the topmost FREE row and 1 at the bottommost. Higher is better.

    Reads as: on average, how far down the maze does this trajectory sit, as a
    percentage of the maze's traversable height.

    The normalizer spans the free rows, not the full grid height (rows - 1) this used
    to divide by. The wall border means rows 0 and `rows - 1` are unreachable, so the
    old score could never leave [0.125, 0.875] and "100% of the way down" was not a
    thing a policy could do. On the 9-row sparse and large mazes free rows run 1..7,
    so this is (row - 1) / 6 against the old row / 8: the old score stretched by
    8 / 6 = 4/3 about the fixed point 0.5. A monotone affine map, so rankings, minted
    pairs and win rates are unchanged, and DEFAULT_SCORE_THRESHOLDS is rescaled by the
    same factor so it gates the same comparisons.

    NOT CLIPPED, for the reason given in `score_center`: a step in the wall border scores
    just outside [0, 1], and clamping it would break the affine equivalence on the pair
    sets that keep collisions. The old `np.clip(row / (rows - 1), 0, 1)` could never fire,
    since row is already within [0, rows - 1], so dropping the clip changes nothing that
    the old metric did.

    `score_bottom_half` is the thresholded version of this, and it saturates in both
    directions: two trajectories that both hover just past x_mid tie at 1.0 even if one
    reaches the bottom row, while two that straddle x_mid by a hair score 1.0 and 0.0.
    Grading depth makes the score difference proportional to the actual difference in
    position, so "farther down, for longer" is rewarded monotonically.

    Its score differences therefore are not on the same scale as `score_bottom_half`'s
    and the preference threshold needs recalibrating -- `extract_preference_pairs`
    prints the number of pairs it minted, which is the number to tune against.

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    maze: 2D boolean array where True = wall (shape AND free rows are both used)
    Returns: (batch,) float array
    """
    free_rows = np.nonzero((~maze).any(axis=1))[0]
    top, bottom = free_rows.min(), free_rows.max()
    return ((xy_traj[:, :, 0] - top) / (bottom - top)).mean(axis=1)


def score_goal_dist(xy_traj, goal):
    """
    Distance from trajectory endpoint to a goal. Lower is better — callers
    that want a "higher is better" score should invert/normalize this
    themselves (see `extract_preference_pairs`'s `endpoint_distance` metric).

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    goal: (2,) array-like in maze coordinate space, broadcastable against
        `xy_traj[:, -1, :]` (so a per-trajectory (batch, 2) goal also works)
    Returns: (batch,) float array
    """
    goal = np.asarray(goal, dtype=float)
    return np.linalg.norm(xy_traj[:, -1, :] - goal, axis=1)


def score_goal_progress(xy_traj, goal, start, clip=True):
    """
    Percentage-to-goal — the fraction of the initial start->goal distance that
    the trajectory endpoint covered: (ref_dist - endpoint_dist) / ref_dist.
    1.0 means the endpoint reached the goal, 0 means it ended no closer than it
    started. Higher is better.

    By default (clip=True) negative progress (ending farther from the goal than
    it started) is clipped to 0 -- this is THE goal preference metric, used by
    `eval_maze` for `<metric>_pct_clipped`, by preference-pair selection, and by
    the energy-ranking eval scripts, so all three score `obs_goal_dist` /
    `finetune_goal_dist` identically under the same names. Pass clip=False for
    the raw signed value (`eval_maze`'s `<metric>_pct` diagnostic).

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    goal:  (2,) or (batch, 2) goal in maze coordinate space
    start: (2,) or (batch, 2) start position in maze coordinate space
        (ref_dist is measured from here to the goal, matching eval_maze's
        `ref_dist = ||goal - state||`)
    clip: clip negative progress to 0 (default True; the standard metric)
    Returns: (batch,) float array
    """
    goal = np.asarray(goal, dtype=float)
    start = np.asarray(start, dtype=float)
    endpoint_dist = score_goal_dist(xy_traj, goal)
    ref_dist = np.linalg.norm(goal - start, axis=-1)
    progress = (ref_dist - endpoint_dist) / ref_dist
    if clip:
        progress = np.clip(progress, 0, None)
    return progress


def score_goal_dist_relative(xy_traj, goal):
    """
    Endpoint distance to a goal, normalized by the WORST endpoint distance in the
    batch: `1 - dist / max(dist)`. Higher is better.

    This is the original `endpoint_distance` formula (see
    `extract_preference_pairs`), generalized to take an explicit goal instead of
    reading one from a human-drawn guide. It differs from `score_goal_progress`
    in two ways that matter for preference selection:

      - Normalizer. The yardstick is the worst of the batch's own endpoint
        distances, not the start->goal distance, so it is re-derived per trial
        from whatever the sampler produced rather than from task geometry.
      - No floor. Trajectories that ended FARTHER from the goal than they started
        stay ordered relative to each other, where `score_goal_progress` clips
        them all to 0 and makes them mutually untied. Pairs can therefore be
        minted inside the "moved away from the goal" region.

    Preference-generation only -- this is NOT an eval metric, and unlike
    `score_goal_progress` its value depends on the other trajectories in the
    batch, so it is not comparable across trials or against an eval log.

    xy_traj: (batch, steps, 2) numpy array in maze coordinate space
    goal: (2,) or (batch, 2) goal in maze coordinate space
    Returns: (batch,) float array
    """
    dists = score_goal_dist(xy_traj, goal)
    return 1.0 - dists / (dists.max() + 1e-6)


# Minimum |score_i - score_j| for a pair to count as an informative preference
# rather than a tie, per maze metric. Used by `extract_preference_pairs` to
# decide which pairs to mint as winner/loser training data. (The energy-ranking
# eval scripts instead throw out only exact ground-truth ties, via
# `preference_scoring.pairwise_win_rate`'s default tie_tol=0.)
DEFAULT_SCORE_THRESHOLDS = {
    'similarity_score': 0.5,
    'endpoint_distance': 0.3,
    'collision_rate': 0.9,
    # Was 0.2 under the old corner-distance normalizer; `score_center` now divides by the
    # max distance over FREE cells, which stretches every score difference by
    # 6.801 / 5.408 = 1.2575, so the same bar is 0.2 * 1.2575. It gates exactly the
    # comparisons 0.2 used to: the sparse pair sets on disk were minted at the old 0.2 and
    # re-minting at this value reproduces them cell for cell. (0.2-equivalent, not 0.3: center
    # scores cluster tightly, and the old 0.3 minted only 22 train / 12 test pairs on sparse
    # against 376 / 480 at 0.2, 2026-11-29.)
    'center_rate': 0.25149,
    'bottom_half_rate': 0.3,
    # The graded depth score is on a different scale from `bottom_half_rate`. Was 0.25 under
    # the old full-grid-height normalizer; `score_bottom_depth` now spans the free rows only,
    # stretching differences by 4/3, so the same bar is 0.25 * 4/3. The sparse pairs on disk
    # were generated at the old 0.25 (366 train / 354 test, 2026-11-29) and re-minting at this
    # value reproduces them.
    'bottom_depth_rate': 0.33333,
    'obs_goal_dist': 0.3,
    'finetune_goal_dist': 0.3,
    # Same 0.3 as `endpoint_distance`, whose formula this metric reuses -- but note
    # the two 0.3s gate different things. Here the bar is 0.3 * (worst endpoint
    # distance in the batch); for `finetune_goal_dist` it is 0.3 * (start->goal
    # distance). Only the second is a fixed function of the observation.
    'finetune_goal_dist_relative': 0.3,
}


def score_metric(metric, xy_traj, maze, start=None, obs_goal=None, fixed_goal=None):
    """Per-trajectory scores for one metric. Higher = more preferred.

    The goal metrics use the same percentage-to-goal calc as eval_maze
    (score_goal_progress): obs_goal_dist toward the per-obs goal-conditioned
    goal, finetune_goal_dist toward a fixed goal.

    This is the preference convention -- direction normalized so higher wins,
    matching how `extract_preference_pairs` labels pairs. It is deliberately NOT
    what `eval_maze` reports: there `collision_rate` is the fraction that DID
    collide, because that is the useful number to log.
    """
    if metric == 'collision_rate':
        return (~check_maze_collision(xy_traj, maze)).astype(float)
    elif metric == 'center_rate':
        return score_center(xy_traj, maze)
    elif metric == 'bottom_half_rate':
        return score_bottom_half(xy_traj, maze)
    elif metric == 'bottom_depth_rate':
        return score_bottom_depth(xy_traj, maze)
    elif metric == 'obs_goal_dist':
        assert obs_goal is not None, \
            "'obs_goal_dist' requires a goal-conditioned obs file (x,y,goal_x,goal_y)"
        assert start is not None, "'obs_goal_dist' requires the start position"
        return score_goal_progress(xy_traj, obs_goal, start)
    elif metric == 'finetune_goal_dist':
        assert fixed_goal is not None, \
            "'finetune_goal_dist' requires --goal (or eval.goal in the checkpoint config)"
        assert start is not None, "'finetune_goal_dist' requires the start position"
        return score_goal_progress(xy_traj, fixed_goal, start)
    else:
        raise NotImplementedError(f"Metric '{metric}' is not implemented.")
