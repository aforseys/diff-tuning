#!/usr/bin/env python
"""Measure the two numbers a new task's preference setup needs, from converted demo file(s).

Reads ONLY the non-image datasets (joint_pos, gripper_width, phase) plus the per-demo attrs, so it
costs seconds on a multi-GB file and never has to leave the machine the data is on.

    python scripts/real_robot/measure_task_windows.py data/real_robot/reach_multi_shelf_cmd.hdf5

What it prints, and what each number sets:

  1. EPISODE LENGTHS, overall and per shelf -> gen_cup_pairs.py --span, and training.pref_n_chunks.
     A pair needs min(T+, T-) - 1 >= span rows or gen_cup_pairs drops it, and PreferencePairDataset
     asserts the same thing again at load. The table gives, for each candidate span, the share of
     ordered pairs that survive -- pick the largest span that keeps essentially all of them, then set
     pref_n_chunks = span / pref_chunk_stride. (Cup: span 240 = 15 x 16.)

  2. SHELF SEPARABILITY by frame window -> eval.branch_frame / branch_frame_end / pre_branch_end.
     A nearest-centroid classifier over each window: take every demo's action rows in [lo, lo+width),
     build one centroid per shelf, and classify each demo against them. Chance is 1/n_shelves. The
     eval's shelf-share metric is meaningless before this reads high, because a chunk sampled where
     the shelves are not yet distinguishable scores noise. Set branch_frame to the first window that
     reads ~100%, branch_frame_end to its end, and pre_branch_end to the last window still at chance.
     (Cup: 16-18% over 94-150, 67% over 150-166, 100% over 158-174 -> 158 / 174 / 150.)

  Leave-one-out: each demo is classified against centroids built WITHOUT it, so a shelf with few
  demos cannot score itself right by being its own centroid.
"""
import argparse
import collections

import h5py
import numpy as np


def load(sources):
    """[{end, T, joints (T, 7), width (T,), release_start}] -- no images read."""
    demos = []
    for src in sources:
        with h5py.File(src, "r") as f:
            names = f.attrs.get("phase_names", "")
            names = names.split(",") if isinstance(names, str) else []
            rel = names.index("release") if "release" in names else None
            for key in f["data"]:
                g = f["data"][key]
                joints = g["obs/joint_pos"][:]
                width = g["obs/gripper_width"][:]
                r0 = None
                if rel is not None and "phase" in g:
                    idx = np.nonzero(g["phase"][:] == rel)[0]
                    r0 = int(idx[0]) if len(idx) else None
                demos.append(dict(end=str(g.attrs["end"]), start=str(g.attrs["start"]),
                                  T=len(joints), joints=joints, width=width, release_start=r0))
    return demos


def report_lengths(demos, shelves, spans):
    print("\n=== 1. EPISODE LENGTHS ===")
    T = np.array([d["T"] for d in demos])
    print(f"{len(demos)} demos over {len(set(d['start'] for d in demos))} start(s); "
          f"T {T.min()}-{T.max()} (median {int(np.median(T))})")
    for s in shelves:
        t = np.array([d["T"] for d in demos if d["end"] == s])
        r = [d["release_start"] for d in demos if d["end"] == s and d["release_start"] is not None]
        extra = f"  release starts {min(r)}-{max(r)}" if r else ""
        print(f"  {s}: n={len(t):4d}  T {t.min()}-{t.max()}{extra}")

    # Ordered pairs, as gen_cup_pairs builds them: within a start, higher shelf beats lower.
    rank = {s: i for i, s in enumerate(shelves)}
    pairs = []
    by_cell = collections.defaultdict(list)
    for d in demos:
        by_cell[(d["start"], d["end"])].append(d)
    for start in sorted({d["start"] for d in demos}):
        for hi in shelves:
            for lo in shelves:
                if rank[lo] >= rank[hi]:
                    continue
                for w in by_cell.get((start, hi), []):
                    for l in by_cell.get((start, lo), []):
                        pairs.append(min(w["T"], l["T"]) - 1)   # loader drops one row per demo
    pairs = np.array(pairs)
    print(f"\n{len(pairs)} ordered pairs; min(T+,T-)-1 ranges {pairs.min()}-{pairs.max()}")
    print(f"{'span':>6} {'n_chunks @stride 16':>20} {'pairs that fit':>18}")
    for span in spans:
        fit = f"{(pairs >= span).sum()} / {len(pairs)} ({(pairs >= span).mean():.0%})"
        print(f"{span:>6} {span / 16:>20.4g} {fit:>18}")


def report_separability(demos, shelves, width, step, use_width):
    print(f"\n=== 2. SHELF SEPARABILITY (window {width} frames, step {step}, "
          f"chance {1/len(shelves):.0%}) ===")
    chan = "joints+width" if use_width else "joints"
    print(f"leave-one-out nearest centroid on {chan}\n")
    shortest = min(d["T"] for d in demos)
    print(f"{'window':>14} {'accuracy':>9}   per-shelf recall")
    for lo in range(0, shortest - width + 1, step):
        feats, labels = [], []
        for d in demos:
            a = d["joints"][lo:lo + width]
            if use_width:
                a = np.concatenate([a, d["width"][lo:lo + width, None]], axis=1)
            feats.append(a.ravel())
            labels.append(d["end"])
        X, y = np.stack(feats), np.array(labels)
        sums = {s: X[y == s].sum(0) for s in shelves}
        counts = {s: int((y == s).sum()) for s in shelves}
        correct, per = 0, collections.defaultdict(lambda: [0, 0])
        for i in range(len(X)):
            # centroids WITHOUT demo i, so it cannot be its own nearest centroid
            cents = []
            for s in shelves:
                n = counts[s] - (1 if y[i] == s else 0)
                if n <= 0:
                    cents.append(np.full_like(X[i], np.inf))
                    continue
                cents.append((sums[s] - (X[i] if y[i] == s else 0)) / n)
            pred = shelves[int(np.argmin([((X[i] - c) ** 2).mean() for c in cents]))]
            correct += pred == y[i]
            per[y[i]][1] += 1
            per[y[i]][0] += pred == y[i]
        rec = "  ".join(f"{s} {per[s][0] / per[s][1]:.0%}" if per[s][1] else f"{s} -" for s in shelves)
        print(f"{f'{lo}-{lo + width}':>14} {correct / len(X):>9.0%}   {rec}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="converted demo hdf5(s), e.g. reach_multi_shelf_cmd.hdf5")
    ap.add_argument("--window", type=int, default=16, help="classifier window, = policy horizon")
    ap.add_argument("--step", type=int, default=8, help="frames between reported windows")
    ap.add_argument("--spans", type=int, nargs="+", default=[80, 112, 144, 160, 192, 208, 240, 256])
    ap.add_argument("--no-width", action="store_true", help="classify on joints only")
    args = ap.parse_args()

    demos = load(args.sources)
    shelves = sorted({d["end"] for d in demos})
    print(f"shelves found: {shelves}")
    report_lengths(demos, shelves, args.spans)
    report_separability(demos, shelves, args.window, args.step, not args.no_width)


if __name__ == "__main__":
    main()
