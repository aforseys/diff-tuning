#!/usr/bin/env python
"""Build preference-pair hdf5s for the cup task from converted demo files.

Preference order is e3 > e2 > e1 (bottom > middle > top), so the WINNER is the higher `end`
index. Three ordered types per start: e3>e2, e3>e1, e2>e1.

Pairs are formed WITHIN a file and WITHIN a start: both source files reuse the labels
s1, s1_disc0..8, but the shifted set has the cup at a different physical position, so the same
label across files is NOT the same start.

Both sides of a pair are truncated to min(T+, T-) frames. PreferencePairDataset asserts the two
datasets have identical episode boundaries (utils.py:702-704), and the loader emits T-1 rows per
demo, so unequal lengths would fail outright. Nothing is lost: `s` is shared and bounded by the
shorter side, so the window never reached past min(T) regardless.

Held-out demos are reserved per (file, start, end) cell BEFORE any pair is formed, so no held-out
pair shares a trajectory with a training pair.

Output loads directly with LeRobotDataset(root=...) -- same group layout, same root attrs.
"""
import argparse, collections, json
from pathlib import Path

import h5py
import numpy as np

# Preference: higher `end` index is better (e3 = bottom = best).
RANK = {"e1": 0, "e2": 1, "e3": 2}
PER_DEMO = ["obs/joint_pos", "obs/gripper_width", "cmd/joint_pos", "cmd/plan_index",
            "obs/agent_image", "obs/wrist_image", "phase", "source_frame_index", "timestamps"]


def index_demos(sources):
    """[(file, key, start, end, T)] for every demo in every source file."""
    out = []
    for src in sources:
        with h5py.File(src, "r") as f:
            for key in f["data"]:
                g = f["data"][key]
                out.append((str(src), key, g.attrs["start"], g.attrs["end"],
                            g["obs/joint_pos"].shape[0]))
    return out


def make_pairs(demos, span, rng, holdout_per_cell):
    """(train_pairs, heldout_pairs); each pair is (winner, loser) demo records."""
    cells = collections.defaultdict(list)
    for d in demos:
        cells[(d[0], d[2], d[3])].append(d)        # (file, start, end)

    train_cells, held_cells = {}, {}
    for k, v in cells.items():
        v = list(v)
        rng.shuffle(v)
        held_cells[k], train_cells[k] = v[:holdout_per_cell], v[holdout_per_cell:]

    def build(cellmap):
        pairs = []
        starts = {(k[0], k[1]) for k in cellmap}
        for file_, start in sorted(starts):
            by_end = {e: cellmap.get((file_, start, e), []) for e in RANK}
            for hi, lo in (("e3", "e2"), ("e3", "e1"), ("e2", "e1")):
                for w in by_end[hi]:
                    for l in by_end[lo]:
                        if min(w[4], l[4]) - 1 >= span:   # loader drops one row per demo
                            pairs.append((w, l))
        return pairs

    return build(train_cells), build(held_cells)


def balanced_sample(pairs, n, rng):
    """Round-robin over (pair type, start, file) so no stratum dominates the first n."""
    groups = collections.defaultdict(list)
    for w, l in pairs:
        groups[(f"{w[3]}>{l[3]}", w[2], w[0])].append((w, l))
    for v in groups.values():
        rng.shuffle(v)
    keys = sorted(groups)
    rng.shuffle(keys)
    picked, i = [], 0
    while len(picked) < n:
        progressed = False
        for k in keys:
            if i < len(groups[k]):
                picked.append(groups[k][i])
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            raise SystemExit(f"only {len(picked)} pairs available, need {n}")
        i += 1
    return picked


def write_side(path, records, lengths, template_attrs):
    """One hdf5 holding `records` truncated to `lengths`, in the converted-demo layout."""
    with h5py.File(path, "w") as out:
        for k, v in template_attrs.items():
            out.attrs[k] = v
        data = out.create_group("data")
        handles = {}
        try:
            for i, ((src, key, start, end, _), T) in enumerate(zip(records, lengths, strict=True)):
                if src not in handles:
                    handles[src] = h5py.File(src, "r")
                g_in = handles[src]["data"][key]
                g_out = data.create_group(f"demo_{i}")
                for name in PER_DEMO:
                    if name not in g_in:
                        continue
                    ds = g_in[name]
                    g_out.create_dataset(name, data=ds[:T], compression=ds.compression,
                                         compression_opts=ds.compression_opts)
                for k, v in g_in.attrs.items():
                    g_out.attrs[k] = v
                g_out.attrs["source_demo"] = f"{Path(src).name}:{key}"
                g_out.attrs["pair_index"] = i
        finally:
            for h in handles.values():
                h.close()


def emit(pairs, out_dir, prefix, span):
    lengths = [min(w[4], l[4]) for w, l in pairs]
    with h5py.File(pairs[0][0][0], "r") as f:
        root_attrs = {k: v for k, v in f.attrs.items()}
    for side, recs in (("winners", [w for w, _ in pairs]), ("losers", [l for _, l in pairs])):
        p = out_dir / f"{prefix}_{side}.hdf5"
        write_side(p, recs, lengths, root_attrs)
        print(f"  {p.name:38s} {len(recs):4d} demos  {p.stat().st_size/2**30:5.2f} GB")
    manifest = [
        {"i": i, "type": f"{w[3]}>{l[3]}", "start": w[2], "file": Path(w[0]).name,
         "winner": w[1], "loser": l[1], "T": int(T), "max_s": int(T - 1 - span)}
        for i, ((w, l), T) in enumerate(zip(pairs, lengths, strict=True))
    ]
    (out_dir / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = collections.Counter(m["type"] for m in manifest)
    print(f"  types: {dict(counts)}   starts: {len({m['start'] for m in manifest})}"
          f"   max_s: {min(m['max_s'] for m in manifest)}-{max(m['max_s'] for m in manifest)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="cup_pref")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-heldout", type=int, default=100)
    ap.add_argument("--holdout-per-cell", type=int, default=3)
    ap.add_argument("--span", type=int, default=240, help="K*H rows a window needs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    demos = index_demos(args.sources)
    print(f"{len(demos)} demos over {len(args.sources)} file(s)")

    train_pool, held_pool = make_pairs(demos, args.span, rng, args.holdout_per_cell)
    print(f"pair pool: {len(train_pool)} train, {len(held_pool)} held-out")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("train:")
    emit(balanced_sample(train_pool, args.n_train, rng), out_dir, f"{args.prefix}_train", args.span)
    print("heldout:")
    emit(balanced_sample(held_pool, args.n_heldout, rng), out_dir, f"{args.prefix}_heldout", args.span)


if __name__ == "__main__":
    main()
