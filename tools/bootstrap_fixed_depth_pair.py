"""Paired block bootstrap of the full and compact arms on one aligned fixture (descriptive).

Usage: bootstrap_fixed_depth_pair.py --reference-script ENSEMBLE_MAPS_PY --surface SURFACE.zarr
       --aligned-labels ALIGNED.npz --full-maps DIR --full-stats JSON --compact-maps DIR --compact-stats JSON
       --output OUT.json [--block-sizes 64 128 256] [--resamples 1000] [--seed 20261213]

The crop is cut into square blocks on its original grid. Each resample draws blocks with replacement, the same draw
for both arms, and turns the draw into per-pixel weights (how many times each pixel's block was drawn). Nothing is
moved or stacked, so the two-pixel stroke tolerance always looks at real neighbours:
- average precision uses the weights directly;
- the stroke cutoff is the highest weighted recall reaching 75% weighted pixel precision, as in score_fixed_depth_pair;
- a centreline pixel is a hit if any scored pixel within the scorer's two-pixel diamond reaches the cutoff, and hits
  are counted with the centreline pixel's weight.
With every weight equal to one this reproduces the whole-crop scores of score_fixed_depth_pair exactly; the tool
checks that before resampling. Resamples where a recall is undefined are counted and reported, not dropped silently.
Blocks share papyrus with their neighbours, so the intervals describe this crop only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, precision_recall_curve

from run_fixed_calibration_sweep import CALIBRATION_DEPTHS
from score_fixed_depth_pair import load_arm, score_strokes

KEY = "centreline_recall_within_two_pixels"


def neighbourhood_max(scores, scored):
    """Max score over scored pixels in the two-pixel diamond used by score_strokes' binary_dilation(iterations=2)."""
    diamond = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), 2)
    source = np.where(scored, scores, -np.inf)
    return ndimage.grey_dilation(source, footprint=diamond, mode="constant", cval=-np.inf)


def weighted_strokes(values, labels, weights, near_max, centre_weights):
    """AP and centreline recall for weighted scored pixels. Returns (ap, recall or nan)."""
    keep = weights > 0
    v, y, w = values[keep], labels[keep], weights[keep]
    if not y.any() or y.all():
        return np.nan, np.nan
    ap = float(average_precision_score(y, v, sample_weight=w))
    precision, recall, cutoffs = precision_recall_curve(y, v, sample_weight=w)
    eligible = np.flatnonzero((precision[:-1] >= 0.75) & (recall[:-1] > 0))
    total = centre_weights.sum()
    if not eligible.size or total <= 0:
        return ap, np.nan
    best = eligible[recall[eligible] == recall[eligible].max()][-1]
    hits = near_max >= cutoffs[best]
    return ap, float((centre_weights * hits).sum() / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("reference-script", "surface", "aligned-labels", "full-maps", "full-stats",
                "compact-maps", "compact-stats", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    import zarr
    from skimage.morphology import skeletonize

    from probe_sparse_depth_calibration import load_reference

    winner = load_reference(args.reference_script)
    stack = zarr.open_group(str(args.surface), mode="r")["0"]
    valid = np.empty(stack.shape[1:], dtype=bool)
    for row in range(0, stack.shape[1], 128):
        valid[row:row + 128] = (stack[:, row:row + 128] > 0).all(axis=0)
    with np.load(args.aligned_labels, allow_pickle=False) as source:
        ink, supervised = source["ink"], source["supervised"]
    scored = valid & supervised
    centreline = skeletonize(ink) & ndimage.binary_erosion(scored, iterations=2)
    (full, _), _ = load_arm(winner, args.surface, list(range(-15, 16)), args.full_maps, args.full_stats, valid, "full")
    (compact, _), _ = load_arm(winner, args.surface, list(CALIBRATION_DEPTHS), args.compact_maps,
                               args.compact_stats, valid, "compact")

    arms = {}
    for name, scores in (("full", full), ("compact", compact)):
        arms[name] = dict(values=scores[scored], near=neighbourhood_max(scores, scored)[centreline],
                          whole=score_strokes(scores, ink, scored, centreline))
    labels = ink[scored]
    rows, cols = np.nonzero(scored)
    crow, ccol = np.nonzero(centreline)

    # Exactness check: unit weights must give the whole-crop scorer's numbers.
    for name, arm in arms.items():
        ap, rec = weighted_strokes(arm["values"], labels, np.ones(labels.size), arm["near"], np.ones(crow.size))
        if not (np.isclose(ap, arm["whole"]["average_precision"], rtol=0, atol=1e-12)
                and np.isclose(rec, arm["whole"][KEY], rtol=0, atol=1e-12)):
            raise RuntimeError(f"{name}: unit weights do not reproduce the whole-crop scores ({ap}, {rec})")

    report = dict(method=__doc__.split("\n\n")[0], seed=args.seed, resamples=args.resamples,
                  whole_crop={n: dict(average_precision=a["whole"]["average_precision"], centreline_recall=a["whole"][KEY])
                              for n, a in arms.items()},
                  unit_weight_check="passed", block_sizes={})
    H, W = valid.shape
    for size in args.block_sizes:
        grid_w = -(-W // size)
        block_of = (rows // size) * grid_w + cols // size
        block_of_centre = (crow // size) * grid_w + ccol // size
        used = np.unique(block_of)
        index = np.full(-(-H // size) * grid_w, -1)
        index[used] = np.arange(used.size)
        pix, cen = index[block_of], index[block_of_centre]
        rng = np.random.default_rng(args.seed)
        out = np.full((args.resamples, 4), np.nan)
        for r in range(args.resamples):
            counts = np.bincount(rng.integers(0, used.size, used.size), minlength=used.size).astype(float)
            w, cw = counts[pix], counts[cen]
            for k, name in enumerate(("full", "compact")):
                out[r, 2 * k:2 * k + 2] = weighted_strokes(arms[name]["values"], labels, w, arms[name]["near"], cw)
        dap = out[:, 2] - out[:, 0]
        both = np.isfinite(out[:, 1]) & np.isfinite(out[:, 3])
        drec = out[both, 3] - out[both, 1]
        q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a.size else None
        report["block_sizes"][str(size)] = dict(
            blocks=int(used.size), ap_full_interval=q(out[np.isfinite(out[:, 0]), 0]),
            ap_delta_interval=q(dap[np.isfinite(dap)]), ap_delta_share_positive=float(np.mean(dap[np.isfinite(dap)] > 0)),
            recall_delta_interval=q(drec), recall_defined_resamples=int(both.sum()),
            recall_undefined_resamples=int((~both).sum()))
        print(size, json.dumps(report["block_sizes"][str(size)]), flush=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
