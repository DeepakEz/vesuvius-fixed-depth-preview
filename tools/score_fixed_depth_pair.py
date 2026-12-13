"""Score a full and compact ink calibration run on one aligned public fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, precision_recall_curve

from run_fixed_calibration_sweep import CALIBRATION_DEPTHS, TARGET_DEPTH


def score_strokes(scores, ink, scored, centreline):
    labels = ink[scored]
    values = scores[scored]
    precision, recall, cutoffs = precision_recall_curve(labels, values)
    eligible = np.flatnonzero((precision[:-1] >= 0.75) & (recall[:-1] > 0))
    report = {
        "average_precision": float(average_precision_score(labels, values)),
        "cutoff_at_75pct_pixel_precision": None,
        "realised_pixel_precision": None,
        "centreline_recall_within_two_pixels": None,
    }
    if not eligible.size:
        return report
    best = eligible[recall[eligible] == recall[eligible].max()][-1]
    threshold = cutoffs[best]
    marked = scored & (scores >= threshold)
    hits = ndimage.binary_dilation(marked, iterations=2)
    report.update(
        cutoff_at_75pct_pixel_precision=float(threshold),
        realised_pixel_precision=float(precision[best]),
        centreline_recall_within_two_pixels=float(hits[centreline].mean()),
    )
    return report


def score_pair(full, compact, valid, ink, supervised, centreline, seconds):
    a, image_a = full
    b, image_b = compact
    if any(item.shape != valid.shape for item in (a, b, image_a, image_b, ink, supervised, centreline)):
        raise ValueError("both arms and every label mask must share the render grid")
    if any(item.dtype != np.bool_ for item in (valid, ink, supervised, centreline)):
        raise ValueError("scoring masks must be boolean")
    scored = valid & supervised
    if not (ink & scored).any() or not (~ink & scored).any() or not centreline.any():
        raise ValueError("missing scored ink, background, or safe interior centreline")
    if (centreline & ~(ink & scored)).any():
        raise ValueError("centreline is outside supervised valid ink")
    if not (np.isfinite(a[valid]).all() and np.isfinite(b[valid]).all()):
        raise ValueError("non-finite score inside the valid render")
    if min(seconds) <= 0 or not np.isfinite(seconds).all():
        raise ValueError("invalid inference timing")

    a_top = a[valid] >= np.percentile(a[valid], 95)
    b_top = b[valid] >= np.percentile(b[valid], 95)
    jaccard = np.count_nonzero(a_top & b_top) / np.count_nonzero(a_top | b_top)
    absolute = np.abs(image_a[valid].astype(np.int16) - image_b[valid])
    p95_change = float(np.percentile(absolute, 95))
    baseline = score_strokes(a, ink, scored, centreline)
    candidate = score_strokes(b, ink, scored, centreline)
    ap_delta = candidate["average_precision"] - baseline["average_precision"]
    line_key = "centreline_recall_within_two_pixels"
    before, after = baseline[line_key], candidate[line_key]
    line_delta = None if before is None or after is None else after - before
    speedup = seconds[0] / seconds[1]
    return {
        "full": baseline,
        "compact": candidate,
        "labelled_pixels": int(scored.sum()),
        "labelled_ink_pixels": int((ink & scored).sum()),
        "centreline_pixels": int(centreline.sum()),
        "top_five_percent_jaccard": float(jaccard),
        "p95_abs_display_difference_out_of_255": p95_change,
        "average_precision_delta": ap_delta,
        "centreline_recall_delta": line_delta,
        "inference_seconds_full_compact": list(seconds),
        "inference_speedup": speedup,
        "numeric_gate_passed": bool(
            jaccard >= 0.95 and p95_change <= 8 and ap_delta >= -0.01
            and line_delta is not None and before > 0 and line_delta >= -0.03 and speedup >= 2
        ),
        "threshold_scope": "within-fixture oracle precision, for a paired comparison",
    }


def load_arm(winner, surface, expected_depths, maps, stats_path, valid, schedule):
    receipt = json.loads((maps / "sweep_schedule.json").read_text(encoding="utf-8"))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    expected_runs = sorted(set(expected_depths) | {TARGET_DEPTH})
    if (
        receipt["schedule"] != schedule or receipt["target_depth"] != TARGET_DEPTH
        or receipt["calibration_depths"] != expected_depths
        or sorted(receipt["inference_depths"]) != expected_runs
        or receipt["checked_model_map_count"] != 2 * len(winner.MODELS) * len(expected_runs)
        or stats["ensemble"]["depths"] != expected_depths
        or stats["surface"] != surface.name or stats["valid_px"] != int(valid.sum())
    ):
        raise ValueError(f"{schedule} receipts do not match the frozen surface and depth schedule")
    name = surface.stem
    scores = np.zeros(valid.shape, dtype=np.float32)
    for short, model in winner.MODELS:
        path = winner.map_path(str(maps), name, model, "reverse", TARGET_DEPTH)
        if path is None:
            raise FileNotFoundError(f"{schedule}: missing target map for {model}")
        layer = winner.read_map(path, valid.shape)
        info = stats["models"][short]
        if info["depths"] != expected_depths or not (np.isfinite(info["sd"]) and info["sd"] > 0):
            raise ValueError(f"{schedule}: invalid calibration for {model}")
        scores += (layer - info["mean"]) / info["sd"]
    scores /= len(winner.MODELS)
    ensemble = stats["ensemble"]
    image = winner.to8(scores, ensemble["p1"], ensemble["p99_5"], valid, "raw")
    return (scores, image), float(receipt["inference_wall_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference-script", "surface", "aligned-labels", "full-maps", "full-stats",
                "compact-maps", "compact-stats", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()

    import zarr
    from skimage.morphology import skeletonize

    from probe_sparse_depth_calibration import load_reference

    winner = load_reference(args.reference_script)
    stack = zarr.open_group(str(args.surface), mode="r")["0"]
    if stack.ndim != 3 or stack.shape[0] != 66:
        raise ValueError("expected the original 66-layer render")
    valid = np.empty(stack.shape[1:], dtype=bool)
    for row in range(0, stack.shape[1], 128):
        valid[row:row + 128] = (stack[:, row:row + 128] > 0).all(axis=0)
    with np.load(args.aligned_labels, allow_pickle=False) as source:
        ink, supervised = source["ink"], source["supervised"]
        registration = json.loads(source["registration"].item())
    if (any(mask.shape != valid.shape or mask.dtype != np.bool_ for mask in (ink, supervised))
            or (ink & ~supervised).any() or int(ink.sum()) != registration["ink_pixels"]
            or int(supervised.sum()) != registration["supervised_pixels"]):
        raise ValueError("labels must match the verified raw render grid and supervision mask")
    centreline = skeletonize(ink) & ndimage.binary_erosion(valid & supervised, iterations=2)

    full, seconds_full = load_arm(winner, args.surface, list(range(-15, 16)), args.full_maps,
                                  args.full_stats, valid, "full")
    compact, seconds_compact = load_arm(winner, args.surface, list(CALIBRATION_DEPTHS), args.compact_maps,
                                        args.compact_stats, valid, "compact")
    scores = score_pair(full, compact, valid, ink, supervised, centreline, (seconds_full, seconds_compact))
    scores["ct_registration"] = registration
    report = json.dumps(scores, indent=2)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
