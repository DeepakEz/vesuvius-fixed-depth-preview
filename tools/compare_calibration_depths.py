"""Compare display calibrations on the same cached target maps (no inference).

Usage: compare_calibration_depths.py --reference-script ENSEMBLE_MAPS_PY --surface SURFACE.zarr
       --aligned-labels ALIGNED.npz --maps FULL_SWEEP_MAP_DIR --work NEW_DIR --output OUT.json

FULL_SWEEP_MAP_DIR must hold maps for every depth from -15 to +15 (a completed full arm). The upstream ensemble is
run three times with --write-depths 1 and three calibration sets:
  single  : --stat-depths 1                      (only the target depth)
  compact : --stat-depths -15 -10 -5 0 5 10 15   (the release's seven depths)
  full    : --stat-depths -15 -14 ... 15          (all 31 depths, the reference)
Depths are passed as separate integers: Python 3.12 and 3.13 argparse reject the range form "-15..15" as a separate
argument after --stat-depths. Every arm scores the identical +1 target maps, so only the calibration differs. Reported per arm: labelled average
precision, centreline recall at 75% within-crop pixel precision, top-5% Jaccard and p95 8-bit display change against
the full calibration, per-model calibration (mean, sd), and per-block AP changes on 128 px blocks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from run_fixed_calibration_sweep import CALIBRATION_DEPTHS, TARGET_DEPTH
from score_fixed_depth_pair import score_strokes
from sklearn.metrics import average_precision_score

SETS = {"single": [str(TARGET_DEPTH)], "compact": [str(d) for d in CALIBRATION_DEPTHS],
        "full": [str(d) for d in range(-15, 16)]}


def arm_scores(winner, name, maps, stats, valid):
    scores = np.zeros(valid.shape, dtype=np.float32)
    for short, model in winner.MODELS:
        path = winner.map_path(str(maps), name, model, "reverse", TARGET_DEPTH)
        if path is None:
            raise FileNotFoundError(f"missing target map for {model}")
        info = stats["models"][short]
        scores += (winner.read_map(path, valid.shape) - info["mean"]) / info["sd"]
    scores /= len(winner.MODELS)
    ens = stats["ensemble"]
    return scores, winner.to8(scores, ens["p1"], ens["p99_5"], valid, "raw")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("reference-script", "surface", "aligned-labels", "maps", "work", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()

    import zarr
    from skimage.morphology import skeletonize

    from probe_sparse_depth_calibration import load_reference

    args.work.mkdir(parents=True, exist_ok=False)
    winner = load_reference(args.reference_script)
    name = args.surface.stem
    stack = zarr.open_group(str(args.surface), mode="r")["0"]
    valid = np.empty(stack.shape[1:], dtype=bool)
    for row in range(0, stack.shape[1], 128):
        valid[row:row + 128] = (stack[:, row:row + 128] > 0).all(axis=0)
    with np.load(args.aligned_labels, allow_pickle=False) as source:
        ink, supervised = source["ink"], source["supervised"]
    scored = valid & supervised
    centreline = skeletonize(ink) & ndimage.binary_erosion(scored, iterations=2)

    arms = {}
    for arm, depths in SETS.items():
        out = args.work / arm
        subprocess.run([sys.executable, str(args.reference_script), "--surface", str(args.surface),
                        "--maps", str(args.maps), "--out", str(out), "--stat-depths", *depths,
                        "--write-depths", str(TARGET_DEPTH), "--orientation", "raw"],
                       check=True, stdout=subprocess.DEVNULL)
        stats = json.loads((out / f"{name}__stats.json").read_text(encoding="utf-8"))
        arms[arm] = (*arm_scores(winner, name, args.maps, stats, valid), stats)

    ref_scores, ref_image, _ = arms["full"]
    ref_top = ref_scores[valid] >= np.percentile(ref_scores[valid], 95)
    size = 128
    report = dict(fixture=name, maps="identical cached +1 target maps for every arm; calibration only differs", arms={})
    for arm, (scores, image, stats) in arms.items():
        top = scores[valid] >= np.percentile(scores[valid], 95)
        change = np.abs(image[valid].astype(np.int16) - ref_image[valid])
        strokes = score_strokes(scores, ink, scored, centreline)
        blocks = []
        for y in range(0, valid.shape[0], size):
            for x in range(0, valid.shape[1], size):
                s = scored[y:y + size, x:x + size]
                lab = ink[y:y + size, x:x + size][s]
                if lab.any() and not lab.all() and lab.sum() >= 200:
                    blocks.append(average_precision_score(lab, scores[y:y + size, x:x + size][s])
                                  - average_precision_score(lab, ref_scores[y:y + size, x:x + size][s]))
        blocks = np.array(blocks)
        report["arms"][arm] = dict(
            stat_depths=stats["ensemble"]["depths"],
            average_precision=strokes["average_precision"],
            centreline_recall=strokes["centreline_recall_within_two_pixels"],
            top_five_percent_jaccard_vs_full=float(np.count_nonzero(top & ref_top) / np.count_nonzero(top | ref_top)),
            p95_display_change_vs_full=float(np.percentile(change, 95)),
            max_display_change_vs_full=int(change.max()),
            display_stretch=[stats["ensemble"]["p1"], stats["ensemble"]["p99_5"]],
            models={short: dict(mean=stats["models"][short]["mean"], sd=stats["models"][short]["sd"])
                    for short, _ in winner.MODELS},
            block_ap_change_vs_full=dict(blocks=int(blocks.size), min=float(blocks.min()), max=float(blocks.max()),
                                         worse_than_minus_0_02=int((blocks < -0.02).sum())))
    text = json.dumps(report, indent=2)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
