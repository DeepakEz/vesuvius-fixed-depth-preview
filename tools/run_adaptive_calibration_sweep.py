"""Render one fixed target depth with weighted 8, 14 or 31-depth calibration."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import zarr

from probe_sparse_depth_calibration import (
    DEPTHS, LAYER_COUNTS, REFINED_DEPTHS, TARGET_DEPTH, fit_sparse, load_reference, top_five_jaccard,
)
from run_fixed_calibration_sweep import MODELS, exact_environment, expected_maps, run_until, write_exact_sweep


REFINED_HALF_LAYER_COUNTS = (3, 5, 5, 5, 5, 5, 6, 5, 5, 5, 5, 5, 3)
STABILITY_MINIMUM = 0.95
FULL_DEPTHS = tuple(range(-15, 16))


def score_target(winner, name, maps, valid, stats):
    score = np.zeros(valid.shape, dtype=np.float32)
    for short, model in winner.MODELS:
        path = winner.map_path(str(maps), name, model, "reverse", TARGET_DEPTH)
        if path is None:
            raise FileNotFoundError(f"missing target map for {model}")
        layer = winner.read_map(path, valid.shape)
        score += (layer - stats[short]["mean"]) / stats[short]["sd"]
    return score / len(winner.MODELS)


def assess_stability(samples, stats, leave_one_out):
    baseline = np.zeros_like(next(iter(samples.values())))
    alternatives = np.zeros((len(next(iter(leave_one_out.values()))), *baseline.shape), dtype=np.float32)
    for model, target in samples.items():
        baseline += (target - stats[model]["mean"]) / stats[model]["sd"]
        for array, (mean, sd) in zip(alternatives, leave_one_out[model], strict=True):
            array += (target - mean) / sd
    baseline /= len(samples)
    alternatives /= len(samples)
    if np.ptp(baseline) == 0:
        return None
    return min(top_five_jaccard(baseline, reduced) for reduced in alternatives)


def calibrate_adaptively(winner, surface, maps, acquire, name=None):
    """Pass acquire only newly requested depths and fit using those maps alone."""
    name = surface.stem if name is None else name
    stack = zarr.open_group(str(surface), mode="r")["0"]
    if stack.ndim != 3 or stack.shape[0] != 66:
        raise ValueError("expected a 66-layer surface render")
    valid = np.empty(stack.shape[1:], dtype=bool)
    for y in range(0, valid.shape[0], 128):
        valid[y:y + 128] = (stack[:, y:y + 128] > 0).all(axis=0)
    grid = np.zeros_like(valid)
    grid[4::8, 4::8] = True
    grid &= valid
    if not grid.any():
        raise ValueError("the surface has no valid calibration grid points")

    computed, summaries, stages = set(), {}, []
    for depths, weights in ((DEPTHS, LAYER_COUNTS), (REFINED_DEPTHS, REFINED_HALF_LAYER_COUNTS),
                            (FULL_DEPTHS, (1,) * len(FULL_DEPTHS))):
        pending = sorted((set(depths) | {TARGET_DEPTH}) - computed, key=lambda d: (d != TARGET_DEPTH, abs(d), d))
        acquire(pending)
        computed.update(pending)
        if not stages:
            target_samples = {}
            for short, model in winner.MODELS:
                path = winner.map_path(str(maps), name, model, "reverse", TARGET_DEPTH)
                if path is None:
                    raise FileNotFoundError(f"missing target map for {model}")
                target_samples[short] = winner.read_map(path, valid.shape)[grid]

        stats, stretch, _, leave_one_out = fit_sparse(winner, name, str(maps), valid, depths, weights, summaries)
        minimum = None if depths == FULL_DEPTHS else assess_stability(target_samples, stats, leave_one_out)
        stages.append({"calibration_depths": depths, "layer_weights": weights, "new_depths": pending,
                       "minimum_leave_one_out_jaccard": minimum})
        if depths == FULL_DEPTHS or (minimum is not None and minimum >= STABILITY_MINIMUM):
            break

    score = score_target(winner, name, maps, valid, stats)
    image = winner.to8(score, *stretch, valid, "raw")
    report = {
        "surface": name, "target_depth": TARGET_DEPTH, "valid_pixels": int(valid.sum()),
        "stability_minimum_jaccard": STABILITY_MINIMUM, "depth_runs": len(computed),
        "stages": stages, "stretch": stretch, "normalization": stats,
    }
    return report, image


def require_depths(maps, surface, depths, name=None):
    for path in expected_maps(surface, depths, name):
        file = maps / path
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_script", type=Path, help="Published ensemble_maps.py")
    parser.add_argument("surface", type=Path, help="66-layer render")
    parser.add_argument("output", type=Path, help="New output directory")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archived-maps", type=Path, help="Replay existing maps without inference")
    inputs.add_argument("--sweep-script", type=Path, help="Run the published inference script")
    parser.add_argument("--archive-prefix", help="Map name prefix if the archive renamed the surface")
    parser.add_argument("--orientation", choices=("reading", "raw"), default="reading")
    parser.add_argument("--time-cap-seconds", type=int, default=5400)
    args = parser.parse_args()
    if args.time_cap_seconds <= 0:
        parser.error("time cap must be positive")
    if args.archive_prefix is not None and (args.archived_maps is None or Path(args.archive_prefix).name != args.archive_prefix):
        parser.error("archive prefix must be a filename prefix for archived maps")
    if args.sweep_script is not None and (os.name != "posix" or not args.sweep_script.is_file()):
        parser.error("inference requires the published script in the Linux environment")

    winner = load_reference(args.reference_script.resolve())
    surface = args.surface.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    maps = args.archived_maps.resolve() if args.archived_maps is not None else args.output.resolve() / "maps"
    env = dict(os.environ, N_LAYERS="66", P_VILLA="1", P_HEC="1", MODELS=" ".join(MODELS))
    start = time.monotonic()
    if args.sweep_script is not None:
        stock = args.sweep_script.resolve()
        exact = args.output.resolve() / "control" / "exact_sweep.sh"
        write_exact_sweep(stock, exact)

    def acquire(depths):
        if args.sweep_script is not None:
            command = ["bash", str(exact), str(surface), str(maps)]
            run_until(command, exact_environment(env, stock, depths), start + args.time_cap_seconds)
        require_depths(maps, surface, depths, args.archive_prefix)

    report, image = calibrate_adaptively(winner, surface, maps, acquire, args.archive_prefix)
    report.update(archive_replay=args.archived_maps is not None, orientation=args.orientation,
                  wall_seconds=time.monotonic() - start)
    path = args.output / "ensemble_d+01.png"
    pixels = image[::-1, ::-1] if args.orientation == "reading" else image
    if not cv2.imwrite(str(path), np.ascontiguousarray(pixels)):
        raise IOError(f"could not write {path}")
    (args.output / "adaptive_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
