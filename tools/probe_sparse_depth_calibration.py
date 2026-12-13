"""Replay a seven-depth calibration on a public PHerc 0343 sweep archive."""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import zarr


DEPTHS = (-15, -10, -5, 0, 5, 10, 15)
TARGET_DEPTH = 1
LAYER_COUNTS = (3, 5, 5, 5, 5, 5, 3)
REFINED_DEPTHS = (-15, -13, -10, -8, -5, -3, 0, 3, 5, 8, 10, 13, 15)


def load_reference(path):
    spec = importlib.util.spec_from_file_location("winner_ensemble_maps", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_sparse(winner, name, maps, valid, depths, depth_weights, summaries=None):
    if summaries is None:
        summaries = {}
    grid = np.zeros_like(valid)
    grid[4::8, 4::8] = True
    grid &= valid
    stats, leave_one_out, ensemble_grid = {}, {}, None
    for short, model in winner.MODELS:
        counts, sums, squares, samples = [], [], [], []
        for depth, weight in zip(depths, depth_weights, strict=True):
            key = (short, depth)
            if key not in summaries:
                path = winner.map_path(maps, name, model, "reverse", depth)
                if path is None:
                    raise FileNotFoundError(f"missing {model}, depth {depth}")
                layer = winner.read_map(path, valid.shape)
                values = layer[valid]
                summaries[key] = (values.size, float(values.sum(dtype=np.float64)),
                                  float(np.square(values, dtype=np.float64).sum()), layer[grid])
            n, first, second, sample = summaries[key]
            counts.append(weight * n)
            sums.append(weight * first)
            squares.append(weight * second)
            samples.append(sample)
        count, total, squared = sum(counts), sum(sums), sum(squares)
        mean = total / count
        sd = float(np.sqrt(max(squared / count - mean * mean, 0)) + 1e-6)
        stats[short] = {"mean": mean, "sd": sd}
        leave_one_out[short] = []
        for n, first, second in zip(counts, sums, squares, strict=True):
            reduced_mean = (total - first) / (count - n)
            reduced_sd = np.sqrt(max((squared - second) / (count - n) - reduced_mean**2, 0)) + 1e-6
            leave_one_out[short].append((reduced_mean, reduced_sd))
        scores = (np.stack(samples) - mean) / sd
        ensemble_grid = scores if ensemble_grid is None else ensemble_grid + scores
    ensemble_grid /= len(winner.MODELS)
    represented = np.repeat(ensemble_grid, depth_weights, axis=0)
    return stats, np.percentile(represented, [1, 99.5]).tolist(), grid, leave_one_out


def target_maps(winner, name, maps, valid, full, sparse, grid, leave_one_out):
    baseline = np.zeros(valid.shape, dtype=np.float32)
    candidate = np.zeros_like(baseline)
    sensitivity = np.zeros((len(next(iter(leave_one_out.values()))), int(grid.sum())), dtype=np.float32)
    for short, model in winner.MODELS:
        path = winner.map_path(maps, name, model, "reverse", TARGET_DEPTH)
        result = winner.read_map(path, valid.shape)
        baseline += (result - full[short]["mean"]) / full[short]["sd"]
        candidate += (result - sparse[short]["mean"]) / sparse[short]["sd"]
        subsample = result[grid]
        for scoring, (mean, sd) in zip(sensitivity, leave_one_out[short], strict=True):
            scoring += (subsample - mean) / sd
    return baseline / len(winner.MODELS), candidate / len(winner.MODELS), sensitivity / len(winner.MODELS)


def top_five_jaccard(a, b):
    a = a >= np.percentile(a, 95)
    b = b >= np.percentile(b, 95)
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def select_spatial_cores(valid):
    # Use only CT render validity and take one 128-pixel core per occupied stratum.
    rows, cols = np.where(valid)
    row_edges = np.linspace(rows.min(), rows.max() + 1, 5, dtype=int)
    col_edges = np.linspace(cols.min(), cols.max() + 1, 5, dtype=int)
    weights = np.zeros(valid.shape, dtype=np.float32)
    cores = []
    for r0, r1 in zip(row_edges[:-1], row_edges[1:], strict=True):
        for c0, c1 in zip(col_edges[:-1], col_edges[1:], strict=True):
            region = valid[r0:r1, c0:c1]
            rr, cc = np.where(region)
            if not rr.size:
                continue
            closest = np.argmin((rr - region.shape[0] / 2)**2 + (cc - region.shape[1] / 2)**2)
            length = np.minimum((128, 128), region.shape)
            start_y, start_x = np.clip((rr[closest], cc[closest]) - length // 2, 0, np.array(region.shape) - length)
            end_y, end_x = (start_y, start_x) + length
            selection = (slice(r0 + start_y, r0 + end_y), slice(c0 + start_x, c0 + end_x))
            core = valid[selection]
            weights[selection] = core * (rr.size / core.sum())
            cores.append([int(r0 + start_y), int(c0 + start_x), int(length[0]), int(length[1])])
    return weights, cores


def weighted_percentile(values, weights, quantiles):
    order = np.argsort(values)
    weights = weights[order]
    fraction = (np.cumsum(weights, dtype=np.float64) - weights / 2) / weights.sum(dtype=np.float64)
    return np.interp(quantiles, fraction, values[order]).tolist()


def fit_spatial(winner, name, maps, valid):
    weights, cores = select_spatial_cores(valid)
    mask = weights > 0
    grid = np.zeros_like(valid)
    grid[4::8, 4::8] = True
    grid &= mask
    # For this diagnostic, a sparsely valid core without a legacy grid point
    # contributes to moments but has no representative in the stretch pool.
    w = weights[mask].astype(np.float64)
    n = len(range(-15, 16)) * w.sum()
    stats, ensemble_grid = {}, None
    for short, model in winner.MODELS:
        total, squares, samples = 0.0, 0.0, []
        for depth in range(-15, 16):
            path = winner.map_path(maps, name, model, "reverse", depth)
            if path is None:
                raise FileNotFoundError(f"missing {model}, depth {depth}")
            layer = winner.read_map(path, valid.shape)
            values = layer[mask].astype(np.float64)
            total += (values * w).sum()
            squares += (values**2 * w).sum()
            samples.append(layer[grid])
        mean = total / n
        sd = np.sqrt(max(squares / n - mean * mean, 0)) + 1e-6
        stats[short] = {"mean": float(mean), "sd": float(sd)}
        scores = (np.stack(samples) - mean) / sd
        ensemble_grid = scores if ensemble_grid is None else ensemble_grid + scores
    ensemble_grid /= len(winner.MODELS)
    stretch = weighted_percentile(ensemble_grid.ravel(), np.tile(weights[grid], 31), [0.01, 0.995])
    return stats, stretch, {"core_count": len(cores), "cores_yxhw": cores,
                            "sampled_fraction_of_valid_area": int(mask.sum()) / int(valid.sum())}


def compare(winner, stack_path, maps_path, stats_path, spatial=False, weighted=False, refined=False):
    baseline = json.loads(stats_path.read_text())
    name = stats_path.name.removesuffix("__stats.json")
    stack = zarr.open_group(str(stack_path), mode="r")["0"]
    _, height, width = stack.shape
    valid = np.zeros((height, width), dtype=bool)
    for y in range(0, height, 128):
        valid[y:y + 128] = (stack[:, y:y + 128] > 0).all(axis=0)
    if int(valid.sum()) != baseline["valid_px"]:
        raise ValueError("replay mask differs from the archived sweep")
    if baseline["ensemble"]["depths"] != list(range(-15, 16)):
        raise ValueError("baseline does not include all 31 depths")

    depths = REFINED_DEPTHS if refined else DEPTHS
    if refined:
        # One whole layer contributes two half-layer units and exact ties split evenly.
        distance = np.abs(np.arange(-15, 16)[:, None] - np.array(depths))
        nearest = distance == distance.min(axis=1, keepdims=True)
        depth_weights = (nearest * (2 // nearest.sum(axis=1, keepdims=True))).sum(axis=0).tolist()
    else:
        depth_weights = LAYER_COUNTS if weighted else (1,) * len(DEPTHS)
    sparse, candidate_stretch, grid, leave_one_out = fit_sparse(winner, name, str(maps_path), valid, depths,
                                                              depth_weights)
    baseline_stretch = [baseline["ensemble"]["p1"], baseline["ensemble"]["p99_5"]]
    base_score, candidate_score, sensitivity = target_maps(
        winner, name, str(maps_path), valid, baseline["models"], sparse, grid, leave_one_out
    )
    base = winner.to8(base_score, *baseline_stretch, valid, "raw")
    candidate = winner.to8(candidate_score, *candidate_stretch, valid, "raw")
    png = cv2.imread(str(stats_path.with_name(f"{name}__ensemble__d+01.png")), cv2.IMREAD_GRAYSCALE)
    if png is None or not (np.array_equal(png, base[::-1, ::-1]) or np.array_equal(png, base)):
        raise ValueError("could not reproduce the archived baseline PNG byte for byte in pixel space")

    before, after = base_score[valid], candidate_score[valid]
    overlap = top_five_jaccard(before, after)
    stability = [top_five_jaccard(candidate_score[grid], reduced) for reduced in sensitivity]
    delta = np.abs(base[valid].astype(np.int16) - candidate[valid])
    p95 = float(np.percentile(delta, 95))
    report = {
        "input": name,
        "target_depth": TARGET_DEPTH,
        "legacy_calibration_depths": 31,
        "candidate_calibration_depths": depths,
        "candidate_calibration_weights": depth_weights,
        "candidate_depth_runs_including_target": len(depths) + 1,
        "valid_pixels": int(valid.sum()),
        "archived_baseline_reproduced": True,
        "baseline_stretch": baseline_stretch,
        "candidate_stretch": candidate_stretch,
        "candidate_model_normalization": sparse,
        "mean_abs_display_difference_out_of_255": float(delta.mean()),
        "p95_abs_display_difference_out_of_255": p95,
        "top_five_percent_jaccard": overlap,
        "exploratory_leave_one_depth_out_top_five_percent_jaccard": dict(zip(depths, stability, strict=True)),
        "within_probe_limits": p95 <= 8 and overlap >= 0.95,
    }
    if spatial:
        cropped, stretch, sampling = fit_spatial(winner, name, str(maps_path), valid)
        scores = np.zeros(valid.shape, dtype=np.float32)
        for short, model in winner.MODELS:
            path = winner.map_path(str(maps_path), name, model, "reverse", TARGET_DEPTH)
            layer = winner.read_map(path, valid.shape)
            scores += (layer - cropped[short]["mean"]) / cropped[short]["sd"]
        scores /= len(winner.MODELS)
        image = winner.to8(scores, *stretch, valid, "raw")
        change = np.abs(base[valid].astype(np.int16) - image[valid])
        spatial_p95 = float(np.percentile(change, 95))
        spatial_overlap = top_five_jaccard(before, scores[valid])
        report["exploratory_all_depths_spatial_cores"] = {
            **sampling, "stretch": stretch, "mean_abs_display_difference_out_of_255": float(change.mean()),
            "p95_abs_display_difference_out_of_255": spatial_p95, "top_five_percent_jaccard": spatial_overlap,
            "within_probe_limits": spatial_p95 <= 8 and spatial_overlap >= 0.95,
        }
    return report


def main():
    args = [arg for arg in sys.argv[1:] if arg not in {"--spatial", "--weighted", "--refined"}]
    spatial = "--spatial" in sys.argv[1:]
    weighted = "--weighted" in sys.argv[1:]
    refined = "--refined" in sys.argv[1:]
    if len(args) < 2 or any(arg in {"-h", "--help"} for arg in args):
        print("usage: probe_sparse_depth_calibration.py ENSEMBLE_MAPS_PY WORK_DIR [SURFACE_NAME ...]"
              " [--spatial] [--weighted] [--refined]\n\n" + __doc__.strip() + "\n"
              "WORK_DIR holds a completed full sweep: one *_66.zarr, maps/ and images/*__stats.json,"
              " or renders/, maps/ and images/ subfolders for each SURFACE_NAME.")
        sys.exit(0 if any(arg in {"-h", "--help"} for arg in args) else 2)
    reference_path, work_path = Path(args[0]), Path(args[1])
    cv2.setNumThreads(1)
    winner = load_reference(reference_path)
    if len(args) > 2:
        cases = []
        for name in args[2:]:
            cases.append((work_path / "renders" / (name + ".zarr"), work_path / "maps" / name,
                          work_path / "images" / name / (name + "__stats.json")))
    else:
        (stack_path,) = work_path.glob("*_66.zarr")
        (stats_path,) = (work_path / "images").glob("*__stats.json")
        cases = [(stack_path, work_path / "maps", stats_path)]
    for stack, maps, stats in cases:
        try:
            report = compare(winner, stack, maps, stats, spatial=spatial, weighted=weighted, refined=refined)
        except (OSError, ValueError, KeyError) as error:
            report = {"input": stack.stem, "error": str(error)}
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
