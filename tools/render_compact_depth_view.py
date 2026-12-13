"""Render a second ink view from the compact run's cached four-model maps."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from run_fixed_calibration_sweep import CALIBRATION_DEPTHS, MODELS


DEPTHS = (-5, 0, 1, 5)
MODEL_KEYS = ("dnative", "ink9-42", "ink9-43", "hecate")


def read_map(path, shape):
    if path.suffix == ".png":
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2 or raw.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"expected a grayscale Hecate map at {path}")
        probability = raw.astype(np.float32) / np.iinfo(raw.dtype).max
        return cv2.resize(probability, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    with Image.open(path) as image:
        raw = np.array(image)
    if raw.shape != shape or raw.dtype != np.uint8:
        raise ValueError(f"expected a native-grid uint8 Villa map at {path}")
    return np.clip((raw.astype(np.float32) - 64) / 128, 0, 1)


def combine(maps, stats, valid, direction):
    shape = (stats["H"], stats["W"])
    if valid.dtype != np.bool_ or valid.shape != shape or valid.sum() != stats["valid_px"]:
        raise ValueError("validity mask differs from compact calibration")
    name = Path(stats["surface"]).stem
    suffix = "_reverse" if direction == "reverse" else ""
    depth_scores = []
    for depth in DEPTHS:
        scores = []
        for key, model in zip(MODEL_KEYS, MODELS, strict=True):
            m = stats["models"][key]
            if tuple(m["depths"]) != CALIBRATION_DEPTHS or not (np.isfinite(m["sd"]) and m["sd"] > 0):
                raise ValueError(f"{key} does not have the required compact calibration")
            tag = (f"zc{32.5 + depth:.2f}{suffix}.png" if key == "hecate"
                   else f"s{25 + depth}{suffix}.tif")
            native = read_map(maps / f"{name}__{model}__L66{tag}", shape)
            scores.append((native - m["mean"]) / m["sd"])
        depth_scores.append(np.mean(scores, axis=0))
    return depth_scores[DEPTHS.index(1)], np.mean(depth_scores, axis=0)


def display(scores, stats, valid):
    low, high = (stats["ensemble"][bound] for bound in ("p1", "p99_5"))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("invalid compact display stretch")
    picture = (np.clip((scores - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    picture[~valid] = 0
    return picture


def read_valid(surface):
    import zarr

    stack = zarr.open_group(str(surface), mode="r")["0"]
    if stack.ndim != 3 or stack.shape[0] != 66:
        raise ValueError("expected a 66-layer source render")
    valid = np.empty(stack.shape[1:], dtype=bool)
    for row in range(0, valid.shape[0], 128):
        valid[row:row + 128] = (np.asarray(stack[:, row:row + 128]) > 0).all(axis=0)
    return valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("maps", "stats", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--surface", type=Path, help="the source 66-layer Zarr")
    source.add_argument("--valid-mask", type=Path, help="an exported boolean NPY validity mask for archive replay")
    parser.add_argument("--direction", choices=("forward", "reverse"), default="reverse")
    args = parser.parse_args()
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    if args.surface and args.surface.name != stats["surface"]:
        parser.error("surface basename differs from the calibration receipt")
    valid = read_valid(args.surface) if args.surface else np.load(args.valid_mask, allow_pickle=False)
    _, integrated = combine(args.maps, stats, valid, args.direction)
    with args.output.open("xb") as file:
        Image.fromarray(display(integrated, stats, valid)).save(file, format="PNG")


if __name__ == "__main__":
    main()
