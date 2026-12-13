"""Register the PHerc 0841 w00 66-layer crop against our 28-layer render using CT alone, then cut the labels.

Same checks and thresholds as align_fixed_depth_fixture.py (w060). Differences: the reference has 28 layers (centre
14), and labels are the strict region (validation AND supervision) and ink, sampled from the 2.403 um label canvas at
reference-render pixel centres (tools/bench_0841.py convention).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from align_fixed_depth_fixture import SHIFT_LIMIT, correlation, samples


def estimate_alignment(new, reference, crop):
    row, col, height, width = crop
    if new.shape != (66, height, width) or reference.shape[0] != 28:
        raise ValueError("expected the 66-layer crop and our 28-layer reference")
    if (min(row, col) < SHIFT_LIMIT or row + height + SHIFT_LIMIT > reference.shape[1]
            or col + width + SHIFT_LIMIT > reference.shape[2]):
        raise ValueError("the candidate shift window would extend outside the reference canvas")
    target = samples(new, 33, 0, 0, height, width)
    offset = SHIFT_LIMIT
    around = np.asarray(reference[9:19, row - offset:row + height + offset, col - offset:col + width + offset])
    ranked = []
    for dy in range(-offset, offset + 1):
        for dx in range(-offset, offset + 1):
            values = samples(around, 5, offset + dy, offset + dx, height, width)
            ranked.append((correlation(target[1], values[1]), dy, dx))
    ranked.sort(reverse=True)
    centre_correlation, dy, dx = ranked[0]
    other = samples(around, 5, offset + dy, offset + dx, height, width)
    forward = float(np.mean([correlation(target[i], other[i]) for i in (0, 2)]))
    reversed_depth = float(np.mean([correlation(target[i], other[2 - i]) for i in (0, 2)]))
    if centre_correlation < 0.94 or forward < 0.90 or forward - reversed_depth < 0.10:
        raise ValueError(f"CT registration did not pass: centre {centre_correlation:.3f}, "
                         f"same depth order {forward:.3f}, reversed {reversed_depth:.3f}")
    return {
        "input_crop_yxhw": crop, "label_crop_yxhw": [row + dy, col + dx, height, width], "label_shift_yx": [dy, dx],
        "centre_correlation": centre_correlation, "runner_up_centre_correlation": ranked[1][0],
        "same_depth_order_correlation": forward, "reversed_depth_order_correlation": reversed_depth,
    }


def sampled_window(path, canvas, window):
    import zarr
    node = zarr.open(str(path), mode="r")
    array = node["0"] if hasattr(node, "keys") else node
    row, col, height, width = window
    ry = np.minimum(((np.arange(row, row + height) + 0.5) * array.shape[0] / canvas[0]).astype(int), array.shape[0] - 1)
    rx = np.minimum(((np.arange(col, col + width) + 0.5) * array.shape[1] / canvas[1]).astype(int), array.shape[1] - 1)
    block = np.asarray(array[ry.min():ry.max() + 1, rx.min():rx.max() + 1]) > 0
    return block[ry - ry.min()][:, rx - rx.min()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture", "new", "reference", "labels", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    import zarr

    bounds = json.loads(args.fixture.read_text(encoding="utf-8"))["crop_yxhw"]
    new = zarr.open_group(str(args.new), mode="r")["0"]
    reference = zarr.open_group(str(args.reference), mode="r")["0"]
    if new.dtype != np.uint8 or reference.dtype != np.uint8:
        raise ValueError("expected uint8 CT renders")
    registration = estimate_alignment(new, reference, bounds)
    window, canvas = registration["label_crop_yxhw"], reference.shape[1:]
    supervised = (sampled_window(args.labels / "validation.zarr", canvas, window)
                  & sampled_window(args.labels / "supervision.zarr", canvas, window))
    masked_ink = sampled_window(args.labels / "inklabels.zarr", canvas, window) & supervised
    if not supervised.any() or not masked_ink.any() or not (supervised & ~masked_ink).any():
        raise ValueError("registered crop needs supervised ink and background")
    registration.update(supervised_pixels=int(supervised.sum()), ink_pixels=int(masked_ink.sum()))
    with args.output.open("xb") as file:
        np.savez_compressed(file, ink=masked_ink, supervised=supervised, registration=json.dumps(registration))
    print(json.dumps(registration, indent=2))


if __name__ == "__main__":
    main()
