"""Register the frozen w060 crop against its public surface render using CT alone."""

import argparse
import json
from pathlib import Path

import numpy as np


SHIFT_LIMIT = 4
DEPTH_OFFSETS = (-4, 0, 4)


def samples(stack, centre, row, col, height, width):
    return np.stack([
        np.asarray(stack[centre + depth - 1:centre + depth + 1,
                         row:row + height:8, col:col + width:8]).mean(axis=0)
        for depth in DEPTH_OFFSETS
    ])


def correlation(a, b):
    valid = (a > 0) & (b > 0)
    x, y = a[valid], b[valid]
    if x.size < 1000 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("too little textured CT for alignment")
    return float(np.corrcoef(x, y)[0, 1])


def estimate_alignment(new, reference, crop):
    row, col, height, width = crop
    if new.shape != (66, height, width) or reference.shape[0] != 24:
        raise ValueError("expected the frozen 66-layer crop and original 24-layer reference")
    if (min(row, col) < SHIFT_LIMIT or row + height + SHIFT_LIMIT > reference.shape[1]
            or col + width + SHIFT_LIMIT > reference.shape[2]):
        raise ValueError("the candidate shift window would extend outside the reference canvas")

    target = samples(new, 33, 0, 0, height, width)
    # Read one padded cuboid before scoring the 81 candidate translations.
    offset = SHIFT_LIMIT
    around = np.asarray(reference[7:17, row - offset:row + height + offset,
                                 col - offset:col + width + offset])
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
    if (centre_correlation < 0.94 or forward < 0.90 or forward - reversed_depth < 0.10):
        raise ValueError(f"CT registration did not pass: centre {centre_correlation:.3f}, "
                         f"same depth order {forward:.3f}, reversed {reversed_depth:.3f}")
    return {
        "input_crop_yxhw": crop,
        "label_crop_yxhw": [row + dy, col + dx, height, width],
        "label_shift_yx": [dy, dx],
        "centre_correlation": centre_correlation,
        "runner_up_centre_correlation": ranked[1][0],
        "same_depth_order_correlation": forward,
        "reversed_depth_order_correlation": reversed_depth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture", "new", "reference", "ink", "supervision", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()

    import cv2
    import zarr

    bounds = json.loads(args.fixture.read_text(encoding="utf-8"))["crop_yxhw"]
    new = zarr.open_group(str(args.new), mode="r")["0"]
    reference = zarr.open_group(str(args.reference), mode="r")["0"]
    if new.dtype != np.uint8 or reference.dtype != np.uint8:
        raise ValueError("expected uint8 CT renders")
    registration = estimate_alignment(new, reference, bounds)
    ink = cv2.imread(str(args.ink), cv2.IMREAD_GRAYSCALE)
    supervision = cv2.imread(str(args.supervision), cv2.IMREAD_GRAYSCALE)
    if any(image is None or image.shape != reference.shape[1:] for image in (ink, supervision)):
        raise ValueError("public label images do not match the reference render canvas")
    row, col, height, width = registration["label_crop_yxhw"]
    region = np.s_[row:row + height, col:col + width]
    supervised = supervision[region] > 0
    masked_ink = (ink[region] > 127) & supervised
    if not supervised.any() or not masked_ink.any() or not (supervised & ~masked_ink).any():
        raise ValueError("registered crop needs supervised ink and background")
    registration.update(supervised_pixels=int(supervised.sum()), ink_pixels=int(masked_ink.sum()))
    with args.output.open("xb") as file:
        np.savez_compressed(file, ink=masked_ink, supervised=supervised,
                            registration=json.dumps(registration))
    print(json.dumps(registration, indent=2))


if __name__ == "__main__":
    main()
