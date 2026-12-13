"""Put two or more preview images side by side at the same scale, for comparing strokes by eye.

Usage: make_comparison_panel.py OUTPUT.png IMAGE.png [IMAGE.png ...] [--labels A B ...] [--crop Y X H W] [--zoom N]

Typical use after a `--schedule pair` run:
  make_comparison_panel.py panel.png images/full/S__ensemble__d+01.png images/compact/S__ensemble__d+01.png \
      --labels full compact
Every image must have the same size. --crop cuts the same window from each, and --zoom enlarges it with
nearest-neighbour pixels, so no image is smoothed or rescaled differently from the others. For a fair reading test,
hide the labels (--labels "" "") and shuffle the order yourself. The panel is made locally from your own outputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("Y", "X", "H", "W"))
    parser.add_argument("--zoom", type=int, default=1)
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.images):
        parser.error("give one label per image")
    if args.zoom < 1:
        parser.error("zoom must be at least 1")
    if args.output.exists():
        parser.error(f"{args.output} exists; choose a new name")
    tiles = []
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            parser.error(f"cannot read {path}")
        tiles.append(image)
    if len({tile.shape for tile in tiles}) != 1:
        parser.error("all images must have the same size")
    if args.crop:
        y, x, h, w = args.crop
        tiles = [tile[y:y + h, x:x + w] for tile in tiles]
    tiles = [np.kron(tile, np.ones((args.zoom, args.zoom), dtype=tile.dtype)) for tile in tiles]
    gap = np.full((tiles[0].shape[0], 8), 255, dtype=np.uint8)
    panel = np.hstack([part for tile in tiles for part in (tile, gap)][:-1])
    if args.labels and any(args.labels):
        band = np.full((32, panel.shape[1]), 255, dtype=np.uint8)
        for i, label in enumerate(args.labels):
            cv2.putText(band, label, (i * (tiles[0].shape[1] + 8) + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        panel = np.vstack([band, panel])
    cv2.imwrite(str(args.output), panel)
    print(f"wrote {args.output} {panel.shape[1]}x{panel.shape[0]}")


if __name__ == "__main__":
    main()
