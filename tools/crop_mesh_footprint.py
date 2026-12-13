"""Cut a TIFXYZ mesh down to the grid cells under a render crop, so only the CT chunks that crop needs are staged.

Usage: crop_mesh_footprint.py MESH_DIR OUTPUT_DIR --crop-yxhw Y X H W [--grid-step N] [--margin 3]

MESH_DIR holds x.tif, y.tif, z.tif and meta.json. Render-canvas pixel (y, x) lies on mesh cell (y // N, x // N),
where N is the canvas-to-grid ratio, 1 / scale in meta.json. By default N is read from meta.json; the tool stops
if the two scale entries differ or are not the reciprocal of a whole number. The measured fixtures:
  PHerc 1447 w060 tifxyz      scale 0.25 -> N = 4
  PHerc 0841 w00 mesh.tifxyz  scale 0.05 -> N = 20
--grid-step overrides meta.json and must then match it. The output is used only to list CT chunks for staging;
render from the original full mesh with the full-canvas crop. Use a new output directory for each volume."""

import argparse
import json
from pathlib import Path

import tifffile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crop-yxhw", type=int, nargs=4, required=True, metavar=("Y", "X", "H", "W"))
    parser.add_argument("--grid-step", type=int, help="canvas pixels per mesh cell (default: from meta.json)")
    parser.add_argument("--margin", type=int, default=3, help="extra grid cells on every side")
    args = parser.parse_args()
    row, col, height, width = args.crop_yxhw
    scale = json.loads((args.mesh / "meta.json").read_text(encoding="utf-8"))["scale"]
    if len(set(scale)) != 1 or abs(1 / scale[0] - round(1 / scale[0])) > 1e-6:
        parser.error(f"unsupported mesh scale {scale}")
    step = round(1 / scale[0])
    if args.grid_step is not None and args.grid_step != step:
        parser.error(f"--grid-step {args.grid_step} disagrees with meta.json scale {scale} (step {step})")
    s, m = step, args.margin
    args.output.mkdir(parents=True, exist_ok=False)
    for axis in "xyz":
        coords = tifffile.imread(args.mesh / f"{axis}.tif")
        tifffile.imwrite(args.output / f"{axis}.tif",
                         coords[max(row // s - m, 0):(row + height) // s + m + 1,
                                max(col // s - m, 0):(col + width) // s + m + 1])
    print(f"wrote {args.output} (grid step {s})")


if __name__ == "__main__":
    main()
