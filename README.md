# Fixed-depth ink preview for Vesuvius surfaces

For a researcher who has already chosen a reading depth on an unwrapped surface, this tool makes the first four-model ink preview with fewer model jobs. It extends Erwin Nieuwlaar's published PHerc 0343 workflow. The same four models still run at depth `+1`. Their display calibration comes from seven other depths instead of all 31, so a run needs 32 model jobs instead of 124. The full sweep remains the tool for choosing a depth or making a final reading image.

## What was measured

Two public known-text crops, both 768 × 1024 pixels, on one RTX 4070. Each crop was run once per arm, with the same 66-layer input, checkpoints, batch sizes, tiling and directions.

| Fixture | Full sweep, 124 jobs | Compact, 32 jobs | Speed-up | Average precision, full → compact | Centreline recall, full → compact | Top-5% overlap | p95 display change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc 1447 w060, 8.640 µm | 46 min 07 s | 11 min 47 s | 3.91× | 0.5806 → 0.5810 | 34.4% → 34.6% | 0.997 | 4/255 |
| PHerc 0841 w00, 9.366 µm | 46 min 28 s | 11 min 59 s | 3.88× | 0.7084 → 0.7102 | 42.5% → 44.2% | 0.990 | 2/255 |

[w060 scores](evidence/w060/paired_scores.json) · [0841 scores](evidence/0841/paired_scores.json) · [scheduling receipts](evidence/receipts/)

- **What the times cover.** The timed stage is the model-job sweep: worker start-up, checkpoint loading and inference for every job. It excludes staging CT chunks, rendering the 66-layer crop, aligning labels and writing the display images. Most of each roughly 80-second job is start-up and data loading, so the saving comes mainly from launching fewer jobs. It saved about 34 minutes per crop. Larger surfaces were not timed, and the gain there may differ.
- **Same inputs, not identical outputs.** The two arms ran the target depth independently. Their +1 maps agree to within one 8-bit level on both crops. [w060 map audit](evidence/w060/target_map_pixel_audit.json) · [0841 map audit](evidence/0841/target_map_pixel_audit.json)
- **Human reading did not show an improvement.** In blinded comparisons the author preferred the compact image on w060 and the full image on w00. The 0841 trial therefore failed its preset rule, under which compact fails if the full image is judged clearer. The claim is a faster preview with close labelled scores, not better or equal legibility.
- **Within-crop thresholds.** Centreline recall uses a cut-off set at 75% pixel precision inside each crop. That suits a paired comparison and does not transfer to finding ink on an unread scroll.

## What it looks like

Both crops at their native size, in raw array orientation, so the letters may appear rotated or mirrored. Left to right: the full sweep, the compact preview, the optional four-depth view and the public ink labels (white = ink, black = labelled papyrus, grey = unlabelled).

![PHerc 1447 w060](figures/w060_whole.png)

![PHerc 0841 w00](figures/0841_whole.png)

The full and compact previews are hard to tell apart, which is the point of the tool. The four-depth view is smoother. None of the three shows crisp letters on these crops: the bright regions follow the labelled strokes only loosely. A 2× zoom of the most ink-dense labelled window in each crop, chosen by a fixed rule rather than by eye, is in [w060 zoom](figures/w060_zoom.png) and [0841 zoom](figures/0841_zoom.png). [Window rule and positions](figures/figures.json) · [script](tools/build_figure_panels.py)

## Calibrating on the target depth alone

The simplest alternative is to calibrate on the target depth alone (`--stat-depths 1`), which would need only 4 model jobs. I tested it on the same cached +1 target maps used by the full sweep, so only the calibration changes. [Calibration comparison](evidence/calibration_depths.json) · [tool](tools/compare_calibration_depths.py)

| Calibration | Average precision, w060 / 0841 | Centreline recall | Top-5% overlap with full | p95 display change | Worst 128 px block, AP change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target depth only | 0.571 / 0.691 | 30.6% / 31.4% | 0.946 / 0.907 | 7 / 10 | −0.024 / −0.072 |
| Seven depths (this tool) | 0.581 / 0.710 | 34.6% / 44.2% | 0.997 / 0.990 | 4 / 2 | −0.001 / −0.002 |
| All 31 depths (reference) | 0.581 / 0.708 | 34.4% / 42.5% | 1 / 1 | 0 / 0 | 0 / 0 |

The target-depth-only calibration fails the release's own numeric limits (top-5% overlap ≥ 0.95, p95 change ≤ 8) on 0841 and falls short of the overlap limit on w060. It also loses 4 and 11 points of centreline recall. The seven-depth calibration met the same limits on both crops. Fewer calibration depths, such as three or five, were not tested, so this does not show how few would suffice. One visible difference: at the target depth alone, Hecate's spread is larger (sd 0.19 against 0.16 on w060, 0.25 against 0.19 on 0841), which gives it less weight in the ensemble. That is consistent with the lower scores but was not tested as their cause. This is a cached comparison on two crops, not a timed run.

To repeat it on a labelled fixture after a `--schedule pair` run (CPU only, no inference; `aligned_labels.npz` comes from step 3 of the walkthrough below):

```bash
python tools/compare_calibration_depths.py --reference-script "$WINNER_SCRIPTS/ensemble_maps.py" \
  --surface "$SURFACE" --aligned-labels aligned_labels.npz --maps preview_maps/full \
  --work calibration_work --output calibration_depths.json
```

## How much the scores vary across each crop

The scores above are single whole-crop numbers. To see how much they depend on which part of the crop is scored, a paired block bootstrap resamples square blocks of the crop 1,000 times, with the same draw for both arms, at three block sizes. Blocks are weighted on the original image grid, so the two-pixel stroke tolerance only ever looks at real neighbours. With all weights equal to one it reproduces the whole-crop scores exactly, which the tool checks before resampling. [Bootstrap results](evidence/bootstrap_paired.json) · [tool](tools/bootstrap_fixed_depth_pair.py)

| Fixture, block size | Full-sweep AP across resamples | AP change, compact − full | Centreline recall change | Resamples with undefined recall |
| --- | ---: | ---: | ---: | ---: |
| w060, 64 px (189 blocks) | 0.47 to 0.68 | +0.0001 to +0.0007 | −0.2 to +0.6 points | 8 of 1,000 |
| w060, 128 px (48) | 0.45 to 0.68 | +0.0000 to +0.0008 | −0.2 to +0.6 points | 0 |
| w060, 256 px (12) | 0.46 to 0.69 | +0.0001 to +0.0009 | −0.2 to +0.6 points | 0 |
| 0841, 64 px (154) | 0.61 to 0.78 | +0.0009 to +0.0027 | 0.0 to +3.2 points | 0 |
| 0841, 128 px (40) | 0.58 to 0.81 | +0.0008 to +0.0029 | 0.0 to +3.3 points | 0 |
| 0841, 256 px (11) | 0.52 to 0.82 | +0.0008 to +0.0033 | 0.0 to +3.2 points | 2 of 1,000 |

Ranges are 2.5th to 97.5th percentiles. A recall is undefined when no cut-off in that resample reaches 75% precision, and those resamples are excluded from the recall range only. The difference between the two arms is small next to the variation between regions of the same crop, and it does not change with block size. Even the largest blocks are only a few letters wide and come from one crop, so these ranges describe these two crops. They do not establish equivalence on other scrolls.

To repeat it on a labelled fixture after a `--schedule pair` run (CPU only; all three block sizes took about 9 minutes per crop on a 28-thread desktop CPU):

```bash
python tools/bootstrap_fixed_depth_pair.py --reference-script "$WINNER_SCRIPTS/ensemble_maps.py" \
  --surface "$SURFACE" --aligned-labels aligned_labels.npz \
  --full-maps preview_maps/full --full-stats full_images/<surface>__stats.json \
  --compact-maps preview_maps/compact --compact-stats preview_images/<surface>__stats.json --output bootstrap.json
```

## Earlier archive checks

These replays start from maps that already existed. They measure agreement with the original pipeline, not speed or readability.

- The published PHerc 0343 surface, at identical +1 target maps: seven-depth calibration gave p95 change 3/255 and top-5% overlap 0.992. Inside the 18 published letter boxes, the worst box overlap was 0.948.
- Six public PHerc 0800 surfaces: five met both limits. One reached only 0.918 top-5% overlap, despite a 5/255 p95 change. These six surfaces come from one scroll and may overlap, and they have no text labels.
- The adaptive route (`tools/run_adaptive_calibration_sweep.py`) starts at eight depths and adds more when its calibration is unstable. It was only replayed on archives and has no timed run. Replayed on the published job ledgers, it keeps 12,320 of 48,374 logged worker-seconds on PHerc 0343 and 17,520 of 45,370 on the six 0800 surfaces. Those are sums of logged jobs, not elapsed time.

## Make a preview

**Requirements.**
- Linux and an NVIDIA GPU with CUDA.
- The upstream workflow at commit `e8370f1` with its four checkpoints, and Villa at `0fb38c4`. Set `PYTHONPATH`, `CKPT_DIR` and the model paths as its README describes. [Upstream setup and credits](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e) · [Pinned Villa](https://github.com/ScrollPrize/villa/tree/0fb38c45b488e192566ea83ae36369cb6db92652)
- Python packages: `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `zarr`, `tifffile`, `opencv-python`, `Pillow`.
- The measured runs used Python 3.14.10, PyTorch 2.12.1+cu130, zarr 3.4.2, OpenCV 5.0.0 and NumPy 2.4.6. [Environment and hashes](evidence/w060/source_environment.txt)

Run from the directory containing this README. Set:
- `WINNER_SCRIPTS` to the absolute path of the upstream `ink/scripts`;
- `SURFACE` to your 66-layer Zarr;
- `NATIVE_UM` to the scan's native spacing: 8.64 for PHerc 1447 and 9.366 for PHerc 0841.

`preview_maps/compact` and its sibling `preview_maps/compact_control` must not exist yet. The runner creates both and refuses to reuse them.

```bash
export PY="$(command -v python)"
export VILLA_BATCH=4 HEC_BATCH=4 OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLOSC_NTHREADS=1
export NATIVE_UM=8.64   # set to your scan's spacing

python tools/run_fixed_calibration_sweep.py \
  "$WINNER_SCRIPTS/run_depth_sweep.sh" "$SURFACE" preview_maps/compact \
  --schedule compact

python "$WINNER_SCRIPTS/ensemble_maps.py" --surface "$SURFACE" \
  --maps preview_maps/compact --out preview_images \
  --stat-depths -15 -10 -5 0 5 10 15 --write-depths 1 --orientation raw
```

- **The preview.** Open `preview_images/<surface>__ensemble__d+01.png` for the reading-side preview. The same command writes the opposite depth order, the individual model displays and the calibration statistics.
- **The receipt.** `preview_maps/compact/sweep_schedule.json` records the exact jobs and the timed seconds.
- **Orientation.** `--orientation raw` keeps the input array orientation, so use the mesh or a verified reading orientation when viewing text. When the paper face is unknown, inspect both depth orders.
- **Time cap.** The whole command defaults to `--time-cap-seconds 5400`, which was ample for the 0.6 cm² crops. Raise it for larger surfaces.
- **Full control.** `--schedule pair` runs the full sweep as well. Give it the root `preview_maps`: it writes `preview_maps/compact` and `preview_maps/full`, with `preview_maps_control` beside them. Then make the full image with the same ensemble command, changed to `--maps preview_maps/full --out full_images --stat-depths=-15..15`.
- **Side by side.** `tools/make_comparison_panel.py` puts the full, compact and optional four-depth images next to each other at the same scale, with an optional shared crop and nearest-neighbour zoom. Use it to check strokes yourself. For a fair test, hide the labels and shuffle the order.

## Optional four-depth view

The compact run already has predictions at −5, 0, +1 and +5. Averaging them gives a second image with no extra model jobs. The +1 preview stays the default, and the command never overwrites it.

- On the two development crops it raised average precision from 0.581 to 0.641 (w060) and from 0.710 to 0.738 (0841) against the compact +1 map.
- The gains were uneven. Scored in 256-pixel blocks, AP rose in 9 of 11 blocks on w060 but only 4 of 8 on 0841, where one block lost 0.157.
- On a third, separately labelled source, the infrared-labelled PHerc 0343P fragment, AP moved only from 0.343 to 0.348 under a 13-depth calibration. That is below the +0.02 gain required on the development crops. False ink at 80% recall fell from 41.0% to 37.3%.
- On the accepted 0343 image it kept at least 80% of the stock signal in 17 of 18 letter boxes, and 77.3% in the worst.
- Its readability has not been tested. Compare it stroke by stroke with the +1 image.

[Pixel scores](evidence/four_depth_replay.json) · [256 px block scores](evidence/four_depth_blocks.json) · [PHerc 0343P result](evidence/four_depth_0343P.json) · [0343 preservation check](evidence/four_depth_0343_preservation.json)

```bash
surface_name=$(basename "$SURFACE" .zarr)
python tools/render_compact_depth_view.py --surface "$SURFACE" \
  --maps preview_maps/compact --stats "preview_images/${surface_name}__stats.json" \
  --output preview_images/mean_four_depths_reverse.png
```

Use `--direction forward` for the other depth order.

## Reproduce the PHerc 1447 w060 comparison end to end

Everything below uses public data. Staging the CT for this crop downloads 152 chunks, about 319 MB. The comparison needs both arms, which take about an hour on an RTX 4070.

You need:
- the public PHerc 1447 w060 segment: its `tifxyz` mesh, the 24-layer `sv.zarr` render, and `inklabels.png` and `mask.png`;
- VC3D's `vc_render_tifxyz`, built from [Villa](https://github.com/ScrollPrize/villa). The measured run used build `f7756c7` of 2026-11-03.

```bash
SEG=/path/to/PHerc1447/w060            # holds tifxyz/, sv.zarr, labels/inklabels.png, labels/mask.png
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
export NATIVE_UM=8.64

# 1. Stage only the CT chunks under the crop (about 319 MB).
python tools/crop_mesh_footprint.py "$SEG/tifxyz" footprint.tifxyz --crop-yxhw 1152 2944 768 1024
python tools/stage_surface_ct_chunks.py "$VOL" ct.zarr footprint.tifxyz --padding 36 --budget-gib 0.9

# 2. Render 66 one-voxel layers from the ORIGINAL mesh, with full-canvas crop coordinates.
vc_render_tifxyz --volume ct.zarr --group-idx 0 --scale 1 --segmentation "$SEG/tifxyz" \
  --crop-y 1152 --crop-x 2944 --crop-height 768 --crop-width 1024 --num-slices 66 --slice-step 1 \
  --zarr-output w060_fixed.zarr

# 3. Check the render against the public 24-layer render and align the labels.
python tools/align_fixed_depth_fixture.py --fixture evidence/w060/fixture.json \
  --new w060_fixed.zarr --reference "$SEG/sv.zarr" \
  --ink "$SEG/labels/inklabels.png" --supervision "$SEG/labels/mask.png" --output aligned_labels.npz

# 4. Run both arms and make both images.
python tools/run_fixed_calibration_sweep.py "$WINNER_SCRIPTS/run_depth_sweep.sh" w060_fixed.zarr arms --schedule pair
python "$WINNER_SCRIPTS/ensemble_maps.py" --surface w060_fixed.zarr --maps arms/full --out images/full \
  --stat-depths=-15..15 --write-depths 1 --orientation raw
python "$WINNER_SCRIPTS/ensemble_maps.py" --surface w060_fixed.zarr --maps arms/compact --out images/compact \
  --stat-depths -15 -10 -5 0 5 10 15 --write-depths 1 --orientation raw

# 5. Score, then the two optional analyses (CPU only, no inference).
python tools/score_fixed_depth_pair.py --reference-script "$WINNER_SCRIPTS/ensemble_maps.py" \
  --surface w060_fixed.zarr --aligned-labels aligned_labels.npz \
  --full-maps arms/full --full-stats images/full/w060_fixed__stats.json \
  --compact-maps arms/compact --compact-stats images/compact/w060_fixed__stats.json --output paired_scores.json
python tools/compare_calibration_depths.py --reference-script "$WINNER_SCRIPTS/ensemble_maps.py" \
  --surface w060_fixed.zarr --aligned-labels aligned_labels.npz --maps arms/full \
  --work calibration_work --output calibration_depths.json
python tools/bootstrap_fixed_depth_pair.py --reference-script "$WINNER_SCRIPTS/ensemble_maps.py" \
  --surface w060_fixed.zarr --aligned-labels aligned_labels.npz \
  --full-maps arms/full --full-stats images/full/w060_fixed__stats.json \
  --compact-maps arms/compact --compact-stats images/compact/w060_fixed__stats.json --output bootstrap.json
```

- **What to expect.** The alignment step should report shift (0, 0) and correlation 1.0 at the expected depth order. The receipts should list 32 compact and 124 full jobs, and the scores should match `evidence/w060/paired_scores.json` up to GPU nondeterminism.
- **PHerc 0841 w00** uses its own segment folder, holding `mesh.tifxyz` (the 9.366 µm mesh, scale 0.05, so 20 canvas pixels per grid cell) and the official labels `inklabels.zarr`, `supervision.zarr` and `validation.zarr`. Use a new working directory, separate from the w060 run. Steps 1 to 3 become:

```bash
SEG=/path/to/PHerc0841/20260220213127-w00   # holds mesh.tifxyz and the three label .zarr stores
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
export NATIVE_UM=9.366

# 1. Stage the crop's chunks. The grid step (20) is read from mesh.tifxyz/meta.json.
python tools/crop_mesh_footprint.py "$SEG/mesh.tifxyz" footprint0841.tifxyz --crop-yxhw 1736 3016 768 1024
python tools/stage_surface_ct_chunks.py "$VOL" ct.zarr footprint0841.tifxyz --padding 36 --budget-gib 0.9

# 2. Render the 66-layer crop from the original mesh.
vc_render_tifxyz --volume ct.zarr --group-idx 0 --scale 1 --segmentation "$SEG/mesh.tifxyz" \
  --crop-y 1736 --crop-x 3016 --crop-height 768 --crop-width 1024 --num-slices 66 --slice-step 1 \
  --voxel-size 9.366 --voxel-unit micrometer --zarr-output w00_fixed.zarr

# 3. Align against a 28-layer full-canvas render of the same mesh, made from the public volume.
vc_render_tifxyz --volume "$VOL" --group-idx 0 --scale 1 --segmentation "$SEG/mesh.tifxyz" \
  --num-slices 28 --voxel-size 9.366 --voxel-unit micrometer --zarr-output w00_reference28.zarr
python tools/align_0841_fixture.py --fixture evidence/0841/fixture.json --new w00_fixed.zarr \
  --reference w00_reference28.zarr --labels "$SEG" --output aligned_labels.npz
```

  The reference render reads the whole segment from the public volume, so it downloads far more than the crop. The measured run used a reference made earlier the same way. Steps 4 and 5 are as for w060, with `w00_fixed` in place of `w060_fixed`.

Checked on 2026-12-13 (release v5) by rescoring the saved maps of both measured runs from a freshly unpacked copy. Every tool printed its usage, and `score_fixed_depth_pair.py` reproduced all 22 numeric fields of both `paired_scores.json` files exactly. That check did not repeat staging, rendering or inference, and the package does not ship the maps. Neither the full walkthrough nor a live timing has yet been run on another machine.

## Credit and licence

This extends Erwin Nieuwlaar's published PHerc 0343 workflow. Its MIT licence is in `LICENSE.upstream`. The models and CT come from their original sources under their own terms. This package contains no CT and no model weights.

- **Code:** the code written for this package is under the MIT licence in `LICENSE`. `NOTICE` lists what that licence does not cover.
- **Figures:** the images in `figures/` are derived from Vesuvius Challenge data ("Vesuvius Challenge – CT Scans of Herculaneum Papyri", [scrollprize.org/data](https://scrollprize.org/data)). They are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the data's licence. Changes: ink-model predictions rendered from the CT and placed beside the public ink labels.
