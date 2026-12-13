"""Build the comparison figures in figures/ from finished runs.

Usage: build_figure_panels.py SOURCE_DIR OUTPUT_DIR
SOURCE_DIR holds, for each fixture F in (w060, 0841): F_full.png and F_compact.png (the __ensemble__d+01.png images
of the two arms), F_four.png (the four-depth view) and F_labels.npz (aligned_labels.npz from the alignment step).
Writes F_whole.png, F_zoom.png and figures.json. The zoom window is chosen by a fixed rule: the 256 x 384 window
(step 32, at least 99% labelled) with the largest labelled-ink share, shown at 2x nearest-neighbour."""
import sys, json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
if len(sys.argv) != 3 or sys.argv[1] in ('-h', '--help'):
    print(__doc__); sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(exist_ok=True)
font = ImageFont.load_default(size=24)
names = {'w060': 'PHerc 1447 w060 (8.640 um)', '0841': 'PHerc 0841 w00 (9.366 um)'}
meta = {}
def label_img(ink, sup):
    a = np.zeros(ink.shape, np.uint8); a[sup] = 0; a[~sup] = 70; a[ink & sup] = 255; return a
def panel(tiles, titles, path):
    h, w = tiles[0].shape; gap = 10; top = 36
    im = Image.new('L', (len(tiles) * w + gap * (len(tiles) - 1), h + top), 255)
    d = ImageDraw.Draw(im)
    for i, (t, s) in enumerate(zip(tiles, titles)):
        x = i * (w + gap); im.paste(Image.fromarray(t), (x, top)); d.text((x + 4, 4), s, fill=0, font=font)
    im.save(path, optimize=True); return im.size
for f in ('w060', '0841'):
    L = np.load(src / f'{f}_labels.npz'); ink, sup = L['ink'], L['supervised']
    imgs = [np.asarray(Image.open(src / f'{f}_{k}.png')) for k in ('full', 'compact', 'four')]
    lab = label_img(ink, sup)
    titles = ['Full sweep, 124 jobs', 'Compact, 32 jobs', 'Four-depth view, 0 extra', 'Public ink labels']
    size = panel(imgs + [lab], titles, out / f'{f}_whole.png')
    # zoom window: 256 x 384 window (step 32) with the largest share of labelled ink among fully supervised windows
    best = None
    for y in range(0, 768 - 256 + 1, 32):
        for x in range(0, 1024 - 384 + 1, 32):
            s = sup[y:y + 256, x:x + 384]
            if s.mean() < 0.99: continue
            v = ink[y:y + 256, x:x + 384].mean()
            if best is None or v > best[0]: best = (v, y, x)
    _, y, x = best
    z = [np.kron(t[y:y + 256, x:x + 384], np.ones((2, 2), np.uint8)) for t in imgs + [lab]]
    zsize = panel(z, titles, out / f'{f}_zoom.png')
    meta[f] = dict(fixture=names[f], whole_px=size, zoom_window_yxhw=[y, x, 256, 384], zoom_rule='256x384 window, step 32, supervised share >= 0.99, max labelled-ink share; shown at 2x nearest-neighbour', zoom_ink_share=round(float(best[0]), 3))
(out / 'figures.json').write_text(json.dumps(meta, indent=1) + '\n'); print(json.dumps(meta, indent=1))
