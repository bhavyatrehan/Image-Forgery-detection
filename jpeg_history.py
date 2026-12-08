"""Detect JPEG compression traces in the PIXELS, regardless of file format.

ELA only looks at pixels, so a PNG that was converted from a JPEG behaves like that JPEG. An image that never
went through JPEG (e.g. Columbia TIFFs) does not, and the model is near chance on those.

Two signals (either one counts):
  1. grid score  - the 8x8 block grid of JPEG leaves slightly larger gradients at block borders.
  2. ghost dip   - re-saving an image at the SAME quality it was last saved at changes it much less than re-saving
                   at neighbouring qualities. Works with standard libjpeg quantisation tables (most web tools).
Blind spots: resized/screenshot images, non-standard camera/editor tables (ghost), very high quality (both).

CLI (calibrate on your own data):
    python jpeg_history.py --folder "C:\\datasets\\CASIA2\\Au"
    python jpeg_history.py --folder "C:\\datasets\\external\\authentic"
"""
import argparse, io
from pathlib import Path
import numpy as np
from PIL import Image

GRID_THRESHOLD = 1.10   # grid score >= this -> block grid detected
GHOST_THRESHOLD = 0.60  # ghost dip ratio <  this -> same-quality dip detected (1.0 = no dip)


def _phases(d):
    n = (len(d) // 8) * 8
    return d[:n].reshape(-1, 8).mean(axis=0)


def grid_score(img):
    """~1.0 = no 8x8 grid; larger = stronger JPEG blocking. None if the image is too small."""
    y = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = y.shape
    if min(h, w) < 64:
        return None
    dh = np.abs(y[:, 1:] - y[:, :-1]).mean(axis=0)
    dv = np.abs(y[1:, :] - y[:-1, :]).mean(axis=1)
    r = lambda d: _phases(d).max() / (np.median(_phases(d)) + 1e-6)
    return float(np.sqrt(r(dh) * r(dv)))


def ghost_dip(img, qs=range(30, 99)):
    """Strength of the same-quality dip (1.0 = none, smaller = stronger). None if too small."""
    g = img.convert("L")
    W, H = g.size
    if min(W, H) < 80:
        return None
    y = np.asarray(g, dtype=np.float32)
    dh = np.abs(y[:, 1:] - y[:, :-1]).mean(axis=0)
    dv = np.abs(y[1:, :] - y[:-1, :]).mean(axis=1)
    ox, oy = (int(_phases(dh).argmax()) + 1) % 8, (int(_phases(dv).argmax()) + 1) % 8   # estimated grid offset
    s = (min(W - ox, H - oy, 256) // 8) * 8
    x0 = ox + (((W - ox - s) // 2) // 8) * 8
    y0 = oy + (((H - oy - s) // 2) // 8) * 8
    crop = g.crop((x0, y0, x0 + s, y0 + s))
    a = np.asarray(crop, dtype=np.float32)
    nb = s // 8
    # pixels pinned at 0/255 were clipped by the decoder, which breaks the "re-save changes nothing" property,
    # so judge the dip only on 8x8 blocks that contain no pinned pixel
    ok = ((a >= 3) & (a <= 252)).reshape(nb, 8, nb, 8).all(axis=(1, 3))
    if ok.sum() < max(12, 0.05 * nb * nb):
        return 1.0                                   # too little clean evidence to say anything
    d = []
    for q in qs:
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=q)
        buf.seek(0)
        diff = np.abs(a - np.asarray(Image.open(buf), dtype=np.float32)).reshape(nb, 8, nb, 8).mean(axis=(1, 3))
        d.append(diff[ok].mean())
    d = np.array(d)
    best = 1.0
    for i in range(2, len(d) - 2):
        if d[i] < d[i - 1] and d[i] < d[i + 1]:
            best = min(best, d[i] / (min(d[i - 2], d[i + 2]) + 1e-6))
    return float(best)


def has_jpeg_history(img):
    """Returns (detected, grid_score, ghost_dip)."""
    gs, gd = grid_score(img), ghost_dip(img)
    detected = (gs is not None and gs >= GRID_THRESHOLD) or (gd is not None and gd < GHOST_THRESHOLD)
    return detected, gs, gd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in exts)[:args.n]
    rows = [has_jpeg_history(Image.open(f)) for f in files]
    rows = [r for r in rows if r[1] is not None and r[2] is not None]
    g = np.array([r[1] for r in rows]); d = np.array([r[2] for r in rows])
    print(f"{len(rows)} images")
    print(f"grid score  median {np.median(g):.3f}  -> detected (>= {GRID_THRESHOLD}): {(g >= GRID_THRESHOLD).mean():.2f}")
    print(f"ghost dip   median {np.median(d):.3f}  -> detected (<  {GHOST_THRESHOLD}): {(d < GHOST_THRESHOLD).mean():.2f}")
    print(f"EITHER signal detected: {np.mean([r[0] for r in rows]):.2f}")
