"""Make clean letter skeletons look as if a finger drew them in the air."""
import json
from pathlib import Path
import cv2
import numpy as np

GRID, MARGIN, PEN = 40, 4, 2.6
SKELETONS = json.loads(Path(__file__).with_name("skeletons.json").read_text())
LETTERS = list(next(iter(SKELETONS.values())))


TAILS = set("ԱԳԴՌ")  # letters told apart from others only by a short tail


def distort(paths, rng, serif=False):
    """paths: list of (n, 2) arrays in a unit box. Returns new paths."""
    paths = [np.asarray(p, np.float32) for p in paths]
    if serif and len(paths) > 2 and rng.random() < 0.6:  # people skip serifs
        size = [np.abs(np.diff(p, axis=0)).sum() for p in paths]
        paths = [p for p, s in zip(paths, size) if s > 0.13] or paths
    pts = np.concatenate(paths)
    cuts = np.cumsum([len(p) for p in paths])[:-1]
    # One smooth warp for the whole letter, so strokes still meet.
    f, ph, amp = rng.uniform(1.2, 5.5, (3, 2)), rng.uniform(0, 6.3, (3, 2)), rng.normal(0, 0.034, (3, 2)) * rng.uniform(0.3, 1.5)
    warped = pts + sum(amp[k] * np.sin(pts[:, ::-1] * f[k] + ph[k]) for k in range(3))
    a, sh = rng.normal(0, 0.13), rng.normal(0, 0.16)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[np.exp(rng.normal(0, 0.17)), sh], [0, 1]])
    out = np.split(warped @ m.T, cuts)
    tremor, roomy = rng.uniform(0, 0.013), rng.random()
    res = []
    for p in out:
        n = len(p)
        if n > 4:
            noise = rng.normal(0, tremor, (n, 2)); noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, 2, 0)) / 1.7
            noise[0] = noise[-1] = 0
            p = p + noise
            if roomy < 0.5:  # quick hands cut corners
                for _ in range(rng.integers(1, 4)):
                    p = np.concatenate([p[:1], (p[:-2] + 2 * p[1:-1] + p[2:]) / 4, p[-1:]])
            t = rng.normal(0, 0.022, 2)  # strokes start and stop a little early or late
            p = p.copy(); p[0] += (p[0] - p[2]) / (np.linalg.norm(p[0] - p[2]) + 1e-6) * t[0]; p[-1] += (p[-1] - p[-3]) / (np.linalg.norm(p[-1] - p[-3]) + 1e-6) * t[1]
        res.append(p + rng.normal(0, 0.008, 2))
    if len(res) > 1 and rng.random() < 0.2:  # the pen was not lifted between two strokes
        i, j = rng.choice(len(res), 2, replace=False)
        res.append(np.stack([res[i][-1], res[j][0]]))
    return res


def rasterize(paths, pen=PEN):
    """Fit into the grid keeping proportions. index.html does the same in net.js."""
    pts = np.concatenate(paths)
    lo, hi = pts.min(0), pts.max(0)
    k = (GRID - 2 * MARGIN) / max((hi - lo).max(), 1e-6)
    off = GRID / 2 - (lo + hi) / 2 * k
    S = 4
    big = np.zeros((GRID * S, GRID * S), np.uint8)
    cv2.polylines(big, [np.int32(np.round(((p * k + off) * S - 0.5) * 16)) for p in paths], False, 255, max(1, round(pen * S)), cv2.LINE_AA, 4)
    return cv2.resize(big, (GRID, GRID), interpolation=cv2.INTER_AREA)


def sample(font, k, rng):
    return distort(SKELETONS[font][LETTERS[k]], rng, "Serif" in font and LETTERS[k] not in TAILS)


def batch(args):
    fonts, n, seed = args
    rng = np.random.default_rng(seed)
    x, y = np.empty((n, GRID, GRID), np.uint8), np.empty(n, np.int64)
    # Plain shapes are closer to finger writing than serif ones, so they come up more often.
    w = np.array([0.4 if "Serif" in f else 1.0 for f in fonts]); w /= w.sum()
    for i in range(n):
        y[i] = i % len(LETTERS)
        x[i] = rasterize(sample(fonts[rng.choice(len(fonts), p=w)], y[i], rng), PEN * rng.uniform(0.8, 1.3))
    return x, y
