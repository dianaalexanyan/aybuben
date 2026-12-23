"""Turn printed Armenian capitals into centre lines: the path a finger would follow.

Usage: python train/skeletons.py FONT_DIR   ->  train/skeletons.json
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

LETTERS = [chr(c) for c in range(0x531, 0x557)]  # 38 capitals; the ligature և has none
SIZE = 220


def bitmap(font, ch):
    im = Image.new("L", (SIZE * 2, SIZE * 2))
    ImageDraw.Draw(im).text((SIZE // 2, SIZE // 3), ch, font=font, fill=255)
    return np.array(im) > 127


def trace(sk):
    """Split a skeleton into paths between junctions and ends."""
    pts = set(zip(*np.nonzero(sk)))
    near = lambda p: [q for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (q := (p[0] + dy, p[1] + dx)) in pts]
    # Two diagonal steps around a corner are one step, not a junction.
    def links(p):
        n = near(p)
        return [q for q in n if q[0] == p[0] or q[1] == p[1] or not any(((p[0], q[1]) == r or (q[0], p[1]) == r) for r in n)]
    nodes = {p for p in pts if len(links(p)) != 2}
    paths, used = [], set()
    for a in nodes:
        for b in links(a):
            if (a, b) in used:
                continue
            path = [a, b]
            while path[-1] not in nodes:
                nxt = [q for q in links(path[-1]) if q != path[-2]]
                if not nxt:
                    break
                path.append(nxt[0])
            used |= {(a, b), (path[-1], path[-2])}
            paths.append(path)
    seen = {p for path in paths for p in path}
    rest = pts - seen
    while rest:  # closed loops without junctions, like O
        path = [next(iter(rest))]
        while True:
            nxt = [q for q in links(path[-1]) if q in rest and q not in path[-2:] and q not in path[1:]]
            nxt = [q for q in nxt if q != path[0]]
            if not nxt:
                break
            path.append(nxt[0]); rest.discard(nxt[0])
        rest.discard(path[0]); rest -= set(path)
        if len(path) > 12:
            paths.append(path + [path[0]])
    return paths, nodes


def clean(sk, thick):
    """Remove the short spurs that skeletonising leaves at corners."""
    for _ in range(3):
        paths, nodes = trace(sk)
        ends = {p for p in nodes if sum(p in (q[0], q[-1]) for q in paths) == 1}
        drop = [q for q in paths if len(q) < thick * 0.8 and (q[0] in ends) != (q[-1] in ends)]
        if not drop:
            break
        for q in drop:
            for p in (q[:-1] if q[0] in ends else q[1:]):
                sk[p] = False
        sk = skeletonize(sk)
    return trace(sk)[0]


def main(folder):
    out = {}
    for file in sorted(Path(folder).glob("*.ttf")):
        font = ImageFont.truetype(str(file), SIZE)
        glyphs = {}
        for ch in LETTERS:
            bm = bitmap(font, ch)
            sk = skeletonize(bm)
            paths = clean(sk, bm.sum() / max(1, sk.sum()))
            ys, xs = np.nonzero(bm)
            s = max(np.ptp(ys), np.ptp(xs))
            cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
            glyphs[ch] = [[[round((x - cx) / s, 3), round((y - cy) / s, 3)] for y, x in (p[::5] + ([p[-1]] if (len(p) - 1) % 5 else []))]
                          for p in paths if len(p) > 3]
        out[file.stem] = glyphs
    Path(__file__).with_name("skeletons.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print({k: sum(map(len, v.values())) for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1])
