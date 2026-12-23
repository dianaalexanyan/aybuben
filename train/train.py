"""Train the letter network.

python train/train.py            measure on fonts the network has never seen
python train/train.py --final    train on every font and write model.js
"""
import base64, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from augment import GRID, LETTERS, SKELETONS, batch, sample

HELD_OUT = ["GoogleSans", "IosevkaCharon"]
ROUNDS, PER_ROUND, PASSES = 5, 38 * 1600, 2


def network():
    c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*c(1, 16), *c(16, 32), *c(32, 64), nn.Flatten(), nn.Dropout(0.25), nn.Linear(64 * 25, 96), nn.ReLU(), nn.Dropout(0.25), nn.Linear(96, len(LETTERS)))


def make(pool, fonts, n, seed):
    parts = list(pool.map(batch, [(fonts, 38 * 200, seed * 1000 + i) for i in range(n // (38 * 200))]))
    return torch.from_numpy(np.concatenate([p[0] for p in parts])), torch.from_numpy(np.concatenate([p[1] for p in parts]))


def fit(net, pool, fonts, seed=1):
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    steps = ROUNDS * PASSES * (PER_ROUND // 128)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps + 5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for r in range(ROUNDS):
        t = time.time(); x, y = make(pool, fonts, PER_ROUND, seed + r); made = time.time() - t
        net.train(); total = 0
        for _ in range(PASSES):
            order = torch.randperm(len(x))
            for i in range(0, len(x) - 127, 128):
                j = order[i:i + 128]
                loss = loss_fn(net(x[j, None].float() / 255), y[j]); opt.zero_grad(); loss.backward(); opt.step(); plan.step(); total += loss.item()
        print(f"round {r + 1}: loss {total / (PASSES * (len(x) // 128)):.3f}  (data {made:.0f}s, total {time.time() - t:.0f}s)", flush=True)


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([net(x[i:i + 512, None].float() / 255) for i in range(0, len(x), 512)])


def report(net, x, y, title):
    p = predict(net, x); top = p.topk(3, 1).indices
    a1, a3 = (top[:, 0] == y).float().mean().item(), (top == y[:, None]).any(1).float().mean().item()
    print(f"{title}: top-1 {a1:.1%}, top-3 {a3:.1%} on {len(y)} samples")
    m = np.zeros((38, 38), int); np.add.at(m, (y.numpy(), top[:, 0].numpy()), 1)
    worst = sorted(((m[i, j] / m[i].sum(), LETTERS[i], LETTERS[j]) for i in range(38) for j in range(38) if i != j), reverse=True)[:8]
    print("  most confused:", ", ".join(f"{a}→{b} {v:.0%}" for v, a, b in worst))
    return {"top1": round(a1, 4), "top3": round(a3, 4), "samples": len(y), "confused": [[a, b, round(float(v), 3)] for v, a, b in worst]}


def export(net, path):
    """Fold batch norm into the convolutions and store weights as 8-bit integers."""
    layers, mods = [], list(net)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Conv2d):
            bn = mods[i + 1]; s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w, b = m.weight * s[:, None, None, None], bn.bias + (m.bias - bn.running_mean) * s
        elif isinstance(m, nn.Linear):
            w, b = m.weight, m.bias
        else:
            continue
        w, b = w.detach().numpy(), b.detach().numpy()
        k = np.abs(w).max() / 127
        layers.append({"shape": list(w.shape), "scale": float(k), "weights": base64.b64encode(np.round(w / k).astype(np.int8).tobytes()).decode(), "bias": [round(float(v), 5) for v in b]})
    data = json.dumps({"letters": LETTERS, "grid": GRID, "layers": layers}, ensure_ascii=False, separators=(",", ":"))
    path.write_text(f"/* Trained by train/train.py */\nvar MODEL = {data};\nif (typeof module === 'object') module.exports = MODEL; else window.MODEL = MODEL;\n")


def main():
    torch.manual_seed(7)
    final, root, fonts = "--final" in sys.argv, Path(__file__).parent.parent, list(SKELETONS)
    with ProcessPoolExecutor(2) as pool:
        net = network()
        if final:
            fit(net, pool, fonts, 50); export(net, root / "model.js")
            rng = np.random.default_rng(99)  # strokes and answers for checking the JavaScript copy
            cases = [{"y": k, "strokes": [np.round(p, 3).tolist() for p in sample(f, k, rng)]} for k in range(38) for f in rng.choice(fonts, 4)]
            (root / "test" / "strokes.json").write_text(json.dumps(cases, separators=(",", ":")))
        else:
            seen = [f for f in fonts if f not in HELD_OUT]
            fit(net, pool, seen)
            out = {"new_shapes": report(net, *make(pool, HELD_OUT, 38 * 400, 900), "Fonts never seen"), "seen_shapes": report(net, *make(pool, seen, 38 * 400, 901), "Fonts seen, new distortions")}
            (root / "train" / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
