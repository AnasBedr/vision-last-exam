"""Separate recovery, scoring and ablation. Best-of grids are privileged comparisons."""

import json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import label, maximum_position, gaussian_filter
from sklearn.decomposition import FastICA

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "solution"), str(root / "tests")]
from recover import bp, clean, scores, ridge, read
from evaluate import grade

ws = root / "environment/assets"
q = np.array(json.loads((root / "tests/gt.json").read_text())["r_ms"])


def result(p):
    p = np.array(sorted(p), int)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "answer.json"
        f.write_text(json.dumps({"r_ms": p.tolist()}))
        reward = grade(f, q)["reward"]
    hits = int((abs(q[:, None] - p) <= 25).any(axis=1).sum()) if len(p) else 0
    return (round(2 * hits / (len(q) + len(p)), 6), hits, len(p), reward)


def best(name, entries):
    print(name, max((result(p), str(desc)) for desc, p in entries))


print("F1, reference windows hit, predictions, reward / best setting")
print("text 130 bpm", result(np.arange(230, 300000, 60000 / 130).round()))
from PIL import Image

width, height = Image.open(ws / "field1.png").size
print("metadata one per row", result(np.arange(height) * width + width // 2))
rng = np.random.default_rng(127)
print(
    "random phase per row",
    result(np.arange(height) * width + rng.integers(0, width, height)),
)
x = read(ws)


def components():
    for blur in [0, 1, 2]:
        a = gaussian_filter(np.linalg.norm(x, axis=0).reshape(600, 500), blur)
        for pct in [90, 95, 97, 99]:
            labels, n = label(a > np.percentile(a, pct))
            yield (blur, pct), [
                500 * i + j for i, j in maximum_position(a, labels, np.arange(1, n + 1))
            ]


best("2D components", components())


def grid(kind):
    for low, high in [(5, 45), (12, 70), (20, 90)]:
        y = bp(x, low, high)
        if kind == "ICA":
            y = FastICA(random_state=42, max_iter=300).fit_transform(y.T).T
        if kind == "PCA":
            y = np.linalg.svd(y, full_matrices=False)[2]
        for j, s in enumerate(np.vstack([y, -y, abs(y)])):
            for d in [340, 380, 400]:
                yield (low, high, j, d), find_peaks(s, distance=d)[0]


for kind in ["raw", "PCA", "ICA"]:
    best(kind, grid(kind))
y, m = clean(x)
c = scores(y)
best(
    "local subtraction",
    (
        ((j, d), find_peaks(s, distance=d)[0])
        for j, s in enumerate([*y, np.median(y[1:], axis=0)])
        for d in [350, 390, 400]
    ),
)
best(
    "matched filter",
    (
        ((d, h), find_peaks(c, distance=d, height=h)[0])
        for d in [340, 350, 380, 390, 400]
        for h in [0, 0.2, 0.3, 0.45, 0.6]
    ),
)
for name, s in [
    ("full", c),
    ("exclude first", scores(y[1:])),
    ("odd leads", scores(y[::2])),
    ("even leads", scores(y[1::2])),
]:
    try:
        p = ridge(s)
    except ValueError:
        print(name, "no full path")
        continue
    print(name, result(p))
    if name == "full":
        e = abs(p - q)
        overlap = abs(m[:, None] - q).min(axis=0) <= 25
        print(
            "median/p95/max ms",
            np.percentile(e, [50, 95, 100]),
            "maternal overlaps",
            sum(overlap),
            "max ms",
            max(e[overlap]),
        )
        print(
            "weakest chosen template response",
            min(c[p]),
            "max RR step ms",
            max(abs(np.diff(q, 2))),
        )
        assert result(p)[-1] == 1
