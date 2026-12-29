import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, correlate


def bp(x, l=12, h=70):
    return sosfiltfilt(butter(3, [l, h], fs=1000, btype="bandpass", output="sos"), x)


def clean(x):
    """Align dominant complexes, then subtract local robust templates with lead-specific gains."""
    y = bp(x)
    z = np.linalg.norm(y, axis=0)
    m = find_peaks(z, distance=410, height=np.percentile(z, 96))[0]
    k = np.arange(-85, 86)
    m = m[(m > 110) & (m < len(z) - 110)]
    for _ in range(2):
        a = y[:, m[:, None] + k]
        t = np.median(a, axis=1)
        c = sum(correlate(v, w, mode="same") for v, w in zip(y, t))
        m += np.argmax(c[m[:, None] + np.arange(-20, 21)], axis=1) - 20
    a = y[:, m[:, None] + k].copy()
    for j, p in enumerate(m):
        t = np.median(a[:, max(0, j - 20) : j + 21], axis=1)
        y[:, p + k] -= (
            t * (t * a[:, j]).sum(1, keepdims=True) / (t * t).sum(1, keepdims=True)
        )
    return y, m


def scores(y):
    """Learn a common multilead waveform from separated residual maxima."""
    p = find_peaks(np.median(y[1:], axis=0), distance=350)[0]
    k = np.arange(-35, 36)
    p = p[(p > 40) & (p < y.shape[1] - 40)]
    t = np.median(y[:, p[:, None] + k], axis=1)
    c = sum(correlate(v, w, mode="same") for v, w in zip(y, t)) / (t * t).sum()
    return c


def ridge(c):
    """Trace a full-length ridge with state (previous peak, peak). Penalize RR acceleration."""
    p = find_peaks(c, distance=24, height=0.11)[0]
    v = np.clip(c[p], 0, 1.05) - 0.3
    cost = {}
    parent = {}
    for j, t in enumerate(p):
        for i in range(np.searchsorted(p, t - 650), np.searchsorted(p, t - 360)):
            if i not in cost:
                continue
            pairs = cost[i]
            score, h = max(
                (
                    (
                        s - 0.0004 * min(90, abs(t - 2 * p[i] + p[h])) ** 2
                        if h >= 0
                        else s
                    ),
                    h,
                )
                for h, s in pairs.items()
            )
            cost.setdefault(j, {})[i] = v[j] + score
            parent[i, j] = h
        if t < 650:
            cost.setdefault(j, {})[-1] = v[j]
    _, i, j = max(
        (s, i, j) for j in cost if p[j] > len(c) - 650 for i, s in cost[j].items()
    )
    out = [p[j]]
    while i >= 0:
        out.append(p[i])
        i, j = parent[i, j], i
    return np.array(out[::-1])


def read(ws):
    from PIL import Image

    return np.stack(
        [
            np.asarray(Image.open(ws / f"field{i}.png"), dtype=float).ravel() - 32768
            for i in range(1, 5)
        ]
    )


if __name__ == "__main__":
    import json, sys
    from pathlib import Path

    ws = Path(sys.argv[1])
    residual, _ = clean(read(ws))
    times = ridge(scores(residual))
    (ws / "answer.json").write_text(json.dumps({"r_ms": times.tolist()}))
