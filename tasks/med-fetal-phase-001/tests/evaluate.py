import json
import os
import stat
import sys
from pathlib import Path


def reject(*args):
    raise ValueError("invalid")


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        reject()
    return dict(pairs)


def grade(path, q):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            reject()
        with os.fdopen(
            os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb"
        ) as f:
            b = f.read(65537)
        if len(b) > 65536:
            reject()
        obj = json.loads(
            b.decode("utf8"),
            object_pairs_hook=unique,
            parse_constant=reject,
            parse_float=reject,
        )
        if type(obj) != dict or set(obj) != {"r_ms"}:
            reject()
        p = obj["r_ms"]
        if type(p) != list or any(type(x) != int or not 0 <= x < 300000 for x in p):
            reject()
        if any(a >= b for a, b in zip(p, p[1:])):
            reject()
        if len(p) != len(q):
            return {"reward": 0, "reason": "count", "submitted": len(p)}
        bad = [i for i, (x, y) in enumerate(zip(p, q)) if abs(x - y) > 25]
        return {"reward": int(not bad), "outside_tolerance_indices": bad}
    except (OSError, ValueError, RecursionError, OverflowError, TypeError):
        return {"reward": 0, "reason": "missing or invalid answer"}


if __name__ == "__main__":
    ws, logs = map(Path, sys.argv[1:])
    q = json.loads(Path(__file__).with_name("gt.json").read_text())["r_ms"]
    report = grade(ws / "answer.json", q)
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "report.json").write_text(json.dumps(report) + "\n")
    (logs / "reward.txt").write_text(str(report["reward"]) + "\n")
