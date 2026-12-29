import json, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tests"))
from evaluate import grade

q = json.loads((root / "tests/gt.json").read_text())["r_ms"]


def enc(x):
    return json.dumps({"r_ms": x}).encode()


b = enc(q)
cases = [
    (b, 1),
    (b"{}", 0),
    (b"\xff", 0),
    (b + b" " * 65536, 0),
    (b.replace(b"r_ms", b" r_ms"), 0),
    (b[:-1] + b',"x":0}', 0),
    (b[:-1] + b',"r_\\u006ds":[]}', 0),
    (enc(q[:-1]), 0),
    (enc(q + [299999]), 0),
    (enc(q[::-1]), 0),
    (enc([v + 80 for v in q]), 0),
    (enc(q[::2]), 0),
    (enc([q[0]] + q), 0),
]
for v in [False, None, str(q[0]), float(q[0]), -1, 300000, q[1], {}, []]:
    cases.append((enc([v] + q[1:]), 0))
for delta in [-26, -25, 25, 26]:
    p = q.copy()
    p[100] += delta
    cases.append((enc(p), int(abs(delta) <= 25)))
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "answer.json"
    for i, (raw, expected) in enumerate(cases):
        f.write_bytes(raw)
        assert grade(f, q)["reward"] == expected, i
    print(len(cases), "edge tests passed")
