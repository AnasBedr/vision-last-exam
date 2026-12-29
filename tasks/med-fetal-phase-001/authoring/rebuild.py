"""Verify the source and rederive every input and reference. Use --write to rebuild."""

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://physionet.org/files/adfecgdb/1.0.0/"


def get(name, digest):
    path = Path(sys.argv[1]) / name
    b = path.read_bytes() if path.exists() else urlopen(BASE + name, timeout=120).read()
    assert hashlib.sha256(b).hexdigest() == digest
    print(name, digest)
    return b


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    write = "--write" in sys.argv
    edf = get(
        "r04.edf", "8ce5afe16194d45097a3c41c263ca122f83f9166441605c2c7a1b261f3ba478f"
    )
    side = get(
        "r04.edf.qrs",
        "30209edc4fc13042a4afde3c849e81e13d7676b375b3931e3297181dc6e8021d",
    )
    assert (
        edf[256:352].split()
        == b"Direct_1 Abdomen_1 Abdomen_2 Abdomen_3 Abdomen_4 EDF Annotations".split()
    )
    assert edf[236:256].split() == [b"60", b"5", b"6"]
    blocks = np.frombuffer(edf, "<i2", offset=1792).reshape(60, 25500)
    channels = blocks[:, :25000].reshape(60, 5, 5000).transpose(1, 0, 2).reshape(5, -1)
    # Parse the EDF+ time-stamped annotation list separately from the WFDB deltas.
    stamps = re.findall(rb"\+(\d+)\.(\d{3})\x14QRS\x14", blocks[:, 25000:].tobytes())
    q = np.array([1000 * int(s) + int(ms) for s, ms in stamps])
    assert (
        side[:36].hex()
        == "005818fc23232074696d65207265736f6c7574696f6e3a203130303000ecffffffff0100"
    )
    words = np.frombuffer(side, "<u2", offset=36)
    assert words[-1] == 0 and (words[:-1] >> 10 == 1).all()
    delta = q - np.cumsum(words[:-1] % 1024, dtype=int)
    assert set(delta) == {0, 1} and delta.sum() == 7
    print("EDF minus sidecar +1 ms at zero-based indices", np.flatnonzero(delta))
    # A separate physical check. Never use these detected peaks to label the task.
    scalp = sosfiltfilt(
        butter(3, [15, 80], btype="bandpass", fs=1000, output="sos"), channels[0]
    )
    peaks = find_peaks(scalp, distance=365)[0]
    assert peaks.shape == q.shape and np.max(abs(peaks - q)) <= 15
    print(
        "beats, scalp max offset, RR range (ms)",
        len(q),
        max(abs(peaks - q)),
        min(np.diff(q)),
        max(np.diff(q)),
    )
    gold = ROOT / "tests/gt.json"
    obj = {"r_ms": q.tolist()}
    if write:
        gold.write_text(json.dumps(obj) + "\n")
    assert json.loads(gold.read_text()) == obj
    for j, row in enumerate(channels[1:], 1):
        a = (row.astype(int) + 32768).reshape(600, 500).astype("uint16")
        path = ROOT / f"environment/assets/field{j}.png"
        if write:
            Image.fromarray(a).save(path, compress_level=0)
        with Image.open(path) as im:
            assert not im.info and np.array_equal(np.array(im), a)
        print(
            path.name,
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    main()
