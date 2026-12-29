# Recover a continuous fetal beat sequence

A monitor needs beat-to-beat timing through a change in fetal heart rate. Four synchronous maternal abdominal electrode fields are in /workspace/field1.png through /workspace/field4.png. Each contains a mixture of maternal and fetal electrical activity, motion and noise. Follow the fetal complexes even as their phase wraps or they coincide with stronger maternal complexes. A coincidence still counts as one fetal beat. Do not report maternal beats.

Each field is a 500-column by 600-row lossless 16-bit grayscale raster of one channel. Read at full depth. For unsigned value u, the signed ADC code is u − 32768 (nominally 0.1 microvolt per code). Each pixel is one original 1 kHz measurement. With zero-based x increasing right and y down from top left, time in milliseconds is 500*y + x. Each row continues directly from the last. The 500 ms fold is a display period, not a beat interval. The four fields have the same clock and no gaps.

Estimate the times of all fetal R waves over the full 300 seconds, including the first and last. Target the fiducials that a simultaneous direct fetal ECG would record. Small lead-dependent offsets are allowed. Use the whole multichannel pattern and continuity of successive intervals to distinguish overlapping sources.

Write /workspace/answer.json as one UTF-8 JSON object (regular file, at most 65536 bytes) with exactly this schema, extending the array as needed.

```json
{"r_ms": [<integer>, <integer>, ...]}
```

Use strictly increasing integer millisecond indices from 0 through 299999 inclusive. No decimal or exponent notation, booleans, duplicate, extra or padded keys. Reward is 1 only for the correct number of beats with every time within ±25 ms inclusive of its corresponding reference in chronological order. All other submissions score 0.
