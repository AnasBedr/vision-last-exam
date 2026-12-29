# Independent check of fetal timing

This is a provisional instrument-data task. Only the four unsigned PNG matrices and instruction belong in the solver context. No plot, interpolation, padding, gain equalization, marker, label, noise injection or masking was used. The 500-sample display fold puts the weaker rhythm near one cycle per row. The ridge drifts across column boundaries as the rate varies. Reading signed samples in scan order is reversible. A conventional sequence algorithm can use this representation without human visual inspection, which limits the evidence for a specifically visual bottleneck.

## Selection and interpretation

I considered the five source records before any frontier evaluation. The two records with uninterrupted sidecar intervals in the 360–650 ms working range were r04 and r07. The first in filename order, r04, also has wider interval variation. The other three showed gaps or special records and were set aside without attributing the cause. Both continuous records were explored during development. The task uses all of r04, with no excision of noisy or coincident beats. There is no held-out generalization claim.

The source identifies simultaneous spiral scalp acquisition and offline cardiologist verification of automatically proposed R locations. EDF+ timestamps take precedence over a derived annotation export. The two encodings are correlated checks of transcription, not independent physicians. Seven exported times are 1 ms early. A separate zero-phase 15–80 Hz filter and positive peak detector with 365 ms exclusion on the direct channel finds the same number of beats, all within 9 ms of the original annotations.

The smallest interval is 408 ms. The 25 ms allowance covers approximately 10 ms of fiducial variability, another 10 ms of lead-dependent timing and a 5 ms reserve for discretization and overlap. This is a benchmark allowance for beat identification, not a clinical diagnostic limit. Windows cannot intersect. A dropped or inserted beat corrupts adjacent RR estimates even if the average rate appears right. The independent uniform-time chance of hitting even a specified first window with a single uniform first timestamp is at most 51/300000. A stronger prior that knows the beat count and draws a time uniformly in each successive reference-centered cycle of width at least 408 ms has joint probability at most (51/408)^632 under independent sampling.

## Recovery from the public fields

The oracle filters the four fields together in chronological order. It aligns the dominant complexes twice, then fits a local median maternal waveform with independent gains. A residual template learned from the recording gives a response at every sample. Dynamic programming chooses a full chain of candidate peaks with intervals above 360 and at most 650 ms, penalizing abrupt interval changes. These assumptions are specific to this observed rhythm. Do not apply them to arbitrary fetal arrhythmias.

The synchrony check uses detector-estimated maternal centers, which are not clinical annotations. The 52 near-overlaps are diagnostic only. For the fixed 350 ms separation and zero threshold, local matched-filter peaks give the correct count but misplace beats near 11.3 s, 95.8 s and twice near 214 s. Global interval continuity corrects those errors. The full-chain solution agrees with every reference window. Repeating the template and chain stages with disjoint odd and even residual leads gives the same pass result, sharing the initial four-lead maternal alignment. This supports recoverability, without proving unique source decomposition or model difficulty.

## Reproduce

From this task directory use Python 3.12 with NumPy, SciPy, Pillow and scikit-learn. Run the following outside the solver. The first command uses original files if present in the given directory or retrieves them over HTTPS. Add --write to regenerate media and gold after hash verification. Different PNG libraries can change file hashes, so the script also checks all decoded samples.

    python authoring/rebuild.py /tmp
    python authoring/edges.py
    OPENBLAS_NUM_THREADS=1 python authoring/audit.py

See source-check.txt and metrics.txt. The grids report their best F1 using the withheld reference to favor each baseline. F1 uses reference windows hit once divided by the mean of predicted and true counts. The actual verifier uses only exact ordered coverage within tolerance. Local shell checks do not constitute a Harbor run. No blinded frontier trial is claimed.
