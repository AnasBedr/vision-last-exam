# Recover paired microscope tilt records from experimental images

A cryogenic transmission electron microscope acquired tilt series from three different fields of view of the same specimen preparation. Six image records lost their nominal motor-angle labels. Each field contributes one pair of equal-magnitude, opposite-sign tilts; all three fields have different magnitudes. Recover the complete signed association from the supplied images and physical acquisition specifications. The fields are independent, so features in one field need not correspond to another.

## Files

The seven PNGs are in /workspace/. The two images of each field share the same physical field:

- field_a_01.png and field_a_02.png
- field_b_01.png and field_b_02.png
- field_c_01.png and field_c_02.png

The field tilt magnitudes are exactly 3, 6, and 9 degrees, each used in one field. Within each field, one image is the negative tilt and one the positive tilt; the assignment of 01 vs 02 is unknown. A seventh image, reference_positive.png, comes from a separate field at the known nominal +30 degree stage position, with the same microscope and detector handedness. It can establish the convention for the positive sign.

Each PNG contains a 2-row by 4-column montage of eight non-overlapping 736×736 detector tiles (2944 columns × 1472 rows). The tile upper-left detector coordinates in pixels are:

- x (columns, increasing right): 128, 1152, 2176, 3200
- y (rows, increasing down): 1280, 3712

Rows and columns in the montage follow the detector-coordinate order. The original sensor image is 4092×5760 pixels. These are not contiguous specimen regions; the stated coordinates give their separation.

Detector sampling at the specimen is 2.1 Å/pixel. Acceleration voltage is 300 kV (electron wavelength approximately 0.0197 Å). Spherical aberration is 2.7 mm; the recorded additional CTF phase shift is zero. The tilt axis is approximately perpendicular to the detector x direction, within about 5 degrees. The detector handedness is not specified; use the labeled positive reference if necessary. Mean defocus and astigmatism may change across views; each field may have its own small specimen-plane pre-tilt and surface imperfections. The two images of the same field share its specimen geometry. Because these are near-normal stage tilts, a local specimen plane may already be inclined by a comparable amount; distinguish nominal motor angle from local apparent tilt.

Motion-corrected images were contrast-standardized with a monotonic equal-histogram transformation; unequal intensity order is preserved and ties are resolved deterministically. Every PNG has the same dimensions, histogram and encoded length. Brightness or file size alone is not a reliable tilt cue.

## Output

Write /workspace/answer.json as a regular UTF-8 JSON file (not a symlink; maximum 64 KiB). Its only top-level key is "tilt_angles_deg", mapping the six unlabeled view stems to their nominal signed tilt angles as JSON integers. Use all six angle values -9, -6, -3, 3, 6, 9 exactly once; the two angles assigned to each field must be equal in magnitude and opposite in sign.

Schema (placeholders, not an example answer):

{"tilt_angles_deg":{"field_a_01":<integer>,"field_a_02":<integer>,"field_b_01":<integer>,"field_b_02":<integer>,"field_c_01":<integer>,"field_c_02":<integer>}}

The reward is 1 only when all six associations equal the original instrument acquisition-angle log, otherwise 0. The verifier also reports how many fields/views are correct (no partial reward). Missing or malformed answer files, duplicate/extra/whitespace-colliding keys, non-integer values (including booleans), invalid angles, or assignments that do not satisfy the signed-pair and global-magnitude constraints score 0. No network or outside information is needed.
