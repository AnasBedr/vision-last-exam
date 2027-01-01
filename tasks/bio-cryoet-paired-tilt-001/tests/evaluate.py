"""Strict deterministic binary grading; no dependencies or network."""
import argparse
import json
from pathlib import Path

KEYS = tuple(f"field_{f}_{i:02d}" for f in "abc" for i in (1,2))
ANGLES = {-9, -6, -3, 3, 6, 9}

def reject_constant(value):
    raise ValueError(f"Non-JSON constant {value}")

def strict_pairs(pairs):
    result = {}
    stripped = set()
    for key, value in pairs:
        if key in result or key.strip() in stripped or key != key.strip():
            raise ValueError("Duplicate or whitespace-colliding object key")
        result[key] = value
        stripped.add(key.strip())
    return result

def load(path):
    # Reject excessively large or missing files without unbounded parsing.
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("missing, symlink or oversized file")
    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=strict_pairs, parse_constant=reject_constant)

def validate(data):
    if type(data) is not dict or set(data) != {"tilt_angles_deg"}:
        raise ValueError("wrong top-level fields")
    values = data["tilt_angles_deg"]
    if type(values) is not dict or set(values) != set(KEYS):
        raise ValueError("exactly the six view keys required")
    if any(type(value) is not int for value in values.values()):
        raise ValueError("angles must be JSON integers")
    if set(values.values()) != ANGLES:
        raise ValueError("angles must form the exact stated bijection")
    if any(values[f"field_{f}_01"] != -values[f"field_{f}_02"] for f in "abc"):
        raise ValueError("pairs must be equal magnitude and opposite sign")
    return values

def grade(gt_path, prediction):
    result = {"reward": 0, "valid": False, "correct": 0, "total": 6, "correct_fields": 0, "total_fields": 3}
    try:
        gt = validate(load(gt_path))
        pred = validate(load(prediction))
        result["valid"] = True
        result["correct"] = sum(pred[k] == gt[k] for k in KEYS)
        result["correct_fields"] = sum(all(pred[f"field_{f}_{i:02d}"] == gt[f"field_{f}_{i:02d}"] for i in (1,2)) for f in "abc")
        result["reward"] = int(result["correct"] == 6)
    except (OSError, ValueError, UnicodeError, TypeError, RecursionError, OverflowError):
        result["reason"] = "invalid or missing answer"
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--reward", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = grade(args.gt, args.pred)
    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{result['reward']}\n")
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))

if __name__ == "__main__":
    main()
