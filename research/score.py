"""Score raw DP2-S outputs against paired TUM depth frames and the PyTorch baseline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .tum import FX, SIZE
else:
    from tum import FX, SIZE


def meters(path):
    raw = np.fromfile(path, dtype="<f4").reshape(SIZE[::-1])
    if not np.isfinite(raw).all():
        raise ValueError(f"Non-finite inverse depth in {path}")
    return np.divide(FX / SIZE[0], raw, where=raw > 0, out=np.zeros_like(raw))


def compare(pred, ref, sensor):
    """Use one sensor mask for every model. Invalid predictions remain in the denominator."""
    mask = (sensor >= 0.3) & (sensor <= 5.0)
    if not mask.any():
        raise ValueError("No valid sensor pixels in frame")
    z, target = pred[mask].astype(float), sensor[mask].astype(float)
    diff = z - target
    relative = np.abs(diff) / target
    within = (z < 1.25 * target) & (target < 1.25 * z)
    fp = (ref >= 0.3) & (ref <= 5.0)
    if not fp.any():
        raise ValueError("No valid FP32 pixels in frame")
    return dict(pixels=z.size, invalid=int(np.count_nonzero(z <= 0)),
                abs_rel=float(relative.mean()), rmse_m=float(np.sqrt(np.mean(diff**2))),
                delta1=float(within.mean()),
                fp32_med_rel=float(np.median(np.abs(pred[fp] / ref[fp] - 1))))


def summarize(rows):
    summary = {k: sum(r[k] for r in rows) for k in ("pixels", "invalid")}
    for k in ("abs_rel", "rmse_m", "delta1"):
        summary[k] = float(np.mean([r[k] for r in rows]))
    summary["fp32_med_rel"] = float(np.median([r["fp32_med_rel"] for r in rows]))
    return summary


def score(data, reference, predictions):
    pairs = json.loads((data / "pairs.json").read_text())
    names = [f"{i:06d}" for i in range(len(pairs))]
    expected = {f"{name}.bin" for name in names}
    for folder in predictions:
        if {p.name for p in folder.glob("*.bin")} != expected:
            raise ValueError(f"{folder} must contain exactly one numbered .bin per input frame")
    if len({p.name for p in predictions} | {"fp32"}) != len(predictions) + 1:
        raise ValueError("Use unique prediction directory names, excluding fp32")
    rows = {name: [] for name in ["fp32", *(p.name for p in predictions)]}
    for name in names:
        sensor = cv2.imread(str(data / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        if sensor is None or sensor.dtype != np.uint16 or sensor.shape != SIZE[::-1]:
            raise ValueError(f"Expected uint16 registered depth for frame {name}")
        sensor = sensor.astype(np.float64) / 5000
        ref = meters(reference / f"{name}.ref")
        rows["fp32"].append(compare(ref, ref, sensor))
        for folder in predictions:
            pred = meters(folder / f"{name}.bin")
            rows[folder.name].append(compare(pred, ref, sensor))
    return {"scene": "TUM RGB-D fr1/desk", "frames": len(pairs), "fx_px": FX,
            "max_gap_ms": max(r["gap_ms"] for r in pairs),
            "median_gap_ms": float(np.median([r["gap_ms"] for r in pairs])),
            "summary": {k: summarize(v) for k, v in rows.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("predictions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = score(args.data, args.reference, args.predictions)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
