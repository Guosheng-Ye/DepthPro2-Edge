"""Prepare TUM RGB-D fr1/desk for evaluation or fr3/cabinet for calibration."""
import argparse
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np

SCENE = "rgbd_dataset_freiburg1_desk"
FX = 525.0 * 512 / 640
SIZE = (512, 320)


def match(rgb, depth, count):
    """Mutual nearest timestamps, within 10 ms. Sample uniformly by matched index."""
    gap = np.abs(np.subtract.outer(rgb, depth))
    nearest = gap.argmin(axis=1)
    reverse = gap.argmin(axis=0)
    candidates = [(i, j) for i, j in enumerate(nearest)
                  if reverse[j] == i and gap[i, j] <= 0.010]
    if not 1 <= count <= len(candidates):
        raise ValueError(f"Choose 1 to {len(candidates)} pairs")
    return [candidates[i] for i in np.linspace(0, len(candidates) - 1, count, dtype=int)]


def read_index(stream):
    rows = (line.split() for line in stream if line.strip() and not line.startswith(b"#"))
    return sorted((float(t), path.decode()) for t, path in rows)


def write_frames(archive, out, paths):
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name not in paths:
                continue
            kind, n = paths.pop(member.name)
            buf = np.frombuffer(tar.extractfile(member).read(), np.uint8)
            pixels = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if pixels is None or pixels.shape[:2] != (480, 640):
                raise ValueError(f"Unexpected dimensions for {member.name}")
            interp = cv2.INTER_AREA if kind == "rgb" else cv2.INTER_NEAREST_EXACT
            small = cv2.resize(pixels[40:440], SIZE, interpolation=interp)
            if not cv2.imwrite(str(out / kind / f"{n:06d}.png"), small):
                raise OSError(member.name)
    if paths:
        raise ValueError(f"Missing {len(paths)} archive members")


def prepare_calibration(archive, out, count):
    """Sample RGB files from a different scene without mixing in the test sequence."""
    with tarfile.open(archive, "r|gz") as tar:
        names = sorted(m.name for m in tar if m.name.startswith("rgbd_dataset_freiburg3_cabinet/rgb/")
                       and m.name.endswith(".png"))
    if not 1 <= count <= len(names):
        raise ValueError(f"Requested {count} frames, found {len(names)} in fr3/cabinet")
    (out / "rgb").mkdir(parents=True, exist_ok=False)
    indices = np.linspace(0, len(names) - 1, count, dtype=int)
    write_frames(archive, out, {names[i]: ("rgb", n) for n, i in enumerate(indices)})
    print(f"Prepared {count} calibration images from {len(names)} RGB frames in fr3/cabinet.")


def prepare(archive, out, count):
    for part in ("rgb", "depth"):
        (out / part).mkdir(parents=True, exist_ok=False)

    # Read archive members in their stored order. Never unpack arbitrary member paths.
    indices = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            for kind in ("rgb", "depth"):
                if member.name == f"{SCENE}/{kind}.txt":
                    indices[kind] = read_index(tar.extractfile(member))
    rgb, depth = indices["rgb"], indices["depth"]
    pairs = match([t for t, _ in rgb], [t for t, _ in depth], count)
    rows, paths = [], {}
    for n, (i, j) in enumerate(pairs):
        rows.append({"frame": n, "rgb": rgb[i][1], "depth": depth[j][1],
                     "gap_ms": round(1000 * abs(rgb[i][0] - depth[j][0]), 3)})
        for kind in ("rgb", "depth"):
            paths[f"{SCENE}/{rows[-1][kind]}"] = (kind, n)
    write_frames(archive, out, paths)
    (out / "pairs.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Prepared {count} pairs. fx = {FX:g} px. Max gap {max(r['gap_ms'] for r in rows):g} ms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--calibration", action="store_true", help="Read only RGB from fr3/cabinet")
    args = parser.parse_args()
    run = prepare_calibration if args.calibration else prepare
    run(args.archive, args.out, args.count)
