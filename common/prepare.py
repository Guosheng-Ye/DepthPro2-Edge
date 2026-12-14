"""Convert rectified images to calibration tensors or paired PNG and FP32 references."""
import argparse
from math import gcd
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

if __package__:
    from .export_utils import CHECKPOINT, UPSTREAM, load_model
else:
    from export_utils import CHECKPOINT, UPSTREAM, load_model


def center_crop(image, h, w):
    """Keep the largest centered rectangle with the exact requested aspect ratio."""
    rows, cols = image.shape[:2]
    divisor = gcd(h, w)
    rh, rw = h // divisor, w // divisor
    scale = min(rows // rh, cols // rw)
    if not scale:
        raise ValueError("Image too small for the requested aspect ratio")
    height, width = scale * rh, scale * rw
    top, left = (rows - height) // 2, (cols - width) // 2
    return image[top:top+height, left:left+width]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", default=UPSTREAM, type=Path, help="Apple checkout (default: %(default)s)")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--size", default="320x512", help="Height x width, e.g. 320x512 or 288x512")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--crop", action="store_true", help="Center-crop to the target ratio before resizing")
    parser.add_argument("--reference", type=Path, nargs="?", const=CHECKPOINT, metavar="CHECKPOINT",
                        help=f"Generate evaluation pairs using a checkpoint (default: {CHECKPOINT})")
    args = parser.parse_args()
    try:
        h, w = map(int, args.size.lower().split("x"))
    except ValueError:
        parser.error("--size must use HxW format, for example 320x512")
    if min(h, w) <= 0 or h % 32 or w % 32:
        parser.error("Expected positive multiples of 32")
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        parser.error("No input images")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory so different frame sets are not mixed")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reference:
        model, transform = load_model(args.upstream, args.reference)
    else:
        sys.path.insert(0, str(args.upstream / "src"))
        from depth_pro_2.model import to_normalized_tensor

    for i, path in enumerate(files):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable image: {path}")
        if args.crop:
            bgr = center_crop(bgr, h, w)
        elif bgr.shape[0]*w != bgr.shape[1]*h:
            raise ValueError(f"Incompatible aspect ratio: {path}. Use --crop for a center crop.")
        small = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        stem = args.out / f"{i:06d}"
        if args.reference:
            ref = model(transform(rgb)[None])
            if not cv2.imwrite(str(stem.with_suffix(".png")), small):
                raise OSError(f"Cannot save {stem}.png")
            ref.numpy().astype("<f4").tofile(stem.with_suffix(".ref"))
        else:
            x = to_normalized_tensor(rgb, torch.device("cpu"))[None]
            np.save(stem.with_suffix(".npy"), x.numpy())
    print(f"Wrote {len(files)} frames at {h}x{w} to {args.out}")


if __name__ == "__main__":
    main()
