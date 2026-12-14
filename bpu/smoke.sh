#!/usr/bin/env bash
# Use an existing HBM and a locally generated test pattern, without a camera.
set -eu
runner=$1
model=$2
tmp=$(mktemp -d)
cleanup() {
  rm -f -- "$tmp/test.bmp" "$tmp/000000_mm.png" "$tmp/000000_color.png"
  rmdir "$tmp"
}
trap cleanup EXIT
python3 - "$tmp/test.bmp" <<'PY'
import struct
import sys

w, h = 512, 320
pixels = bytes(c for y in range(h) for x in range(w) for c in (x//2, y//2, 60 + 120*((x//64 + y//64) % 2)))
header = struct.pack("<2sIHHI", b"BM", 54 + len(pixels), 0, 0, 54)
dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixels), 0, 0, 0, 0)
with open(sys.argv[1], "wb") as stream:
    stream.write(header + dib + pixels)
PY
"$runner" "$model" "$tmp/test.bmp" --fx=512 --warmup=0 --out="$tmp"
test -s "$tmp/000000_mm.png" && test -s "$tmp/000000_color.png"
