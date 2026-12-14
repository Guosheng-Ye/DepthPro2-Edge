#!/usr/bin/env bash
# Run from the source root. Only synthetic images are generated.
set -euo pipefail
build=${1:-build-trt}
models=${2:-models}
tmp=$(mktemp -d)
cleanup() {
  rm -f -- "$tmp"/{left,right,front}.{mp4,yaml} "$tmp/input.png" "$tmp/replay.json"
  rmdir "$tmp"
}
trap cleanup EXIT
gst-launch-1.0 -q videotestsrc num-buffers=1 pattern=ball ! video/x-raw,width=512,height=320 ! videoconvert ! pngenc ! filesink location="$tmp/input.png"
for model in dp2s_float dp2s_selective; do
  echo "$model"
  "$build/dp2_run" "$models/$model.engine" "$tmp/input.png" --fx=512 --bench=5 --warmup=2
done

for camera in left right front; do
  w=1280; h=800
  if [ "$camera" = front ]; then w=1024; h=576; fi
  gst-launch-1.0 -q videotestsrc num-buffers=150 pattern=ball ! video/x-raw,format=I420,width=$w,height=$h,framerate=20/1 ! x264enc speed-preset=ultrafast threads=2 ! h264parse ! mp4mux ! filesink location="$tmp/$camera.mp4"
  cat > "$tmp/$camera.yaml" <<YAML
image_size: [$w, $h]
K: [[$w, 0, $((w/2))], [0, $w, $((h/2))], [0, 0, 1]]
D: [-0.05, 0.01, 0, 0, 0]
YAML
done
"$build/dp2_three" "$models/dp2s_float.engine" "$models/dp2s_front288.engine" "$tmp" 5 20 "$tmp/replay.json"
