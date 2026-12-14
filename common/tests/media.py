"""Exercise dp2_run's actual media path using the host-only test engine."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

runner = Path(sys.argv[1]).resolve()


def run(*args, error=None, short=False):
    model = [] if short else ["stub"]
    result = subprocess.run([runner, *model, *args, "--warmup=0"], cwd=work,
                            text=True, capture_output=True, timeout=20)
    if error:
        assert result.returncode and error in result.stderr, result
    elif result.returncode:
        raise RuntimeError(result.stderr)


def read_video(name, frames, fps):
    cap = cv2.VideoCapture(str(work / name))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.1
    for _ in range(frames):
        ok, frame = cap.read()
        assert ok and frame.shape == (32, 64, 3)
    assert not cap.read()[0]
    cap.release()


with TemporaryDirectory() as tmp:
    work = Path(tmp)
    if "--gst" in sys.argv:
        run("gst:videotestsrc is-live=true num-buffers=4 ! "
            "video/x-raw,format=BGR,width=128,height=64,framerate=10/1 ! appsink",
            "--fx=64", "--out=png", "--video-out=depth.avi",
            "--stream-out=appsrc ! videoconvert ! jpegenc ! multifilesink location=frame-%02d.jpg")
        read_video("depth.avi", 4, 10)
        assert len(list(work.glob("frame-*.jpg"))) == 4
        for i in range(4):
            streamed = cv2.imread(str(work / f"frame-{i:02d}.jpg"))
            preview = cv2.imread(str(work / "png" / f"{i:06d}_color.png"))
            assert cv2.absdiff(preview, streamed).mean() < 15
        sys.exit(0)

    run("--demo", short=True, error="Missing default model")
    (work / "models").mkdir()
    (work / "models/depthpro2-s_320x512_int16_nashm.hbm").touch()
    run("--demo", short=True)
    assert cv2.imread(str(work / "out/demo/000000_color.png")).shape == (32, 64, 3)
    run("--demo", "--fx=500", short=True, error="Run --demo without")
    (work / "frames").mkdir()
    for i in range(3):
        frame = np.full((64, 160, 3), 255 * (i % 2), np.uint8)
        frame[:, :16] = frame[:, -16:] = 255 - frame[0, 80]
        assert cv2.imwrite(str(work / "frames" / f"{i}.png"), frame)
    (work / "cal.yaml").write_text("image_size: [160, 64]\nK: [[64,0,80], [0,64,32], [0,0,1]]\nD: [0,0,0,0]\n")
    run("frames/0.png", "--fx=64", error="aspect ratios")
    run("frames", "--camera=cal.yaml", "--crop", "--fps=12", "--out=png",
        "--video-out=video/depth.avi", "--report=run.json")
    report = json.loads((work / "run.json").read_text())
    assert report["frames"] == 3 and report["fx"] == 32
    for i, expected in enumerate([2000, 1000, 2000]):
        mm = cv2.imread(str(work / "png" / f"{i:06d}_mm.png"), cv2.IMREAD_UNCHANGED)
        assert mm.dtype == np.uint16 and mm.shape == (32, 64) and np.all(mm == expected)
        assert cv2.imread(str(work / "png" / f"{i:06d}_color.png")).shape == (32, 64, 3)
    run("video/depth.avi", "--fx=32", "--video-out=video/depth.avi", error="different files")
    read_video("video/depth.avi", 3, 12)
    run("video/depth.avi", "--fx=32", "--frames=2", "--video-out=depth.mp4")
    read_video("depth.mp4", 2, 12)
    run("frames/1.png", "--fx=64", "--crop", "--inverse-out=raw")
    assert (work / "raw/000000.bin").stat().st_size == 64 * 32 * 4
    run("frames/1.png", "--fx=64", "--crop", "--inverse-out=short", short=True)
    assert (work / "raw/000000.bin").read_bytes() == (work / "short/000000.bin").read_bytes()
