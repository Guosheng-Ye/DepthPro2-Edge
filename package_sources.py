"""Export both committed branches of a full checkout as source-only ZIPs."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
dist = root / "dist"
dist.mkdir(exist_ok=True)
for platform in ("bpu", "tensorrt"):
    ref = f"codex/{platform}"
    if subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{ref}"], cwd=root).returncode:
        ref = f"origin/{ref}"
    name = f"depthpro2-{platform}"
    archive = dist / f"{name}.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={name}/", "-o", archive, ref],
                   cwd=root, check=True)
    print(archive)
