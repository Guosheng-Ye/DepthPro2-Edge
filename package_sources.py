"""Package two development branches or a pair of release tags, including an offline home page."""
import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def source_ref(platform, version):
    if version:
        tag = version if platform == "bpu" else f"tensorrt/{version}"
        return f"refs/tags/{tag}"
    branch = f"dev/{platform}"
    local = f"refs/heads/{branch}"
    if not subprocess.run(["git", "show-ref", "--verify", "--quiet", local], cwd=ROOT).returncode:
        return local
    return f"refs/remotes/origin/{branch}"


def build(out, version):
    out.mkdir(parents=True, exist_ok=True)
    refs = {key: source_ref(key, version) for key in ("bpu", "tensorrt")}
    # Resolve both refs first so a missing second tag leaves existing downloads intact.
    for ref in refs.values():
        subprocess.run(["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=ROOT, check=True)
    page = (ROOT / "site/index.html").read_text(encoding="utf-8")
    page = page.replace("@VERSION@", escape(version or "dev"))
    if version:
        page = page.replace("/blob/dev/bpu/", f"/blob/{escape(version)}/")
        page = page.replace("/blob/dev/tensorrt/", f"/blob/tensorrt/{escape(version)}/")
    for key, ref in refs.items():
        name = f"depthpro2-{key}"
        archive = out / f"{name}.zip"
        subprocess.run(["git", "archive", "--format=zip", f"--prefix={name}/",
                        "-o", archive.resolve(), ref], cwd=ROOT, check=True)
        print(f"{ref} → {archive}")
        with ZipFile(archive) as files:
            docs = name + "/docs/"
            graph = "layernorm" if key == "bpu" else "sensitivity"
            values = {graph: files.read(docs + f"figures/{graph}.png")}
            if key == "bpu":
                values["desk"] = files.read(docs + "figures/desk.png")
                results = json.loads(files.read(docs + "results/tum.json"))
                (out / "tum.json").write_bytes(files.read(docs + "results/tum.json"))
                page = page.replace("@RESULTS@", json.dumps(results).replace("<", "\\u003c"))
            for label, data in values.items():
                page = page.replace(f"@{label.upper()}@", b64encode(data).decode("ascii"))
    shutil.copyfile(ROOT / "site/social-preview.png", out / "social-preview.png")
    (out / "index.html").write_text(page, encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Use tags vX.Y.Z (BPU) and tensorrt/vX.Y.Z (Jetson)")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    build(args.out, args.version)
