# Working on the two branches

| Branch | Changes that belong here |
|---|---|
| `dev/bpu` | LayerNorm rewrite, OE configuration, HBM and DNN/UCP |
| `dev/tensorrt` | Residual scaling, Q/DQ selection, TensorRT, CUDA and replay |

A checkout contains one backend. Use `git switch dev/bpu` or `git switch dev/tensorrt` in a full clone. The two branches share an initial commit. Keep changes to `common/`, the shared tests and this guide in a separate commit so that it can be applied on the other branch with `git cherry-pick <commit>`. Merging entire branches would mix device SDKs and replace the platform README.

Run the [host tests](docs/guide.md#local-tests) before and after quantization changes. For a device run, report the board, SDK, resolution, precision, warmup, frame count and timing boundary. Keep selection images separate from held-out images. State whether a result measures agreement with FP32 or physical distance.

Share source, aggregate results and appropriately credited public examples only. Keep weights, engines, calibration, recordings, SDK files, private paths and network addresses out of contributions. Original code is under [Apache-2.0](LICENSE). Document the source, license and modifications for public examples in [NOTICE.md](NOTICE.md).

## Reporting an issue

Choose a [bug report, benchmark or feature request](https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose). English and Chinese are both welcome. Reproduce failures with public or synthetic inputs when possible.

## Home page and releases

From a full Git clone, run `python3 package_sources.py` and open `dist/index.html` in a browser. The comparison, figures and metrics work offline. Keep both ZIPs beside the HTML for the download buttons. The [live comparison](https://guosheng-ye.github.io/DepthPro2-Edge/) shows the deployed version and links to both packages and the latest release. The web preview uses `site/social-preview.png`, a 1280 × 640 render of `site/social-preview.svg`. Add `?en` to open the English page. The script prefers local branch tips, falling back to origin for branches you have not checked out. Use `--out` for another directory. The source ZIPs omit the site template, CI configuration and packaging script.

**Host tests** runs on pushes and pull requests targeting the two development branches. It checks Python tests, the exporter CLI and the C++ core on Ubuntu. Device SDKs, model export and board tests run separately.

**Package both platforms** can be run manually from the Actions tab. Run from `dev/bpu` with the default inputs to download a preview artifact containing the page and both archives. To host that preview, first choose GitHub Actions in Settings → Pages. To deploy a release, set `version` to the paired tag (for example `v0.1.1`) and check `deploy_pages`. Leaving the version blank uses the development branches. A tag push never deploys Pages.

### Prepare a version

One Git tag refers to one commit. Use a matching pair of annotated tags so an older release can still be packaged when either branch advances. Put the same release notes under `docs/releases/` in both branches. The [v0.1.1 notes](docs/releases/v0.1.1.md) illustrate the format.

After reviewing both branch tips, a maintainer can prepare local tags and test the matching archives in a fresh directory. Run these commands only for an untagged version.

```bash
version=v0.1.1
git tag -a "tensorrt/$version" dev/tensorrt -m "Jetson $version"
git tag -a "$version" dev/bpu -m "S100P $version"
python3 package_sources.py --version "$version" --out "dist/$version"
```

When ready to share the tags, push the TensorRT tag first and the BPU tag second. The latter triggers the draft workflow. It reads the paired tags, takes the bilingual notes from the BPU archive and attaches both ZIPs to one GitHub Release draft. Publishing the draft is a separate action. Git tags themselves are visible to repository readers when pushed.

## 主页与发布

在有两条分支的完整仓库运行 `python3 package_sources.py`，打开 `dist/index.html` 即可离线查看对比图。两个 ZIP 应保留在同一目录。手动运行 **Package both platforms** 默认只生成预览包。勾选 `deploy_pages` 才会部署主页和两个下载包。将 `version` 设为配对标签版本（如 `v0.1.1`）可部署正式版，留空则使用开发分支。

每个版本用一对标签分别标记两个后端。上方命令只在本地创建标签并试打包。正式提交版本时先推送 `tensorrt/v0.1.1`，再推送 `v0.1.1`。后者触发自动打包和 GitHub Release 草稿创建。推送后的标签对仓库读者可见，草稿需另行发布。
