# Working on the two branches

| Branch | Changes that belong here |
|---|---|
| `dev/bpu` | LayerNorm rewrite, OE configuration, HBM and DNN/UCP |
| `dev/tensorrt` | Residual scaling, Q/DQ selection, TensorRT, CUDA and replay |

A checkout contains one backend. Use `git switch dev/bpu` or `git switch dev/tensorrt` in a full clone. The two branches share an initial commit. Keep changes to `common/`, the shared tests and this guide in a separate commit so that it can be applied on the other branch with `git cherry-pick <commit>`. Merging entire branches would mix device SDKs and replace the platform README.

Run the [host tests](docs/guide.md#local-tests) before and after quantization changes. For a device run, report the board, SDK, resolution, precision, warmup, frame count and timing boundary. Keep selection images separate from held-out images. State whether a result measures agreement with FP32 or physical distance.

Share source, aggregate results and appropriately credited public examples only. Keep weights, engines, calibration, recordings, SDK files, private paths and network addresses out of contributions. Original code is under [Apache-2.0](LICENSE). Document the source, license and modifications for public examples in [NOTICE.md](NOTICE.md).

Maintainers with both branch references available can run `python3 package_sources.py` to create source ZIPs in `dist/`. It archives committed files from each branch, preferring local branches over remote-tracking references. Source ZIPs can be used independently of Git.
