# Known limitations

## Environment / verification limitations (this build)

The project was assembled on Windows under a **Device Guard (WDAC/AppLocker)
policy** that blocks unsigned executables and C-extension DLLs from user paths.
Consequences:

- **C++**: `ortrace_bench.exe`, `ortrace_diff.exe`, `ortrace_tests.exe` compile
  and link cleanly (verified with CMake + MinGW-w64 GCC), but the binaries
  could not be executed, so the GoogleTest suite was not run and no real
  MobileNetV2 run was produced here.
- **Python**: the `quantizer_py` modules pass `py_compile`, but
  `onnxruntime`/`numpy` could not be imported (their `.pyd`/DLLs are blocked)
  and `pip` cannot reach PyPI (the `_ssl` extension is blocked). The
  quantization commands were therefore not executed.
- **Web**: `npm run build` succeeded (Next.js static export to `web_lab/out/`)
  and TypeScript type-checking passed. The viewer was not exercised in a
  browser against a real report in this environment.

These are environment restrictions, not code issues. Re-run on a normal
machine to get real numbers; do not quote any figure that was not produced by
a real run.

## Tool limitations (by design)

- **Timeline precision/shapes**: the ORT Chrome trace does not carry per-node
  precision, arena memory, or I/O shapes for every event. `precision` is
  `"unknown"` and shapes are `null` unless they can be inferred.
- **Accuracy**: `accuracy` stays `null` in the benchmark engine. Accuracy is
  only populated by the quantizer on a user-supplied eval set; the sample
  count is recorded.
- **Synthetic inputs**: the benchmark generates inputs from model input
  metadata with a seeded RNG. Latency is real; the input data is synthetic and
  is flagged via `provenance.is_synthetic`.
- **Latency statistics**: percentiles use the nearest-rank method on the timed
  runs only (warmup excluded). Run-to-run noise is estimated from the standard
  error of the mean; a delta smaller than that noise is flagged, not claimed.
- **Diff compatibility**: the diff tool compares model name, ORT version and
  execution provider. Hardware identity and model SHA-256 are not present in
  the v1.0.0 schema and are therefore not checked.
- **Quantization diagnosis**: `diagnose` compares model outputs positionally;
  it does not yet walk internal node outputs via `qdq_loss_debug` for every
  node, so per-layer numbers are per-output-tensor unless extended.
- **Local pairing server / IoBinding comparison / predict-first labs**: these
  are described in the project brief as optional extras. They are not
  implemented here; IoBinding comparison is only meaningful on an NVIDIA GPU,
  which the build environment does not have.
