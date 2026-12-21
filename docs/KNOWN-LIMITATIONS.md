# Known limitations

## Environment / verification limitations

The original Windows/Device Guard environment notes are obsolete: the project
was rebuilt and verified on Linux x64 (Ubuntu 22.04, Intel Celeron N4020,
2 cores, g++ 11.4.0, ONNX Runtime 1.32.0 for both the C++ SDK and Python
3.12 onnxruntime). Build, ctest, Python tests, and CI all pass on that machine.

Still not verified:

- **GPU providers**: no CUDA, TensorRT, or OpenVINO hardware/runtime was
  available. Only the CPU execution provider was exercised. Unavailable-
  provider failure and `--allow-fallback` behavior are covered by tests.
- **Accuracy**: no evaluation dataset was supplied, so `accuracy` remains
  `null` and quantization accuracy impact is unmeasured.
- **Healing**: `diagnose` currently compares final model outputs only
  (`output_0`), which is not a graph node, so `heal` excluded nothing and
  produced an identical model. Real per-node diagnosis is future work.
- **Benchmark stability**: the 2-core test machine showed high run-to-run
  variance (p50 CV 57.5%); single-run speed-up numbers are indicative only.
- **Web viewer**: verified by typecheck and static build, not exercised in a
  browser against a real report.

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
