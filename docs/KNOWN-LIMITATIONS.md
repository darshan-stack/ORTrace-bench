# Known limitations

## Environment / verification limitations

Verified on Linux x64 (Ubuntu 22.04.5, Intel Celeron N4020, 2 cores, g++ 11.4.0,
CMake 3.22.1, ONNX Runtime 1.32.0 for both the C++ SDK and Python 3.12
onnxruntime). Build, ctest (30 tests), Python tests (21), web tests, the
Playwright browser smoke test, and CI pass on that machine (run 50776273854).

Still not verified:

- **GPU providers**: no CUDA, TensorRT, or OpenVINO hardware/runtime was
  available. Only the CPU execution provider was exercised. Unavailable-
  provider failure and `--allow-fallback` behavior are covered by tests.
- **Accuracy scope**: accuracy is a 10-class restricted top-1 on 500 held-out
  Imagenette val images (50 per class), not full 1000-class ImageNet top-1.
  FP32 497/500 (0.994, CI [0.9825, 0.9980]), INT8 496/500 (0.992, CI
  [0.9796, 0.9969]), healed 498/500 (0.996, CI [0.9855, 0.9989]) — the CIs
  overlap, so the differences are not statistically distinguishable.
- **Healing is near-full dequantization**: per-node SQNR is cumulative
  downstream, so at the 30 dB threshold 62 of 63 diagnosed nodes were flagged
  and excluded. The healed model grows back to 13.97 MB (INT8 3.6 MB, FP32
  14.0 MB), only `Conv_0` stays quantized among diagnosed nodes, average SQNR
  rises 13.345 → 22.104 dB but 61/63 nodes remain below 30 dB, and
  `accuracy_recovered` is `false`. It did not produce a selective repair or a
  speed gain beyond run-to-run noise.
- **Calibration method comparison**: MinMax / Entropy / Percentile were
  compared with 10 calibration images instead of 100 because ORT's
  `HistogramCalibrater` accumulated per-sample outputs and the process was
  OOM-killed on this 3.4 GB machine (`docs/results/calibration_oom.log`).
  MinMax at 100 images succeeds. MinMax and Entropy produced byte-identical
  models at 10 images.
- **Benchmark stability**: p50/mean CV across 5 runs is 1–11%, but tail
  latencies remain noisy (p95/p99 CV 10–52%). The CPU governor stayed
  `schedutil` (not writable without a password) and desktop apps were not
  closed (load 2.2–3.0 on 2 cores; sampled frequency 1.99–2.78 GHz). Under
  these conditions INT8 was 15.55% slower than FP32 in median mean latency;
  HEALED was within run-to-run noise of FP32. These are single-machine,
  CPU-only results.
- **Image decoding**: real-image preprocessing uses the system `ffmpeg`
  binary (bilinear resize/crop), which may differ slightly from torchvision's
  default implementation. The Imagenette dataset is gitignored and must be
  downloaded separately.
- **Web viewer**: verified with a headless Chromium Playwright smoke test on
  the static export (KPI, timeline, layer chart, screenshot in
  `docs/results/web_viewer_smoke.png`); not tested across browsers or with
  every optional report field combination.

## Tool limitations (by design)

- **Timeline precision/shapes**: the ORT Chrome trace does not carry per-node
  precision, arena memory, or I/O shapes for every event. `precision` is
  `"unknown"`, shapes are `null`, and session events (e.g.
  `model_loading_uri`) appear as events with `op_type: "unknown"`. The parser
  accepts both `{"traceEvents": [...]}` (ORT ≤ 1.20) and the top-level array
  format written by ORT 1.32.
- **Accuracy in raw reports**: `accuracy` stays `null` in `ortrace_bench`
  output. It is populated only by merging an `evaluate` result for a
  user-supplied labeled dataset (Imagenette in the recorded run).
- **Synthetic benchmark inputs**: `ortrace_bench` generates inputs from model
  input metadata with a seeded RNG. Latency is real; `provenance.is_synthetic`
  is `true` even in reports whose calibration/accuracy used real images.
- **Latency statistics**: percentiles use the nearest-rank method on the timed
  runs only (warmup excluded). `ortrace_diff` flags a delta smaller than the
  combined standard error and, when `--before-cv`/`--after-cv` are supplied,
  warns when `|mean delta| < max CV`.
- **Diff compatibility**: the diff tool compares model name, ORT version and
  execution provider. Hardware identity and model SHA-256 are not present in
  the v1.0.0 schema and are therefore not checked.
- **Quantization diagnosis**: `diagnose` adds the outputs of `Conv`, `Gemm`,
  `MatMul` and `Add` nodes as extra graph outputs in both FP32 and INT8 models
  and pairs them by node name (it does not use `qdq_loss_debug`, whose
  tensor-name pairing is not reliable after `quantize_static` folds
  Clip/ReLU). Other op types are not diagnosed. SQNR is measured against
  FP32 outputs on the calibration inputs, so it is cumulative downstream.
- **C++ schema validation**: the C++ test uses a hand-written subset validator
  (supported keywords in `docs/SCHEMA-VALIDATOR.md`), not a full Draft
  2020-12 implementation; Python (`jsonschema`) and web (`ajv`) are the full
  validators. The guard test fails if the schema starts using an unsupported
  keyword.
- **Local pairing server / IoBinding comparison / predict-first labs**: these
  are described in the project brief as optional extras. They are not
  implemented here; IoBinding comparison is only meaningful on an NVIDIA GPU,
  which the build environment does not have.
