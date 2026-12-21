# ORTrace Bench

[![CI](https://github.com/darshan-stack/ORTrace-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/darshan-stack/ORTrace-bench/actions/workflows/ci.yml)

Show where ONNX Runtime inference time and quantization accuracy are lost, and
compare two runs (before/after).

**How fast does this ONNX model run on a selected execution provider, and can I
trust the latency report?** ORTrace answers that with a small scriptable
workflow around the ONNX Runtime C++ API: explicit execution-provider selection,
warmup exclusion, nearest-rank percentile statistics, explicit fallback
behavior, and machine-readable JSON output.

`ortrace` has three parts:

| Part | What it is | Where |
|---|---|---|
| **Benchmark + trace engine** | C++20 CLI on the ORT C++ API. Benchmarks a model, optionally profiles it, emits a portable JSON report, and provides a before/after diff tool. | `engine_cpp/` |
| **Quantization doctor** | Python CLI: static PTQ (QDQ), per-layer SQNR/cosine/MSE diagnosis, healing by excluding sensitive nodes, merging into a report. | `quantizer_py/` |
| **Web viewer** | Next.js static export, client-side only, file-drop report viewer (KPIs, timeline, layers, diff). | `web_lab/` |

The report schema in `schema/report.schema.json` is the single source of truth;
TypeScript bindings are generated from it.

## Credit / reference

Workflow ideas (a CLI that emits a portable JSON report, a before/after diff, a
client-side viewer) were informed by
[gofunc](https://github.com/atharvamhaske/gofunc) (`gofunc.xyz`), verified as:
MIT licensed, a Go runtime lab and trace viewer with a CLI, a `diff`
subcommand and a browser lab. No code, name, layout or branding was copied.

## Workflow

```text
baseline -> quantize -> diagnose -> heal -> re-benchmark -> diff
```

1. **Baseline** — `ortrace_bench` on the FP32 model (CPU/EP, threads, warmup, runs) → `report.before.json`.
2. **Quantize** — `ortrace-quantize quantize` produces a QDQ INT8 model.
3. **Diagnose** — `ortrace-quantize diagnose` reports per-layer SQNR / cosine / MSE and flags sensitive nodes.
4. **Heal** — `ortrace-quantize heal` excludes sensitive nodes and re-quantizes.
5. **Re-benchmark** — `ortrace_bench` on the quantized/healed model → `report.after.json`.
6. **Diff** — `ortrace_diff` compares before/after latency and refuses mismatched runs unless `--force`.

Accuracy is `null` in a raw benchmark report; it is populated only when a
held-out labeled dataset is evaluated (the MobileNetV2 run below uses
Imagenette val, 500 images). No default accuracy number is invented.

## How this differs from `onnxruntime_perf_test` and `trtexec`

ORTrace is not intended to replace ONNX Runtime's own performance test utility,
TensorRT's `trtexec`, OpenVINO's `benchmark_app`, or MLPerf. Those tools serve
different scopes and workflows. ORTrace focuses on a small, scriptable,
provider-aware C++ benchmark contract, a consistent versioned JSON report, and a
quantization diagnosis/healing/diff loop.

| Tool | Primary focus | Typical strength | ORTrace's intended distinction |
|---|---|---|---|
| ONNX Runtime `onnxruntime_perf_test` | ONNX Runtime performance testing | Runtime-native performance test utility | ORTrace emphasizes a compact CLI contract, explicit fallback recording, schema-oriented JSON reports, and quantization diagnose/heal/diff around the same report |
| TensorRT `trtexec` | TensorRT engine build and inference benchmarking | TensorRT-specific engine and performance controls | ORTrace starts from an ONNX model and exposes a common interface across supported ORT execution providers |
| OpenVINO `benchmark_app` | OpenVINO model benchmarking | OpenVINO device-specific benchmarking | ORTrace exposes OpenVINO as one provider within a multi-provider ONNX Runtime workflow |
| MLPerf Inference | Standardized end-to-end inference benchmarking | Formal, workload- and scenario-based comparisons | ORTrace is a developer tool for local experiments, not a substitute for MLPerf-compliant results |

**Fair-comparison note:** These tools differ in measurement methodology,
supported workloads, runtime configuration, and reporting. Do not compare raw
latency numbers across tools unless model, hardware, precision, batch size,
input shape, warmup, concurrency, and measurement conditions are aligned.

## Repository layout

```text
ORTrace-bench/
  schema/report.schema.json     JSON Schema (draft 2020-12) — single source of truth
  engine_cpp/                   ortrace_bench, ortrace_diff, ortrace_tests (C++20, CMake)
    src/                        benchmark runner, CLI, stats, report, trace parser, diff
    tests/                      GoogleTest suite + trace fixture
  quantizer_py/                 ortrace-quantize (Python 3.11+, ONNX Runtime)
  web_lab/                      Next.js static-export report viewer
    tests/                      TypeScript/Node schema validation test
  tests/python/                 Python schema and quantizer tests
  docs/                         known limitations, milestone notes, interview questions
  scripts/                      validate_report.py
  .github/workflows/ci.yml      CI
  LICENSE                       MIT
```

## Quick start

### 1. Benchmark engine (C++20)

Requires CMake >= 3.20, a C++20 compiler, and an extracted ONNX Runtime C/C++
SDK (`include/` + `lib/`). `nlohmann/json` 3.12.0 and GoogleTest 1.18.0 are
fetched by CMake via FetchContent.

```bash
cmake -S engine_cpp -B engine_cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT=<path/to/onnxruntime>
cmake --build engine_cpp/build --config Release
ctest --test-dir engine_cpp/build --output-on-failure &&
  ./engine_cpp/build/ortrace_bench --model <model.onnx> --ep cpu \
    --threads 4 --warmup 20 --runs 100 --profile --export report.json
```

If the ONNX Runtime SDK is extracted under `deps/onnxruntime-*` in the repo
root, `-DORT_ROOT` is auto-detected and can be omitted.

`ortrace_bench` flags (all parsed in `engine_cpp/src/cli.cpp`):

| Flag | Meaning |
|---|---|
| `--model <path>` | Path to an ONNX model (required) |
| `--ep cpu\|cuda\|tensorrt\|openvino` | Requested execution provider (default: `cpu`). Fails clearly if unavailable unless `--allow-fallback`. |
| `--threads <N>` | Intra-op thread count (`0` = ORT default, default: `0`) |
| `--inter-threads <N>` | Inter-op thread count (`0` = ORT default, default: `0`) |
| `--opt-level disable\|basic\|extended\|all` | Graph optimization level (default: `all`, i.e. `ORT_ENABLE_ALL`) |
| `--warmup <N>` | Warmup runs excluded from statistics (default: `20`) |
| `--runs <N>` | Timed runs, must be >= 1 (default: `100`) |
| `--export <path>` | Output JSON report path (default: `report.json`) |
| `--allow-fallback` | Permit fallback to CPU if the requested EP is unavailable; records `actual_ep` and `fallback_reason` |
| `--profile [prefix]` | Enable ORT profiling (Chrome trace JSON) and add `timeline[]` to the report (default prefix: `ortrace_profile`) |
| `--dim <name=value>` | Override a symbolic dynamic dimension (repeatable) |
| `--input-shape <name:d0,d1,...>` | Override a full input shape (repeatable) |
| `--seed <uint64>` | RNG seed for synthetic input generation (default: `42`) |
| `-h`, `--help` | Show usage |

### 2. Compare two reports

```bash
./engine_cpp/build/ortrace_diff before.json after.json [--force] [--html diff.html]
```

Refuses to diff if model, ORT version or execution provider differ unless
`--force` is given. Prints a latency table with a run-to-run noise warning
(`RUN-TO-RUN NOISE EXCEEDS DELTA` when combined standard error exceeds the
delta) and can write a self-contained HTML timeline diff (no CDN).

### 3. Quantization doctor (Python 3.11+)

Requires Python 3.11+, ONNX Runtime (pinned in `requirements.lock`), and the
system `ffmpeg` binary for real-image calibration/accuracy (no Python image
library is installed). The dataset is expected in Imagenette layout
(`<dir>/train/<synset>/*`, `<dir>/val/<synset>/*`).

```bash
pip install -r requirements.lock
pip install --no-deps -e quantizer_py

# Real-image calibration (default --calibration-source images; requires --images-dir)
ortrace-quantize quantize model.onnx model.int8.onnx --algorithm MinMax \
  --images-dir <imagenette-dir> --calibration-samples 100
ortrace-quantize diagnose model.onnx model.int8.onnx --threshold 30 \
  --images-dir <imagenette-dir> --calibration-samples 100
ortrace-quantize heal model.onnx model.int8.onnx model.healed.onnx --threshold 30 \
  --images-dir <imagenette-dir> --calibration-samples 100
ortrace-quantize evaluate model.onnx --images-dir <imagenette-dir> \
  --split val --samples 500 --output accuracy.json
ortrace-quantize compare-calibration model.onnx --images-dir <imagenette-dir> \
  --calibration-samples 10 --eval-samples 500 --work-dir . \
  --output calibration_comparison.json --details calibration_details.json
ortrace-quantize merge report.json diagnosis.json --accuracy accuracy.json \
  --calibration-comparison calibration_comparison.json --output report.quant.json
```

`--calibration-source synthetic` keeps the old RNG-noise calibration for
offline/smoke use. Shared flags: `--calibration-samples`,
`--calibration-source images|synthetic`, `--images-dir`, `--images-split`,
`--algorithm MinMax|Entropy|Percentile`, `--weight-type QInt8|QUInt8`,
`--activation-type QInt8|QUInt8`, `--exclude-node <name>` (repeatable),
`--op-types ...`, `--threshold <db>`. `evaluate` recomputes Top-1 on held-out
images with a Wilson 95% confidence interval. See `quantizer_py/README.md`.

### 4. Web viewer

```bash
cd web_lab
npm install
npm run build        # static export -> web_lab/out/
npx serve out        # or open web_lab/out/index.html
```

Client-side only: drop one report for KPIs/timeline/layers, or two for diff.
No upload. A visible SYNTHETIC banner appears when `provenance.is_synthetic`
is true. No sample data is shipped.

Browser smoke test (Playwright 1.65.1, Apache-2.0 devDependency):

```bash
npx playwright install chromium    # once; CI uses --with-deps
npm run build && npm run test:browser
```

It serves `out/`, drops `docs/results/web_viewer_smoke_report.json` (real
profiled report merged with 408 timeline events and 63 diagnosed layers),
asserts the KPI cards, timeline SVG rects and layer table/SQNR bar chart
render, and saves `docs/results/web_viewer_smoke.png`.

## Report schema (v1.0.0)

Top-level: `schema_version`, `timestamp_utc`, `model`, `runtime`, `benchmark`,
`accuracy`, and optional `timeline`, `layers`, `calibration_comparison`,
`provenance`. Fields that were not measured are `null` — never a default.
See `schema/report.schema.json` for the authoritative contract. Minimal shape:

```json
{
  "schema_version": "1.0.0",
  "timestamp_utc": "2026-01-01T00:00:00Z",
  "model": {
    "path": "model.onnx",
    "name": "model.onnx",
    "inputs": [{ "name": "x", "dtype": "float32", "shape": [1, 3, 224, 224] }],
    "outputs": [{ "name": "y", "dtype": "float32", "shape": [1, 1000] }]
  },
  "runtime": {
    "ort_version": "1.32.0",
    "requested_ep": "cpu",
    "actual_ep": "cpu",
    "allow_fallback": false,
    "fallback_occurred": false,
    "fallback_reason": null,
    "graph_optimization_level": "ORT_ENABLE_ALL",
    "intra_op_threads": 4,
    "inter_op_threads": 0,
    "available_eps": ["CPUExecutionProvider"]
  },
  "benchmark": {
    "warmup_runs": 20,
    "timed_runs": 100,
    "latency_ms": {
      "method": "nearest-rank", "unit": "ms", "count": 100,
      "min": 0.0, "max": 0.0, "mean": 0.0, "stddev": 0.0,
      "p50": 0.0, "p95": 0.0, "p99": 0.0
    },
    "throughput_ips": 0.0
  },
  "accuracy": null
}
```

The zeros are placeholders, not benchmark results.

## Latency methodology

Samples are the `--runs` timed runs only; `--warmup` runs are excluded before
sorting. Latency uses a monotonic (`std::chrono::steady_clock`) wall clock per
`session.Run`. For sorted samples `x_1 <= ... <= x_n`, the nearest-rank
percentile is:

```text
rank(p) = ceil(p * n)
P(p)    = x[rank(p)]
```

The report records requested and actual execution provider, fallback state,
thread configuration, graph optimization level, warmup/run counts, model input
and output metadata, latency stats, and provenance (`is_synthetic: true` when
inputs were RNG-generated from metadata).

## Design requirements

| Requirement | ORTrace approach | Why it matters |
|---|---|---|
| Provider selection | Explicit CPU / CUDA / TensorRT / OpenVINO selection | Makes the intended runtime path clear |
| Provider availability | Fail clearly if unavailable; fallback only with explicit opt-in | Avoids silently reporting CPU results as accelerator results |
| Input generation | Read model input metadata; require explicit handling for dynamic dimensions (`--dim` / `--input-shape`) | Reduces accidental shape mismatch |
| Warmup | Warmup iterations excluded from measured samples | Separates initialization effects from steady-state samples |
| Percentiles | Nearest-rank p50, p95 and p99 | Makes tail-latency methodology explicit |
| Thread control | Configurable intra-op and inter-op thread counts | Enables controlled CPU experiments |
| Report | JSON output validated against a versioned schema | Supports automation and regression tracking |
| Accuracy | `null` unless measured on a user-supplied eval set | Avoids implying accuracy validation that was not performed |

## Dependencies and licenses

| Dependency | Version | License |
|---|---|---|
| ONNX Runtime (C++ SDK) | 1.32.0 (downloaded by CI) | MIT |
| nlohmann/json | 3.12.0 (FetchContent) | MIT |
| GoogleTest | 1.18.0 (FetchContent) | BSD-3-Clause |
| onnxruntime (Python) | 1.32.0 (pinned in `requirements.lock`) | MIT |
| onnx (Python) | 1.24.0 (pinned in `requirements.lock`) | Apache-2.0 |
| numpy (Python) | 2.5.5 (pinned in `requirements.lock`) | BSD-3-Clause |
| jsonschema (Python, tests) | 4.26.0 (pinned in `requirements.lock`) | MIT |
| Next.js | 16.5.3 | MIT |
| React | 19.3.1 | MIT |
| Tailwind CSS | 4.3.5 | MIT |
| ajv (Node, tests) | 8.17.1 (exact in `web_lab/package.json`) | MIT |
| Playwright (Node, browser smoke test) | 1.65.1 (exact in `web_lab/package.json`) | Apache-2.0 |
| ffmpeg (system binary, image decode) | system-installed (not a package dependency) | LGPL/GPL per build |

Provider support depends on the ONNX Runtime build and installed provider
libraries. CUDA, TensorRT and OpenVINO have not been verified on hardware here;
only CPU is verified.

## Benchmark results (CPU, real run)

MobileNetV2 (`mobilenetv2-12.onnx`; INT8 = real-image QDQ MinMax; HEALED =
heal output), batch 1, warmup 20 / 200 timed runs, `--ep cpu --threads 2`,
pinned with `taskset -c 0,1`, ORT 1.32.0 `CPUExecutionProvider`, Intel
Celeron N4020, Ubuntu 22.04.5. Each model was run in 5 separate processes,
interleaved round-robin (15 reports:
`docs/results/mobilenetv2_{fp32,int8,healed}_run1..5.json`). The table shows
the **median across the 5 runs of each per-run statistic**, with run-to-run
CV = sample standard deviation (n-1) / mean × 100. Values are computed by
`scripts/summarize_benchmarks.py` from those reports
(`docs/results/stable_benchmarks_summary.json`). Environment, sampled
frequency (1.99–2.78 GHz, `schedutil` governor — not writable without sudo)
and temperature (50–57 °C acpitz) are recorded in
`docs/results/benchmark_environment.txt`.

| Model | p50 med (ms) | p95 med (ms) | p99 med (ms) | mean med (ms) | throughput med (inf/s) | CV p50 | CV mean | CV throughput |
|---|---|---|---|---|---|---|---|---|
| FP32 | 37.202 | 65.909 | 111.997 | 41.447 | 24.127 | 4.67% | 7.42% | 7.40% |
| INT8 | 44.742 | 57.119 | 102.622 | 47.894 | 20.880 | 6.00% | 10.60% | 10.81% |
| HEALED | 38.735 | 45.282 | 63.269 | 39.802 | 25.125 | 1.00% | 4.99% | 4.92% |

Per-run p50 range: FP32 33.547–37.605 ms, INT8 38.981–45.367 ms, HEALED
37.941–38.931 ms. **Variance is still high in the tail latencies**: p95/p99
CV is 10–52% (p99 CV 51.75% FP32, 43.96% INT8, 52.43% HEALED), while p50/mean
CV is 1–11%. Load average was 2.2–3.0 on 2 cores (desktop processes were not
closed) and the sampled CPU frequency ranged 1.99–2.78 GHz under the
`schedutil` governor.

Under these pinned conditions **INT8 is slower than FP32**: median mean
47.894 vs 41.447 ms (+15.55%; CV 10.60% / 7.42%), median p50 44.742 vs
37.202 ms (+20.27%), throughput 20.880 vs 24.127 inf/s. HEALED (39.802 ms
median mean, CV 4.99%) is within run-to-run noise of FP32. The earlier
single-run 100-run comparison that showed INT8 faster is not robust and is
withdrawn. Diff outputs with measured CVs (run with the median-p50 report of
each model): `docs/results/diff_fp32_vs_int8_stable.txt` (mean delta +15.66%
> max CV 10.60%, no warning) and
`docs/results/diff_fp32_vs_healed_stable.txt` (mean delta -0.32% < max CV
7.42%, warning printed). Accuracy is evaluated in the quantization section
below.

## Quantization doctor results (MobileNetV2)

Full commands, caveats and raw files are in `docs/results/quantization.md`,
`quantize.json`, `diagnose.json`, `heal.json`, `accuracy_*.json`,
`calibration_comparison*.json`. Python 3.12 venv, ONNX Runtime 1.32.0 (same
version as the C++ engine), QDQ MinMax with **100 real Imagenette train
images** (`--calibration-source images`); held-out accuracy on **500
Imagenette val images** (50 per class; 10-class restricted top-1).

**Accuracy (Wilson 95% CI):**

| Model | Correct / samples | Top-1 | Wilson 95% CI | File |
|---|---|---|---|---|
| FP32 | 497 / 500 | 0.994 | [0.9825, 0.9980] | `accuracy_fp32.json` |
| INT8 QDQ MinMax (100 calib) | 496 / 500 | 0.992 | [0.9796, 0.9969] | `accuracy_int8.json` |
| Healed (62 nodes excluded) | 498 / 500 | 0.996 | [0.9855, 0.9989] | `accuracy_healed.json` |

The three intervals overlap and differ by 1–2 images out of 500: on this
held-out set the accuracy impact of quantization and healing is not
distinguishable from FP32. This is a 10-class restricted top-1 on Imagenette,
not full ImageNet-1k top-1.

- **Quantize** (`quantize.json`): `mobilenetv2_int8.onnx` 3,596,026 bytes
  (SHA-256 `f181e214…81f3`) vs 13,964,571 bytes FP32.
- **Diagnose** (`diagnose.json`): per-node comparison of 63 real graph nodes
  by name (52 Conv, 10 Add, 1 Gemm; node outputs added to both FP32 and INT8
  graphs, same 100 real calibration inputs), reporting SQNR dB, cosine, MSE,
  min/max per node. Threshold 30 dB. **62 of 63 nodes sensitive** (only
  `Conv_0` at 38.08 dB passes); average SQNR 13.345 dB, range 6.73–38.08 dB;
  worst `Conv_94` 6.73, `Conv_95` 6.87, `Conv_71` 9.83, `Conv_65` 9.98,
  `Conv_54` 10.20 dB.
- **Heal** (`heal.json`): passes the 62 flagged node names to
  `quantize_static(nodes_to_exclude=...)` and writes a different file:
  `mobilenetv2_healed.onnx` 13,967,981 bytes (SHA-256 `30acad41…fe85`, hash
  differs from INT8). Average SQNR 13.345 → 22.104 dB, but 61/63 nodes are
  still below 30 dB and `accuracy_recovered` is `false`. The exclusion list
  is recorded in `heal.json` → `heal_config.nodes_excluded`.
- **Why healing is close to full dequantization:** per-node SQNR is cumulative
  downstream, so the 30 dB threshold flags almost every diagnosed node (62/63).
  The healed model is back to ~FP32 size (13.97 MB vs 3.6 MB) and only
  `Conv_0` remains quantized among diagnosed nodes. It gained +2 correct
  images over FP32 (498 vs 497/500) while INT8 was 1 image below (496/500) —
  all within the same confidence interval.
- **Calibration comparison**
  (`calibration_comparison.json`, 10 real calibration images, 500 val):

  | Method | Calib samples | Accuracy | Avg SQNR (dB) |
  |---|---|---|---|
  | MinMax | 10 | 0.988 (494/500) | 13.497 |
  | Entropy | 10 | 0.988 (494/500) | 13.497 |
  | Percentile | 10 | 0.988 (494/500) | 12.348 |

  MinMax and Entropy produced byte-identical models at 10 images. Only 10
  images were used because ORT's `HistogramCalibrater` buffered all samples'
  outputs and the process was OOM-killed at 100 real images on this 3.4 GB
  machine (`calibration_oom.log`); the comparison is therefore at equal small
  sample size, not directly comparable to the 100-image INT8 row above.
- **Speed (5×200-run medians, benchmark section above):** FP32 mean 41.447 ms
  (CV 7.42%) vs INT8 47.894 ms (CV 10.60%) — INT8 is 15.55% **slower** on this
  CPU; HEALED 39.802 ms (CV 4.99%) is within run-to-run noise of FP32. The
  earlier single-run 100-run comparison that showed INT8 faster is withdrawn.
- **Accuracy provenance:** `provenance.is_synthetic` stays `true` in the
  merged report because benchmark latency inputs are RNG-generated; the
  `provenance.notes` field records that calibration and accuracy used real
  Imagenette images. Raw benchmark reports keep `accuracy: null`.

## Validation checklist

- [x] Configure and build from a clean environment
- [x] Run GoogleTest suite successfully (30 tests)
- [x] Verify nearest-rank percentile edge cases
- [x] Verify JSON serialization and schema validation
- [x] Run a real MobileNetV2 CPU benchmark (5 × 200 timed runs per model, median and CV recorded)
- [x] Confirm the actual execution provider in the report
- [x] Verify unavailable-provider failure behavior
- [x] Verify fallback only occurs when explicitly enabled
- [x] Verify dynamic input dimensions require explicit configuration
- [x] Validate a real report against `report.schema.json` in C++, Python, and TypeScript
- [x] Guard the C++ subset schema validator against unsupported schema keywords (`docs/SCHEMA-VALIDATOR.md`)
- [x] Run quantize → diagnose → heal → diff and save outputs under `docs/results/`
- [x] Report per-node SQNR / cosine / MSE diagnostics (63 MobileNetV2 nodes)
- [x] Verify heal passes flagged node names to `nodes_to_exclude` and writes a model with a different hash (`tests/python/test_heal.py`)
- [x] Evaluate FP32 / INT8 / healed accuracy on 500 held-out Imagenette images with Wilson 95% CI
- [x] Compare MinMax / Entropy / Percentile calibration (10 calibration images; OOM caveat documented)
- [x] Build the C++ engine and Python quantizer against the same ONNX Runtime version (1.32.0)
- [x] Verify the web viewer renders KPI, timeline and layer chart in a headless Chromium smoke test (Playwright)
- [x] Run build, ctest, Python tests, and web tests on Linux in CI (run 50776273854 green)
- [ ] Verify CUDA / TensorRT / OpenVINO providers (no hardware in test environment)
- [ ] Recover accuracy or speed selectively via `heal` (heal excluded 62/63 nodes — near-full dequantization; avg SQNR 13.345 → 22.104 dB still below 30 dB, no speed gain beyond run-to-run noise)

Each checked item is backed by local command output saved under `docs/results/`
and green CI runs on Linux (`.github/workflows/ci.yml`). Unchecked items were
not verified. See `docs/KNOWN-LIMITATIONS.md` for environment and tool
limitations.

## Open-source contribution

Contributions are welcome: bug reports, reproducible benchmark cases, provider
integration, documentation improvements, and tests.

1. Fork the repository.
2. Create a focused branch: `git checkout -b feat/your-change`.
3. Make a small, testable change.
4. Run the build and test suite.
5. Open a pull request with the environment, model, provider, and benchmark settings used.

Please include reproducible steps and avoid submitting hardware-specific latency claims without the corresponding test environment.

### Contributors

The contributor image below is generated from the public GitHub repository and updates as contributors are recorded:

<p align="center">
  <a href="https://github.com/darshan-stack/ORTrace-bench/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=darshan-stack/ORTrace-bench" alt="ORTrace Bench contributors" />
  </a>
</p>

## Roadmap

- [x] Define a provider-aware C++ benchmark CLI contract
- [x] Define warmup-excluded nearest-rank latency metrics
- [x] Define schema-backed JSON reporting
- [x] Add profiling timeline parsing and diff tool
- [x] Add quantization diagnose/heal/merge and web viewer
- [x] Verify clean build and tests in CI
- [x] Publish reproducible CPU benchmark evidence
- [ ] Add provider-specific validation on supported hardware
- [ ] Add benchmark history / regression comparison

## License

Released under the MIT License. See [LICENSE](LICENSE).

## References

- [ONNX Runtime — Performance tuning](https://onnxruntime.ai/docs/performance/tune-performance/)
- [ONNX Runtime — Execution Providers](https://onnxruntime.ai/docs/execution-providers/)
- [TensorRT — trtexec](https://docs.nvidia.com/deeplearning/tensorrt/)
- [OpenVINO — Benchmark Tool](https://docs.openvino.ai/)
- [MLCommons — MLPerf Inference](https://mlcommons.org/benchmarks/inference/)

---

<p align="center">
  Built for transparent, reproducible ONNX inference experiments.
</p>
