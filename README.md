<<<<<<< HEAD
# ortrace

Show where ONNX Runtime inference time and quantization accuracy are lost, and
compare two runs (before/after).

`ortrace` has three parts:

| Part | What it is | Where |
|---|---|---|
| **Benchmark + trace engine** | C++20 CLI on the ORT C++ API. Benchmarks a model, profiles it, emits a portable JSON report. | `engine_cpp/` |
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

## Repository layout

```
ortrace/
  schema/report.schema.json   JSON Schema (draft 2020-12) — single source of truth
  engine_cpp/                 ortrace_bench, ortrace_diff (C++20, CMake)
  quantizer_py/               ortrace-quantize (Python, onnxruntime)
  web_lab/                    Next.js static export viewer
  docs/                       milestone notes, limitations, interview questions
  scripts/                    helper scripts
  .github/workflows/ci.yml    CI
  LICENSE                     MIT
```

## Quick start

### 1. Benchmark engine (C++)

Requires CMake >= 3.20, a C++20 compiler, and an extracted ONNX Runtime SDK
(`include/` + `lib/`). `nlohmann/json` and GoogleTest are fetched by CMake.

```bash
cmake -S engine_cpp -B engine_cpp/build -DORT_ROOT=<path/to/onnxruntime>
cmake --build engine_cpp/build --config Release
ctest --test-dir engine_cpp/build --output-on-failure

ortrace_bench --model models/mobilenetv2-12.onnx --ep cpu \
  --threads 4 --warmup 20 --runs 100 --profile --export report.json
```

See `engine_cpp/README.md` for flags (`--ep`, `--opt-level`, `--profile`,
`--allow-fallback`, `--dim`, `--input-shape`, `--seed`).

### 2. Compare two reports

```bash
ortrace_diff before.json after.json --html diff.html
```

Refuses to diff if model, ORT version or EP differ unless `--force` is given.
Prints a latency table with a run-to-run noise warning and writes a
self-contained HTML timeline diff.

### 3. Quantization doctor (Python 3.11+)

```bash
pip install -e quantizer_py
ortrace-quantize quantize model.onnx model.int8.onnx --algorithm MinMax --calibration-samples 100
ortrace-quantize diagnose model.onnx model.int8.onnx --threshold 30
ortrace-quantize heal model.onnx model.int8.onnx model.healed.onnx --threshold 30
ortrace-quantize merge report.json diagnosis.json
```

### 4. Web viewer

```bash
cd web_lab
npm install
npm run build        # static export -> web_lab/out/
npx serve out        # or open out/index.html
```

Client-side only: drop one report for KPIs/timeline/layers, or two for diff.
No upload. A visible SYNTHETIC banner appears when `provenance.is_synthetic`
is true. No sample data is shipped.

## Report schema (v1.0.0)

Top-level: `schema_version`, `timestamp_utc`, `model`, `runtime`, `benchmark`,
`accuracy`, and optional `timeline`, `layers`, `calibration_comparison`,
`provenance`. Fields that were not measured are `null` — never a default.
See `schema/report.schema.json`.

## Dependencies and licenses

| Dependency | Version | License |
|---|---|---|
| ONNX Runtime (C++ SDK) | 1.32.0 (pinned in `deps/`) | MIT |
| nlohmann/json | 3.12.0 | MIT |
| GoogleTest | 1.18.0 | BSD-3-Clause |
| onnxruntime (Python) | >=1.16 | MIT |
| onnx | >=1.14 | Apache-2.0 |
| numpy | >=1.24 | BSD-3-Clause |
| Next.js | 16.5.3 | MIT |
| React | 19.3.1 | MIT |
| Tailwind CSS | 4.3.5 | MIT |

## Environment note

This project was assembled in a Windows environment where **Device Guard
(WDAC/AppLocker) blocks unsigned executables and C-extension DLLs from user
paths**. What that meant for verification is documented honestly in
`docs/KNOWN-LIMITATIONS.md` — the C++ targets compile and link, the web
viewer builds and type-checks, and the Python modules compile, but runtime
execution of the compiled binaries and onnxruntime-backed Python code could
not be performed there. Run the commands above on a normal machine to verify.
=======
# ORTrace Bench

> A C++ inference benchmarking tool for ONNX models, focused on reproducible latency measurement and execution-provider transparency.

<p align="center">
  <a href="https://github.com/darshan-stack/ORTrace-bench/stargazers"><img src="https://img.shields.io/github/stars/darshan-stack/ORTrace-bench?style=for-the-badge" alt="GitHub stars"></a>
  <a href="https://github.com/darshan-stack/ORTrace-bench/issues"><img src="https://img.shields.io/github/issues/darshan-stack/ORTrace-bench?style=for-the-badge" alt="GitHub issues"></a>
  <a href="https://github.com/darshan-stack/ORTrace-bench/blob/main/LICENSE"><img src="https://img.shields.io/github/license/darshan-stack/ORTrace-bench?style=for-the-badge" alt="License"></a>
  <a href="https://github.com/darshan-stack/ORTrace-bench"><img src="https://img.shields.io/github/languages/top/darshan-stack/ORTrace-bench?style=for-the-badge" alt="Language"></a>
</p>

ORTrace Bench is designed to answer a practical deployment question:

**How fast does this ONNX model run on a selected execution provider, and can I trust the latency report?**

It provides a command-line workflow around the ONNX Runtime C++ API, with configurable execution providers, warmup exclusion, percentile latency statistics, explicit fallback behavior, and machine-readable JSON output.

> **Project status:** Milestone 1 — C++ benchmarking engine. This README documents the intended interface and design. Check the repository's build, test, and release workflows for the latest verified implementation status; provider support depends on the ONNX Runtime build and installed provider libraries.

## At a glance

- **Language:** C++ (C++17 or project-configured standard)
- **Runtime:** ONNX Runtime C++ API
- **Build:** CMake + FetchContent
- **Tests:** GoogleTest
- **Report format:** JSON, validated against `schema/report.schema.json`
- **Primary metric:** p50 / p95 / p99 inference latency
- **Execution providers:** CPU, CUDA, TensorRT, OpenVINO (when available in the linked ONNX Runtime build)

## 3D-style system workflow

The workflow is organized as four connected planes. The layered view separates model preparation, runtime execution, measurement, and report validation so that each stage can be reasoned about independently.

```mermaid
flowchart TB
  subgraph P1["01 · MODEL & CONFIGURATION PLANE"]
    A["ONNX model"] --> B["Read input metadata"]
    B --> C["Resolve static / dynamic dimensions"]
    D["CLI configuration"] --> E["EP · threads · warmup · runs"]
    C --> F["Input tensor generator"]
    E --> F
  end

  subgraph P2["02 · EXECUTION PLANE"]
    F --> G["ORT C++ Session"]
    H["Execution Provider"] --> G
    G --> I["Warmup phase"]
    I --> J["Measured inference runs"]
  end

  subgraph P3["03 · MEASUREMENT PLANE"]
    J --> K["Per-run latency samples"]
    K --> L["Nearest-rank percentile calculation"]
    L --> M["p50 · p95 · p99"]
  end

  subgraph P4["04 · VALIDATION & REPORTING PLANE"]
    M --> N["Report serializer"]
    G --> O["Actual provider + runtime metadata"]
    N --> P["report.json"]
    O --> P
    P --> Q["JSON Schema validation"]
  end

  style P1 fill:#172554,stroke:#60a5fa,color:#eff6ff
  style P2 fill:#12352b,stroke:#34d399,color:#ecfdf5
  style P3 fill:#3b245e,stroke:#c4b5fd,color:#f5f3ff
  style P4 fill:#4a2b16,stroke:#fb923c,color:#fff7ed
```

### Execution sequence

```mermaid
sequenceDiagram
  actor User
  participant CLI as ortrace_bench
  participant Meta as ONNX metadata
  participant ORT as ONNX Runtime C++
  participant Stats as Statistics engine
  participant JSON as JSON serializer

  User->>CLI: model + EP + benchmark options
  CLI->>Meta: Inspect input names, types and shapes
  Meta-->>CLI: Tensor metadata
  CLI->>ORT: Create session with selected EP
  ORT-->>CLI: Session ready / clear provider error
  CLI->>ORT: Warmup inference (excluded)
  loop Measured runs
    CLI->>ORT: Run inference
    ORT-->>CLI: Output + elapsed time
  end
  CLI->>Stats: Latency samples
  Stats-->>CLI: Nearest-rank p50/p95/p99
  CLI->>JSON: Serialize runtime + metrics
  JSON-->>User: report.json
```

## Why ORTrace Bench?

Benchmark numbers can be misleading when warmup, provider fallback, input shapes, or percentile definitions are hidden. ORTrace makes these decisions explicit in the command and report.

### Design requirements

| Requirement | ORTrace approach | Why it matters |
|---|---|---|
| Provider selection | Explicit CPU / CUDA / TensorRT / OpenVINO selection | Makes the intended runtime path clear |
| Provider availability | Fail clearly if unavailable; fallback only with explicit opt-in | Avoids silently reporting CPU results as accelerator results |
| Input generation | Read model input metadata; require explicit handling for dynamic dimensions | Reduces accidental shape mismatch |
| Warmup | Warmup iterations excluded from measured samples | Separates initialization effects from steady-state samples |
| Percentiles | Nearest-rank p50, p95 and p99 | Makes tail-latency methodology explicit |
| Thread control | Configurable intra-op thread count | Enables controlled CPU experiments |
| Report | JSON output validated against a versioned schema | Supports automation and regression tracking |
| Accuracy | `null` in Milestone 1 | Avoids implying accuracy validation that is not part of this milestone |

## How it differs from adjacent tools

ORTrace is not intended to replace ONNX Runtime's own performance test utility, TensorRT's `trtexec`, OpenVINO's benchmark tool, or MLPerf. Those tools serve different scopes and workflows. ORTrace focuses on a small, scriptable, provider-aware C++ benchmark contract and a consistent JSON report.

| Tool | Primary focus | Typical strength | ORTrace's intended distinction |
|---|---|---|---|
| ONNX Runtime `onnxruntime_perf_test` | ONNX Runtime performance testing | Runtime-native performance test utility | ORTrace emphasizes a compact CLI contract, explicit fallback recording, and schema-oriented JSON reports |
| TensorRT `trtexec` | TensorRT engine build and inference benchmarking | TensorRT-specific engine and performance controls | ORTrace starts from an ONNX model and provides a common interface across supported ORT execution providers |
| OpenVINO `benchmark_app` | OpenVINO model benchmarking | OpenVINO device-specific benchmarking | ORTrace exposes OpenVINO as one provider within a multi-provider ONNX Runtime workflow |
| MLPerf Inference | Standardized end-to-end inference benchmarking | Formal, workload- and scenario-based comparisons | ORTrace is a developer tool for local experiments, not a substitute for MLPerf-compliant results |

**Fair-comparison note:** These tools differ in measurement methodology, supported workloads, runtime configuration, and reporting. Do not compare raw latency numbers across tools unless model, hardware, precision, batch size, input shape, warmup, concurrency, and measurement conditions are aligned.

## CLI

The Milestone 1 interface is designed around:

```bash
ortrace_bench \
  --model examples/mobilenetv2.onnx \
  --ep cpu \
  --threads 4 \
  --warmup 20 \
  --runs 100 \
  --export report.json
```

Supported options:

| Option | Description |
|---|---|
| `--model <path>` | Path to an ONNX model |
| `--ep cpu\|cuda\|tensorrt\|openvino` | Requested execution provider |
| `--threads N` | Intra-op thread count |
| `--warmup N` | Warmup runs excluded from statistics |
| `--runs N` | Number of measured inference runs |
| `--export <path>` | Destination JSON report |
| `--allow-fallback` | Explicitly permit provider fallback; actual provider must be recorded |
| Dynamic-dimension option | Supply dimensions for dynamic model inputs (see CLI help for the implemented syntax) |

Use `ortrace_bench --help` for the exact options supported by the checked-out version.

## Latency methodology

For sorted latency samples (x_1 \leq x_2 \leq \dots \leq x_n), the nearest-rank percentile is:

```text
rank(p) = ceil(p × n)
P(p)    = x[rank(p)]
```

where (p) is expressed as a fraction (0.50, 0.95, or 0.99). Warmup samples are excluded before sorting and calculating percentiles.

The report should preserve enough context to interpret the numbers, including the requested and actual execution provider, thread configuration, warmup count, measured run count, model/input metadata, and latency statistics.

## Report contract

The report is written to JSON and checked against `schema/report.schema.json`. Accuracy is deliberately `null` in Milestone 1 because this milestone measures runtime performance rather than numerical agreement.

Example shape (illustrative; the schema in the repository is authoritative):

```json
{
  "model": "mobilenetv2.onnx",
  "requested_execution_provider": "cpu",
  "actual_execution_provider": "CPUExecutionProvider",
  "threads": 4,
  "warmup_runs": 20,
  "measured_runs": 100,
  "latency_ms": {
    "p50": 0.0,
    "p95": 0.0,
    "p99": 0.0
  },
  "accuracy": null
}
```

Values above are placeholders, not benchmark results.

## Build and test

The project uses CMake, FetchContent, nlohmann/json, and GoogleTest. Build instructions and ONNX Runtime dependency setup can vary by operating system and the selected execution providers.

```bash
git clone https://github.com/darshan-stack/ORTrace-bench.git
cd ORTrace-bench

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

ctest --test-dir build --output-on-failure
```

Before treating a build as verified, confirm that the required ONNX Runtime headers and libraries are discoverable by CMake on your machine. CUDA, TensorRT, and OpenVINO provider tests additionally require compatible provider packages, drivers, and runtime versions.

## Project structure

The intended Milestone 1 layout:

```text
ORTrace-bench/
├── engine_cpp/              # C++ CLI and benchmark engine
├── schema/
│   └── report.schema.json   # JSON report contract
├── tests/                   # GoogleTest unit tests
├── CMakeLists.txt
├── README.md
└── LICENSE
```

The checked-out repository may contain additional files as development progresses.

## Validation checklist

- [ ] Configure and build from a clean environment
- [ ] Run GoogleTest suite successfully
- [ ] Verify nearest-rank percentile edge cases
- [ ] Verify JSON serialization and schema validation
- [ ] Run a real MobileNetV2 CPU benchmark
- [ ] Confirm the actual execution provider in the report
- [ ] Verify unavailable-provider failure behavior
- [ ] Verify fallback only occurs when explicitly enabled
- [ ] Verify dynamic input dimensions require explicit configuration

Only mark an item complete when its command output or CI evidence is available.

## Open-source contribution

Contributions are welcome: bug reports, reproducible benchmark cases, provider integration, documentation improvements, and tests.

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

See the live [GitHub contributors graph](https://github.com/darshan-stack/ORTrace-bench/graphs/contributors).

## Roadmap

- [x] Define a provider-aware C++ benchmark CLI contract
- [x] Define warmup-excluded nearest-rank latency metrics
- [x] Define schema-backed JSON reporting
- [ ] Verify clean build and tests in CI
- [ ] Publish reproducible CPU benchmark evidence
- [ ] Add provider-specific validation on supported hardware
- [ ] Add accuracy comparison and numerical validation in a later milestone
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
>>>>>>> f4ae39c4b3b53456b7f3a7b69f5f55d8bb86ec5d
