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
