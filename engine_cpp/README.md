# ortrace `engine_cpp` (Milestone 1)

C++20 CLI benchmarking tool built on the ONNX Runtime C++ API.

## Build

Requires CMake >= 3.20, a C++20 compiler (MSVC, Clang, or MinGW-w64 GCC), and an extracted ONNX Runtime SDK (`include/` and `lib/`). `nlohmann/json` and `GoogleTest` are fetched automatically via `FetchContent`.

```bash
cmake -S engine_cpp -B engine_cpp/build -DORT_ROOT=<path/to/onnxruntime>
cmake --build engine_cpp/build --config Release
ctest --test-dir engine_cpp/build --output-on-failure
```

If ONNX Runtime is extracted under `deps/onnxruntime-*`, `-DORT_ROOT` is auto-detected.

## Usage

```bash
ortrace_bench \
  --model models/mobilenetv2-12.onnx \
  --ep cpu \
  --threads 4 \
  --warmup 20 \
  --runs 100 \
  --export report.json
```

### Options
- `--model <path>`: Path to ONNX model (required).
- `--ep cpu|cuda|tensorrt|openvino`: Requested execution provider (default: `cpu`). Fails with an error listing available providers if unavailable unless `--allow-fallback` is passed.
- `--allow-fallback`: Fall back to CPU if the requested EP is unavailable or fails to initialize, recording `actual_ep` and `fallback_reason`.
- `--threads <N>`: Intra-op threads (`0` = ORT default).
- `--inter-threads <N>`: Inter-op threads (`0` = ORT default).
- `--opt-level disable|basic|extended|all`: Graph optimization level (default: `ORT_ENABLE_ALL`). Also accepts `ORT_*` names.
- `--warmup <N>`: Warmup inferences excluded from latency stats (default: `20`).
- `--runs <N>`: Timed inferences (default: `100`).
- `--export <path>`: JSON report output path validated against `schema/report.schema.json` (default: `report.json`).
- `--dim <name=value>`: Override a symbolic dynamic dimension (repeatable).
- `--input-shape <input_name:d0,d1,...>`: Override full shape for an input tensor (repeatable).
- `--seed <uint64>`: Deterministic RNG seed for synthetic inputs (default: `42`).

Latency percentiles (`p50`, `p95`, `p99`) use the nearest-rank method. `accuracy` is `null` in Milestone 1.
