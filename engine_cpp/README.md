# engine_cpp

C++20 ONNX Runtime benchmark + trace tools.

- **`ortrace_bench`** — benchmark an ONNX model and emit a JSON report
  (`schema/report.schema.json`).
- **`ortrace_diff`** — compare two reports; refuses on mismatch unless
  `--force`; emits a text table and a self-contained HTML timeline diff.
- **`ortrace_tests`** — GoogleTest suite (stats, serializer, CLI).

## Build

Requires CMake >= 3.20, a C++20 compiler, and an extracted ONNX Runtime SDK
(`include/` and `lib/`). `nlohmann/json` (MIT) and GoogleTest (BSD-3) are
fetched via FetchContent.

```bash
cmake -S engine_cpp -B engine_cpp/build -DORT_ROOT=<path/to/onnxruntime>
cmake --build engine_cpp/build --config Release
ctest --test-dir engine_cpp/build --output-on-failure
```

If the SDK is extracted under `deps/onnxruntime-*`, `-DORT_ROOT` is
auto-detected.

## ortrace_bench usage

```bash
ortrace_bench \
  --model models/mobilenetv2-12.onnx \
  --ep cpu \
  --threads 4 \
  --warmup 20 \
  --runs 100 \
  --profile \
  --export report.json
```

| Flag | Meaning |
|---|---|
| `--model <path>` | ONNX model (required) |
| `--ep cpu\|cuda\|tensorrt\|openvino` | Requested EP (default `cpu`). Fails with a list of available providers if missing, unless `--allow-fallback`. |
| `--allow-fallback` | Fall back to CPU; records `actual_ep` and `fallback_reason`. |
| `--threads <N>` / `--inter-threads <N>` | Intra/inter-op threads (0 = ORT default). |
| `--opt-level disable\|basic\|extended\|all` | Graph optimization level (default `ORT_ENABLE_ALL`). |
| `--warmup <N>` / `--runs <N>` | Warmup (excluded) and timed runs. |
| `--profile [prefix]` | Enable ORT profiling and add `timeline[]` to the report. |
| `--export <path>` | Report output path (default `report.json`). |
| `--dim name=value` | Resolve a symbolic dynamic dimension (repeatable). |
| `--input-shape name:d0,d1,...` | Override a full input shape (repeatable). |
| `--seed <uint64>` | RNG seed for synthetic inputs (default 42). |

Percentiles use the nearest-rank method on timed runs only. `accuracy` is
null. `provenance.is_synthetic` is true — inputs are RNG-generated; latency
numbers are real measurements.

## ortrace_diff usage

```bash
ortrace_diff before.json after.json [--force] [--html diff.html]
```

Refuses with a clear error when model, ORT version or execution provider
differ, unless `--force`. The HTML output is fully self-contained (no CDN).
The mean-latency row carries a `RUN-TO-RUN NOISE EXCEEDS DELTA` warning when
the combined standard error of the two means is larger than the observed
delta.
