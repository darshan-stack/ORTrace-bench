# Milestone notes

Each milestone lists what it added, how to build/test it, and five interview
questions you should be able to answer.

## Milestone 1 — benchmark engine (`engine_cpp/`)

- `ortrace_bench --model <onnx> --ep cpu|cuda|tensorrt|openvino --threads N
  --warmup 20 --runs 100 --export report.json`.
- ORT C++ API; configurable graph optimization level (default
  `ORT_ENABLE_ALL`); requested EP fails clearly if unavailable, or falls back
  only with `--allow-fallback` (recording `actual_ep` + `fallback_reason`).
- Inputs generated from model input metadata; dynamic dims need `--dim` or
  `--input-shape`.
- Latency stats: nearest-rank p50/p95/p99, warmup excluded; mean/stddev/min/max.
- Report validates against `schema/report.schema.json`; `accuracy` is null.
- Build: `cmake -S engine_cpp -B engine_cpp/build -DORT_ROOT=<ort>` then
  `cmake --build engine_cpp/build`. Tests: GoogleTest (`test_stats.cpp`,
  `test_report.cpp`).

Interview questions:
1. Why nearest-rank percentiles instead of interpolation, and what does
   `ceil(p/100 * N)` guarantee?
2. Why exclude warmup runs, and what would happen to p50 if you did not?
3. How does `--allow-fallback` stay honest about which EP actually ran?
4. How do you turn ONNX input metadata into a valid input tensor when a
   dimension is symbolic?
5. Why is `accuracy` `null` here rather than a placeholder value?

## Milestone 2 — profiling (`--profile`)

- Enables ORT profiling, parses the Chrome-trace JSON into `timeline[]`
  (`op_name`, `op_type`, `ep`, `start_us`, `duration_us`, `is_memcpy`,
  `input_shape`, `output_shape`, `precision`).
- The trace does not provide precision or arena memory; those stay
  `"unknown"` / `null`.
- Tests: `test_report.cpp` covers timeline + provenance serialization.

Interview questions:
1. What is the Chrome trace event format and why filter to `ph == "X"`?
2. How do you know when ORT has finished writing the profile file?
3. Why is per-node precision `"unknown"` rather than guessed from the op type?
4. How would you detect a node that ran on a different EP than requested?
5. Why scope the ORT session so it is destroyed before reading the trace?

## Milestone 3 — diff (`ortrace_diff`)

- `ortrace_diff before.json after.json [--force] [--html out.html]`.
- Refuses to diff if model, ORT version or EP differ unless `--force`.
- Text table of latency deltas + a self-contained HTML timeline diff on a
  shared time scale; flags when run-to-run noise exceeds the delta.

Interview questions:
1. Why is a delta smaller than the standard error of the mean not a result?
2. How do you combine the uncertainty of two means into one noise estimate?
3. Why refuse to compare reports with a different ORT version or EP?
4. How do you put two timelines on one time scale in a single HTML file?
5. What does `--force` change about how you present the comparison?

## Milestone 4 — quantization doctor (`quantizer_py/`)

- `quantize` (static PTQ, QDQ, MinMax/Entropy/Percentile, configurable
  calibration sample count), `diagnose` (per-layer SQNR/cosine/MSE with a
  configurable threshold), `heal` (exclude sensitive nodes via
  `nodes_to_exclude`, re-measure, report whether accuracy recovered),
  `merge` (inject `layers[]` + `calibration_comparison[]` into a C++ report).
- Thresholds are recorded in the report; sample count is recorded; if healing
  does not recover accuracy it is reported honestly.

Interview questions:
1. What is QDQ format and why is it preferred for portability?
2. How is SQNR defined, and why compare it per layer?
3. Why exclude sensitive nodes instead of re-quantizing everything?
4. How do you decide a layer is "sensitive" and where is that threshold kept?
5. What does `merge` change in the report, and why keep one schema?

## Milestone 5 — web viewer (`web_lab/`)

- Next.js static export, TypeScript, Tailwind, client-side only.
- File drop (one report for KPIs/timeline/layers, two for diff). Timeline has
  zoom/pan and click-for-details. Layer chart shows SQNR/cosine. A visible
  SYNTHETIC banner appears when `provenance.is_synthetic` is true. No sample
  data shipped.

Interview questions:
1. What does `output: "export"` change about how the app is served?
2. How do you guarantee report files never leave the browser?
3. How do you implement zoom/pan on a timeline without a charting library?
4. Why show a SYNTHETIC banner and where does that flag come from?
5. How are the TypeScript types kept in sync with the JSON Schema?
