# Benchmark environment

> Historical baseline (3 × 100 runs, ORT 1.20.1). Superseded by the 5 × 200-run
> ORT 1.32.0 measurements in `benchmark_environment.txt` and
> `stable_benchmarks_summary.json`.

Date: 2026-12-20 (UTC)

| Field | Value |
|---|---|
| CPU | Intel(R) Celeron(R) N4020 CPU @ 1.10GHz (2 cores, 1 thread/core) |
| OS | Ubuntu 22.04.5 LTS, Linux 6.8.0-149-generic x86_64 |
| Compiler | g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0 |
| CMake | 3.22.1 |
| ONNX Runtime | 1.20.1 (Linux x64 SDK from GitHub release) |
| Execution provider | CPUExecutionProvider |
| Intra-op threads | 2 |
| Inter-op threads | 0 (ORT default) |
| Graph optimization level | ORT_ENABLE_ALL |
| Warmup / timed runs | 20 / 100 |
| Model | `mobilenetv2-12.onnx` (ONNX model zoo) |
| Model SHA-256 | `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` |

## Command

```bash
./engine_cpp/build/ortrace_bench \
  --model models/mobilenetv2-12.onnx \
  --ep cpu --threads 2 --warmup 20 --runs 100 \
  --dim batch_size=1 \
  --export docs/results/mobilenetv2_cpu_run<N>.json
```

Three sequential runs were executed and saved as `mobilenetv2_cpu_run1.json`,
`mobilenetv2_cpu_run2.json`, and `mobilenetv2_cpu_run3.json`.

Note: `mobilenetv2-12.onnx` has a symbolic batch dimension, so `--dim batch_size=1`
is required (the tool exits with an error without it).
