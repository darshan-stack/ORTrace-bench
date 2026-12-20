# Quantization doctor run (MobileNetV2)

Date: 2026-12-20 (UTC)

Environment: Python 3.12.16 virtualenv (`.venv`, created with `uv`),
`ortrace-quantizer` from this repo, Python `onnxruntime` 1.32.0, `onnx` 1.24.0,
`numpy` 2.5.5. The FP32 and quantized models were benchmarked with the C++
`ortrace_bench` linked against ONNX Runtime 1.20.1 (`CPUExecutionProvider`,
`--threads 2`, warmup 20, runs 100, `--dim batch_size=1`).

Model: `mobilenetv2-12.onnx` (SHA-256
`c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`).

## Commands

```bash
.venv/bin/ortrace-quantize quantize models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --algorithm MinMax --calibration-samples 100 \
  > docs/results/quantize.json

.venv/bin/ortrace-quantize diagnose models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --threshold 30 --calibration-samples 100 \
  > docs/results/diagnose.json

.venv/bin/ortrace-quantize heal models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx docs/results/mobilenetv2_healed.onnx \
  --threshold 30 --calibration-samples 100 > docs/results/heal.json

# Benchmarks of the quantized and healed models (not committed: 3.5 MB each, *.onnx ignored)
./engine_cpp/build/ortrace_bench --model docs/results/mobilenetv2_int8.onnx \
  --ep cpu --threads 2 --warmup 20 --runs 100 --dim batch_size=1 \
  --export docs/results/mobilenetv2_int8_cpu.json
./engine_cpp/build/ortrace_bench --model docs/results/mobilenetv2_healed.onnx \
  --ep cpu --threads 2 --warmup 20 --runs 100 --dim batch_size=1 \
  --export docs/results/mobilenetv2_healed_cpu.json

./engine_cpp/build/ortrace_diff docs/results/mobilenetv2_cpu_run1.json \
  docs/results/mobilenetv2_int8_cpu.json --force --html \
  docs/results/diff_fp32_vs_int8.html > docs/results/diff_fp32_vs_int8.txt
```

Calibration inputs are 100 seeded synthetic samples from uniform(-1, 1) (not
real images). `accuracy` is `null` everywhere: no evaluation dataset was
available, so no accuracy number is reported.

## Results (from the saved JSON files)

- **Quantize:** QDQ MinMax, QInt8 weights and activations, 100 calibration
  samples. Output `mobilenetv2_int8.onnx` is 3.5 MB vs 14 MB FP32
  (`quantize.json`).
- **Diagnose** (`diagnose.json`): only the model output tensor is compared —
  1 "layer" (`output_0`, op_type `unknown`), not per-node internal layers.
  SQNR = **11.386 dB**, cosine similarity = 0.9646, MSE = 0.2753,
  marked sensitive (threshold 30 dB). `avg_sqnr_db` = 11.386.
- **Heal** (`heal.json`): the sensitive "node" name `output_0` is not an actual
  graph node name, so `nodes_to_exclude=["output_0"]` excluded nothing. The
  healed model has the **same SHA-256 as the quantized model**
  (`0872af1a…05cc03`). Before/after avg SQNR are both 11.386 dB,
  `sensitive_node_count` stays 1, **`accuracy_recovered: false`**.
- **Diff FP32 run 1 vs INT8** (`diff_fp32_vs_int8.txt`): mean 95.148 → 50.976
  ms (-46.42%), p50 61.096 → 39.681 ms, p95 209.512 → 87.986 ms, p99
  279.187 → 167.752 ms, throughput 10.510 → 19.617 inf/s. `ortrace_diff`
  refused without `--force` because the model file names differ
  (`mobilenetv2-12.onnx` vs `mobilenetv2_int8.onnx`); output with refusal is
  in `diff_fp32_vs_int8_refused.txt`.
- **Diff FP32 run 1 vs "healed"** (`diff_fp32_vs_healed.txt`): p50 46.554 ms,
  mean 82.757 ms, throughput 12.084 inf/s. Because the healed model is
  byte-identical to the INT8 model, this difference from the INT8 benchmark
  (p50 39.681 ms) is purely run-to-run noise on this machine.

## Honest caveats

- **Healing did not recover anything.** `diagnose` compares only final model
  outputs (known limitation), so `heal` received `output_0` and could not
  exclude any real graph node. Treat "heal" here as untested on real per-node
  sensitivity.
- **Accuracy is unknown** (`null`): calibration inputs are synthetic
  uniform noise, not ImageNet images; no eval dataset exists in this repo.
- **Speed comparison is noisy.** Baseline runs varied 57% CV on p50 (see
  `environment.md`). INT8 p50 is lower than every FP32 run in this session
  (39.7 vs 60.0–150.7 ms), but with only one quantized run and a noisy
  2-core Celeron, treat it as indicative.
- Python quantization used ONNX Runtime 1.32.0 while the benchmark binary uses
  ONNX Runtime 1.20.1. The QDQ model loaded and ran in 1.20.1, but versions
  differ between the two steps.
