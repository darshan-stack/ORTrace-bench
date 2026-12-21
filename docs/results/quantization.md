# Quantization doctor run (MobileNetV2)

Date: 2026-12-21 (UTC)

Environment: Python 3.12.16 virtualenv (`.venv`, created with `uv`),
`ortrace-quantizer` from this repo, Python `onnxruntime` 1.32.0, `onnx` 1.24.0,
`numpy` 2.5.5, CPUExecutionProvider.

Model: `models/mobilenetv2-12.onnx` (13,964,571 bytes, SHA-256
`c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`).

Calibration inputs: 100 seeded synthetic samples from uniform(-1, 1) (not
real images). `accuracy` is `null` everywhere: no evaluation dataset was
available, so no accuracy number is reported.

## Commands

```bash
.venv/bin/ortrace-quantize quantize models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --algorithm MinMax --calibration-samples 100 \
  > docs/results/quantize.json 2> docs/results/quantize.stderr.log

.venv/bin/ortrace-quantize diagnose models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --threshold 30 --calibration-samples 100 \
  > docs/results/diagnose.json 2> docs/results/diagnose.stderr.log

.venv/bin/ortrace-quantize heal models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx docs/results/mobilenetv2_healed.onnx \
  --threshold 30 --calibration-samples 100 \
  > docs/results/heal.json 2> docs/results/heal.stderr.log
```

## Results (from the saved JSON files)

- **Quantize** (`quantize.json`): QDQ MinMax, QInt8 weights and activations,
  100 calibration samples, no nodes excluded. Output
  `mobilenetv2_int8.onnx` is 3,596,044 bytes (3.6 MB) vs 13,964,571 bytes FP32,
  SHA-256 `0872af1a944b68151c7b25d100af07cf9371840b2609a840de6cdb057f05cc03`.
- **Diagnose** (`diagnose.json`): per-node outputs compared by ONNX node name
  for `Conv`, `Gemm`, `MatMul`, `Add`. 63 nodes compared (52 Conv, 10 Add,
  1 Gemm), 100 samples, threshold 30 dB. **62 of 63 nodes are sensitive**
  (SQNR < 30 dB); only `Conv_0` is above threshold (45.76 dB). SQNR range
  10.22–45.76 dB, cosine 0.9534–0.99999, MSE 5.9e-06–0.1584, avg SQNR
  18.015 dB. Worst nodes: `Conv_94` 10.22, `Conv_95` 10.54, `Add_89` 11.86,
  `Conv_88` 11.96, `Conv_65` 12.61 dB.
- **Heal** (`heal.json`): threshold 30 dB, 62 flagged node names passed via
  `nodes_to_exclude` (full list in `heal.json` → `heal_config.nodes_excluded`).
  Healed model: 13,967,972 bytes, SHA-256
  `1383f0178f51d3094f2e31b7616e6935613a99cc43d7f9e7b7ed7eeb8421c70b`
  (differs from the INT8 model hash). Before: avg SQNR 18.015 dB, 62/63
  sensitive. After: avg SQNR 31.352 dB, 21/63 sensitive,
  `accuracy_recovered: true` (the flag only checks avg SQNR >= threshold).

## Honest caveats

- **Healing is close to full dequantization.** Per-node SQNR is cumulative
  downstream, so at a 30 dB threshold 62 of 63 diagnosed nodes were flagged.
  Excluding 62 nodes leaves only `Conv_0` quantized among diagnosed nodes
  (the healed graph still has 5 QuantizeLinear / 7 DequantizeLinear nodes for
  non-diagnosed ops such as GlobalAveragePool/Reshape). Model size returns to
  ~FP32 size. The SQNR improvement therefore comes mostly from removing
  quantization, not from selective healing. A per-node threshold tuned to a
  non-cumulative metric, or top-K exclusion, would be needed for selective
  healing.
- **Not fully recovered per node:** after heal, 21/63 nodes are still below
  the 30 dB threshold (cumulative error from the remaining quantized ops).
- **Accuracy is unknown** (`null`): calibration inputs are synthetic uniform
  noise, not ImageNet images; no eval dataset exists in this repo.
- **Excluded node types:** diagnose/heal cover `Conv`, `Gemm`, `MatMul`, `Add`
  (the default diagnose op types). Other quantizable ops are not diagnosed.
- Python quantization uses ONNX Runtime 1.32.0 while the C++ benchmark binary
  uses ONNX Runtime 1.20.1 (reconciliation is a later step).

Benchmarks and diffs for the FP32 / INT8 / healed models are produced in the
stable-benchmark step and saved alongside these files.
