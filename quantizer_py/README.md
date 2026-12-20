# quantizer_py

Python quantization "doctor" for ONNX models. Python 3.11+.

Dependencies (pinned ranges): `onnxruntime>=1.16` (MIT), `onnx>=1.14`
(Apache-2.0), `numpy>=1.24` (BSD-3-Clause).

## Install

```bash
pip install -e quantizer_py
```

## Commands

```bash
# 1. Static PTQ to a QDQ model.
#    Calibration: MinMax | Entropy | Percentile; sample count is yours.
ortrace-quantize quantize model.onnx model.int8.onnx \
  --algorithm MinMax --calibration-samples 100 \
  --weight-type QInt8 --activation-type QInt8

# 2. Per-layer diagnosis: SQNR (dB), cosine similarity, MSE (FP32 vs QDQ).
#    A layer is flagged sensitive when SQNR < --threshold.
ortrace-quantize diagnose model.onnx model.int8.onnx --threshold 30

# 3. Heal: re-quantize excluding the sensitive nodes (nodes_to_exclude),
#    then re-measure. If accuracy does not recover, it says so.
ortrace-quantize heal model.onnx model.int8.onnx model.healed.onnx --threshold 30

# 4. Merge layers[] and calibration_comparison[] into a C++ report.
ortrace-quantize merge report.json diagnosis.json --output report.quant.json
```

Calibration data is generated from the model's input metadata with a seeded
RNG (`--calibration-samples` controls the count). Accuracy evaluation on a
real eval set is model-specific: supply your own reader/labels and record the
sample count in the report — never a default number.

## Honesty rules implemented here

- Thresholds (`--threshold`) are recorded in every layer entry
  (`threshold_used`).
- `heal` returns `accuracy_recovered: false` when the healed model still
  measures below the threshold.
- Values that were not measured are `null`, not filled in.
