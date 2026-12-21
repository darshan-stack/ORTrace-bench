# Quantization doctor run (MobileNetV2)

Date: 2026-12-21 (UTC)

Environment: Python 3.12.16 virtualenv (`.venv`, created with `uv`),
`ortrace-quantizer` from this repo, Python `onnxruntime` 1.32.0, `onnx` 1.24.0,
`numpy` 2.5.5, CPUExecutionProvider.

Model: `models/mobilenetv2-12.onnx` (13,964,571 bytes, SHA-256
`c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`).

## Dataset and preprocessing

- Dataset: Imagenette 320px (`imagenette2-320.tgz`, 341,663,724 bytes, from
  `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz`), extracted
  under `datasets/imagenette2-320/` (gitignored): `train/` 9,469 images,
  `val/` 3,925 images, 10 synset folders.
- Class mapping: Imagenette's 10 synsets are ImageNet-1k synsets; they map to
  MobileNetV2 output indices `n01440764`→0, `n02102040`→217, `n02979186`→482,
  `n03000684`→491, `n03028079`→497, `n03394916`→566, `n03417042`→569,
  `n03425413`→571, `n03445777`→574, `n03888257`→701 (verified empirically:
  FP32 model restricted top-1 was 100/100 on a 10-per-class sample with this
  mapping and ImageNet normalization; without normalization it was 93/100).
- Preprocessing: decoded with system `ffmpeg` (no Python image dependency):
  resize shorter side to 256 (bilinear), center crop 224×224, scale 1/255,
  normalize mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, NCHW
  float32.
- Calibration images: 100 from `train/`, selected round-robin over sorted
  class folders (10 per class).
- Evaluation images: 500 held-out from `val/`, round-robin over sorted class
  folders (50 per class), same fixed set for every model. Top-1 is computed
  by restricting the 1000-way logits to the 10 classes; 95% confidence
  intervals use the Wilson score interval.

## Commands

```bash
# FP32 baseline accuracy on 500 held-out val images
.venv/bin/ortrace-quantize evaluate models/mobilenetv2-12.onnx \
  --images-dir datasets/imagenette2-320 --split val --samples 500 \
  --output docs/results/accuracy_fp32.json

# Quantize with 100 real calibration images (MinMax, QDQ)
.venv/bin/ortrace-quantize quantize models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --algorithm MinMax \
  --calibration-source images --images-dir datasets/imagenette2-320 \
  --calibration-samples 100 \
  > docs/results/quantize.json 2> docs/results/quantize.stderr.log

# Per-node diagnosis on the same 100 real calibration images
.venv/bin/ortrace-quantize diagnose models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx --threshold 30 \
  --calibration-source images --images-dir datasets/imagenette2-320 \
  --calibration-samples 100 \
  > docs/results/diagnose.json 2> docs/results/diagnose.stderr.log

# Heal: exclude flagged nodes and re-quantize
.venv/bin/ortrace-quantize heal models/mobilenetv2-12.onnx \
  docs/results/mobilenetv2_int8.onnx docs/results/mobilenetv2_healed.onnx \
  --threshold 30 --calibration-source images --images-dir datasets/imagenette2-320 \
  --calibration-samples 100 \
  > docs/results/heal.json 2> docs/results/heal.stderr.log

# Accuracy of INT8 and healed models on the same 500 val images
.venv/bin/ortrace-quantize evaluate docs/results/mobilenetv2_int8.onnx \
  --images-dir datasets/imagenette2-320 --split val --samples 500 \
  --output docs/results/accuracy_int8.json
.venv/bin/ortrace-quantize evaluate docs/results/mobilenetv2_healed.onnx \
  --images-dir datasets/imagenette2-320 --split val --samples 500 \
  --output docs/results/accuracy_healed.json

# Calibration method comparison (10 calibration images, see caveat)
.venv/bin/ortrace-quantize compare-calibration models/mobilenetv2-12.onnx \
  --images-dir datasets/imagenette2-320 --calibration-samples 10 \
  --eval-samples 500 --threshold 30 --work-dir docs/results \
  --output docs/results/calibration_comparison.json \
  --details docs/results/calibration_comparison_details.json

# Merge into a real report and validate against the schema
.venv/bin/ortrace-quantize merge docs/results/mobilenetv2_cpu_run1.json \
  docs/results/diagnose.json \
  --calibration-comparison docs/results/calibration_comparison.json \
  --accuracy docs/results/accuracy_fp32.json \
  --provenance-notes "Benchmark latency inputs are RNG-generated from model metadata (synthetic). Quantization calibration (Imagenette train, 100 images) and accuracy evaluation (Imagenette val, 500 images) used real images." \
  --output docs/results/mobilenetv2_cpu_run1_merged.json
python3 scripts/validate_report.py schema/report.schema.json \
  docs/results/mobilenetv2_cpu_run1_merged.json
```

## Accuracy (500 held-out Imagenette val images, 50 per class)

| Model | Correct | Samples | Top-1 | Wilson 95% CI | File |
|---|---|---|---|---|---|
| FP32 `mobilenetv2-12.onnx` | 497 | 500 | 0.994 | [0.9825, 0.9980] | `accuracy_fp32.json` |
| INT8 QDQ MinMax (100 real calib images) | 496 | 500 | 0.992 | [0.9796, 0.9969] | `accuracy_int8.json` |
| Healed (62 nodes excluded) | 498 | 500 | 0.996 | [0.9855, 0.9989] | `accuracy_healed.json` |

The three models differ by 1–2 images out of 500 and all confidence
intervals overlap: on this held-out set, the accuracy impact of INT8
quantization and of healing is not statistically distinguishable from FP32.
Note this is a 10-class restricted top-1 on Imagenette, not full ImageNet-1k
top-1.

## Per-node diagnose and heal (real calibration images)

- **Quantize** (`quantize.json`): QDQ MinMax, QInt8 weights and activations,
  100 calibration images, `calibration_source: "images"`, no nodes excluded.
  Output `mobilenetv2_int8.onnx` is 3,596,026 bytes, SHA-256
  `f181e214dbcadde40946f5c5de105f466f437cd1e7006d26d2dca1dd39e681f3`.
- **Diagnose** (`diagnose.json`): 63 nodes compared by name (52 Conv, 10 Add,
  1 Gemm), 100 samples, threshold 30 dB. **62 of 63 nodes sensitive**; only
  `Conv_0` is above threshold (38.08 dB). SQNR range 6.73–38.08 dB, cosine
  0.9047–0.99992, MSE 3.99e-05–0.789, average SQNR 13.345 dB. Worst nodes:
  `Conv_94` 6.73, `Conv_95` 6.87, `Conv_71` 9.83, `Conv_65` 9.98,
  `Conv_54` 10.20 dB.
- **Heal** (`heal.json`): 62 flagged node names passed via `nodes_to_exclude`
  (full list in `heal.json` → `heal_config.nodes_excluded`). Healed model:
  13,967,981 bytes, SHA-256
  `30acad41711e09ffa83201647ad9306407d14c2bb16f3a7125dabf2b9ec9fe85`
  (differs from INT8 hash). Before: avg SQNR 13.345 dB, 62/63 sensitive.
  After: avg SQNR 22.104 dB, 61/63 still sensitive, `accuracy_recovered:
  false` (average SQNR is still below the 30 dB threshold).

## Calibration comparison (MinMax / Entropy / Percentile)

`calibration_comparison.json` (schema entries):

| Method | Calibration samples | Accuracy (500 val) | Avg SQNR (dB) |
|---|---|---|---|
| MinMax | 10 | 0.988 | 13.497 |
| Entropy | 10 | 0.988 | 13.497 |
| Percentile | 10 | 0.988 | 12.348 |

- With 10 calibration images, MinMax and Entropy produced **byte-identical**
  models (both SHA-256 `821471c8…1a66eb`); Percentile produced a different
  model (SHA-256 `1fcc5a7b…7c0823`). All three scored 494/500 on the eval set.
- **Why only 10 calibration images:** with 100 real images, ORT's
  `HistogramCalibrater` (Entropy/Percentile) appends every sample's output
  for every calibrated tensor to `intermediate_outputs` before building
  histograms, and the process was killed by the kernel OOM killer
  (`Out of memory: Killed process … anon-rss:2201372kB`) on this 3.4 GB
  machine. Peak RSS with 10 images was 798,928 kB (`/usr/bin/time -v`).
  `compare-calibration` runs each quantize/diagnose stage in its own
  subprocess so memory is released between stages. MinMax with 100 images
  (the main model above) does not accumulate all outputs and succeeds.
- Because the comparison used 10 calibration images (1 per class) while the
  main INT8 model used 100, the table is a method comparison at equal small
  sample size, not directly comparable to the 0.992 accuracy in the previous
  table.

## Honest caveats

- **Healing is close to full dequantization.** Per-node SQNR is cumulative
  downstream, so at a 30 dB threshold 62 of 63 diagnosed nodes were flagged.
  Excluding 62 nodes leaves only `Conv_0` quantized among diagnosed nodes
  (the healed graph still has Quantize/Dequantize nodes for non-diagnosed
  ops). Model size returns to ~FP32 (13.97 MB vs 3.6 MB). Healing improved
  average SQNR (13.345 → 22.104 dB) but did not reach the 30 dB threshold
  (61/63 nodes still below it) and accuracy was already within 1 image of
  FP32 before healing (496 vs 497 of 500).
- **Excluded node types:** diagnose/heal cover `Conv`, `Gemm`, `MatMul`, `Add`
  (the default diagnose op types). Other quantizable ops are not diagnosed.
- **Provenance:** `ortrace_bench` still generates latency-probe inputs from
  model metadata with a seeded RNG, so `provenance.is_synthetic` stays `true`
  in the merged report; `provenance.notes` records that calibration and
  accuracy used real Imagenette images. The `accuracy` object comes from
  `accuracy_fp32.json`.
- **Image decoding:** uses system `ffmpeg` (no new Python dependency);
  resize/crop filters are bilinear and may differ slightly from torchvision's
  default implementation.
- Both Python quantization and the C++ benchmark binary now use ONNX Runtime
  1.32.0 (reconciled in Step 5; earlier runs in this file were produced with
  the C++ engine at 1.20.1, see `environment.md`).

Stable benchmarks and diffs for the FP32 / INT8 / healed models are saved in
`docs/results/stable_benchmarks_summary.json` and the README benchmark table.
