import type { OrtReport } from "../lib/report";
import { isOrtReport } from "../lib/report";
import sample from "../../docs/results/mobilenetv2_cpu_run1.json";

// Type-level check: the sample real report narrows to the generated type.
const value: unknown = sample;
if (isOrtReport(value)) {
  const report: OrtReport = value;
  void report.benchmark.latency_ms.p95;
  void report.runtime.actual_ep;
  void report.model.inputs[0]?.shape;
  void report.layers?.[0]?.sqnr_db;
  void report.calibration_comparison?.[0]?.avg_sqnr_db;
}
