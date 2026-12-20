// Types come from the generated schema bindings (single source of truth).
// Regenerate with: npm run gen-types
import type { ORTraceBenchmarkReport } from "./report.gen";

export type OrtReport = ORTraceBenchmarkReport;
export type TimelineEvent = NonNullable<OrtReport["timeline"]>[number];
export type LayerDiagnostic = NonNullable<OrtReport["layers"]>[number];
export type CalibrationComparison =
  NonNullable<OrtReport["calibration_comparison"]>[number];
export type Provenance = NonNullable<OrtReport["provenance"]>;

export function isOrtReport(value: unknown): value is OrtReport {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.schema_version === "string" &&
    typeof v.timestamp_utc === "string" &&
    typeof v.model === "object" &&
    typeof v.runtime === "object" &&
    typeof v.benchmark === "object"
  );
}
