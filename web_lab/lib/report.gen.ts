// GENERATED from schema/report.schema.json — do not edit by hand.
// Regenerate: npm run gen-types (in web_lab/)

/**
 * Schema for benchmark reports emitted by ortrace_bench (Milestone 1).
 */
export interface ORTraceBenchmarkReport {
  schema_version: "1.0.0";
  timestamp_utc: string;
  model: {
    path: string;
    name: string;
    inputs: {
      name: string;
      dtype: string;
      shape: number[];
    }[];
    outputs: {
      name: string;
      dtype: string;
      shape: number[];
    }[];
  };
  runtime: {
    ort_version: string;
    requested_ep: "cpu" | "cuda" | "tensorrt" | "openvino";
    actual_ep: "cpu" | "cuda" | "tensorrt" | "openvino";
    allow_fallback: boolean;
    fallback_occurred: boolean;
    fallback_reason: string | null;
    graph_optimization_level: "ORT_DISABLE_ALL" | "ORT_ENABLE_BASIC" | "ORT_ENABLE_EXTENDED" | "ORT_ENABLE_ALL";
    intra_op_threads: number;
    inter_op_threads: number;
    available_eps: string[];
  };
  benchmark: {
    warmup_runs: number;
    timed_runs: number;
    latency_ms: {
      method: "nearest-rank";
      unit: "ms";
      count: number;
      min: number;
      max: number;
      mean: number;
      stddev: number;
      p50: number;
      p95: number;
      p99: number;
    };
    throughput_ips: number;
  };
  accuracy: {
    [k: string]: unknown;
  } | null;
  timeline?:
    | {
        op_name: string;
        op_type: string;
        ep: string;
        start_us: number;
        duration_us: number;
        is_memcpy?: boolean;
        input_shape?: number[] | null;
        output_shape?: number[] | null;
        precision?: "FP32" | "FP16" | "INT8" | "MIXED" | "unknown";
      }[]
    | null;
  layers?:
    | {
        name: string;
        op_type: string;
        sqnr_db?: number | null;
        cosine_sim?: number | null;
        mse?: number | null;
        min_val?: number | null;
        max_val?: number | null;
        sensitive?: boolean;
        threshold_used?: number | null;
      }[]
    | null;
  calibration_comparison?:
    | {
        method: string;
        sample_count?: number | null;
        accuracy?: number | null;
        avg_sqnr_db?: number | null;
      }[]
    | null;
  provenance?: {
    is_synthetic?: boolean;
    notes?: string;
  } | null;
}
