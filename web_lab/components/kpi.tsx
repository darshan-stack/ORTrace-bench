import type { OrtReport } from "@/lib/report";

function Stat({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <div className="text-xs uppercase tracking-wide text-gray-500">
        {label}
      </div>
      <div className="mt-1 text-xl font-semibold tabular-nums">{value}</div>
      {hint && <div className="mt-1 text-xs text-gray-500">{hint}</div>}
    </div>
  );
}

export default function KpiView({ report }: { report: OrtReport }) {
  const lat = report.benchmark.latency_ms;
  const rt = report.runtime;

  return (
    <section className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat
          label="p50 latency"
          value={`${lat.p50.toFixed(3)} ms`}
          hint={`nearest-rank over ${lat.count} runs`}
        />
        <Stat label="p95 latency" value={`${lat.p95.toFixed(3)} ms`} />
        <Stat label="p99 latency" value={`${lat.p99.toFixed(3)} ms`} />
        <Stat
          label="Throughput"
          value={`${report.benchmark.throughput_ips.toFixed(1)} inf/s`}
          hint={`mean ${lat.mean.toFixed(3)} ms`}
        />
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="rounded-lg border border-gray-800 bg-gray-900 p-4 text-sm">
          <h2 className="mb-2 font-semibold">Model</h2>
          <dl className="space-y-1 text-gray-300">
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Name</dt>
              <dd className="truncate">{report.model.name}</dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Inputs</dt>
              <dd>
                {report.model.inputs
                  .map((i) => `${i.name} ${i.dtype}[${i.shape.join(",")}]`)
                  .join("; ")}
              </dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Outputs</dt>
              <dd>
                {report.model.outputs
                  .map((o) => `${o.name} ${o.dtype}[${o.shape.join(",")}]`)
                  .join("; ")}
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded-lg border border-gray-800 bg-gray-900 p-4 text-sm">
          <h2 className="mb-2 font-semibold">Runtime</h2>
          <dl className="space-y-1 text-gray-300">
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">ORT version</dt>
              <dd>{rt.ort_version}</dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Execution provider</dt>
              <dd>
                {rt.actual_ep}
                {rt.fallback_occurred && (
                  <span className="ml-2 rounded bg-amber-500/20 px-1.5 py-0.5 text-xs text-amber-300">
                    fallback from {rt.requested_ep}
                  </span>
                )}
              </dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Graph optimization</dt>
              <dd>{rt.graph_optimization_level}</dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Threads (intra/inter)</dt>
              <dd>
                {rt.intra_op_threads} / {rt.inter_op_threads}
              </dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-gray-500">Warmup / timed runs</dt>
              <dd>
                {report.benchmark.warmup_runs} / {report.benchmark.timed_runs}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900 p-4 text-sm">
        <h2 className="mb-2 font-semibold">Accuracy</h2>
        {report.accuracy === null ? (
          <p className="text-gray-500">
            null — not measured in this report. No invented numbers.
          </p>
        ) : (
          <pre className="overflow-x-auto text-xs text-gray-300">
            {JSON.stringify(report.accuracy, null, 2)}
          </pre>
        )}
      </div>
    </section>
  );
}
