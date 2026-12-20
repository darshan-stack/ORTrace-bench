import type { OrtReport } from "@/lib/report";

function Row({
  metric,
  before,
  after,
  unit = "ms",
  lowerIsBetter = true,
}: {
  metric: string;
  before: number | null;
  after: number | null;
  unit?: string;
  lowerIsBetter?: boolean;
}) {
  if (before === null || after === null) {
    return (
      <tr>
        <td className="px-3 py-1.5 text-gray-400">{metric}</td>
        <td className="px-3 py-1.5 tabular-nums">{before ?? "null"}</td>
        <td className="px-3 py-1.5 tabular-nums">{after ?? "null"}</td>
        <td className="px-3 py-1.5 text-gray-500">—</td>
      </tr>
    );
  }
  const delta = after - before;
  const pct = before !== 0 ? (delta / before) * 100 : 0;
  const improved = lowerIsBetter ? delta < 0 : delta > 0;
  const neutral = Math.abs(delta) < 1e-12;
  return (
    <tr>
      <td className="px-3 py-1.5 text-gray-400">{metric}</td>
      <td className="px-3 py-1.5 tabular-nums">
        {before.toFixed(3)} {unit}
      </td>
      <td className="px-3 py-1.5 tabular-nums">
        {after.toFixed(3)} {unit}
      </td>
      <td
        className={`px-3 py-1.5 tabular-nums ${
          neutral
            ? "text-gray-400"
            : improved
              ? "text-emerald-400"
              : "text-red-400"
        }`}
      >
        {delta >= 0 ? "+" : ""}
        {delta.toFixed(3)} {unit} ({pct >= 0 ? "+" : ""}
        {pct.toFixed(1)}%)
      </td>
    </tr>
  );
}

export default function DiffView({
  before,
  after,
}: {
  before: OrtReport;
  after: OrtReport | null;
}) {
  if (!after) {
    return (
      <section className="rounded-lg border border-gray-800 bg-gray-900 p-6 text-sm text-gray-400">
        Drop <strong className="text-gray-200">two</strong> report files at once
        (before first, after second) to compare. Only one report is loaded.
      </section>
    );
  }

  const bLat = before.benchmark.latency_ms;
  const aLat = after.benchmark.latency_ms;
  const noiseBefore = bLat.count > 0 ? bLat.stddev / Math.sqrt(bLat.count) : 0;
  const noiseAfter = aLat.count > 0 ? aLat.stddev / Math.sqrt(aLat.count) : 0;
  const noise = Math.sqrt(noiseBefore ** 2 + noiseAfter ** 2);
  const meanDelta = Math.abs(aLat.mean - bLat.mean);
  const noiseExceeds = noise > 0 && meanDelta < noise;

  const sameModel = before.model.name === after.model.name;
  const sameOrt = before.runtime.ort_version === after.runtime.ort_version;
  const sameEp = before.runtime.actual_ep === after.runtime.actual_ep;

  return (
    <section className="space-y-4">
      <div className="rounded-lg border border-gray-800 bg-gray-900 p-4 text-sm">
        <h2 className="mb-2 font-semibold">Compatibility</h2>
        <ul className="space-y-1 text-gray-300">
          <li>
            Model: {sameModel ? "same" : `differs (${before.model.name} → ${after.model.name})`}
          </li>
          <li>ORT version: {sameOrt ? "same" : `differs (${before.runtime.ort_version} → ${after.runtime.ort_version})`}</li>
          <li>EP: {sameEp ? "same" : `differs (${before.runtime.actual_ep} → ${after.runtime.actual_ep})`}</li>
        </ul>
        {(!sameModel || !sameOrt || !sameEp) && (
          <p className="mt-2 text-xs text-amber-300">
            Reports differ in setup — treat the comparison as indicative only.
          </p>
        )}
      </div>

      {noiseExceeds && (
        <div className="rounded-md border border-amber-500/60 bg-amber-500/10 px-4 py-3 text-sm text-amber-300">
          <strong>Run-to-run noise exceeds the mean delta.</strong> Combined
          standard error of the mean is {noise.toFixed(3)} ms; the mean delta is{" "}
          {meanDelta.toFixed(3)} ms. The difference may not be real — rerun with
          more runs before drawing conclusions.
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-gray-800">
        <table className="w-full text-left text-sm">
          <thead className="bg-gray-900 text-xs uppercase text-gray-500">
            <tr>
              <th className="px-3 py-2">Metric</th>
              <th className="px-3 py-2">Before</th>
              <th className="px-3 py-2">After</th>
              <th className="px-3 py-2">Delta</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-800 bg-gray-950">
            <Row metric="mean" before={bLat.mean} after={aLat.mean} />
            <Row metric="p50" before={bLat.p50} after={aLat.p50} />
            <Row metric="p95" before={bLat.p95} after={aLat.p95} />
            <Row metric="p99" before={bLat.p99} after={aLat.p99} />
            <Row metric="stddev" before={bLat.stddev} after={aLat.stddev} />
            <Row
              metric="throughput"
              before={before.benchmark.throughput_ips}
              after={after.benchmark.throughput_ips}
              unit="inf/s"
              lowerIsBetter={false}
            />
          </tbody>
        </table>
      </div>
    </section>
  );
}
