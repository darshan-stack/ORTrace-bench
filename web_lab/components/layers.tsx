import type { OrtReport } from "@/lib/report";

export default function LayerView({ report }: { report: OrtReport }) {
  const layers = report.layers ?? [];

  if (layers.length === 0) {
    return (
      <section className="rounded-lg border border-gray-800 bg-gray-900 p-6 text-sm text-gray-400">
        No layer diagnostics in this report. Run the quantizer{" "}
        <code className="rounded bg-gray-800 px-1">diagnose</code> and{" "}
        <code className="rounded bg-gray-800 px-1">merge</code> commands to add
        per-layer SQNR/cosine data.
      </section>
    );
  }

  const withSqnr = layers.filter(
    (l): l is typeof l & { sqnr_db: number } =>
      typeof l.sqnr_db === "number"
  );
  const maxSqnr = Math.max(...withSqnr.map((l) => l.sqnr_db), 1);
  const minSqnr = Math.min(...withSqnr.map((l) => l.sqnr_db), 0);
  const threshold = layers[0]?.threshold_used ?? null;

  const fmt = (v: number | null | undefined, digits: number) =>
    typeof v === "number" ? v.toFixed(digits) : "null";

  return (
    <section className="space-y-4">
      <div className="overflow-x-auto rounded-lg border border-gray-800">
        <table className="w-full text-left text-sm">
          <thead className="bg-gray-900 text-xs uppercase text-gray-500">
            <tr>
              <th className="px-3 py-2">Layer</th>
              <th className="px-3 py-2">Op</th>
              <th className="px-3 py-2">SQNR (dB)</th>
              <th className="px-3 py-2">cosine</th>
              <th className="px-3 py-2">MSE</th>
              <th className="px-3 py-2">sensitive</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-800 bg-gray-950">
            {layers.map((l, i) => (
              <tr key={i} className={l.sensitive ? "bg-red-500/10" : ""}>
                <td className="max-w-64 truncate px-3 py-1.5" title={l.name}>
                  {l.name}
                </td>
                <td className="px-3 py-1.5 text-gray-400">{l.op_type}</td>
                <td className="px-3 py-1.5 tabular-nums">
                  {fmt(l.sqnr_db, 2)}
                </td>
                <td className="px-3 py-1.5 tabular-nums">
                  {fmt(l.cosine_sim, 4)}
                </td>
                <td className="px-3 py-1.5 tabular-nums">
                  {typeof l.mse === "number" ? l.mse.toExponential(2) : "null"}
                </td>
                <td className="px-3 py-1.5">
                  {l.sensitive ? (
                    <span className="rounded bg-red-500/20 px-1.5 py-0.5 text-xs text-red-300">
                      yes
                    </span>
                  ) : (
                    <span className="text-xs text-gray-500">no</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
        <h3 className="mb-3 text-sm font-semibold">SQNR per layer (dB)</h3>
        <svg
          viewBox={`0 0 ${Math.max(layers.length * 14, 100)} 120`}
          className="w-full"
          preserveAspectRatio="none"
        >
          {layers.map((l, i) => {
            if (typeof l.sqnr_db !== "number") return null;
            const norm = (l.sqnr_db - minSqnr) / (maxSqnr - minSqnr || 1);
            const barH = norm * 100;
            return (
              <rect
                key={i}
                x={i * 14 + 2}
                y={110 - barH}
                width={10}
                height={barH}
                rx={1}
                fill={l.sensitive ? "#ef4444" : "#6366f1"}
              >
                <title>{`${l.name}: ${l.sqnr_db.toFixed(2)} dB`}</title>
              </rect>
            );
          })}
        </svg>
        <p className="mt-2 text-xs text-gray-500">
          {withSqnr.length} of {layers.length} layers have SQNR values; lower is
          worse. Sensitive layers (below threshold {threshold ?? "—"} dB) are
          red.
        </p>
      </div>
    </section>
  );
}
