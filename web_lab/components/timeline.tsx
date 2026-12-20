"use client";

import { useEffect, useMemo, useRef, useState, type WheelEvent } from "react";
import type { OrtReport, TimelineEvent } from "@/lib/report";

const EP_COLORS: Record<string, string> = {
  CPUExecutionProvider: "#6366f1",
  CUDAExecutionProvider: "#10b981",
  TensorrtExecutionProvider: "#f59e0b",
  OpenVINOExecutionProvider: "#ec4899",
};

function colorFor(ep: string, isMemcpy: boolean): string {
  if (isMemcpy) return "#64748b";
  return EP_COLORS[ep] ?? "#94a3b8";
}

export default function TimelineView({ report }: { report: OrtReport }) {
  const events = report.timeline ?? [];
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef<{ x: number; start: number; end: number } | null>(
    null
  );

  const bounds = useMemo(() => {
    if (events.length === 0) return { min: 0, max: 1 };
    let min = Infinity;
    let max = -Infinity;
    for (const e of events) {
      min = Math.min(min, e.start_us);
      max = Math.max(max, e.start_us + e.duration_us);
    }
    if (min === max) max = min + 1;
    return { min, max };
  }, [events]);

  const [view, setView] = useState({ start: bounds.min, end: bounds.max });
  const [selected, setSelected] = useState<TimelineEvent | null>(null);

  // Reset the viewport whenever a different report's bounds arrive.
  useEffect(() => {
    setView({ start: bounds.min, end: bounds.max });
    setSelected(null);
  }, [bounds.min, bounds.max]);

  // Greedy lane assignment so overlapping events don't collide.
  const lanes = useMemo(() => {
    const sorted = [...events].sort((a, b) => a.start_us - b.start_us);
    const laneEnds: number[] = [];
    const assignment = new Map<TimelineEvent, number>();
    for (const ev of sorted) {
      let lane = laneEnds.findIndex((end) => ev.start_us >= end);
      if (lane === -1) {
        laneEnds.push(ev.start_us + ev.duration_us);
        lane = laneEnds.length - 1;
      } else {
        laneEnds[lane] = ev.start_us + ev.duration_us;
      }
      assignment.set(ev, lane);
    }
    return { assignment, count: laneEnds.length };
  }, [events]);

  if (events.length === 0) {
    return (
      <section className="rounded-lg border border-gray-800 bg-gray-900 p-6 text-sm text-gray-400">
        No timeline in this report. Re-run{" "}
        <code className="rounded bg-gray-800 px-1">ortrace_bench --profile</code>{" "}
        to capture one.
      </section>
    );
  }

  const span = view.end - view.start;
  const width = 1000;
  const rowHeight = 18;
  const height = Math.min(lanes.count, 40) * rowHeight + 30;
  const xFor = (us: number) => ((us - view.start) / span) * width;

  const onWheel = (e: WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    const rel = (e.clientX - rect.left) / rect.width;
    const anchor = view.start + rel * span;
    const factor = e.deltaY > 0 ? 1.2 : 1 / 1.2;
    let newStart = anchor - (anchor - view.start) * factor;
    let newEnd = anchor + (view.end - anchor) * factor;
    newStart = Math.max(bounds.min, newStart);
    newEnd = Math.min(bounds.max, newEnd);
    if (newEnd - newStart > 0.01) setView({ start: newStart, end: newEnd });
  };

  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    dragging.current = { x: e.clientX, start: view.start, end: view.end };
    (e.target as Element).setPointerCapture?.(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const drag = dragging.current;
    const rect = svgRef.current?.getBoundingClientRect();
    if (!drag || !rect) return;
    const deltaUs = ((e.clientX - drag.x) / rect.width) * (drag.end - drag.start);
    let newStart = drag.start - deltaUs;
    let newEnd = drag.end - deltaUs;
    if (newStart < bounds.min) {
      newEnd += bounds.min - newStart;
      newStart = bounds.min;
    }
    if (newEnd > bounds.max) {
      newStart -= newEnd - bounds.max;
      newEnd = bounds.max;
    }
    setView({ start: newStart, end: newEnd });
  };

  const endDrag = () => {
    dragging.current = null;
  };

  const visible = events.filter(
    (ev) => ev.start_us + ev.duration_us >= view.start && ev.start_us <= view.end
  );

  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between text-xs text-gray-500">
        <span>
          {visible.length} events in view · total {events.length} · zoom with
          wheel, pan by dragging
        </span>
        <span>
          window: {view.start.toFixed(0)}–{view.end.toFixed(0)} µs
        </span>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full cursor-grab rounded-lg border border-gray-800 bg-gray-950 active:cursor-grabbing"
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerLeave={endDrag}
      >
        {visible.slice(0, 2000).map((ev, i) => {
          const lane = lanes.assignment.get(ev) ?? 0;
          if (lane >= 40) return null;
          const x = xFor(ev.start_us);
          const w = Math.max(1, (ev.duration_us / span) * width);
          const y = lane * rowHeight + 4;
          const fill = colorFor(ev.ep, ev.is_memcpy ?? false);
          return (
            <g key={i} onClick={() => setSelected(ev)} className="cursor-pointer">
              <rect
                x={x}
                y={y}
                width={w}
                height={rowHeight - 4}
                rx={2}
                fill={fill}
                opacity={selected === ev ? 1 : 0.85}
              />
              {w > 70 && (
                <text x={x + 4} y={y + 11} fontSize={9} fill="#0b0f19">
                  {ev.op_name.length > 14
                    ? ev.op_name.slice(0, 13) + "…"
                    : ev.op_name}
                </text>
              )}
              <title>
                {ev.op_name} ({ev.op_type}) on {ev.ep}
                {"\n"}
                {ev.start_us.toFixed(1)} → {(ev.start_us + ev.duration_us).toFixed(1)} µs
              </title>
            </g>
          );
        })}
      </svg>

      <div className="flex flex-wrap gap-4 text-xs text-gray-400">
        {Object.entries(EP_COLORS).map(([ep, color]) => (
          <span key={ep} className="flex items-center gap-1.5">
            <span
              className="inline-block h-3 w-3 rounded"
              style={{ background: color }}
            />
            {ep}
          </span>
        ))}
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded bg-slate-500" />
          memcpy
        </span>
      </div>

      {selected && (
        <div className="rounded-lg border border-gray-800 bg-gray-900 p-4 text-sm">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="font-semibold">{selected.op_name}</h3>
            <button
              onClick={() => setSelected(null)}
              className="text-xs text-gray-500 hover:text-gray-300"
            >
              close
            </button>
          </div>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-gray-300 md:grid-cols-3">
            <div>
              <dt className="text-gray-500">op_type</dt>
              <dd>{selected.op_type}</dd>
            </div>
            <div>
              <dt className="text-gray-500">ep</dt>
              <dd>{selected.ep}</dd>
            </div>
            <div>
              <dt className="text-gray-500">duration</dt>
              <dd>{selected.duration_us.toFixed(2)} µs</dd>
            </div>
            <div>
              <dt className="text-gray-500">start</dt>
              <dd>{selected.start_us.toFixed(2)} µs</dd>
            </div>
            <div>
              <dt className="text-gray-500">is_memcpy</dt>
              <dd>{String(selected.is_memcpy ?? false)}</dd>
            </div>
            <div>
              <dt className="text-gray-500">precision</dt>
              <dd>{selected.precision ?? "unknown"}</dd>
            </div>
          </dl>
        </div>
      )}

      <p className="text-xs text-gray-500">
        Note: the ORT Chrome trace does not provide per-node precision, arena
        memory or I/O shapes for every event; those fields are null/unknown in
        the report, not omitted.
      </p>
    </section>
  );
}
