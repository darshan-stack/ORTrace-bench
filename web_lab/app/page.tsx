"use client";

import { useCallback, useRef, useState } from "react";
import { isOrtReport, type OrtReport } from "@/lib/report";
import KpiView from "@/components/kpi";
import TimelineView from "@/components/timeline";
import LayerView from "@/components/layers";
import DiffView from "@/components/diff";

type Tab = "kpi" | "timeline" | "layers" | "diff";

export default function Home() {
  const [report, setReport] = useState<OrtReport | null>(null);
  const [secondReport, setSecondReport] = useState<OrtReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("kpi");
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const loadFiles = useCallback((files: FileList | null) => {
    if (!files || files.length === 0) return;
    setError(null);
    const reads = Array.from(files)
      .slice(0, 2)
      .map(
        (file) =>
          new Promise<{ name: string; text: string }>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () =>
              resolve({ name: file.name, text: String(reader.result) });
            reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
            reader.readAsText(file);
          })
      );
    Promise.all(reads)
      .then((results) => {
        const parsed = results.map(({ name, text }) => {
          const json = JSON.parse(text);
          if (!isOrtReport(json)) {
            throw new Error(
              `${name} does not look like an ortrace report (missing schema_version/model/runtime/benchmark).`
            );
          }
          return { name, report: json };
        });
        setReport(parsed[0].report);
        setFileName(parsed[0].name);
        setSecondReport(parsed[1]?.report ?? null);
        setTab(parsed[1] ? "diff" : "kpi");
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setReport(null);
        setSecondReport(null);
      });
  }, []);

  const synthetic = report?.provenance?.is_synthetic === true;

  return (
    <main className="mx-auto max-w-6xl px-4 py-8">
      <header className="mb-6">
        <h1 className="text-2xl font-bold tracking-tight">ortrace web_lab</h1>
        <p className="mt-1 text-sm text-gray-400">
          Client-side viewer for ortrace benchmark reports. Files never leave
          your machine.
        </p>
      </header>

      {synthetic && (
        <div
          data-testid="synthetic-banner"
          className="mb-4 rounded-md border border-amber-500/60 bg-amber-500/10 px-4 py-3 text-sm text-amber-300"
        >
          <strong className="font-semibold">SYNTHETIC:</strong>{" "}
          {report?.provenance?.notes ??
            "This report was produced with synthetic (RNG-generated) inputs. Latency numbers are real measurements; input data is not real."}
        </div>
      )}

      {!report && (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            loadFiles(e.dataTransfer.files);
          }}
          onClick={() => inputRef.current?.click()}
          className={`flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 text-center transition-colors ${
            dragOver
              ? "border-indigo-400 bg-indigo-500/10"
              : "border-gray-700 hover:border-gray-500"
          }`}
        >
          <p className="text-base font-medium">Drop report.json here</p>
          <p className="mt-1 text-sm text-gray-400">
            or click to choose a file. Drop two reports to compare (diff view).
          </p>
          <input
            ref={inputRef}
            type="file"
            accept=".json,application/json"
            multiple
            className="hidden"
            onChange={(e) => loadFiles(e.target.files)}
          />
        </div>
      )}

      {error && (
        <div className="mt-4 rounded-md border border-red-500/60 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {report && (
        <>
          <div className="mb-4 flex flex-wrap items-center gap-2">
            {(
              [
                ["kpi", "KPI summary"],
                ["timeline", "Timeline"],
                ["layers", "Layers"],
                ["diff", "Diff"],
              ] as [Tab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                  tab === key
                    ? "bg-indigo-600 text-white"
                    : "bg-gray-800 text-gray-300 hover:bg-gray-700"
                }`}
              >
                {label}
              </button>
            ))}
            <span className="ml-auto text-xs text-gray-500">
              {fileName}
              {secondReport ? ` + second file loaded` : ""}
            </span>
            <button
              onClick={() => {
                setReport(null);
                setSecondReport(null);
                setFileName(null);
                setError(null);
              }}
              className="rounded-md bg-gray-800 px-3 py-1.5 text-sm text-gray-300 hover:bg-gray-700"
            >
              Reset
            </button>
          </div>

          {tab === "kpi" && <KpiView report={report} />}
          {tab === "timeline" && <TimelineView report={report} />}
          {tab === "layers" && <LayerView report={report} />}
          {tab === "diff" && (
            <DiffView before={report} after={secondReport} />
          )}
        </>
      )}
    </main>
  );
}
