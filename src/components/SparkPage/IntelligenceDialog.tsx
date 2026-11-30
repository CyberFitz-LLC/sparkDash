import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelIntelligence,
  clearIntelligenceHistory,
  listIntelligence,
  startIntelligence,
} from "../../api/client";
import type { IntelligenceJob } from "../../api/types";

/**
 * Intelligence benchmark — MMLU-Pro / GPQA accuracy, via the capability_eval.py
 * harness on the host.
 *
 * Two things this dialog is careful about:
 *
 * - Runs are LONG. A full GPQA split with reasoning on took five hours on this
 *   host, so the controls warn before a full-split run rather than letting one
 *   start by accident.
 * - Accuracy can be a FLOOR rather than a measurement. When answers fail to
 *   parse (usually reasoning truncated at max-tokens), the score understates
 *   the model. Past 5% the result is labelled, because comparing a floor
 *   against a clean score silently inverts the ranking.
 */

const BENCHMARKS = [
  { value: "mmlu-pro", label: "MMLU-Pro", full: 12032 },
  { value: "gpqa", label: "GPQA Diamond", full: 198 },
];
const SIZES = [12, 25, 50, 100, 250, 0];

interface Props {
  open: boolean;
  onClose: () => void;
  sparkId: string;
  llmPort: number;
  modelId: string | null;
  /** "page" drops the modal scrim so this can live on a bench route. */
  variant?: "dialog" | "page";
}

function unparsedPct(job: IntelligenceJob): number | null {
  const s = job.summary;
  if (!s || !s.n) return null;
  return ((s.unparsed || 0) / s.n) * 100;
}

export function IntelligenceDialog({ open, onClose, sparkId, llmPort, modelId, variant = "dialog" }: Props) {
  const [benchmark, setBenchmark] = useState("mmlu-pro");
  const [n, setN] = useState(25);
  const [concurrency, setConcurrency] = useState(4);
  const [maxTokens, setMaxTokens] = useState(16384);
  const [thinking, setThinking] = useState(true);

  const [active, setActive] = useState<IntelligenceJob | null>(null);
  const [history, setHistory] = useState<IntelligenceJob[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await listIntelligence(sparkId, { limit: 20 });
      setActive(data.active);
      setHistory(data.history || []);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [sparkId]);

  // Poll only while the dialog is open; these runs outlive it happily.
  useEffect(() => {
    if (!open) {
      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = null;
      return;
    }
    void refresh();
    pollRef.current = setInterval(() => void refresh(), 3000);
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = null;
    };
  }, [open, refresh]);

  const isRunning = active?.status === "running";

  const handleStart = async () => {
    if (!modelId) {
      setError("No model detected on this port — start the model first.");
      return;
    }
    const full = BENCHMARKS.find((b) => b.value === benchmark);
    if (n === 0 && full) {
      const est = benchmark === "gpqa" && thinking ? "several hours" : "a long time";
      if (
        !window.confirm(
          `Run the whole ${full.label} split (${full.full} items)? ` +
            `With these settings that takes ${est}, and it shares request slots ` +
            `with anything else using this model.`
        )
      ) {
        return;
      }
    }
    setStarting(true);
    try {
      await startIntelligence(sparkId, {
        port: llmPort,
        modelId,
        benchmark,
        n,
        concurrency,
        maxTokens,
        thinking,
      });
      setError(null);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  const handleCancel = async () => {
    if (!active) return;
    try {
      await cancelIntelligence(sparkId, active.benchId);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleClear = async () => {
    if (!window.confirm("Clear saved intelligence history for this Spark?")) return;
    try {
      await clearIntelligenceHistory(sparkId);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  if (!open) return null;

  const body = (
    <div
      className={variant === "page" ? "intelligence-page bench-sheet" : "bench-sheet"}
      role="dialog"
      aria-modal={variant !== "page"}
      aria-labelledby="intel-title"
    >
      <header className="bench-sheet__header">
          <div className="bench-sheet__header-text">
            <h2 id="intel-title" className="bench-sheet__title">
              Intelligence benchmark
            </h2>
            <p className="bench-sheet__subtitle">
              Port {llmPort}
              {modelId ? ` · ${modelId}` : " · no model detected"}
            </p>
          </div>
          <button type="button" className="compare-btn" onClick={onClose}>
            Close
          </button>
        </header>

        {error ? <p className="compare-error">{error}</p> : null}

        <div className="intel-controls">
          <label className="compare-pin">
            <span>Benchmark</span>
            <select
              value={benchmark}
              disabled={isRunning}
              onChange={(e) => setBenchmark(e.target.value)}
            >
              {BENCHMARKS.map((b) => (
                <option key={b.value} value={b.value}>
                  {b.label}
                </option>
              ))}
            </select>
          </label>
          <label className="compare-pin">
            <span>Items</span>
            <select
              value={n}
              disabled={isRunning}
              onChange={(e) => setN(Number(e.target.value))}
            >
              {SIZES.map((v) => (
                <option key={v} value={v}>
                  {v === 0 ? "Whole split" : v}
                </option>
              ))}
            </select>
          </label>
          <label className="compare-pin">
            <span>Concurrency</span>
            <select
              value={concurrency}
              disabled={isRunning}
              onChange={(e) => setConcurrency(Number(e.target.value))}
            >
              {[1, 2, 4, 6, 8].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label className="compare-pin">
            <span>Max tokens</span>
            <select
              value={maxTokens}
              disabled={isRunning}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            >
              {[2048, 4096, 8192, 16384, 32768].map((v) => (
                <option key={v} value={v}>
                  {v.toLocaleString()}
                </option>
              ))}
            </select>
          </label>
          <label className="compare-pin">
            <span>Thinking</span>
            <input
              type="checkbox"
              checked={thinking}
              disabled={isRunning}
              onChange={(e) => setThinking(e.target.checked)}
            />
          </label>
          {isRunning ? (
            <button type="button" className="compare-btn" onClick={() => void handleCancel()}>
              Cancel run
            </button>
          ) : (
            <button
              type="button"
              className="compare-btn"
              disabled={starting || !modelId}
              onClick={() => void handleStart()}
            >
              {starting ? "Starting…" : "Run"}
            </button>
          )}
        </div>

        <p className="compare-note">
          Reasoning needs headroom: if answers get truncated at max-tokens they fail to parse and
          the accuracy becomes a floor. Concurrency shares request slots with everything else using
          this model.
        </p>

        {active ? (
          <div className="intel-active">
            <strong>Running</strong> — {active.progress.done}
            {active.progress.total ? `/${active.progress.total}` : ""} items
            {active.progress.accuracyPct != null
              ? ` · running accuracy ${active.progress.accuracyPct}%`
              : ""}
          </div>
        ) : null}

        <div className="compare-section__head">
          <h3 className="compare-section__title">Past runs</h3>
          <button
            type="button"
            className="compare-btn"
            disabled={!history.length || isRunning}
            onClick={() => void handleClear()}
          >
            Clear
          </button>
        </div>

        <div className="compare-table-wrap">
          <table className="compare-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Benchmark</th>
                <th>Think</th>
                <th>n</th>
                <th>Accuracy</th>
                <th>vs random</th>
                <th>Unparsed</th>
                <th>Wall</th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 ? (
                <tr>
                  <td colSpan={8} className="compare-empty">
                    No runs recorded yet.
                  </td>
                </tr>
              ) : (
                history.map((j) => {
                  const s = j.summary;
                  const up = unparsedPct(j);
                  const floor = up != null && up > 5;
                  return (
                    <tr key={j.benchId} className={j.status !== "completed" ? "is-errored" : undefined}>
                      <td className="compare-model" title={j.config.modelId ?? ""}>
                        {j.config.modelId ?? "—"}
                      </td>
                      <td>{j.config.benchmark}</td>
                      <td>{j.config.thinking ? "on" : "off"}</td>
                      <td>{s?.n ?? j.config.n}</td>
                      <td className="compare-strong">
                        {s ? `${s.accuracy_pct}%` : j.status}
                        {floor ? (
                          <span
                            className="compare-flag"
                            title={`${up!.toFixed(1)}% of answers did not parse — this accuracy is a floor, not a measurement. Raise max-tokens and re-run before comparing it.`}
                          >
                            !
                          </span>
                        ) : null}
                      </td>
                      <td>{s ? `${s.random_baseline_pct}%` : "—"}</td>
                      <td>{s ? `${s.unparsed}` : "—"}</td>
                      <td>{s ? `${s.wall_minutes}m` : "—"}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
    </div>
  );

  if (variant === "page") return body;

  return (
    <div className="bench-overlay is-open" role="presentation">
      <button
        type="button"
        className="bench-overlay__scrim"
        aria-label="Close dialog"
        onClick={() => onClose()}
      />
      {body}
    </div>
  );
}
