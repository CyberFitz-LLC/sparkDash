import { useCallback, useEffect, useMemo, useState } from "react";
import { listResults } from "../../api/client";
import type { ResultFacets, ResultRow } from "../../api/types";

/**
 * Cross-model comparison: every recorded benchmark in one place, sortable and
 * filterable, with speed / quality / intelligence side by side.
 *
 * Read-only by design -- runs are launched from the per-Spark dialogs.
 *
 * The pinned concurrency is the point of the whole page. Single-stream tok/s is
 * not throughput, so a model matrix that averaged across concurrency levels
 * would compare nothing. Every speed cell is measured at one pinned level and
 * says so.
 */

type SortDir = "asc" | "desc";

const DASH = "—";

/** Trim the HF org prefix for display only; the full id stays the identity. */
function shortModel(id: string): string {
  return id.includes("/") ? id.slice(id.lastIndexOf("/") + 1) : id;
}

function fmt(n: number | undefined, digits = 1): string {
  return n == null || !Number.isFinite(n) ? DASH : n.toFixed(digits);
}

function fmtDate(ms: number | null): string {
  if (!ms) return DASH;
  return new Date(ms).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

interface ModelSummary {
  modelId: string;
  runs: number;
  lastRun: number;
  decodeTps?: number;
  aggregateTps?: number;
  ttftMs?: number;
  prefillTps?: number;
  mmluPct?: number;
  gpqaPct?: number;
  quality?: number;
  /** Judge/prompt/rubric triples seen; >1 means the scores are not comparable. */
  judgeTriples: Set<string>;
  /** An intelligence run whose accuracy is a floor, not a measurement. */
  hasUnreliable: boolean;
  /** Other recorded ids folded in by config/model-aliases.json. */
  aliasedFrom: Set<string>;
}

const best = (a: number | undefined, b: number | undefined) =>
  b == null ? a : a == null ? b : Math.max(a, b);

const lowest = (a: number | undefined, b: number | undefined) =>
  b == null ? a : a == null ? b : Math.min(a, b);

export function ComparePage() {
  const [rows, setRows] = useState<ResultRow[]>([]);
  const [facets, setFacets] = useState<ResultFacets | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Pinned axes for the matrix.
  const [concurrency, setConcurrency] = useState<number | null>(null);
  const [contextSize, setContextSize] = useState<number | null>(null);

  // Table filters.
  const [fModel, setFModel] = useState("");
  const [fKind, setFKind] = useState("");
  const [fPort, setFPort] = useState("");
  const [fPromptType, setFPromptType] = useState("");

  const [sortKey, setSortKey] = useState<string>("startedAt");
  const [sortDir, setSortDir] = useState<SortDir>("desc");

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await listResults();
      setRows(data.rows || []);
      setFacets(data.facets || null);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Default the pinned axes to something present in the data rather than a
  // hard-coded guess that may match nothing.
  useEffect(() => {
    if (!facets) return;
    setConcurrency((c) =>
      c != null && facets.concurrencies.includes(c)
        ? c
        : facets.concurrencies.includes(4)
          ? 4
          : (facets.concurrencies[0] ?? null)
    );
    setContextSize((n) =>
      n != null && facets.contextSizes.includes(n) ? n : (facets.contextSizes[0] ?? null)
    );
  }, [facets]);

  const matrix = useMemo(() => {
    const byModel = new Map<string, ModelSummary>();
    const get = (id: string) => {
      let m = byModel.get(id);
      if (!m) {
        m = {
          modelId: id,
          runs: 0,
          lastRun: 0,
          judgeTriples: new Set(),
          hasUnreliable: false,
          aliasedFrom: new Set(),
        };
        byModel.set(id, m);
      }
      return m;
    };

    for (const r of rows) {
      if (!r.modelId) continue;
      const m = get(r.modelId);
      m.runs += 1;
      if (r.rawModelId) m.aliasedFrom.add(r.rawModelId);
      m.lastRun = Math.max(m.lastRun, r.startedAt ?? 0);

      if (r.kind === "decode" && r.params.concurrency === concurrency) {
        // Best observed across repeat runs; the table below shows every run.
        m.decodeTps = best(m.decodeTps, r.metrics.decodeTps);
        m.aggregateTps = best(m.aggregateTps, r.metrics.aggregateDecodeTps);
        m.ttftMs = lowest(m.ttftMs, r.metrics.ttftMs);
      }
      if (r.kind === "prefill" && r.params.contextSize === contextSize) {
        m.prefillTps = best(m.prefillTps, r.metrics.prefillTps);
      }
      if (r.kind === "intelligence") {
        if (r.unreliable) {
          // Accuracy is a floor here; flag it instead of ranking it.
          m.hasUnreliable = true;
        } else if (r.params.benchmark === "gpqa") {
          m.gpqaPct = best(m.gpqaPct, r.metrics.accuracyPct);
        } else {
          m.mmluPct = best(m.mmluPct, r.metrics.accuracyPct);
        }
      }
      if (r.kind === "quality") {
        m.quality = best(m.quality, r.metrics.qualityScore);
        const { promptSetVersion, rubricVersion, judgeModel } = r.params;
        if (promptSetVersion || rubricVersion || judgeModel) {
          m.judgeTriples.add(
            `${promptSetVersion || "?"}|${rubricVersion || "?"}|${judgeModel || "?"}`
          );
        }
      }
    }

    return [...byModel.values()].sort(
      (a, b) => (b.aggregateTps ?? -1) - (a.aggregateTps ?? -1)
    );
  }, [rows, concurrency, contextSize]);

  /** Quality is only comparable within one judge/prompt/rubric triple. */
  const mixedJudges = useMemo(() => {
    const all = new Set<string>();
    for (const m of matrix) for (const t of m.judgeTriples) all.add(t);
    return all.size > 1;
  }, [matrix]);

  const filtered = useMemo(() => {
    let out = rows;
    if (fModel) out = out.filter((r) => r.modelId === fModel);
    if (fKind) out = out.filter((r) => r.kind === fKind);
    if (fPort) out = out.filter((r) => String(r.port) === fPort);
    if (fPromptType) out = out.filter((r) => r.params.promptType === fPromptType);

    const val = (r: ResultRow): number | string => {
      switch (sortKey) {
        case "model":
          return r.modelId || "";
        case "kind":
          return r.kind;
        case "concurrency":
          return r.params.concurrency ?? r.params.contextSize ?? -1;
        case "decodeTps":
          return r.metrics.decodeTps ?? r.metrics.prefillTps ?? -1;
        case "aggregateTps":
          return r.metrics.aggregateDecodeTps ?? -1;
        case "ttftMs":
          return r.metrics.ttftMs ?? Number.MAX_SAFE_INTEGER;
        case "score":
          return r.metrics.accuracyPct ?? r.metrics.qualityScore ?? -1;
        default:
          return r.startedAt ?? 0;
      }
    };

    return [...out].sort((a, b) => {
      const av = val(a);
      const bv = val(b);
      const cmp =
        typeof av === "number" && typeof bv === "number"
          ? av - bv
          : String(av).localeCompare(String(bv));
      return sortDir === "asc" ? cmp : -cmp;
    });
  }, [rows, fModel, fKind, fPort, fPromptType, sortKey, sortDir]);

  const toggleSort = (key: string) => {
    if (sortKey === key) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(key);
      setSortDir("desc");
    }
  };

  const sortMark = (key: string) => (sortKey === key ? (sortDir === "asc" ? " ▲" : " ▼") : "");

  return (
    <div className="compare-page">
      <header className="compare-header">
        <div>
          <h1 className="compare-title">Model comparison</h1>
          <p className="compare-subtitle">
            {rows.length} recorded result{rows.length === 1 ? "" : "s"}
            {facets?.models.length ? ` · ${facets.models.length} models` : ""}
          </p>
        </div>
        <div className="compare-header__actions">
          <a className="compare-btn" href="/">
            ← Dashboard
          </a>
          <button
            type="button"
            className="compare-btn"
            disabled={loading}
            onClick={() => void refresh()}
          >
            {loading ? "Loading…" : "Refresh"}
          </button>
        </div>
      </header>

      {error ? <p className="compare-error">{error}</p> : null}

      <section className="compare-section">
        <div className="compare-section__head">
          <h2 className="compare-section__title">Model matrix</h2>
          <div className="compare-pins">
            <label className="compare-pin">
              <span>Concurrency</span>
              <select
                value={concurrency ?? ""}
                onChange={(e) => setConcurrency(e.target.value ? Number(e.target.value) : null)}
              >
                {(facets?.concurrencies ?? []).map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <label className="compare-pin">
              <span>Prefill ctx</span>
              <select
                value={contextSize ?? ""}
                onChange={(e) => setContextSize(e.target.value ? Number(e.target.value) : null)}
              >
                {(facets?.contextSizes ?? []).map((n) => (
                  <option key={n} value={n}>
                    {n.toLocaleString()}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <p className="compare-note">
          Speed is the best observed run at concurrency {concurrency ?? DASH}; prefill at{" "}
          {contextSize?.toLocaleString() ?? DASH} tokens. {DASH} means not measured — not zero.
        </p>
        {mixedJudges ? (
          <p className="compare-warn">
            Quality scores come from more than one judge/prompt/rubric combination and are not
            comparable across models. Re-score against a single judge before ranking.
          </p>
        ) : null}

        <div className="compare-table-wrap">
          <table className="compare-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Decode tok/s<br /><small>per stream</small></th>
                <th>Aggregate tok/s<br /><small>all streams</small></th>
                <th>TTFT ms</th>
                <th>Prefill tok/s</th>
                <th>MMLU-Pro %</th>
                <th>GPQA %</th>
                <th>Quality</th>
                <th>Runs</th>
                <th>Last run</th>
              </tr>
            </thead>
            <tbody>
              {matrix.length === 0 ? (
                <tr>
                  <td colSpan={10} className="compare-empty">
                    No results recorded yet.
                  </td>
                </tr>
              ) : (
                matrix.map((m) => (
                  <tr key={m.modelId}>
                    <td
                      className="compare-model"
                      title={
                        m.aliasedFrom.size
                          ? `${m.modelId}\nalso recorded as: ${[...m.aliasedFrom].join(", ")}`
                          : m.modelId
                      }
                    >
                      {shortModel(m.modelId)}
                      {m.aliasedFrom.size ? (
                        <span className="compare-alias" title="Rows merged via config/model-aliases.json">
                          ≡
                        </span>
                      ) : null}
                      {m.hasUnreliable ? (
                        <span
                          className="compare-flag"
                          title="An intelligence run had >5% unparsed answers — its accuracy is a floor, not a measurement, and is excluded here."
                        >
                          !
                        </span>
                      ) : null}
                    </td>
                    <td>{fmt(m.decodeTps)}</td>
                    <td className="compare-strong">{fmt(m.aggregateTps)}</td>
                    <td>{fmt(m.ttftMs, 0)}</td>
                    <td>{fmt(m.prefillTps, 0)}</td>
                    <td>{fmt(m.mmluPct)}</td>
                    <td>{fmt(m.gpqaPct)}</td>
                    <td>{fmt(m.quality, 2)}</td>
                    <td>{m.runs}</td>
                    <td>{fmtDate(m.lastRun || null)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="compare-section">
        <div className="compare-section__head">
          <h2 className="compare-section__title">All results</h2>
          <div className="compare-filters">
            <select value={fModel} onChange={(e) => setFModel(e.target.value)}>
              <option value="">All models</option>
              {(facets?.models ?? []).map((m) => (
                <option key={m} value={m}>
                  {shortModel(m)}
                </option>
              ))}
            </select>
            <select value={fKind} onChange={(e) => setFKind(e.target.value)}>
              <option value="">All tests</option>
              {(facets?.kinds ?? []).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
            <select value={fPort} onChange={(e) => setFPort(e.target.value)}>
              <option value="">All ports</option>
              {(facets?.ports ?? []).map((p) => (
                <option key={p} value={String(p)}>
                  :{p}
                </option>
              ))}
            </select>
            <select value={fPromptType} onChange={(e) => setFPromptType(e.target.value)}>
              <option value="">All prompts</option>
              {(facets?.promptTypes ?? []).map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
            {fModel || fKind || fPort || fPromptType ? (
              <button
                type="button"
                className="compare-btn"
                onClick={() => {
                  setFModel("");
                  setFKind("");
                  setFPort("");
                  setFPromptType("");
                }}
              >
                Clear
              </button>
            ) : null}
          </div>
        </div>

        <p className="compare-note">
          {filtered.length} of {rows.length} rows. A decode run contributes one row per concurrency
          level, a prefill run one per context size.
        </p>

        <div className="compare-table-wrap">
          <table className="compare-table">
            <thead>
              <tr>
                <th className="is-sortable" onClick={() => toggleSort("startedAt")}>
                  When{sortMark("startedAt")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("model")}>
                  Model{sortMark("model")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("kind")}>
                  Test{sortMark("kind")}
                </th>
                <th>Port</th>
                <th className="is-sortable" onClick={() => toggleSort("concurrency")}>
                  Conc / ctx{sortMark("concurrency")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("decodeTps")}>
                  tok/s{sortMark("decodeTps")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("aggregateTps")}>
                  Aggregate{sortMark("aggregateTps")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("ttftMs")}>
                  TTFT ms{sortMark("ttftMs")}
                </th>
                <th className="is-sortable" onClick={() => toggleSort("score")}>
                  Score{sortMark("score")}
                </th>
                <th>Params</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={10} className="compare-empty">
                    Nothing matches these filters.
                  </td>
                </tr>
              ) : (
                filtered.map((r) => (
                  <tr key={r.resultId} className={r.error ? "is-errored" : undefined}>
                    <td>{fmtDate(r.startedAt)}</td>
                    <td
                      className="compare-model"
                      title={
                        r.rawModelId
                          ? `${r.modelId}\nrecorded as: ${r.rawModelId}`
                          : (r.modelId ?? "")
                      }
                    >
                      {r.modelId ? shortModel(r.modelId) : DASH}
                      {r.rawModelId ? <span className="compare-alias">≡</span> : null}
                    </td>
                    <td>{r.kind}</td>
                    <td>{r.port ? `:${r.port}` : DASH}</td>
                    <td>
                      {r.params.concurrency != null
                        ? `c=${r.params.concurrency}`
                        : r.params.contextSize != null
                          ? r.params.contextSize.toLocaleString()
                          : DASH}
                    </td>
                    <td>{fmt(r.metrics.decodeTps ?? r.metrics.prefillTps)}</td>
                    <td>{fmt(r.metrics.aggregateDecodeTps)}</td>
                    <td>{fmt(r.metrics.ttftMs, 0)}</td>
                    <td>
                      {fmt(r.metrics.accuracyPct ?? r.metrics.qualityScore, 2)}
                      {r.unreliable ? (
                        <span className="compare-flag" title="Over 5% unparsed — accuracy is a floor.">
                          !
                        </span>
                      ) : null}
                    </td>
                    <td className="compare-params">
                      {Object.entries(r.params)
                        .filter(([k]) => k !== "concurrency" && k !== "contextSize")
                        .map(([k, v]) => `${k}=${v}`)
                        .join(" · ") || DASH}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
