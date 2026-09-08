import { canonicalModelId, loadAliases } from "./modelIdentity.js";

/**
 * Normalize every recorded benchmark into one flat row shape so models can be
 * compared across speed, quality and intelligence in a single view.
 *
 * Two rules drive the shape:
 *
 * 1. `modelId` always comes from the RUN, never from a live probe. Reading the
 *    currently-served model relabels historical results whenever the served
 *    model changes -- the bug fixed in 714a9fc. Per-level results carry their
 *    own `model`, so that is the fallback, not the live panel value.
 *
 * 2. A decode job expands to ONE ROW PER CONCURRENCY LEVEL. Single-stream tok/s
 *    is not throughput, so collapsing a job to one number would destroy the axis
 *    the comparison actually turns on. The same applies to prefill, one row per
 *    context size.
 */

/** Drop undefined/null so a row never claims a metric it does not have. */
function compact(obj) {
  const out = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v !== undefined && v !== null) out[k] = v;
  }
  return out;
}

function jobModelId(job, levelResult) {
  return job?.config?.modelId || levelResult?.model || null;
}

/**
 * Decode benchmark -> one row per concurrency level.
 * @param {object} job a DecodeBench history record
 */
export function decodeRows(job) {
  if (!job || !Array.isArray(job.results)) return [];
  const cfg = job.config || {};
  return job.results.map((r) => ({
    resultId: `${job.benchId}:c${r.concurrency}`,
    runId: job.benchId,
    kind: "decode",
    sparkId: job.sparkId,
    modelId: jobModelId(job, r),
    port: cfg.port ?? null,
    startedAt: job.startedAt ?? null,
    completedAt: job.completedAt ?? null,
    status: job.status,
    error: r.error || job.error || null,
    params: compact({
      concurrency: r.concurrency,
      maxTokens: cfg.maxTokens,
      promptType: cfg.promptType,
    }),
    metrics: compact({
      // meanDecodeTps is per-stream; aggregate is the whole-system figure.
      // Both matter and they are not interchangeable, so keep them distinct.
      decodeTps: r.meanDecodeTps,
      medianDecodeTps: r.medianDecodeTps,
      maxDecodeTps: r.maxDecodeTps,
      aggregateDecodeTps: r.aggregateDecodeTps,
      prefillTps: r.meanPrefillTps,
      ttftMs: r.meanTtftMs,
      streams: r.streams,
      streamsOk: r.streamsOk,
      streamsFailed: r.streamsFailed,
      totalDecodeTokens: r.totalDecodeTokens,
    }),
  }));
}

/**
 * Prefill benchmark -> one row per context size.
 * @param {object} job a PrefillBench history record
 */
export function prefillRows(job) {
  if (!job || !Array.isArray(job.results)) return [];
  const cfg = job.config || {};
  return job.results.map((r) => ({
    resultId: `${job.benchId}:n${r.targetTokens}`,
    runId: job.benchId,
    kind: "prefill",
    sparkId: job.sparkId,
    modelId: jobModelId(job, r),
    port: cfg.port ?? null,
    startedAt: job.startedAt ?? null,
    completedAt: job.completedAt ?? null,
    status: job.status,
    error: r.error || job.error || null,
    params: compact({
      contextSize: r.targetTokens,
      promptTokens: r.promptTokens,
    }),
    metrics: compact({
      prefillTps: r.prefillTps,
      ttftMs: r.ttftMs,
      completionTokens: r.completionTokens,
    }),
  }));
}

/**
 * Showcase session -> one row. Showcase measures sustained concurrent
 * generation, so streamCount is its concurrency analogue.
 * @param {object} rec a ShowcaseManager history summary
 */
export function showcaseRows(rec) {
  if (!rec) return [];
  return [
    {
      resultId: rec.sessionId,
      runId: rec.sessionId,
      kind: "showcase",
      sparkId: rec.sparkId,
      modelId: rec.modelId || null,
      port: rec.port ?? null,
      startedAt: rec.startedAt ?? null,
      completedAt: rec.completedAt ?? null,
      status: rec.status,
      error: rec.error || null,
      params: compact({
        concurrency: rec.streamCount,
        maxTokens: rec.maxTokens,
        promptType: rec.promptType,
        temperature: rec.temperature,
        thinking: rec.thinking,
      }),
      metrics: compact({
        decodeTps: rec.meanDecodeTps,
        serverGenerationTps: rec.serverGenerationTps,
        maxDecodeTps: rec.peakStreamTps,
        totalTokens: rec.totalTokens,
      }),
    },
  ];
}

/**
 * Intelligence run -> one row. Shape matches capability_eval.py's summary.json.
 *
 * `unparsed` is carried deliberately: the harness warns that once unparsed
 * exceeds ~5% of items, accuracy is a FLOOR rather than a measurement. The view
 * flags such a run instead of silently ranking it against clean ones.
 */
export function intelligenceRows(job) {
  if (!job) return [];
  const s = job.summary || {};
  const n = s.n ?? null;
  const unparsed = s.unparsed ?? null;
  return [
    {
      resultId: job.benchId,
      runId: job.benchId,
      kind: "intelligence",
      sparkId: job.sparkId,
      modelId: job.config?.modelId || s.model || null,
      port: job.config?.port ?? null,
      startedAt: job.startedAt ?? null,
      completedAt: job.completedAt ?? null,
      status: job.status,
      error: job.error || null,
      params: compact({
        benchmark: s.benchmark ?? job.config?.benchmark,
        n,
        seed: s.seed,
        concurrency: s.concurrency,
        maxTokens: s.max_tokens,
        thinking: s.thinking,
      }),
      metrics: compact({
        accuracyPct: s.accuracy_pct,
        randomBaselinePct: s.random_baseline_pct,
        unparsed,
        truncated: s.truncated_at_max_tokens,
        meanCompletionTokens: s.mean_completion_tokens,
        wallMinutes: s.wall_minutes,
      }),
      // Surfaced separately so the UI can mark the row rather than hide it.
      unreliable:
        n && unparsed != null ? unparsed > n * 0.05 : false,
      byCategory: s.by_category || null,
    },
  ];
}

/**
 * Quality run -> one row.
 *
 * Judged scores are only comparable within an identical
 * (promptSetVersion, rubricVersion, judgeModel) triple -- a different judge or
 * rubric is a different measurement, not a better/worse score. The triple is
 * carried on every row so the view can group by it and refuse to rank across
 * a mismatch.
 */
export function qualityRows(job) {
  if (!job) return [];
  const c = job.config || {};
  return [
    {
      resultId: job.benchId,
      runId: job.benchId,
      kind: "quality",
      sparkId: job.sparkId,
      modelId: c.modelId || null,
      port: c.port ?? null,
      startedAt: job.startedAt ?? null,
      completedAt: job.completedAt ?? null,
      status: job.status,
      error: job.error || null,
      params: compact({
        promptSetVersion: c.promptSetVersion,
        rubricVersion: c.rubricVersion,
        judgeModel: c.judgeModel,
        maxTokens: c.maxTokens,
        temperature: c.temperature,
        thinking: c.thinking,
      }),
      metrics: compact({
        qualityScore: job.meanScore,
        promptsScored: job.promptsScored,
        promptsFailed: job.promptsFailed,
      }),
      dimensions: job.meanByDimension || null,
    },
  ];
}

/** Judge/prompt/rubric identity for a quality row; null for other kinds. */
export function judgeTriple(row) {
  if (!row || row.kind !== "quality") return null;
  const { promptSetVersion, rubricVersion, judgeModel } = row.params || {};
  if (!promptSetVersion && !rubricVersion && !judgeModel) return null;
  return `${promptSetVersion || "?"}|${rubricVersion || "?"}|${judgeModel || "?"}`;
}

const BUILDERS = {
  decode: decodeRows,
  prefill: prefillRows,
  showcase: showcaseRows,
  intelligence: intelligenceRows,
  quality: qualityRows,
};

/**
 * Flatten every store into one array, newest first.
 * @param {Record<string, object[]>} stores keyed by kind
 * @param {{kind?: string, modelId?: string, sparkId?: string, since?: number}} [filter]
 */
export function aggregateResults(stores = {}, filter = {}, aliases = null) {
  let rows = [];
  for (const [kind, records] of Object.entries(stores)) {
    const build = BUILDERS[kind];
    if (!build || !Array.isArray(records)) continue;
    for (const rec of records) rows = rows.concat(build(rec));
  }

  // Collapse ids that name the same model. Applied BEFORE filtering so a filter
  // or facet uses the canonical name. The recorded id is kept as rawModelId so
  // an alias is always visible rather than silently rewriting history.
  const map = aliases || loadAliases();
  rows = rows.map((r) => {
    const canon = canonicalModelId(r.modelId, map);
    return canon === r.modelId ? r : { ...r, modelId: canon, rawModelId: r.modelId };
  });

  if (filter.kind) rows = rows.filter((r) => r.kind === filter.kind);
  if (filter.modelId) rows = rows.filter((r) => r.modelId === filter.modelId);
  if (filter.sparkId) rows = rows.filter((r) => r.sparkId === filter.sparkId);
  if (Number.isFinite(filter.since)) {
    rows = rows.filter((r) => (r.startedAt ?? 0) >= filter.since);
  }

  // Newest first; rows with no timestamp sort last rather than jumping to top.
  rows.sort((a, b) => (b.startedAt ?? -Infinity) - (a.startedAt ?? -Infinity));
  return rows;
}

/** Distinct values for the view's filter controls, derived from the rows. */
export function facets(rows = []) {
  const uniq = (vals) =>
    [...new Set(vals.filter((v) => v !== undefined && v !== null))].sort((a, b) =>
      typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b))
    );
  return {
    models: uniq(rows.map((r) => r.modelId)),
    kinds: uniq(rows.map((r) => r.kind)),
    ports: uniq(rows.map((r) => r.port)),
    concurrencies: uniq(rows.map((r) => r.params?.concurrency)),
    contextSizes: uniq(rows.map((r) => r.params?.contextSize)),
    promptTypes: uniq(rows.map((r) => r.params?.promptType)),
    benchmarks: uniq(rows.map((r) => r.params?.benchmark)),
  };
}
