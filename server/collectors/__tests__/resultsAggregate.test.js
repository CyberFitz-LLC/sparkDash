import test from "node:test";
import assert from "node:assert/strict";
import {
  decodeRows,
  prefillRows,
  showcaseRows,
  intelligenceRows,
  qualityRows,
  judgeTriple,
  aggregateResults,
  facets,
} from "../../results/aggregate.js";

/**
 * Normalization for the cross-model comparison view.
 *
 * The two properties worth pinning are the ones a regression would silently
 * corrupt: the model must come from the RUN (not a live probe, which relabels
 * history whenever the served model changes), and a decode job must expand to
 * one row per concurrency level (collapsing it destroys the axis the whole
 * comparison turns on).
 */

const decodeJob = {
  benchId: "b1",
  sparkId: "fitzark",
  status: "completed",
  startedAt: 1000,
  completedAt: 2000,
  config: { port: 8888, modelId: "qwen3.8-flash-next", maxTokens: 400, promptType: "structured" },
  results: [
    { concurrency: 1, model: "qwen3.8-flash-next", meanDecodeTps: 52.6, aggregateDecodeTps: 52.6, meanTtftMs: 90 },
    { concurrency: 4, model: "qwen3.8-flash-next", meanDecodeTps: 30.1, aggregateDecodeTps: 120.4, meanTtftMs: 140 },
  ],
};

const prefillJob = {
  benchId: "p1",
  sparkId: "fitzark",
  status: "completed",
  startedAt: 900,
  config: { port: 8888, modelId: "qwen3.8-flash-next" },
  results: [
    { targetTokens: 1024, promptTokens: 1064, prefillTps: 1413.44, ttftMs: 752.78, completionTokens: 2 },
    { targetTokens: 2048, promptTokens: 2100, prefillTps: 1600.0, ttftMs: 800.0, completionTokens: 2 },
  ],
};

test("decode job expands to one row per concurrency level", () => {
  const rows = decodeRows(decodeJob);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map((r) => r.params.concurrency), [1, 4]);
  // Per-stream and whole-system throughput are different numbers and must not
  // be conflated -- at c=4 the per-stream figure drops while aggregate rises.
  assert.equal(rows[1].metrics.decodeTps, 30.1);
  assert.equal(rows[1].metrics.aggregateDecodeTps, 120.4);
  // Distinct ids so the two levels never collide in a keyed list.
  assert.notEqual(rows[0].resultId, rows[1].resultId);
  assert.equal(rows[0].runId, "b1");
});

test("modelId comes from the run, not a live probe", () => {
  const rows = decodeRows(decodeJob);
  assert.equal(rows[0].modelId, "qwen3.8-flash-next");

  // Falls back to the per-level result when config lost the id...
  const noCfgId = { ...decodeJob, config: { ...decodeJob.config, modelId: null } };
  assert.equal(decodeRows(noCfgId)[0].modelId, "qwen3.8-flash-next");

  // ...and reports null rather than inventing one when neither has it.
  const bare = {
    ...decodeJob,
    config: { ...decodeJob.config, modelId: null },
    results: [{ concurrency: 1, meanDecodeTps: 10 }],
  };
  assert.equal(decodeRows(bare)[0].modelId, null);
});

test("prefill job expands to one row per context size", () => {
  const rows = prefillRows(prefillJob);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map((r) => r.params.contextSize), [1024, 2048]);
  assert.equal(rows[0].metrics.prefillTps, 1413.44);
});

test("a metric that was never measured is absent, not zero", () => {
  const rows = decodeRows({
    ...decodeJob,
    results: [{ concurrency: 1, meanDecodeTps: 52.6 }],
  });
  // An unmeasured model must not read as a slow one.
  assert.equal("prefillTps" in rows[0].metrics, false);
  assert.equal("ttftMs" in rows[0].metrics, false);
  assert.equal(rows[0].metrics.decodeTps, 52.6);
});

test("showcase session maps streamCount onto the concurrency axis", () => {
  const rows = showcaseRows({
    sessionId: "s1",
    sparkId: "fitzark",
    status: "completed",
    port: 8888,
    modelId: "qwen3.8-flash-next",
    streamCount: 6,
    meanDecodeTps: 20.91,
    serverGenerationTps: 62.05,
    peakStreamTps: 52.7,
    startedAt: 500,
  });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].params.concurrency, 6);
  assert.equal(rows[0].metrics.serverGenerationTps, 62.05);
});

test("intelligence row flags a run whose accuracy is only a floor", () => {
  const clean = intelligenceRows({
    benchId: "i1",
    sparkId: "fitzark",
    status: "completed",
    config: { modelId: "m", port: 8902 },
    summary: { benchmark: "mmlu-pro", n: 250, unparsed: 2, accuracy_pct: 61.2, random_baseline_pct: 11.1 },
  })[0];
  assert.equal(clean.metrics.accuracyPct, 61.2);
  assert.equal(clean.unreliable, false);

  // >5% unparsed: the harness itself says accuracy is a FLOOR, so the row must
  // carry the warning rather than be ranked as a clean measurement.
  const noisy = intelligenceRows({
    benchId: "i2",
    sparkId: "fitzark",
    status: "completed",
    config: { modelId: "m", port: 8902 },
    summary: { benchmark: "mmlu-pro", n: 100, unparsed: 20, accuracy_pct: 40 },
  })[0];
  assert.equal(noisy.unreliable, true);
});

test("quality rows are only comparable within one judge/prompt/rubric triple", () => {
  const mk = (judgeModel) =>
    qualityRows({
      benchId: `q-${judgeModel}`,
      sparkId: "fitzark",
      status: "completed",
      config: { modelId: "m", promptSetVersion: "v1", rubricVersion: "r1", judgeModel },
      meanScore: 7.5,
    })[0];

  const a = mk("haiku-max");
  const b = mk("deep");
  assert.equal(judgeTriple(a), "v1|r1|haiku-max");
  assert.notEqual(judgeTriple(a), judgeTriple(b));
  // Non-quality kinds have no triple at all.
  assert.equal(judgeTriple(decodeRows(decodeJob)[0]), null);
});

test("aggregate merges stores, sorts newest first, and filters", () => {
  const rows = aggregateResults({ decode: [decodeJob], prefill: [prefillJob] });
  assert.equal(rows.length, 4);
  // decode startedAt 1000 > prefill 900, so decode rows lead.
  assert.equal(rows[0].kind, "decode");
  assert.equal(rows[rows.length - 1].kind, "prefill");

  assert.equal(aggregateResults({ decode: [decodeJob], prefill: [prefillJob] }, { kind: "prefill" }).length, 2);
  assert.equal(aggregateResults({ decode: [decodeJob] }, { modelId: "nope" }).length, 0);
  assert.equal(aggregateResults({ decode: [decodeJob] }, { since: 5000 }).length, 0);
});

test("unknown or empty stores are ignored rather than throwing", () => {
  assert.deepEqual(aggregateResults({ bogus: [{}] }), []);
  assert.deepEqual(aggregateResults({}), []);
  assert.deepEqual(aggregateResults({ decode: null }), []);
  assert.deepEqual(decodeRows(null), []);
  assert.deepEqual(decodeRows({ benchId: "x" }), []);
});

test("facets expose the filter values the view offers", () => {
  const f = facets(aggregateResults({ decode: [decodeJob], prefill: [prefillJob] }));
  assert.deepEqual(f.models, ["qwen3.8-flash-next"]);
  assert.deepEqual(f.concurrencies, [1, 4]);
  assert.deepEqual(f.contextSizes, [1024, 2048]);
  assert.deepEqual(f.kinds, ["decode", "prefill"]);
});
