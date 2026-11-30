#!/usr/bin/env node
/**
 * One-off: import capability_eval.py summaries that predate the SparkDash
 * intelligence collector, so /compare opens with the runs already on disk.
 *
 * Idempotent — re-running replaces entries with the same label rather than
 * duplicating them. Safe to run again after new manual evals.
 *
 * Usage: node scripts/backfill-capability.mjs [--dir DIR] [--out FILE] [--spark ID]
 */
import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const SRC = arg("--dir", process.env.CAPABILITY_OUT_DIR || "./capability-runs");
const OUT = arg(
  "--out",
  process.env.INTELLIGENCE_HISTORY_PATH || "./config/intelligence-history.json"
);
const SPARK = arg("--spark", "default");

const files = fs
  .readdirSync(SRC)
  .filter((f) => f.endsWith(".summary.json"))
  .sort();

const existing = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, "utf8")) : {};
const list = Array.isArray(existing[SPARK]) ? existing[SPARK] : [];
const byId = new Map(list.map((j) => [j.benchId, j]));

let added = 0;
for (const f of files) {
  const full = path.join(SRC, f);
  let s;
  try {
    s = JSON.parse(fs.readFileSync(full, "utf8"));
  } catch (err) {
    console.warn(`  skip ${f}: ${err.message}`);
    continue;
  }
  if (!s.model || s.accuracy_pct == null) {
    // Perplexity runs (*.ppl.json) and partial files have a different shape.
    console.warn(`  skip ${f}: not an accuracy summary`);
    continue;
  }

  const label = s.label || f.replace(/\.summary\.json$/, "");
  // The harness records wall_minutes but no start time; derive it from the
  // file's mtime so the row lands at roughly the right point on the timeline.
  const endedAt = fs.statSync(full).mtimeMs;
  const startedAt = endedAt - (s.wall_minutes || 0) * 60_000;

  byId.set(label, {
    benchId: label,
    sparkId: SPARK,
    status: "completed",
    startedAt: Math.round(startedAt),
    completedAt: Math.round(endedAt),
    config: {
      // Port is unknown for historical runs; the endpoint was not recorded.
      port: null,
      modelId: s.model,
      benchmark: s.benchmark,
      n: s.n,
      seed: s.seed,
      concurrency: s.concurrency,
      maxTokens: s.max_tokens,
      thinking: s.thinking,
      endpoint: s.endpoint || null,
      backfilled: true,
    },
    progress: { done: s.n, total: s.n, accuracyPct: s.accuracy_pct },
    summary: s,
    error: null,
    durationMs: Math.round((s.wall_minutes || 0) * 60_000),
  });
  added += 1;
}

const merged = [...byId.values()].sort((a, b) => (b.startedAt ?? 0) - (a.startedAt ?? 0));
existing[SPARK] = merged;
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(existing, null, 2), { mode: 0o600 });

console.log(`  imported ${added} summaries -> ${merged.length} total for ${SPARK}`);
for (const j of merged) {
  const s = j.summary;
  const pct = s.n ? ((s.unparsed || 0) / s.n) * 100 : 0;
  const flag = pct > 5 ? `  UNRELIABLE (${pct.toFixed(1)}% unparsed)` : "";
  console.log(
    `    ${String(s.model).padEnd(22)} ${String(s.benchmark).padEnd(9)} ` +
      `think=${s.thinking ? "on " : "off"} n=${String(s.n).padStart(4)} ` +
      `acc=${String(s.accuracy_pct).padStart(6)}%${flag}`
  );
}
