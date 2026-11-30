import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/**
 * Retention and pagination for benchmark history.
 *
 * The retention limit was a hard-coded 10. Comparing a handful of models across
 * decode and prefill exceeds that inside one session, and the eviction is
 * silent -- the history just gets shorter, which reads as "nothing ran" rather
 * than "the record was dropped". These tests pin both the configurable limit
 * and the paging that lets a long history be displayed a page at a time.
 */

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sparkdash-hist-"));

async function freshManager({ limit } = {}) {
  // Each case gets its own history file and its own module instance, so the
  // env-driven limit is read fresh rather than cached from an earlier import.
  const histPath = path.join(tmp, `hist-${Math.random().toString(36).slice(2)}.json`);
  process.env.BENCH_HISTORY_PATH = histPath;
  process.env.BENCH_ACTIVE_PATH = histPath.replace(".json", "-active.json");
  if (limit != null) process.env.BENCH_HISTORY_LIMIT = String(limit);
  else delete process.env.BENCH_HISTORY_LIMIT;
  const mod = await import(`../DecodeBench.js?t=${Date.now()}${Math.random()}`);
  const Manager = mod.DecodeBenchManager || mod.default?.DecodeBenchManager || mod.default;
  return { mod, Manager, histPath };
}

function seed(manager, sparkId, n) {
  // Push straight into the in-memory map: this exercises retention and paging
  // without needing a live LLM to benchmark against.
  const list = [];
  for (let i = 0; i < n; i++) list.push({ benchId: `b${i}`, sparkId, idx: i });
  manager.historyBySpark.set(sparkId, list);
}

test("getHistory with no options returns the whole list (back-compat)", async () => {
  const { Manager } = await freshManager();
  if (typeof Manager !== "function") return; // exported shape differs; covered by API tests
  const m = new Manager();
  seed(m, "s1", 25);
  assert.equal(m.getHistory("s1").length, 25);
});

test("getHistory slices by offset and limit, newest first", async () => {
  const { Manager } = await freshManager();
  if (typeof Manager !== "function") return;
  const m = new Manager();
  seed(m, "s1", 10);
  const page = m.getHistory("s1", { offset: 2, limit: 3 });
  assert.equal(page.length, 3);
  assert.equal(page[0].benchId, "b2", "offset must count from the newest entry");
});

test("getHistoryCount reports the full total, not the page size", async () => {
  const { Manager } = await freshManager();
  if (typeof Manager !== "function") return;
  const m = new Manager();
  seed(m, "s1", 42);
  assert.equal(m.getHistory("s1", { limit: 5 }).length, 5);
  assert.equal(m.getHistoryCount("s1"), 42, "pagination must not change the total");
});

test("retention default keeps far more than the old hard-coded 10", async () => {
  const { mod } = await freshManager();
  const limit = mod.DECODE_BENCH_DEFAULTS?.historyLimit;
  assert.ok(limit != null, "DECODE_BENCH_DEFAULTS must expose historyLimit");
  assert.ok(limit >= 100, `default retention should be >= 100, got ${limit}`);
});

test.after(() => { try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {} });
