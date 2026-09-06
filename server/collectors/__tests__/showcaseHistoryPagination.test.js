import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/**
 * Retention and pagination for showcase history.
 *
 * "Past runs" is the only history the UI actually renders, and it was capped at
 * a hard-coded 20 with no way to reach anything older. A sweep across several
 * models overruns that inside one sitting, and the eviction is silent -- the
 * list just gets shorter. These tests pin the configurable limit and the
 * offset/limit paging the list controls depend on.
 */

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sparkdash-showhist-"));

async function freshManager({ limit } = {}) {
  // Fresh module instance per case so the env-driven limit is re-read rather
  // than cached from an earlier import.
  const histPath = path.join(tmp, `h-${Math.random().toString(36).slice(2)}.json`);
  if (limit != null) process.env.SHOWCASE_HISTORY_LIMIT = String(limit);
  else delete process.env.SHOWCASE_HISTORY_LIMIT;
  const mod = await import(`../ShowcaseManager.js?t=${Date.now()}${Math.random()}`);
  return { mod, manager: new mod.ShowcaseManager(histPath) };
}

function seed(manager, sparkId, n) {
  // Push straight into the in-memory map: exercises retention and paging
  // without needing a live LLM to run a showcase against.
  const list = [];
  for (let i = 0; i < n; i++) {
    list.push({
      sessionId: `s${i}`,
      sparkId,
      status: "completed",
      port: 8902,
      idx: i,
    });
  }
  manager.historyBySpark.set(sparkId, list);
}

test("getHistory with no options returns every retained row (back-compat)", async () => {
  const { manager } = await freshManager();
  seed(manager, "spark1", 30);
  assert.equal(manager.getHistory("spark1").length, 30);
});

test("getHistory slices by offset and limit", async () => {
  const { manager } = await freshManager();
  seed(manager, "spark1", 30);

  const page1 = manager.getHistory("spark1", { offset: 0, limit: 10 });
  assert.equal(page1.length, 10);
  assert.equal(page1[0].sessionId, "s0");

  const page2 = manager.getHistory("spark1", { offset: 10, limit: 10 });
  assert.equal(page2.length, 10);
  assert.equal(page2[0].sessionId, "s10");

  // A partial final page returns only what remains, not a padded page.
  const tail = manager.getHistory("spark1", { offset: 25, limit: 10 });
  assert.equal(tail.length, 5);
  assert.equal(tail[0].sessionId, "s25");
});

test("an offset past the end yields an empty page, not a throw", async () => {
  const { manager } = await freshManager();
  seed(manager, "spark1", 5);
  assert.deepEqual(manager.getHistory("spark1", { offset: 99, limit: 10 }), []);
});

test("getHistoryCount reports the full total, independent of paging", async () => {
  const { manager } = await freshManager();
  seed(manager, "spark1", 30);
  assert.equal(manager.getHistoryCount("spark1"), 30);
  // Reading one page must not disturb the total the pager renders.
  manager.getHistory("spark1", { offset: 0, limit: 10 });
  assert.equal(manager.getHistoryCount("spark1"), 30);
  assert.equal(manager.getHistoryCount("no-such-spark"), 0);
});

test("retention limit is configurable and defaults well above the old 20", async () => {
  const { mod } = await freshManager();
  assert.ok(
    mod.SHOWCASE_DEFAULTS.historyLimit >= 100,
    `expected a large default, got ${mod.SHOWCASE_DEFAULTS.historyLimit}`
  );

  const { mod: capped } = await freshManager({ limit: 7 });
  assert.equal(capped.SHOWCASE_DEFAULTS.historyLimit, 7);
});
