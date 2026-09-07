import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/**
 * Intelligence collector.
 *
 * The eval itself is capability_eval.py; what is tested here is the contract
 * around it — argument clamping, single-flight (two concurrent evals would
 * exceed the server's request slots and starve live traffic on the same model,
 * Hindsight's retain lane included), and that a run which produces no parsable
 * summary is reported as FAILED rather than as a silent success with no numbers.
 */

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sparkdash-intel-"));

/** A stand-in harness so the spawn path is exercised without a live model. */
function fakeHarness(body) {
  const p = path.join(tmp, `harness-${Math.random().toString(36).slice(2)}.sh`);
  fs.writeFileSync(p, `#!/bin/sh\n${body}\n`, { mode: 0o755 });
  return p;
}

async function freshManager({ harness, outDir, procDir } = {}) {
  const hist = path.join(tmp, `h-${Math.random().toString(36).slice(2)}.json`);
  const out = outDir || fs.mkdtempSync(path.join(tmp, "out-"));
  process.env.INTELLIGENCE_HISTORY_PATH = hist;
  process.env.CAPABILITY_OUT_DIR = out;
  process.env.CAPABILITY_PYTHON = "/bin/sh";
  process.env.CAPABILITY_EVAL_PATH = harness || fakeHarness("exit 0");
  process.env.HOST_PROC_PATH = procDir || path.join(tmp, "empty-proc");
  fs.mkdirSync(process.env.HOST_PROC_PATH, { recursive: true });
  const mod = await import(`../IntelligenceBench.js?t=${Date.now()}${Math.random()}`);
  return { mod, manager: new mod.IntelligenceBenchManager(hist), out, hist };
}

/** Wait for the async job to settle without polling forever. */
async function settle(manager, sparkId, ms = 5000) {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline) {
    if (!manager.getActive(sparkId)) return;
    await new Promise((r) => setTimeout(r, 20));
  }
  throw new Error("job did not settle");
}

test("a completed run parses the harness summary into the job", async () => {
  // Writes the summary where the collector expects it, keyed by the label.
  const harness = fakeHarness(`
label=""; outdir=""
while [ $# -gt 0 ]; do
  case "$1" in --label) label="$2"; shift 2;; --outdir) outdir="$2"; shift 2;; *) shift;; esac
done
echo "   50/100  acc= 61.0%"
cat > "$outdir/$label.summary.json" <<EOF
{"benchmark":"mmlu-pro","model":"m1","n":100,"accuracy_pct":61.2,
 "random_baseline_pct":11.1,"unparsed":2,"by_category":{"law":{"correct":5,"n":8,"pct":62.5}}}
EOF
exit 0`);
  const { manager } = await freshManager({ harness });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m1", benchmark: "mmlu-pro", n: 100 });
  await settle(manager, "s1");

  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "completed");
  assert.equal(job.summary.accuracy_pct, 61.2);
  assert.equal(job.summary.random_baseline_pct, 11.1);
  assert.equal(job.progress.accuracyPct, 61.2);
});

test("exit 0 with no parsable summary is a FAILURE, not a silent success", async () => {
  const { manager } = await freshManager({ harness: fakeHarness("exit 0") });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m1" });
  await settle(manager, "s1");

  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "failed");
  assert.match(job.error, /could not read summary/);
  assert.equal(job.summary, null);
});

test("a non-zero exit surfaces the harness's own reason", async () => {
  const harness = fakeHarness('echo "gpqa is gated and this account is not authorised" >&2; exit 1');
  const { manager } = await freshManager({ harness });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m1", benchmark: "gpqa" });
  await settle(manager, "s1");

  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "failed");
  assert.match(job.error, /gated/);
});

test("a second run is refused while one is in flight", async () => {
  const { manager } = await freshManager({ harness: fakeHarness("sleep 2; exit 0") });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m1" });
  assert.throws(
    () => manager.start({ sparkId: "s1", port: 8902, modelId: "m2" }),
    (e) => e.status === 409
  );
  manager.cancel(manager.getActive("s1").benchId);
  await settle(manager, "s1");
});

test("a host-launched eval also blocks a new run", async () => {
  // Two evals at once exceed the server's slots; the host suite script has the
  // same guard, so SparkDash must not be the one that breaks it.
  const procDir = fs.mkdtempSync(path.join(tmp, "proc-"));
  fs.mkdirSync(path.join(procDir, "4242"));
  fs.writeFileSync(
    path.join(procDir, "4242", "cmdline"),
    "python3\0/home/fitzy/spark-bench/capability_eval.py\0--model\0qwen\0"
  );
  const { mod, manager } = await freshManager({ procDir });
  assert.equal(mod.hostEvalRunning(procDir), true);
  assert.throws(
    () => manager.start({ sparkId: "s1", port: 8902, modelId: "m1" }),
    (e) => e.status === 409 && /already running on the host/.test(e.message)
  );
});

test("hostEvalRunning ignores unrelated processes and unreadable dirs", async () => {
  const procDir = fs.mkdtempSync(path.join(tmp, "proc2-"));
  fs.mkdirSync(path.join(procDir, "7"));
  fs.writeFileSync(path.join(procDir, "7", "cmdline"), "node\0server/index.js\0");
  const { mod } = await freshManager();
  assert.equal(mod.hostEvalRunning(procDir), false);
  // A missing proc dir must not throw, or a quirk would block every run.
  assert.equal(mod.hostEvalRunning(path.join(tmp, "nope")), false);
});

test("params are clamped, and n=0 stays 0 because it means the whole split", async () => {
  const { manager } = await freshManager({ harness: fakeHarness("sleep 2; exit 0") });
  const job = manager.start({
    sparkId: "s1",
    port: 8902,
    modelId: "m1",
    n: 0,
    concurrency: 99, // would starve the server
    maxTokens: 10,
  });
  assert.equal(job.config.n, 0);
  assert.equal(job.config.concurrency, 8);
  assert.equal(job.config.maxTokens, 256);
  assert.equal(job.config.endpoint, "http://127.0.0.1:8902/v1");
  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

test("modelId is required — a run must be labelled with what it measured", async () => {
  const { manager } = await freshManager();
  assert.throws(
    () => manager.start({ sparkId: "s1", port: 8902 }),
    (e) => e.status === 400
  );
});

test("history persists, paginates, and counts", async () => {
  const { manager, hist } = await freshManager();
  manager.historyBySpark.set("s1", Array.from({ length: 30 }, (_, i) => ({ benchId: `b${i}` })));
  manager._saveHistory();
  assert.equal(manager.getHistoryCount("s1"), 30);
  assert.equal(manager.getHistory("s1", { offset: 10, limit: 5 }).length, 5);
  assert.equal(manager.getHistory("s1", { offset: 10, limit: 5 })[0].benchId, "b10");
  assert.equal(manager.getHistory("s1").length, 30);
  assert.ok(fs.existsSync(hist));
});

test("a run left 'running' by a restart is reloaded as cancelled, not pending", async () => {
  const { mod, hist } = await freshManager();
  fs.writeFileSync(hist, JSON.stringify({ s1: [{ benchId: "b1", status: "running" }] }));
  const revived = new mod.IntelligenceBenchManager(hist);
  assert.equal(revived.getHistory("s1")[0].status, "cancelled");
});
