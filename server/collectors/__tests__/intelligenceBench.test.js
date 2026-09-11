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
  // Isolated per case: the active file is how a run survives losing its owner.
  process.env.INTELLIGENCE_ACTIVE_PATH = hist.replace(".json", "-active.json");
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

test("a command that merely MENTIONS the harness is not a running eval", async () => {
  // `pgrep -af capability_eval.py`, or any shell running a script that greps
  // for it, has the string in its own cmdline. Substring matching there
  // produced a 409 that blocked two legitimate launches.
  const procDir = fs.mkdtempSync(path.join(tmp, "proc-mention-"));
  const mk = (pid, argv) => {
    fs.mkdirSync(path.join(procDir, pid));
    fs.writeFileSync(path.join(procDir, pid, "cmdline"), argv.join("\0") + "\0");
  };
  mk("11", ["pgrep", "-af", "capability_eval.py"]);
  mk("12", ["/bin/bash", "-c", "curl ... && pgrep -af capability_eval.py | head"]);
  mk("13", ["grep", "capability_eval.py", "/var/log/syslog"]);
  const { mod } = await freshManager();
  assert.equal(mod.hostEvalRunning(procDir), false, "mentions must not count as a run");

  // A genuine invocation still does.
  mk("14", ["python3", "/spark-bench/capability_eval.py", "--benchmark", "gpqa"]);
  assert.equal(mod.hostEvalRunning(procDir), true);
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

test("a run that ran out of tokens FAILS — it is not reported as a low score", async () => {
  // 20/100 answers cut off at max_tokens. The model was still reasoning; the
  // accuracy measures the budget, not the model. Reporting 40% here is how
  // "the new model got worse" gets concluded from a broken test.
  const harness = fakeHarness(`
label=""; outdir=""
while [ $# -gt 0 ]; do
  case "$1" in --label) label="$2"; shift 2;; --outdir) outdir="$2"; shift 2;; *) shift;; esac
done
cat > "$outdir/$label.summary.json" <<EOF
{"benchmark":"mmlu-pro","model":"m","n":100,"accuracy_pct":40.0,
 "unparsed":21,"truncated_at_max_tokens":20}
EOF
exit 0`);
  const { manager } = await freshManager({ harness });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m", n: 100, maxTokens: 16384 });
  await settle(manager, "s1");

  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "failed");
  assert.match(job.error, /Not a measurement/);
  assert.match(job.error, /is a FLOOR/);
  assert.match(job.error, /cut off at max_tokens/);
  // It must name a concrete larger budget rather than just complaining.
  assert.match(job.error, /maxTokens >= 32768/);
});

test("timeouts also fail the run, and are diagnosed as timeouts not budget", async () => {
  // The distinguishing signal: many unusable answers but nothing truncated.
  // Telling these apart matters -- the fixes differ, and guessing wrong costs
  // another multi-hour run.
  const harness = fakeHarness(`
label=""; outdir=""
while [ $# -gt 0 ]; do
  case "$1" in --label) label="$2"; shift 2;; --outdir) outdir="$2"; shift 2;; *) shift;; esac
done
cat > "$outdir/$label.summary.json" <<EOF
{"benchmark":"mmlu-pro","model":"m","n":250,"accuracy_pct":80.4,
 "unparsed":24,"truncated_at_max_tokens":0,"errors":24}
EOF
exit 0`);
  const { manager } = await freshManager({ harness });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m", n: 250 });
  await settle(manager, "s1");

  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "failed");
  assert.match(job.error, /timed out or errored/);
  assert.match(job.error, /requestTimeoutSec/);
  // Must NOT misdiagnose this as a budget problem.
  assert.equal(/cut off at max_tokens/.test(job.error), false);
});

test("the request timeout covers a full-budget answer at the slowest observed rate", async () => {
  const { mod, manager } = await freshManager({ harness: fakeHarness("sleep 2; exit 0") });
  const d = mod.INTELLIGENCE_DEFAULTS;
  // Measured, not estimated: slowest 5% generate at 9.6 tok/s, and full-budget
  // answers are real (a GPQA item produced all 65536 tokens). An item that
  // needs 65536/9.6 = 6856s must not be killed -- the harness scores a timeout
  // as a WRONG ANSWER, so an over-tight value silently understates the model.
  const worstCaseSec = d.defaultMaxTokens / 9.6;
  assert.ok(
    d.defaultRequestTimeoutSec > worstCaseSec,
    `timeout ${d.defaultRequestTimeoutSec}s must exceed the ${Math.round(worstCaseSec)}s worst case`
  );
  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m" });
  assert.ok(job.config.requestTimeoutSec >= 3600);
  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

test("a clean run below the truncation threshold still completes", async () => {
  const harness = fakeHarness(`
label=""; outdir=""
while [ $# -gt 0 ]; do
  case "$1" in --label) label="$2"; shift 2;; --outdir) outdir="$2"; shift 2;; *) shift;; esac
done
cat > "$outdir/$label.summary.json" <<EOF
{"benchmark":"mmlu-pro","model":"m","n":250,"accuracy_pct":85.6,
 "unparsed":2,"truncated_at_max_tokens":1}
EOF
exit 0`);
  const { manager } = await freshManager({ harness });
  manager.start({ sparkId: "s1", port: 8902, modelId: "m", n: 250 });
  await settle(manager, "s1");
  const job = manager.getHistory("s1")[0];
  assert.equal(job.status, "completed");
  assert.equal(job.summary.accuracy_pct, 85.6);
});

test("the default output budget is far above the observed reasoning tail", async () => {
  const { mod } = await freshManager();
  // Mean output was ~2,950 tokens but the tail overran 16,384. Sizing from the
  // mean is the mistake; the default must have real headroom.
  assert.ok(
    mod.INTELLIGENCE_DEFAULTS.defaultMaxTokens >= 65536,
    `expected a large default, got ${mod.INTELLIGENCE_DEFAULTS.defaultMaxTokens}`
  );
  assert.ok(mod.INTELLIGENCE_DEFAULTS.truncationFailPct <= 5);
});

/* ── durability ──────────────────────────────────────────────────────────
   A four-hour GPQA run was lost outright: the manager stopped tracking it
   while the harness kept working, so nothing supervised it and it left no
   trace. History alone cannot catch that -- it is only written on completion.
   These tests pin that a run exists on disk from the moment it starts, and
   that it always reaches a terminal state. */

test("a run is persisted the instant it starts, before any work", async () => {
  const { manager } = await freshManager({ harness: fakeHarness("sleep 3; exit 0") });
  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m" });
  const active = JSON.parse(fs.readFileSync(process.env.INTELLIGENCE_ACTIVE_PATH, "utf8"));
  assert.equal(active.length, 1);
  assert.equal(active[0].benchId, job.benchId);
  assert.equal(active[0].status, "running");
  manager.cancel(job.benchId);
  await settle(manager, "s1");
  // Cleared once terminal, so it cannot be replayed as a phantom next boot.
  assert.deepEqual(JSON.parse(fs.readFileSync(process.env.INTELLIGENCE_ACTIVE_PATH, "utf8")), []);
});

test("an interrupted run whose summary DID land is salvaged, not thrown away", async () => {
  // Exactly the run that was lost: the harness finished, but nothing was
  // watching. The result is on disk and must be recovered.
  const { mod, out, hist } = await freshManager();
  const benchId = "salvage-me";
  fs.writeFileSync(
    path.join(out, `${benchId}.summary.json`),
    JSON.stringify({ benchmark: "gpqa", model: "m", n: 198, accuracy_pct: 83.3, unparsed: 2 })
  );
  fs.writeFileSync(
    process.env.INTELLIGENCE_ACTIVE_PATH,
    JSON.stringify([{ benchId, sparkId: "s1", status: "running", config: {}, pid: 999999 }])
  );
  const revived = new mod.IntelligenceBenchManager(hist);
  const job = revived.getHistory("s1")[0];
  assert.equal(job.status, "completed");
  assert.equal(job.summary.accuracy_pct, 83.3);
});

test("an interrupted run with no summary is archived as failed, never invisible", async () => {
  const { mod, hist } = await freshManager();
  fs.writeFileSync(
    process.env.INTELLIGENCE_ACTIVE_PATH,
    JSON.stringify([{ benchId: "vanished", sparkId: "s1", status: "running", config: {}, pid: 999999 }])
  );
  const revived = new mod.IntelligenceBenchManager(hist);
  const job = revived.getHistory("s1")[0];
  assert.equal(job.status, "failed");
  assert.match(job.error, /disappeared without writing a summary/);
});

test("a running job whose process died is resolved on the next read", async () => {
  const { manager } = await freshManager({ harness: fakeHarness("sleep 30; exit 0") });
  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m" });
  // Simulate the orphaning: the child is gone but the close handler never ran.
  await new Promise((r) => setTimeout(r, 120));
  const inner = manager.jobs.get(job.benchId);
  inner.pid = 999999; // a pid that is not alive
  assert.equal(manager.getActive("s1"), null, "must not report a phantom active run");
  const archived = manager.getHistory("s1")[0];
  assert.equal(archived.status, "failed");
  assert.match(archived.error, /exited without writing a summary/);
  inner._child?.kill("SIGKILL");
});

test("the harness writes to a FILE, not a pipe, and is detached", async () => {
  // This container runs `node --watch`; a server edit reloads the process and
  // tears down any stdio pipes. Python block-buffers to a pipe, so the harness
  // survived for hours and then died on EPIPE when the buffer flushed --
  // losing a 4.5h run with no summary and no diagnosis. A file cannot break
  // that way, and a detached child is not taken down with its parent.
  const harness = fakeHarness('echo "   40/198  acc= 83.1%"; sleep 4; exit 0');
  const { manager, out } = await freshManager({ harness });
  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m", n: 198 });
  await new Promise((r) => setTimeout(r, 600));

  const logPath = path.join(out, `${job.benchId}.run.log`);
  assert.ok(fs.existsSync(logPath), "the run log must exist for diagnosis");
  assert.match(fs.readFileSync(logPath, "utf8"), /40\/198/);

  const inner = manager.jobs.get(job.benchId);
  assert.equal(inner._child.stdout, null, "stdout must not be a pipe");
  assert.equal(inner._child.stderr, null, "stderr must not be a pipe");

  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

test("progress reaches the active file so a lost run is still diagnosable", async () => {
  const harness = fakeHarness('echo "   40/198  acc= 83.1%"; sleep 25; exit 0');
  const { manager } = await freshManager({ harness });
  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m", n: 198 });
  // Progress is polled from the log rather than pushed from a pipe.
  const deadline = Date.now() + 25000;
  let active = [];
  while (Date.now() < deadline) {
    active = JSON.parse(fs.readFileSync(process.env.INTELLIGENCE_ACTIVE_PATH, "utf8"));
    if (active[0] && active[0].progress.done === 40) break;
    await new Promise((r) => setTimeout(r, 500));
  }
  assert.equal(active[0].progress.done, 40);
  assert.equal(active[0].progress.accuracyPct, 83.1);
  assert.ok(active[0].pid, "the pid must be recorded so liveness is checkable");
  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

/* ── ceilings ────────────────────────────────────────────────────────────
   Four separate limits in this pipeline each silently broke a multi-hour run
   before being found: the token budget, the per-request timeout, job tracking,
   and then the whole-job timeout. These pin the two that remained. */

test("the job timeout is far above a legitimate long run", async () => {
  const { mod } = await freshManager();
  // A 250-item reasoning run takes 6-10h by design; a 6h cap killed one at
  // ~230 items and, because the harness writes only at the end, lost it all.
  assert.ok(
    mod.INTELLIGENCE_DEFAULTS.jobTimeoutHours >= 12,
    `expected >=12h, got ${mod.INTELLIGENCE_DEFAULTS.jobTimeoutHours}`
  );
});

test("maxTokens is never silently clamped down to the default", async () => {
  const { mod, manager } = await freshManager({ harness: fakeHarness("sleep 2; exit 0") });
  // The ceiling used to equal the default, so the guard's own advice to raise
  // the budget was discarded without a word and the re-run failed identically.
  assert.ok(mod.INTELLIGENCE_DEFAULTS.maxTokensCeiling > mod.INTELLIGENCE_DEFAULTS.defaultMaxTokens);

  const job = manager.start({ sparkId: "s1", port: 8902, modelId: "m", maxTokens: 131072 });
  assert.equal(job.config.maxTokens, 131072, "a larger budget must be honoured, not downgraded");
  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

test("an explicit requestTimeoutSec is honoured, not replaced by the default", async () => {
  // Raising the token budget without raising the timeout guarantees the long
  // items the budget was raised FOR will time out instead of finishing. The
  // route dropped this field once, so the pairing must be pinned.
  const { manager } = await freshManager({ harness: fakeHarness("sleep 2; exit 0") });
  const job = manager.start({
    sparkId: "s1", port: 8902, modelId: "m",
    maxTokens: 200000, requestTimeoutSec: 21600,
  });
  assert.equal(job.config.maxTokens, 200000);
  assert.equal(job.config.requestTimeoutSec, 21600);
  manager.cancel(job.benchId);
  await settle(manager, "s1");
});

test("a budget above the ceiling is refused loudly, not quietly reduced", async () => {
  const { mod, manager } = await freshManager();
  const over = mod.INTELLIGENCE_DEFAULTS.maxTokensCeiling + 1;
  assert.throws(
    () => manager.start({ sparkId: "s1", port: 8902, modelId: "m", maxTokens: over }),
    (e) => e.status === 400 && /exceeds the .* ceiling/.test(e.message)
  );
});
