import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { atomicWrite } from "../util/atomicWrite.js";

/**
 * Intelligence benchmark — MMLU-Pro / GPQA accuracy.
 *
 * This spawns the existing `capability_eval.py` rather than reimplementing it.
 * That harness already carries logic that took real debugging: answer parsing,
 * stratified sampling, and the weighted random-baseline correction (MMLU-Pro
 * items do NOT all have 10 options, and reading options[0] reported 25% chance
 * level for a set whose true weighted chance was 11.1% — a 2x error in the
 * headline "vs random" number). Re-deriving that in JS would risk reintroducing
 * exactly those bugs.
 *
 * ⚠️ Single-flight, deliberately. The eval asks for `--concurrency` slots
 * against the server's `max_running_requests`; two at once starve everything
 * else sharing that model — including Hindsight's retain lane, which runs on
 * :8902. We refuse to start a second run, and also refuse if a host-launched
 * eval (e.g. run_capability_suite.sh) is already in flight.
 */

const ROOT = path.resolve(import.meta.dirname, "../..");
const HISTORY_PATH =
  process.env.INTELLIGENCE_HISTORY_PATH ||
  path.join(ROOT, "config", "intelligence-history.json");
/**
 * Running jobs are persisted HERE the moment they start, with the child's pid.
 *
 * A four-hour GPQA run was once lost outright: the manager stopped tracking it
 * while the harness kept working, so nothing supervised it, nothing captured
 * its exit, and it left no trace. History alone cannot prevent that -- it is
 * only written on completion, so a run that never completes is invisible.
 */
const ACTIVE_PATH =
  process.env.INTELLIGENCE_ACTIVE_PATH ||
  HISTORY_PATH.replace(/\.json$/, "-active.json");
const EVAL_PATH =
  process.env.CAPABILITY_EVAL_PATH || "/spark-bench/capability_eval.py";
const OUT_DIR = process.env.CAPABILITY_OUT_DIR || "/nas/history/capability";
const PYTHON = process.env.CAPABILITY_PYTHON || "python3";
/** Where to look for host-launched evals; /host/proc is mounted by compose. */
const HOST_PROC = process.env.HOST_PROC_PATH || "/proc";

const HISTORY_LIMIT = Math.max(
  1,
  parseInt(process.env.INTELLIGENCE_HISTORY_LIMIT || "", 10) || 200,
);

export const BENCHMARKS = ["mmlu-pro", "gpqa"];
const DEFAULT_BENCHMARK = "mmlu-pro";
/** 0 means "the whole split"; the harness understands it. */
const DEFAULT_N = 100;
const MAX_N = 2000;
/** Conservative: the eval shares slots with live traffic on the same model. */
const DEFAULT_CONCURRENCY = 4;
const MAX_CONCURRENCY = 8;
/**
 * Output budget per item. This is the single most damaging knob to get wrong.
 *
 * At 16384 a Qwen3.8-Flash-Next MMLU-Pro run truncated 20 of 250 answers: the
 * model was still reasoning when the budget ran out, so those items scored as
 * wrong and the headline accuracy was a FLOOR rather than a measurement. Mean
 * output was only 2,950 tokens -- it is the reasoning TAIL that overruns, so
 * sizing from the mean is exactly the mistake. Default now ~22x the observed
 * mean; a run that still truncates is reported as failed, never as a score.
 */
const DEFAULT_MAX_TOKENS = 65536;
/** Hard ceiling: the served context length. Above the default so the
 *  guard's escalation advice is actually actionable. */
const MAX_MAX_TOKENS = Math.max(
  DEFAULT_MAX_TOKENS,
  parseInt(process.env.INTELLIGENCE_MAX_TOKENS_CEILING || "", 10) || 262144,
);
/**
 * Above this share of items truncated, the run is not a measurement. Reporting
 * it as one is how "the model got worse" gets concluded from a broken test.
 */
/** Any item without a usable answer is scored wrong, whatever the cause. */
const UNUSABLE_FAIL_PCT = Math.max(
  0,
  parseFloat(process.env.INTELLIGENCE_UNUSABLE_FAIL_PCT || "") || 5,
);
const TRUNCATION_FAIL_PCT = Math.max(
  0,
  parseFloat(process.env.INTELLIGENCE_TRUNCATION_FAIL_PCT || "") || 2,
);
/** A full GPQA run with reasoning on is measured in hours, not minutes. */
/**
 * Whole-JOB ceiling. Distinct from the per-request timeout and previously 6h,
 * which killed a 250-item MMLU-Pro run at ~230 items and produced NOTHING --
 * the harness only writes its summary at the end, so a job killed near the
 * finish loses everything.
 *
 * Per-item bounding is the per-request timeout's job. This exists only to stop
 * a genuinely wedged run, so it must be far above any legitimate duration: a
 * 250-item reasoning run with a large budget takes 6-10h by design.
 */
const DEFAULT_TIMEOUT_MS = Math.max(
  60_000,
  (parseInt(process.env.INTELLIGENCE_JOB_TIMEOUT_HOURS || "", 10) || 24) * 3600 * 1000,
);
/**
 * Per-REQUEST timeout handed to the harness (--timeout, seconds).
 *
 * Sized from MEASURED per-item timings, not estimated -- estimating is what
 * produced two failed multi-hour runs.
 *
 *   harness default 900s  -> 24/250 MMLU-Pro items errored; the slowest item
 *                            that DID finish took 829s, i.e. the tail was being
 *                            cut exactly at the wall.
 *   observed rate         -> median 19-24 tok/s, slowest 5% 9.6 tok/s.
 *   observed worst item   -> GPQA generated the FULL 65536-token budget and
 *                            took 2250s; full-budget items are real, not
 *                            hypothetical.
 *   worst case            -> 65536 tokens at 9.6 tok/s = 6856s (114 min).
 *
 * 3600s would therefore still have blocked a slow full-budget MMLU-Pro item.
 * 10800s is ~1.6x the measured worst case; a request that trips it is genuinely
 * stuck, not merely thinking. A timeout is scored as a WRONG ANSWER by the
 * harness, so an over-tight value silently understates the model.
 */
const DEFAULT_REQUEST_TIMEOUT_SEC = Math.max(
  60,
  parseInt(process.env.INTELLIGENCE_REQUEST_TIMEOUT_SEC || "", 10) || 10800,
);

/** Progress lines look like "   42/250  acc= 61.9%  ..." */
const PROGRESS_RE = /^\s*(\d+)\s*\/\s*(\d+)\s+acc=\s*([\d.]+)%/;

function clampInt(value, fallback, min, max) {
  let n = Number(value);
  if (!Number.isFinite(n)) n = fallback;
  n = Math.round(n);
  if (n < min) n = min;
  if (n > max) n = max;
  return n;
}

/**
 * True if a capability eval is already running on the host outside our control.
 * Reads the mounted /host/proc; any failure is treated as "cannot tell", which
 * we report as not-running so a proc-read quirk never blocks a legitimate run.
 */
export function hostEvalRunning(procDir = HOST_PROC) {
  try {
    for (const entry of fs.readdirSync(procDir)) {
      if (!/^\d+$/.test(entry)) continue;
      let cmd;
      try {
        cmd = fs.readFileSync(path.join(procDir, entry, "cmdline"), "utf8");
      } catch {
        continue; // process exited between readdir and read
      }
      // Match the SHAPE of a real invocation, not the mere presence of the
      // string. A plain substring test also matches any shell whose command
      // line merely mentions the script -- including `pgrep -af
      // capability_eval.py`, or an ssh session running a script that greps for
      // it. That false positive blocked two legitimate launches with a 409
      // claiming an eval was running when none was.
      const argv = cmd.split("\0").filter(Boolean);
      if (argv.length < 2) continue;
      const isPython = /(^|\/)python[0-9.]*$/.test(argv[0]);
      const runsHarness = argv
        .slice(1)
        .some((a) => a.endsWith("capability_eval.py"));
      if (isPython && runsHarness) return true;
    }
  } catch {
    return false;
  }
  return false;
}

/** Is that pid still alive? signal 0 tests existence without touching it. */
function pidAlive(pid) {
  if (!pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    // EPERM means it exists but is not ours -- still alive for our purposes.
    return err && err.code === "EPERM";
  }
}

function publicJob(job) {
  return {
    benchId: job.benchId,
    sparkId: job.sparkId,
    status: job.status,
    startedAt: job.startedAt,
    completedAt: job.completedAt,
    config: { ...job.config },
    progress: { ...job.progress },
    summary: job.summary || null,
    error: job.error,
    durationMs:
      job.completedAt != null
        ? job.completedAt - job.startedAt
        : Date.now() - job.startedAt,
  };
}

export class IntelligenceBenchManager {
  constructor(historyPath = HISTORY_PATH, activePath = ACTIVE_PATH) {
    /** @type {Map<string, object>} */
    this.jobs = new Map();
    /** @type {Map<string, string>} sparkId → active benchId */
    this.activeBySpark = new Map();
    /** @type {Map<string, object[]>} */
    this.historyBySpark = new Map();
    this.historyPath = historyPath;
    this.activePath = activePath;
    this._loadHistory();
    this._recoverInterrupted();
  }

  _saveActive() {
    try {
      const out = [];
      for (const id of this.activeBySpark.values()) {
        const job = this.jobs.get(id);
        if (job) out.push({ ...publicJob(job), pid: job.pid || null });
      }
      atomicWrite(this.activePath, JSON.stringify(out, null, 2), 0o600);
    } catch (err) {
      console.warn("[Intelligence] failed to save active:", err?.message || err);
    }
  }

  /**
   * Resolve jobs that were running when we last had visibility.
   *
   * If the harness actually finished, its summary is on disk and the run is
   * salvaged rather than thrown away -- that is exactly the case that was lost
   * before. Otherwise it is archived as failed, so it can never sit invisible.
   */
  _recoverInterrupted() {
    let pending = [];
    try {
      if (!fs.existsSync(this.activePath)) return;
      pending = JSON.parse(fs.readFileSync(this.activePath, "utf8")) || [];
    } catch {
      return;
    }
    for (const rec of pending) {
      if (!rec || !rec.benchId) continue;
      const summaryPath = path.join(OUT_DIR, `${rec.benchId}.summary.json`);
      if (fs.existsSync(summaryPath)) {
        try {
          rec.summary = JSON.parse(fs.readFileSync(summaryPath, "utf8"));
          rec.status = "completed";
          rec.error = null;
          rec.completedAt = rec.completedAt || Date.now();
        } catch {
          rec.status = "failed";
          rec.error = "interrupted; summary present but unreadable";
        }
      } else {
        rec.status = "failed";
        rec.error = pidAlive(rec.pid)
          ? `interrupted: still running as pid ${rec.pid} but no longer supervised — its summary can be imported with scripts/backfill-capability.mjs when it lands`
          : "interrupted: the harness process disappeared without writing a summary";
      }
      const list = this.historyBySpark.get(rec.sparkId) || [];
      if (!list.some((j) => j.benchId === rec.benchId)) {
        this.historyBySpark.set(
          rec.sparkId,
          [rec, ...list].slice(0, HISTORY_LIMIT)
        );
      }
    }
    if (pending.length) {
      this._saveHistory();
      try {
        atomicWrite(this.activePath, "[]", 0o600);
      } catch {
        /* best effort */
      }
    }
  }

  /**
   * Called on every read: a job marked running whose process is gone is
   * resolved immediately rather than lingering as a phantom "active" run.
   */
  _reconcile(sparkId) {
    const id = this.activeBySpark.get(sparkId);
    if (!id) return;
    const job = this.jobs.get(id);
    if (!job || job.status !== "running") return;
    if (!job.pid || pidAlive(job.pid)) return;

    const summaryPath = path.join(OUT_DIR, `${job.benchId}.summary.json`);
    if (fs.existsSync(summaryPath)) {
      try {
        job.summary = JSON.parse(fs.readFileSync(summaryPath, "utf8"));
        job.status = "completed";
      } catch (err) {
        job.status = "failed";
        job.error = `summary unreadable: ${err?.message || err}`;
      }
    } else {
      job.status = "failed";
      job.error =
        "the harness process exited without writing a summary — no result was produced";
    }
    job.completedAt = Date.now();
    this.activeBySpark.delete(sparkId);
    this._archive(job);
    this._saveActive();
  }

  _loadHistory() {
    try {
      if (!fs.existsSync(this.historyPath)) return;
      const data = JSON.parse(fs.readFileSync(this.historyPath, "utf8"));
      if (!data || typeof data !== "object") return;
      for (const [sparkId, list] of Object.entries(data)) {
        if (!Array.isArray(list)) continue;
        const cleaned = list
          .filter((j) => j && j.benchId)
          // A run recorded as still running cannot survive a restart: the child
          // process is gone, so call it cancelled rather than leave it pending.
          .map((j) => (j.status === "running" ? { ...j, status: "cancelled" } : j))
          .slice(0, HISTORY_LIMIT);
        if (cleaned.length) this.historyBySpark.set(sparkId, cleaned);
      }
    } catch (err) {
      console.warn("[Intelligence] failed to load history:", err?.message || err);
    }
  }

  _saveHistory() {
    try {
      const out = {};
      for (const [sparkId, list] of this.historyBySpark.entries()) out[sparkId] = list;
      atomicWrite(this.historyPath, JSON.stringify(out, null, 2), 0o600);
    } catch (err) {
      console.warn("[Intelligence] failed to save history:", err?.message || err);
    }
  }

  _archive(job) {
    const record = publicJob(job);
    const list = this.historyBySpark.get(job.sparkId) || [];
    const next = [record, ...list.filter((j) => j.benchId !== record.benchId)].slice(
      0,
      HISTORY_LIMIT
    );
    this.historyBySpark.set(job.sparkId, next);
    this._saveHistory();
    this._saveActive();
  }

  getJob(benchId) {
    const job = this.jobs.get(benchId);
    if (job) return publicJob(job);
    for (const list of this.historyBySpark.values()) {
      const found = list.find((j) => j.benchId === benchId);
      if (found) return found;
    }
    return null;
  }

  getActive(sparkId) {
    this._reconcile(sparkId);
    const id = this.activeBySpark.get(sparkId);
    if (!id) return null;
    const job = this.jobs.get(id);
    return job ? publicJob(job) : null;
  }

  /** @param {{offset?: number, limit?: number}} [opts] omit for the whole list */
  getHistory(sparkId, opts = {}) {
    const all = this.historyBySpark.get(sparkId) || [];
    const { offset, limit } = opts;
    if (offset == null && limit == null) return all;
    const start = Number.isInteger(offset) && offset > 0 ? offset : 0;
    const end = Number.isInteger(limit) && limit > 0 ? start + limit : all.length;
    return all.slice(start, end);
  }

  getHistoryCount(sparkId) {
    return (this.historyBySpark.get(sparkId) || []).length;
  }

  clearHistory(sparkId) {
    this.historyBySpark.delete(sparkId);
    this._saveHistory();
  }

  /**
   * Launch an eval. Returns the job immediately; it runs in the background.
   */
  start(opts) {
    const {
      sparkId,
      port,
      modelId,
      benchmark: rawBenchmark,
      n: rawN,
      seed: rawSeed,
      concurrency: rawConcurrency,
      maxTokens: rawMaxTokens,
      thinking = true,
      requestTimeoutSec: rawRequestTimeout,
      endpoint: rawEndpoint,
      timeoutMs = DEFAULT_TIMEOUT_MS,
    } = opts || {};

    if (this.activeBySpark.has(sparkId)) {
      const err = new Error("An intelligence run is already in progress for this Spark");
      err.status = 409;
      throw err;
    }
    if (hostEvalRunning()) {
      const err = new Error(
        "A capability eval is already running on the host. Two at once would " +
          "exceed the server's request slots and starve live traffic on the same model."
      );
      err.status = 409;
      throw err;
    }
    if (!modelId) {
      const err = new Error("modelId is required — the run is labelled with it");
      err.status = 400;
      throw err;
    }
    const benchmark = BENCHMARKS.includes(rawBenchmark) ? rawBenchmark : DEFAULT_BENCHMARK;
    // n = 0 is meaningful ("whole split"), so it is allowed through the clamp.
    const n = rawN === 0 ? 0 : clampInt(rawN, DEFAULT_N, 1, MAX_N);
    const seed = clampInt(rawSeed, 0, 0, 2 ** 31 - 1);
    const concurrency = clampInt(rawConcurrency, DEFAULT_CONCURRENCY, 1, MAX_CONCURRENCY);
    // Ceiling was 65536 -- the SAME as the default, so the guard's own advice
    // ("re-run with maxTokens >= 131072") was silently clamped back down and
    // the re-run failed identically with no indication why. A limit that
    // silently discards what you asked for is worse than one that refuses.
    const maxTokens = clampInt(rawMaxTokens, DEFAULT_MAX_TOKENS, 256, MAX_MAX_TOKENS);
    if (rawMaxTokens != null && Number.isFinite(Number(rawMaxTokens)) && Number(rawMaxTokens) > MAX_MAX_TOKENS) {
      const err = new Error(
        `maxTokens ${rawMaxTokens} exceeds the ${MAX_MAX_TOKENS} ceiling — raise the ` +
          `model's context or lower the request, but do not expect a silent downgrade`
      );
      err.status = 400;
      throw err;
    }
    const endpoint = rawEndpoint || `http://127.0.0.1:${port}/v1`;

    const benchId = randomUUID();
    const job = {
      benchId,
      sparkId,
      status: "running",
      startedAt: Date.now(),
      completedAt: null,
      config: {
        port, modelId, benchmark, n, seed, concurrency, maxTokens, thinking, endpoint,
        requestTimeoutSec: clampInt(rawRequestTimeout, DEFAULT_REQUEST_TIMEOUT_SEC, 60, 21600),
      },
      progress: { done: 0, total: n || null, accuracyPct: null },
      summary: null,
      error: null,
      _child: null,
      _stderr: "",
    };
    this.jobs.set(benchId, job);
    this.activeBySpark.set(sparkId, benchId);
    // Persisted BEFORE any work starts, so the run exists on disk even if
    // this process dies in the next instant.
    this._saveActive();

    this._run(job, timeoutMs).catch((err) => {
      job.status = "failed";
      job.error = err?.message || String(err);
      job.completedAt = Date.now();
      this.activeBySpark.delete(sparkId);
      this._archive(job);
    });

    return publicJob(job);
  }

  async _run(job, timeoutMs) {
    const c = job.config;
    const args = [
      EVAL_PATH,
      "--endpoint", c.endpoint,
      "--model", c.modelId,
      "--benchmark", c.benchmark,
      "--n", String(c.n),
      "--seed", String(c.seed),
      "--concurrency", String(c.concurrency),
      "--max-tokens", String(c.maxTokens),
      "--timeout", String(c.requestTimeoutSec),
      "--outdir", OUT_DIR,
      "--label", job.benchId,
    ];
    // The harness defaults to thinking ON; the flag only turns it off.
    if (!c.thinking) args.push("--no-thinking");

    try {
      fs.mkdirSync(OUT_DIR, { recursive: true });
    } catch {
      /* the spawn will fail loudly enough if this really matters */
    }

    await new Promise((resolve, reject) => {
      /**
       * Detached, with output to a FILE rather than pipes.
       *
       * This container runs `node --watch` (upstream default: server edits
       * reload without an image rebuild). That is harmless for a metrics
       * dashboard but lethal here -- a reload tears down this process and with
       * it the child's stdio pipes. Python block-buffers to a pipe, so the
       * harness kept running for HOURS and then died on EPIPE the moment its
       * buffer finally flushed, losing a 4.5h run with no summary and no clue.
       *
       * Writing to a file and detaching means a parent reload cannot touch the
       * run: the harness keeps going, its output survives for diagnosis, and
       * recovery imports the summary when it lands.
       */
      const logPath = path.join(OUT_DIR, `${job.benchId}.run.log`);
      let logFd;
      let child;
      try {
        logFd = fs.openSync(logPath, "a");
        child = spawn(PYTHON, args, {
          stdio: ["ignore", logFd, logFd],
          detached: true,
        });
      } catch (err) {
        if (logFd != null) try { fs.closeSync(logFd); } catch {}
        reject(err);
        return;
      }
      // Do not hold the event loop open for it, and do not die with us.
      child.unref();
      job._child = child;
      job._logPath = logPath;
      job.pid = child.pid;
      this._saveActive();

      // Progress now comes from the log file rather than a stdout pipe.
      const readProgress = () => {
        try {
          const txt = fs.readFileSync(logPath, "utf8");
          const lines = txt.split("\n");
          for (let i = lines.length - 1; i >= 0; i--) {
            const m = PROGRESS_RE.exec(lines[i]);
            if (m) {
              const done = parseInt(m[1], 10);
              if (done !== job.progress.done) {
                job.progress = {
                  done,
                  total: parseInt(m[2], 10),
                  accuracyPct: parseFloat(m[3]),
                };
                this._saveActive();
              }
              return;
            }
          }
        } catch {
          /* the file may not exist yet */
        }
      };
      const progressTimer = setInterval(readProgress, 15_000);

      const timer = setTimeout(() => {
        job.error = `Timed out after ${Math.round(timeoutMs / 60000)} min`;
        child.kill("SIGKILL");
      }, timeoutMs);

      const tailOfLog = () => {
        try {
          return fs.readFileSync(logPath, "utf8").slice(-4000);
        } catch {
          return "";
        }
      };

      child.on("error", (err) => {
        clearTimeout(timer);
        clearInterval(progressTimer);
        try { fs.closeSync(logFd); } catch {}
        reject(err);
      });

      child.on("close", (code) => {
        clearTimeout(timer);
        clearInterval(progressTimer);
        readProgress();
        try { fs.closeSync(logFd); } catch {}
        job._child = null;
        if (job.status === "cancelled") {
          job.completedAt = Date.now();
          this.activeBySpark.delete(job.sparkId);
          this._archive(job);
          resolve();
          return;
        }
        if (code !== 0) {
          // The harness sys.exit()s with a human-readable reason for the common
          // failures (gated dataset, unreachable endpoint); surface it verbatim.
          const why = (tailOfLog() || job._stderr || "").trim().split("\n").slice(-3).join(" ");
          job.status = "failed";
          job.error = job.error || `capability_eval exited ${code}${why ? `: ${why}` : ""}`;
          job.completedAt = Date.now();
          this.activeBySpark.delete(job.sparkId);
          this._archive(job);
          resolve();
          return;
        }

        try {
          const summaryPath = path.join(OUT_DIR, `${job.benchId}.summary.json`);
          job.summary = JSON.parse(fs.readFileSync(summaryPath, "utf8"));

          // A run whose answers were cut off at the budget did not measure the
          // model, it measured the budget. Refuse to report it as a score.
          const n = job.summary.n || 0;
          const truncated = job.summary.truncated_at_max_tokens || 0;
          const unusable = job.summary.unparsed || 0;
          const truncPct = n ? (truncated / n) * 100 : 0;
          const unusablePct = n ? (unusable / n) * 100 : 0;
          if (n && (truncPct > TRUNCATION_FAIL_PCT || unusablePct > UNUSABLE_FAIL_PCT)) {
            // Name the actual cause: a budget problem and a timeout problem
            // need different fixes, and guessing wrong costs another long run.
            const cause =
              truncPct > TRUNCATION_FAIL_PCT
                ? `${truncated}/${n} answers were cut off at max_tokens=${job.config.maxTokens} — re-run with maxTokens >= ${Math.min(262144, job.config.maxTokens * 2)}`
                : `${unusable}/${n} answers were unusable with only ${truncated} truncated, so they timed out or errored at --timeout=${job.config.requestTimeoutSec}s — re-run with a longer requestTimeoutSec`;
            job.status = "failed";
            job.error =
              `Not a measurement: ${cause}. Unusable answers score as WRONG, so ` +
              `accuracy ${job.summary.accuracy_pct}% is a FLOOR.`;
            job.completedAt = Date.now();
            this.activeBySpark.delete(job.sparkId);
            this._archive(job);
            resolve();
            return;
          }
          job.status = "completed";
          job.progress = {
            done: job.summary.n ?? job.progress.done,
            total: job.summary.n ?? job.progress.total,
            accuracyPct: job.summary.accuracy_pct ?? job.progress.accuracyPct,
          };
        } catch (err) {
          // Exit 0 but no parsable summary means the contract changed; that is a
          // failure, not a silent success with no numbers.
          job.status = "failed";
          job.error = `could not read summary: ${err?.message || err}`;
        }
        job.completedAt = Date.now();
        this.activeBySpark.delete(job.sparkId);
        this._archive(job);
        resolve();
      });
    });
  }

  cancel(benchId) {
    const job = this.jobs.get(benchId);
    if (!job || job.status !== "running") return null;
    job.status = "cancelled";
    job.error = "Cancelled";
    if (job._child) job._child.kill("SIGTERM");
    return publicJob(job);
  }
}

export const intelligenceBenchManager = new IntelligenceBenchManager();

export const INTELLIGENCE_DEFAULTS = {
  benchmarks: BENCHMARKS,
  defaultBenchmark: DEFAULT_BENCHMARK,
  defaultN: DEFAULT_N,
  maxN: MAX_N,
  defaultConcurrency: DEFAULT_CONCURRENCY,
  maxConcurrency: MAX_CONCURRENCY,
  defaultMaxTokens: DEFAULT_MAX_TOKENS,
  maxTokensCeiling: MAX_MAX_TOKENS,
  jobTimeoutHours: DEFAULT_TIMEOUT_MS / 3600000,
  truncationFailPct: TRUNCATION_FAIL_PCT,
  unusableFailPct: UNUSABLE_FAIL_PCT,
  defaultRequestTimeoutSec: DEFAULT_REQUEST_TIMEOUT_SEC,
  historyLimit: HISTORY_LIMIT,
};
