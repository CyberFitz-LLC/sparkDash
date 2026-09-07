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
const DEFAULT_MAX_TOKENS = 16384;
/** A full GPQA run with reasoning on is measured in hours, not minutes. */
const DEFAULT_TIMEOUT_MS = 6 * 60 * 60 * 1000;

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
      if (cmd.includes("capability_eval.py")) return true;
    }
  } catch {
    return false;
  }
  return false;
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
  constructor(historyPath = HISTORY_PATH) {
    /** @type {Map<string, object>} */
    this.jobs = new Map();
    /** @type {Map<string, string>} sparkId → active benchId */
    this.activeBySpark = new Map();
    /** @type {Map<string, object[]>} */
    this.historyBySpark = new Map();
    this.historyPath = historyPath;
    this._loadHistory();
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
    const maxTokens = clampInt(rawMaxTokens, DEFAULT_MAX_TOKENS, 256, 65536);
    const endpoint = rawEndpoint || `http://127.0.0.1:${port}/v1`;

    const benchId = randomUUID();
    const job = {
      benchId,
      sparkId,
      status: "running",
      startedAt: Date.now(),
      completedAt: null,
      config: { port, modelId, benchmark, n, seed, concurrency, maxTokens, thinking, endpoint },
      progress: { done: 0, total: n || null, accuracyPct: null },
      summary: null,
      error: null,
      _child: null,
      _stderr: "",
    };
    this.jobs.set(benchId, job);
    this.activeBySpark.set(sparkId, benchId);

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
      let child;
      try {
        child = spawn(PYTHON, args, { stdio: ["ignore", "pipe", "pipe"] });
      } catch (err) {
        reject(err);
        return;
      }
      job._child = child;

      const timer = setTimeout(() => {
        job.error = `Timed out after ${Math.round(timeoutMs / 60000)} min`;
        child.kill("SIGKILL");
      }, timeoutMs);

      let tail = "";
      child.stdout.on("data", (buf) => {
        tail = (tail + buf.toString()).slice(-4000);
        for (const line of buf.toString().split("\n")) {
          const m = PROGRESS_RE.exec(line);
          if (m) {
            job.progress = {
              done: parseInt(m[1], 10),
              total: parseInt(m[2], 10),
              accuracyPct: parseFloat(m[3]),
            };
          }
        }
      });
      child.stderr.on("data", (buf) => {
        job._stderr = (job._stderr + buf.toString()).slice(-4000);
      });

      child.on("error", (err) => {
        clearTimeout(timer);
        reject(err);
      });

      child.on("close", (code) => {
        clearTimeout(timer);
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
          const why = (job._stderr || tail || "").trim().split("\n").slice(-3).join(" ");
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
  historyLimit: HISTORY_LIMIT,
};
