/*
 * CyberFitz: LLM-JUDGED quality (answers scored by a judge model via LiteLLM).
 * Not Mia's QualityBench.js, which is a deterministic auto-scored suite; the two
 * measure different things and live side by side.
 */
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { atomicWrite } from "../util/atomicWrite.js";
import {
  QUALITY_PROMPTS,
  RUBRIC_DIMENSIONS,
  PROMPT_SET_VERSION,
  RUBRIC_VERSION,
  buildJudgePrompt,
  parseJudgeReply,
} from "../../src/shared/qualityPrompts.js";

/**
 * Quality benchmark — a fixed prompt set answered by the model under test, then
 * graded by a fixed judge against a fixed rubric.
 *
 * The hard part of a judged benchmark is not running it, it is keeping the
 * numbers comparable. Three rules are enforced here rather than left to
 * discipline:
 *
 *   1. Every record carries (promptSetVersion, rubricVersion, judgeModel).
 *      Scores are only ever comparable within an identical triple; the view
 *      refuses to rank across a mismatch.
 *   2. The judge is blind. It is never told which model produced the answer,
 *      so it cannot reward a familiar name.
 *   3. A judge reply that cannot be parsed, or that omits a dimension, marks
 *      that item FAILED. Substituting a default would invent data, and a run
 *      that silently averaged over invented scores would look identical to a
 *      real one.
 *
 * The judge is called through the LiteLLM gateway, never headroom-ua-proxy
 * directly: probing the proxy bypasses LiteLLM's retry handling and 429s in
 * ways the real path does not.
 */

const ROOT = path.resolve(import.meta.dirname, "../..");
const HISTORY_PATH =
  process.env.JUDGED_QUALITY_HISTORY_PATH ||
  process.env.QUALITY_HISTORY_PATH ||
  path.join(ROOT, "config", "quality-history.json");
const JUDGE_BASE_URL = process.env.JUDGE_BASE_URL || "";
const JUDGE_API_KEY = process.env.LITELLM_API_KEY || "";
const DEFAULT_JUDGE_MODEL = process.env.JUDGE_MODEL || "gpt-4o-mini";

const HISTORY_LIMIT = Math.max(
  1,
  parseInt(process.env.JUDGED_QUALITY_HISTORY_LIMIT || process.env.QUALITY_HISTORY_LIMIT || "", 10) || 200,
);

const DEFAULT_MAX_TOKENS = 1024;
/**
 * Anthropic lanes need real headroom: with a small budget, extended thinking
 * consumes it all and the response comes back with content: null.
 */
const JUDGE_MAX_TOKENS = 600;
const ANSWER_TIMEOUT_MS = 180_000;
const JUDGE_TIMEOUT_MS = 120_000;

async function postJson(url, body, { apiKey, timeoutMs }) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: "POST",
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let json = null;
    try {
      json = JSON.parse(text);
    } catch {
      /* non-JSON error body */
    }
    if (!res.ok) {
      const msg = json?.error?.message || text.slice(0, 200);
      throw new Error(`HTTP ${res.status}: ${msg}`);
    }
    return json;
  } finally {
    clearTimeout(timer);
  }
}

function contentOf(response) {
  const msg = response?.choices?.[0]?.message;
  if (!msg) return "";
  // Some lanes put the text in `reasoning` and leave content null when thinking
  // is on; fall back rather than scoring an empty answer.
  return (msg.content || msg.reasoning || "").trim();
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
    results: job.results,
    meanScore: job.meanScore,
    meanByDimension: job.meanByDimension,
    promptsScored: job.promptsScored,
    promptsFailed: job.promptsFailed,
    error: job.error,
    durationMs:
      job.completedAt != null
        ? job.completedAt - job.startedAt
        : Date.now() - job.startedAt,
  };
}

export class JudgedQualityBenchManager {
  constructor(historyPath = HISTORY_PATH) {
    this.jobs = new Map();
    this.activeBySpark = new Map();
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
          .map((j) => (j.status === "running" ? { ...j, status: "cancelled" } : j))
          .slice(0, HISTORY_LIMIT);
        if (cleaned.length) this.historyBySpark.set(sparkId, cleaned);
      }
    } catch (err) {
      console.warn("[Quality] failed to load history:", err?.message || err);
    }
  }

  _saveHistory() {
    try {
      const out = {};
      for (const [sparkId, list] of this.historyBySpark.entries()) out[sparkId] = list;
      atomicWrite(this.historyPath, JSON.stringify(out, null, 2), 0o600);
    } catch (err) {
      console.warn("[Quality] failed to save history:", err?.message || err);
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

  start(opts) {
    const {
      sparkId,
      port,
      modelId,
      judgeModel = DEFAULT_JUDGE_MODEL,
      maxTokens = DEFAULT_MAX_TOKENS,
      temperature = 0,
      thinking = false,
      apiKey = null,
    } = opts || {};

    if (this.activeBySpark.has(sparkId)) {
      const err = new Error("A quality run is already in progress for this Spark");
      err.status = 409;
      throw err;
    }
    if (!modelId) {
      const err = new Error("modelId is required — the run is labelled with it");
      err.status = 400;
      throw err;
    }
    if (!JUDGE_BASE_URL) {
      const err = new Error(
        "No JUDGE_BASE_URL configured — set it to an OpenAI-compatible judge endpoint"
      );
      err.status = 503;
      throw err;
    }
    if (!JUDGE_API_KEY) {
      // Fail loudly at start rather than producing a run of zero scored items.
      const err = new Error(
        "No LITELLM_API_KEY configured — the judge cannot be reached, so no run was started"
      );
      err.status = 503;
      throw err;
    }

    const benchId = randomUUID();
    const job = {
      benchId,
      sparkId,
      status: "running",
      startedAt: Date.now(),
      completedAt: null,
      config: {
        port,
        modelId,
        promptSetVersion: PROMPT_SET_VERSION,
        rubricVersion: RUBRIC_VERSION,
        judgeModel,
        maxTokens,
        temperature,
        thinking,
      },
      progress: { done: 0, total: QUALITY_PROMPTS.length },
      results: [],
      meanScore: null,
      meanByDimension: null,
      promptsScored: 0,
      promptsFailed: 0,
      error: null,
      _cancelled: false,
      _answerApiKey: apiKey,
    };
    this.jobs.set(benchId, job);
    this.activeBySpark.set(sparkId, benchId);

    this._run(job).catch((err) => {
      job.status = "failed";
      job.error = err?.message || String(err);
      job.completedAt = Date.now();
      this.activeBySpark.delete(sparkId);
      this._archive(job);
    });

    return publicJob(job);
  }

  async _run(job) {
    const c = job.config;
    const answerUrl = `http://127.0.0.1:${c.port}/v1/chat/completions`;

    for (const item of QUALITY_PROMPTS) {
      if (job._cancelled) break;

      const row = { id: item.id, category: item.category, error: null, scores: null, mean: null, note: null };

      // 1) the model under test answers
      let answer = "";
      try {
        const body = {
          model: c.modelId,
          messages: [{ role: "user", content: item.prompt }],
          max_tokens: c.maxTokens,
          temperature: c.temperature,
        };
        if (!c.thinking) body.chat_template_kwargs = { enable_thinking: false };
        const res = await postJson(answerUrl, body, {
          apiKey: job._answerApiKey,
          timeoutMs: ANSWER_TIMEOUT_MS,
        });
        answer = contentOf(res);
        row.answerChars = answer.length;
      } catch (err) {
        row.error = `answer failed: ${err?.message || err}`;
        job.promptsFailed += 1;
        job.results.push(row);
        job.progress.done += 1;
        continue;
      }

      // 2) the blind judge grades it
      try {
        const res = await postJson(
          `${JUDGE_BASE_URL}/chat/completions`,
          {
            model: c.judgeModel,
            messages: [{ role: "user", content: buildJudgePrompt(item, answer) }],
            max_tokens: JUDGE_MAX_TOKENS,
            temperature: 0,
          },
          { apiKey: JUDGE_API_KEY, timeoutMs: JUDGE_TIMEOUT_MS }
        );
        const parsed = parseJudgeReply(contentOf(res));
        if (!parsed) {
          // Unparsable or incomplete: do NOT default the missing dimensions.
          row.error = "judge reply unusable";
          job.promptsFailed += 1;
        } else {
          row.scores = parsed.scores;
          row.mean = parsed.mean;
          row.note = parsed.note;
          job.promptsScored += 1;
        }
      } catch (err) {
        row.error = `judge failed: ${err?.message || err}`;
        job.promptsFailed += 1;
      }

      job.results.push(row);
      job.progress.done += 1;
    }

    const scored = job.results.filter((r) => r.scores);
    if (scored.length) {
      const byDim = {};
      for (const d of RUBRIC_DIMENSIONS) {
        byDim[d.key] =
          scored.reduce((a, r) => a + r.scores[d.key], 0) / scored.length;
      }
      job.meanByDimension = byDim;
      job.meanScore = scored.reduce((a, r) => a + r.mean, 0) / scored.length;
    }

    if (job._cancelled) {
      job.status = "cancelled";
      job.error = job.error || "Cancelled";
    } else if (!scored.length) {
      // A run that scored nothing is a failure, not a 0-quality model.
      job.status = "failed";
      job.error = job.error || "no prompts could be scored";
    } else {
      job.status = "completed";
    }
    job.completedAt = Date.now();
    this.activeBySpark.delete(job.sparkId);
    this._archive(job);
  }

  cancel(benchId) {
    const job = this.jobs.get(benchId);
    if (!job || job.status !== "running") return null;
    job._cancelled = true;
    return publicJob(job);
  }
}

export const judgedQualityBenchManager = new JudgedQualityBenchManager();

export const JUDGED_QUALITY_DEFAULTS = {
  promptSetVersion: PROMPT_SET_VERSION,
  rubricVersion: RUBRIC_VERSION,
  defaultJudgeModel: DEFAULT_JUDGE_MODEL,
  dimensions: RUBRIC_DIMENSIONS.map((d) => ({ key: d.key, label: d.label })),
  promptCount: QUALITY_PROMPTS.length,
  defaultMaxTokens: DEFAULT_MAX_TOKENS,
  historyLimit: HISTORY_LIMIT,
  judgeConfigured: Boolean(JUDGE_API_KEY),
};
