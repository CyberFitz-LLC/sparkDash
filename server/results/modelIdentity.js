import fs from "node:fs";
import path from "node:path";

/**
 * Model identity for benchmark records.
 *
 * The same model can be recorded under two names. A server launched with
 *   --model-path RadixArk/Qwen3.8-27B-NVFP4 --served-model-name qwen3.8-27b-sglang
 * advertises `qwen3.8-27b-sglang` on /v1/models, but LlmProbe prefers
 * props.model_path when a server exposes it (correctly, since llama.cpp's
 * /v1/models is unreliable). A benchmark started from the panel therefore
 * recorded the checkpoint path, while an eval run against the API recorded the
 * served name -- splitting one model across two rows, so neither row could
 * answer "is this model fast AND accurate".
 *
 * Two fixes, because they solve different halves:
 *
 * 1. resolveServedModelId() -- at capture time, ask the server what it serves.
 *    That is the name you actually request and the one LiteLLM lanes reference,
 *    so it is the right identity for a measurement. Stops new splits.
 *
 * 2. canonicalModelId() -- an explicit, user-edited alias map that repairs
 *    history already recorded. Nothing is ever guessed: an unlisted id is
 *    returned unchanged.
 */

const ROOT = path.resolve(import.meta.dirname, "../..");
const ALIASES_PATH =
  process.env.MODEL_ALIASES_PATH || path.join(ROOT, "config", "model-aliases.json");

/** Cached so the aggregate route does not re-read the file per request. */
let cache = null;
let cacheMtime = 0;

/**
 * Load the alias map: { "recorded-id": "canonical-id" }.
 * Re-reads when the file changes so edits take effect without a restart.
 * @returns {Record<string, string>}
 */
export function loadAliases(file = ALIASES_PATH) {
  try {
    const mtime = fs.statSync(file).mtimeMs;
    if (cache && mtime === cacheMtime) return cache;
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    const out = {};
    for (const [from, to] of Object.entries(raw)) {
      // Keys beginning with _ are comments; the file is meant to be hand-edited.
      if (from.startsWith("_")) continue;
      if (typeof to === "string" && to && to !== from) out[from] = to;
    }
    cache = out;
    cacheMtime = mtime;
    return out;
  } catch {
    // Absent or malformed: alias nothing rather than guess.
    cache = {};
    cacheMtime = 0;
    return cache;
  }
}

/**
 * Map a recorded model id onto its canonical name.
 * Unlisted ids pass through untouched — this never infers equivalence.
 */
export function canonicalModelId(id, aliases) {
  if (!id) return id;
  const map = aliases || loadAliases();
  // One hop only. A chain would need cycle detection, and the map is meant to
  // be a flat "this recorded name IS that model" statement.
  return map[id] || id;
}

/**
 * Ask the server what it actually serves, so a run is labelled with the name
 * you would use to request it.
 *
 * Returns null on any failure; callers keep whatever they already had rather
 * than losing the label because a probe timed out.
 */
export async function resolveServedModelId(port, { host = "127.0.0.1", timeoutMs = 4000 } = {}) {
  if (!port) return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`http://${host}:${port}/v1/models`, {
      signal: controller.signal,
    });
    if (!res.ok) return null;
    const body = await res.json();
    const first = Array.isArray(body?.data) ? body.data[0] : null;
    const id = first?.id;
    return typeof id === "string" && id ? id : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}
