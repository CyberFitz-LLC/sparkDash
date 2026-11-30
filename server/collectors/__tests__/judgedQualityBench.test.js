import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import {
  buildJudgePrompt,
  parseJudgeReply,
  RUBRIC_DIMENSIONS,
  QUALITY_PROMPTS,
  PROMPT_SET_VERSION,
  RUBRIC_VERSION,
} from "../../../src/shared/qualityPrompts.js";

/**
 * Quality benchmark.
 *
 * The property worth defending is integrity of the number: a judged score that
 * quietly substitutes defaults for missing dimensions, or averages over items
 * that never scored, looks identical to a real measurement. These tests pin
 * that a bad judge reply FAILS the item rather than inventing data, and that a
 * run which scored nothing is reported as failed rather than as a 0-quality
 * model.
 */

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sparkdash-qual-"));

test("the judge prompt is blind and carries the reference", () => {
  const item = QUALITY_PROMPTS.find((p) => p.reference);
  const text = buildJudgePrompt(item, "some answer");
  assert.ok(text.includes(item.prompt));
  assert.ok(text.includes(item.reference));
  assert.ok(text.includes("some answer"));
  // It must never name the system under test, or the judge can favour a brand.
  assert.equal(/qwen|flash-next|gemma|nemotron|lightning/i.test(text), false);
  assert.ok(text.includes("unnamed"));
});

test("an empty answer is graded, not skipped", () => {
  const text = buildJudgePrompt(QUALITY_PROMPTS[0], "   ");
  assert.ok(text.includes("(empty answer)"));
});

test("a well-formed judge reply parses to scores and a mean", () => {
  const reply = JSON.stringify({
    correctness: 5,
    instruction_following: 4,
    coherence: 5,
    completeness: 2,
    note: "good but thin",
  });
  const r = parseJudgeReply(reply);
  assert.equal(r.scores.correctness, 5);
  assert.equal(r.mean, 4);
  assert.equal(r.note, "good but thin");
});

test("JSON wrapped in a code fence still parses", () => {
  const r = parseJudgeReply(
    'Here you go:\n```json\n{"correctness":3,"instruction_following":3,"coherence":3,"completeness":3}\n```'
  );
  assert.equal(r.mean, 3);
});

test("a missing dimension FAILS the item — no default is substituted", () => {
  const partial = JSON.stringify({ correctness: 5, coherence: 5, completeness: 5 });
  // instruction_following absent: defaulting it would invent a measurement.
  assert.equal(parseJudgeReply(partial), null);
});

test("out-of-range or non-numeric scores fail the item", () => {
  const dims = Object.fromEntries(RUBRIC_DIMENSIONS.map((d) => [d.key, 3]));
  assert.equal(parseJudgeReply(JSON.stringify({ ...dims, correctness: 9 })), null);
  assert.equal(parseJudgeReply(JSON.stringify({ ...dims, correctness: 0 })), null);
  assert.equal(parseJudgeReply(JSON.stringify({ ...dims, correctness: "great" })), null);
  assert.equal(parseJudgeReply("no json here at all"), null);
  assert.equal(parseJudgeReply(""), null);
});

/** Stub both the model under test and the judge. */
function stubServers({ answer = "an answer", judge, judgeStatus = 200 }) {
  const target = http.createServer((req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ choices: [{ message: { content: answer } }] }));
  });
  const judgeSrv = http.createServer((req, res) => {
    if (judgeStatus !== 200) {
      res.writeHead(judgeStatus, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "boom" } }));
      return;
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ choices: [{ message: { content: judge } }] }));
  });
  return { target, judgeSrv };
}

async function listen(srv) {
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  return srv.address().port;
}

async function freshManager({ judgeBase, key = "test-key" }) {
  const hist = path.join(tmp, `q-${Math.random().toString(36).slice(2)}.json`);
  process.env.QUALITY_HISTORY_PATH = hist;
  process.env.LITELLM_API_KEY = key;
  if (judgeBase) process.env.JUDGE_BASE_URL = judgeBase;
  const mod = await import(`../JudgedQualityBench.js?t=${Date.now()}${Math.random()}`);
  return { mod, manager: new mod.JudgedQualityBenchManager(hist) };
}

async function settle(manager, sparkId, ms = 15000) {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline) {
    if (!manager.getActive(sparkId)) return;
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error("run did not settle");
}

test("a scored run records the comparability triple and per-dimension means", async () => {
  const good = JSON.stringify(
    Object.fromEntries([...RUBRIC_DIMENSIONS.map((d) => [d.key, 4]), ["note", "ok"]])
  );
  const { target, judgeSrv } = stubServers({ judge: good });
  const tPort = await listen(target);
  const jPort = await listen(judgeSrv);
  try {
    const { manager } = await freshManager({ judgeBase: `http://127.0.0.1:${jPort}/v1` });
    manager.start({ sparkId: "s1", port: tPort, modelId: "m-under-test" });
    await settle(manager, "s1");

    const job = manager.getHistory("s1")[0];
    assert.equal(job.status, "completed");
    assert.equal(job.promptsScored, QUALITY_PROMPTS.length);
    assert.equal(job.promptsFailed, 0);
    assert.equal(job.meanScore, 4);
    assert.equal(job.meanByDimension.correctness, 4);
    // The triple is what makes the score comparable at all.
    assert.equal(job.config.promptSetVersion, PROMPT_SET_VERSION);
    assert.equal(job.config.rubricVersion, RUBRIC_VERSION);
    assert.ok(job.config.judgeModel);
  } finally {
    target.close();
    judgeSrv.close();
  }
});

test("unusable judge replies fail their items and never average in", async () => {
  const { target, judgeSrv } = stubServers({ judge: "the model did fine, 4/5 overall" });
  const tPort = await listen(target);
  const jPort = await listen(judgeSrv);
  try {
    const { manager } = await freshManager({ judgeBase: `http://127.0.0.1:${jPort}/v1` });
    manager.start({ sparkId: "s1", port: tPort, modelId: "m" });
    await settle(manager, "s1");

    const job = manager.getHistory("s1")[0];
    // Nothing could be scored, so this is a FAILED run -- not a 0-quality model.
    assert.equal(job.status, "failed");
    assert.equal(job.promptsScored, 0);
    assert.equal(job.promptsFailed, QUALITY_PROMPTS.length);
    assert.equal(job.meanScore, null);
    assert.match(job.error, /no prompts could be scored/);
  } finally {
    target.close();
    judgeSrv.close();
  }
});

test("a judge outage fails items rather than scoring them", async () => {
  const { target, judgeSrv } = stubServers({ judge: "{}", judgeStatus: 429 });
  const tPort = await listen(target);
  const jPort = await listen(judgeSrv);
  try {
    const { manager } = await freshManager({ judgeBase: `http://127.0.0.1:${jPort}/v1` });
    manager.start({ sparkId: "s1", port: tPort, modelId: "m" });
    await settle(manager, "s1");
    const job = manager.getHistory("s1")[0];
    assert.equal(job.status, "failed");
    assert.match(job.results[0].error, /judge failed/);
  } finally {
    target.close();
    judgeSrv.close();
  }
});

test("no judge credential means no run at all, stated plainly", async () => {
  const { manager } = await freshManager({ key: "" });
  assert.throws(
    () => manager.start({ sparkId: "s1", port: 1, modelId: "m" }),
    (e) => e.status === 503 && /LITELLM_API_KEY/.test(e.message)
  );
});

test("modelId is required and runs are single-flight", async () => {
  const good = JSON.stringify(Object.fromEntries(RUBRIC_DIMENSIONS.map((d) => [d.key, 3])));
  const { target, judgeSrv } = stubServers({ judge: good });
  const tPort = await listen(target);
  const jPort = await listen(judgeSrv);
  try {
    const { manager } = await freshManager({ judgeBase: `http://127.0.0.1:${jPort}/v1` });
    assert.throws(
      () => manager.start({ sparkId: "s1", port: tPort }),
      (e) => e.status === 400
    );
    manager.start({ sparkId: "s1", port: tPort, modelId: "m" });
    assert.throws(
      () => manager.start({ sparkId: "s1", port: tPort, modelId: "m2" }),
      (e) => e.status === 409
    );
    await settle(manager, "s1");
  } finally {
    target.close();
    judgeSrv.close();
  }
});
