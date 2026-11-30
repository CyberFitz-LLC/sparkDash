import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";

/**
 * Model identity.
 *
 * One model was occupying two rows in the comparison view: a bench started from
 * the panel recorded the checkpoint path (LlmProbe prefers props.model_path,
 * which is correct for llama.cpp) while evals recorded the served name. Neither
 * row could then answer "is this model fast AND accurate".
 *
 * The rule these tests defend: equivalence is never inferred. An id absent from
 * the alias file passes through untouched.
 */

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sparkdash-ident-"));

function aliasFile(obj) {
  const p = path.join(tmp, `a-${Math.random().toString(36).slice(2)}.json`);
  fs.writeFileSync(p, JSON.stringify(obj, null, 2));
  return p;
}

async function fresh() {
  return import(`../../results/modelIdentity.js?t=${Date.now()}${Math.random()}`);
}

test("aliases map a recorded id onto its canonical name", async () => {
  const { loadAliases, canonicalModelId } = await fresh();
  const f = aliasFile({ "RadixArk/Qwen3.8-27B-NVFP4": "qwen3.8-27b-sglang" });
  const map = loadAliases(f);
  assert.equal(canonicalModelId("RadixArk/Qwen3.8-27B-NVFP4", map), "qwen3.8-27b-sglang");
});

test("an unlisted id is never rewritten", async () => {
  const { loadAliases, canonicalModelId } = await fresh();
  const map = loadAliases(aliasFile({ a: "b" }));
  // Equivalence is a statement the user makes, not something we infer.
  assert.equal(canonicalModelId("qwen3.8-flash-next", map), "qwen3.8-flash-next");
  assert.equal(canonicalModelId(null, map), null);
  assert.equal(canonicalModelId("", map), "");
});

test("comment keys and self-maps are ignored", async () => {
  const { loadAliases } = await fresh();
  const map = loadAliases(
    aliasFile({ _comment: "notes", _why: "more notes", same: "same", a: "b" })
  );
  assert.deepEqual(map, { a: "b" });
});

test("a missing or malformed alias file aliases nothing rather than throwing", async () => {
  const { loadAliases } = await fresh();
  assert.deepEqual(loadAliases(path.join(tmp, "nope.json")), {});
  const bad = path.join(tmp, "bad.json");
  fs.writeFileSync(bad, "{ not json");
  assert.deepEqual(loadAliases(bad), {});
});

test("aggregate applies the alias and keeps the recorded id visible", async () => {
  const { aggregateResults, facets } = await import(
    `../../results/aggregate.js?t=${Date.now()}${Math.random()}`
  );
  const job = {
    benchId: "b1",
    sparkId: "s",
    status: "completed",
    startedAt: 1,
    config: { port: 8902, modelId: "RadixArk/Qwen3.8-27B-NVFP4" },
    results: [{ concurrency: 1, meanDecodeTps: 70 }],
  };
  const aliases = { "RadixArk/Qwen3.8-27B-NVFP4": "qwen3.8-27b-sglang" };
  const rows = aggregateResults({ decode: [job] }, {}, aliases);

  assert.equal(rows[0].modelId, "qwen3.8-27b-sglang");
  // The original is preserved so an alias is auditable, not a silent rewrite.
  assert.equal(rows[0].rawModelId, "RadixArk/Qwen3.8-27B-NVFP4");
  // Facets and filters must operate on canonical names or the UI would offer a
  // filter value that matches nothing.
  assert.deepEqual(facets(rows).models, ["qwen3.8-27b-sglang"]);
  assert.equal(
    aggregateResults({ decode: [job] }, { modelId: "qwen3.8-27b-sglang" }, aliases).length,
    1
  );
});

test("without an alias the row is untouched and carries no rawModelId", async () => {
  const { aggregateResults } = await import(
    `../../results/aggregate.js?t=${Date.now()}${Math.random()}`
  );
  const rows = aggregateResults(
    {
      decode: [
        {
          benchId: "b",
          sparkId: "s",
          status: "completed",
          startedAt: 1,
          config: { modelId: "qwen3.8-flash-next" },
          results: [{ concurrency: 1, meanDecodeTps: 1 }],
        },
      ],
    },
    {},
    {}
  );
  assert.equal(rows[0].modelId, "qwen3.8-flash-next");
  assert.equal("rawModelId" in rows[0], false);
});

test("resolveServedModelId reads the name the server advertises", async () => {
  const { resolveServedModelId } = await fresh();
  const server = http.createServer((req, res) => {
    if (req.url === "/v1/models") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ data: [{ id: "qwen3.8-27b-sglang" }] }));
    } else {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address();
  try {
    assert.equal(await resolveServedModelId(port), "qwen3.8-27b-sglang");
  } finally {
    server.close();
  }
});

test("resolveServedModelId returns null on failure so the caller keeps its label", async () => {
  const { resolveServedModelId } = await fresh();
  // Nothing listening: losing the label because a probe failed would be worse
  // than recording the panel's value.
  assert.equal(await resolveServedModelId(1, { timeoutMs: 500 }), null);
  assert.equal(await resolveServedModelId(null), null);

  const server = http.createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ data: [] }));
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    assert.equal(await resolveServedModelId(server.address().port), null);
  } finally {
    server.close();
  }
});
