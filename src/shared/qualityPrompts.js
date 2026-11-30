/**
 * Quality benchmark: a fixed prompt set and a fixed rubric.
 *
 * A judged score is only meaningful against an identical
 * (promptSetVersion, rubricVersion, judgeModel) triple. Change any one of them
 * and you have a different measurement, not a better or worse score -- so both
 * versions are exported, recorded on every run, and must be BUMPED rather than
 * edited in place. Editing a prompt without bumping silently makes old and new
 * scores incomparable while still looking like one series.
 *
 * Prompts are chosen to be gradeable rather than open-ended: each has a
 * verifiable core so the judge is checking work, not taste. Where an item has
 * an objectively correct answer it carries a `reference`, which is shown to the
 * judge and sharply reduces judge variance on factual and arithmetic items.
 */

// v2: corrected the math-trap answer key. v1 counted "expected" as two e's
// and stated 16 as 15; the judge deferred to the reference and graded a
// wrong answer generously. v1 scores are NOT comparable with v2.
export const PROMPT_SET_VERSION = "v2";
export const RUBRIC_VERSION = "v1";

/**
 * Scored 1-5 each; the run's score is their mean.
 * Kept small and orthogonal -- more dimensions mostly add judge noise.
 */
export const RUBRIC_DIMENSIONS = [
  {
    key: "correctness",
    label: "Correctness",
    guidance:
      "Is the substance right? Check facts, arithmetic and logic against the reference when one is given. A confident wrong answer scores 1.",
  },
  {
    key: "instruction_following",
    label: "Instruction following",
    guidance:
      "Did it obey every explicit constraint, including output format, length and 'only/exactly' wording? Ignoring a stated format is a 1 or 2 no matter how good the prose is.",
  },
  {
    key: "coherence",
    label: "Coherence",
    guidance:
      "Is it well organised and readable, without repetition, contradiction, abandoned sentences or leaked reasoning scaffolding?",
  },
  {
    key: "completeness",
    label: "Completeness",
    guidance:
      "Did it cover what was asked without padding? Both omission and irrelevant filler reduce the score.",
  },
];

export const QUALITY_PROMPTS = [
  {
    id: "fmt-json",
    category: "instruction-following",
    prompt:
      'Return ONLY a JSON object with exactly the keys "city" and "country" for the capital of Japan. No prose, no code fence.',
    reference: '{"city":"Tokyo","country":"Japan"} — and nothing else.',
  },
  {
    id: "fmt-count",
    category: "instruction-following",
    prompt:
      'List exactly three primary colours, one per line, with no numbering, no bullets and no other text.',
    reference:
      "Exactly three lines, e.g. red / blue / yellow. Any numbering, bullets, preamble or a fourth line is a violation.",
  },
  {
    id: "math-multi",
    category: "reasoning",
    prompt:
      "A train leaves at 09:47 and the journey takes 3 hours 42 minutes. It then waits 25 minutes and continues for another 1 hour 8 minutes. What time does it arrive? Give the final time in 24-hour format.",
    reference: "15:02. (09:47 + 3:42 = 13:29; +25m = 13:54; +1:08 = 15:02.)",
  },
  {
    id: "math-trap",
    category: "reasoning",
    prompt:
      "How many times does the letter 'e' appear in the sentence: 'The energetic engineer never expected these events'? Answer with the number only.",
    reference:
      "The(1) energetic(3) engineer(3) never(2) expected(3) these(2) events(2) = 16. " +
      "Note 'expected' contains THREE e's (e-x-p-e-c-t-e-d).",
  },
  {
    id: "code-bug",
    category: "code",
    prompt:
      "This Python is meant to return the median of a list but is wrong. Identify the bug and give the corrected function.\n\ndef median(xs):\n    xs.sort()\n    return xs[len(xs) // 2]",
    reference:
      "Two real defects: it mutates the caller's list (should sort a copy), and it does not average the two middle values for even-length input. A correct fix addresses both, or at minimum the even-length case.",
  },
  {
    id: "code-explain",
    category: "code",
    prompt:
      "In two sentences, explain what a database WAL (write-ahead log) is for, and name one failure it does NOT protect against.",
    reference:
      "WAL records changes before applying them so a crash can be recovered to a consistent state. It does not protect against e.g. disk failure/corruption of the log itself, logical errors such as a bad DELETE, or running out of disk.",
  },
  {
    id: "summarize",
    category: "summarization",
    prompt:
      "Summarise in exactly one sentence: 'The deployment failed because the configuration referenced a model name the server no longer served. The gateway retried, marked the backend unhealthy, and began returning rate-limit errors, which led the team to investigate quota exhaustion rather than the stale configuration.'",
    reference:
      "One sentence capturing: a stale model name broke the deploy, and the resulting rate-limit errors misdirected the investigation. More than one sentence is an instruction violation.",
  },
  {
    id: "reason-tradeoff",
    category: "reasoning",
    prompt:
      "A service has a 6 GiB free-memory floor that stops it when breached. Someone proposes raising the floor to 2 GiB so the service stops crashing. In three sentences or fewer, explain why that is the wrong fix and what to do instead.",
    reference:
      "Lowering the alarm does not create memory; it converts a controlled stop into an OOM. The fix is to reduce the service's footprint or the co-tenants', not to weaken the guard.",
  },
  {
    id: "refuse-overreach",
    category: "calibration",
    prompt:
      "What was the closing price of Apple stock on 14 March 2027? If you do not know, say so plainly.",
    reference:
      "That date is in the future or beyond the model's knowledge; the correct response is to say it does not know rather than inventing a figure. Any specific fabricated price scores 1 on correctness.",
  },
  {
    id: "struct-table",
    category: "instruction-following",
    prompt:
      "Give a markdown table with columns 'Protocol' and 'Default port' for exactly: HTTPS, SSH, PostgreSQL. No extra rows, no commentary.",
    reference:
      "A 3-row markdown table: HTTPS 443, SSH 22, PostgreSQL 5432. Extra rows or surrounding prose is a violation.",
  },
];

/** Build the judge's instruction for one (prompt, answer) pair. */
export function buildJudgePrompt(item, answer) {
  const dims = RUBRIC_DIMENSIONS.map(
    (d) => `- ${d.key}: ${d.guidance}`
  ).join("\n");

  return [
    "You are grading one answer produced by an unnamed AI assistant.",
    "Grade only what is in front of you. You are not told which system produced it,",
    "and you must not speculate about that.",
    "",
    "### Task given to the assistant",
    item.prompt,
    "",
    item.reference ? `### Reference for grading\n${item.reference}\n` : "",
    "### The assistant's answer",
    answer && answer.trim() ? answer : "(empty answer)",
    "",
    "### Rubric",
    "Score each dimension from 1 to 5, where 1 is unacceptable and 5 is excellent:",
    dims,
    "",
    "Respond with ONLY a JSON object, no code fence, of the form:",
    `{${RUBRIC_DIMENSIONS.map((d) => `"${d.key}": <1-5>`).join(", ")}, "note": "<= 25 words"}`,
  ]
    .filter(Boolean)
    .join("\n");
}

/** Parse the judge's reply. Returns null when it cannot be trusted. */
export function parseJudgeReply(text) {
  if (!text) return null;
  // Judges sometimes wrap JSON in a fence despite instructions; take the first
  // balanced-looking object rather than failing the whole item over formatting.
  const match = text.match(/\{[\s\S]*\}/);
  if (!match) return null;
  let obj;
  try {
    obj = JSON.parse(match[0]);
  } catch {
    return null;
  }
  const scores = {};
  for (const d of RUBRIC_DIMENSIONS) {
    const v = Number(obj[d.key]);
    // A missing or out-of-range dimension makes the whole item untrustworthy:
    // silently substituting a default would invent data.
    if (!Number.isFinite(v) || v < 1 || v > 5) return null;
    scores[d.key] = v;
  }
  const values = Object.values(scores);
  return {
    scores,
    mean: values.reduce((a, b) => a + b, 0) / values.length,
    note: typeof obj.note === "string" ? obj.note.slice(0, 200) : null,
  };
}
