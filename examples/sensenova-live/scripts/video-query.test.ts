import assert from "node:assert/strict";
import { test } from "node:test";
import { VideoQuery, type Message } from "../src/video-query.ts";

const QUESTION = { question: "Which way?", options: "left\nright", window_seconds: 8 };
/** Connection ids: this page's, and another client's in the same session. */
const ME = 5001;
const OTHER = 5002;

/** A page on a stand-in for the SDK. Each call waits until the test settles it. */
function page(timeoutMs = 1000) {
  const calls: ((reply?: Message) => void)[] = [];
  const shown: string[] = [];
  const query = new VideoQuery(
    () => new Promise(resolve => calls.push(resolve)),
    {
      onQuery: active => shown.push(active ? `query ${active.revision}${active.camera === "waiting" ? "" : ` ${active.camera}`}` : "none"),
      onAnswer: (active, _type, answer) => shown.push(`answer ${answer.revision} to ${active.text}`),
      onUnknownQuery: () => shown.push("unknown"),
    },
    timeoutMs,
  );
  const accepted = (revision: number, question = `Q${revision}`) => ({
    question, options: ["a"], option_descriptions: { a: "the first" }, window_seconds: 8, revision,
  });
  return {
    query,
    /** What the page showed since the last look. */
    seen: () => shown.splice(0),
    ask: () => query.ask("set_video_question", QUESTION),
    state: (revision: number, more = {}) =>
      query.receive({ type: "state_update", data: { task: "video", ...accepted(revision), ...more } }),
    answer: (revision: number, source_id = ME) =>
      query.receive({ type: "video_decision", data: { revision, source_id } }),
    reply: (call: number, revision: number, connection_id: number | null = ME) =>
      calls[call]({ type: "video_question_set", data: { ...accepted(revision), connection_id } }),
    /** The SDK emits the error, then resolves the call with nothing. */
    fail: (call: number, code: string, message = code) => {
      query.fail({ code, message });
      calls[call]();
    },
    async start() {
      const asked = this.ask();
      this.state(1);
      this.reply(0, 1);
      assert.deepEqual(await asked, { kind: "accepted" });
      assert.deepEqual(this.seen(), ["query 1"]);
    },
  };
}

test("a refused update keeps showing answers to the question the model still has", async () => {
  const live = page();
  await live.start();
  const asked = live.ask();
  live.answer(1);
  live.fail(1, "invalid_options", "command 'set_video_question' failed (invalid_options): Enter two answers.");
  assert.deepEqual(await asked, { kind: "refused", reason: "Enter two answers." });
  live.answer(1);
  assert.deepEqual(live.seen(), ["answer 1 to Q1", "answer 1 to Q1"]);
});

test("an accepted update drops late answers to the old question", async () => {
  const live = page();
  await live.start();
  const asked = live.ask();
  live.state(2);
  live.answer(1);
  live.reply(1, 2);
  assert.deepEqual(await asked, { kind: "accepted" });
  live.answer(1);
  live.answer(2);
  assert.deepEqual(live.seen(), ["query 2", "answer 2 to Q2"]);
  assert.deepEqual(live.query.active?.meanings, { a: "the first" });
});

test("a reply is enough when the broadcast is missing", async () => {
  const live = page();
  const asked = live.ask();
  live.reply(0, 1);
  assert.deepEqual(await asked, { kind: "accepted" });
  live.answer(1);
  assert.deepEqual(live.seen(), ["query 1", "answer 1 to Q1"]);
});

for (const code of ["REQUEST_TIMEOUT", "DISCONNECTED", "a_code_from_a_later_model"]) {
  test(`${code} doesn't count as a refusal`, async () => {
    const live = page();
    await live.start();
    const asked = live.ask();
    live.fail(1, code, "No reply.");
    assert.deepEqual(await asked, { kind: "unconfirmed", reason: "No reply." });
    live.answer(1);
    // The model took the question after all.
    live.state(2);
    live.answer(2);
    assert.deepEqual(live.seen(), ["answer 1 to Q1", "query 2", "answer 2 to Q2"]);
  });
}

test("a call that never settles times out, and its late reply still counts", async () => {
  const live = page(5);
  await live.start();
  assert.deepEqual(await live.ask(), { kind: "unconfirmed" });
  live.answer(1);
  live.reply(1, 2);
  await Promise.resolve();
  live.answer(1);
  live.answer(2);
  assert.deepEqual(live.seen(), ["answer 1 to Q1", "query 2", "answer 2 to Q2"]);
});

test("overlapping updates end on the newest one, whatever order the replies come in", async () => {
  const live = page();
  await live.start();
  const [first, second] = [live.ask(), live.ask()];
  live.reply(2, 3);
  live.reply(1, 2);
  assert.deepEqual([await first, await second], [{ kind: "accepted" }, { kind: "accepted" }]);
  live.state(2);
  live.answer(2);
  live.answer(3);
  assert.deepEqual(live.seen(), ["query 3", "answer 3 to Q3"]);
});

test("each of two overlapping failures goes to its own call", async () => {
  const live = page();
  await live.start();
  const [first, second] = [live.ask(), live.ask()];
  live.fail(2, "invalid_question", "No.");
  live.fail(1, "REQUEST_TIMEOUT", "No reply.");
  assert.deepEqual(await second, { kind: "refused", reason: "No." });
  assert.deepEqual(await first, { kind: "unconfirmed", reason: "No reply." });
});

test("a late refusal of a timed-out call isn't blamed on the next one", async () => {
  const live = page(5);
  await live.start();
  await live.ask();
  const next = live.ask();
  live.fail(1, "invalid_question");
  live.reply(2, 2);
  assert.deepEqual(await next, { kind: "accepted" });
  const last = live.ask();
  live.fail(3, "REQUEST_TIMEOUT", "No reply.");
  assert.deepEqual(await last, { kind: "unconfirmed", reason: "No reply." });
});

test("asking the active question again leaves its answers on the page", async () => {
  const live = page();
  await live.start();
  const asked = live.ask();
  live.state(1);
  live.reply(1, 1);
  assert.deepEqual(await asked, { kind: "accepted" });
  assert.deepEqual(live.seen(), []);
});

test("another client's question replaces this one, and another task ends it", async () => {
  const live = page();
  await live.start();
  live.state(2);
  live.query.receive({ type: "state_update", data: { task: "packing" } });
  live.answer(2);
  assert.deepEqual(live.seen(), ["query 2", "none"]);
  live.state(3);
  assert.deepEqual(live.seen(), ["query 3"]);
});

test("answers to a question this page never heard of are reported, not shown", async () => {
  const live = page();
  await live.start();
  live.answer(2);
  assert.deepEqual(live.seen(), ["unknown"]);
  // Asking for that question again returns its revision.
  const asked = live.ask();
  live.reply(1, 2);
  await asked;
  live.answer(2);
  assert.deepEqual(live.seen(), ["query 2", "answer 2 to Q2"]);
});

test("a camera without a known sender is reported until the model can answer again", async () => {
  const live = page();
  await live.start();
  live.state(1, { blocked_by: "unknown_sender" });
  live.state(1, { source_id: ME });
  live.answer(1);
  assert.deepEqual(live.seen(), ["query 1 unknown", "query 1 mine", "answer 1 to Q1"]);
});

test("only answers from this page's connection are shown, before and after the model names a new one", async () => {
  const live = page();
  await live.start();
  live.state(1, { source_id: OTHER });
  live.answer(1, OTHER);
  // This page's camera has taken over. The last answer about the other one is already on its way, and
  // the revision and the latest state_update both still match it.
  live.answer(1, OTHER);
  live.state(1, { source_id: ME });
  live.answer(1, OTHER);
  live.answer(1);
  // Now the other camera takes over again.
  live.state(1, { source_id: OTHER });
  live.answer(1, OTHER);
  assert.deepEqual(live.seen(), ["query 1 other", "query 1 mine", "answer 1 to Q1", "query 1 other"]);
});

test("the id sent on connect is enough without one in the reply", async () => {
  const live = page();
  live.query.receive({ type: "connection_info", data: { connection_id: ME } });
  const asked = live.ask();
  live.reply(0, 1, null);
  await asked;
  live.state(1, { source_id: ME });
  live.answer(1);
  assert.deepEqual(live.seen(), ["query 1", "query 1 mine", "answer 1 to Q1"]);
});

for (const from of ["connection_info", "reply"]) {
  test(`an id learned from ${from} after the source still lets the next source clear the answers`, async () => {
    const live = page();
    const asked = live.ask();
    live.state(1, { source_id: ME });
    if (from === "reply") live.reply(0, 1);
    else live.query.receive({ type: "connection_info", data: { connection_id: ME } });
    await Promise.resolve();
    live.answer(1);
    live.state(1, { source_id: OTHER });
    assert.deepEqual(live.seen(), ["query 1 other", "query 1 mine", "answer 1 to Q1", "query 1 other"]);
    if (from !== "reply") live.reply(0, 1);
    assert.deepEqual(await asked, { kind: "accepted" });
    assert.deepEqual(live.seen(), []);
  });
}

test("a source that changes before the id is known isn't forgotten", async () => {
  const live = page();
  live.state(1, { source_id: OTHER });
  live.state(1, { source_id: ME });
  live.query.receive({ type: "connection_info", data: { connection_id: ME } });
  assert.deepEqual(live.seen(), ["query 1 other", "query 1 mine"]);
  assert.equal(live.query.active?.camera, "mine");
});

test("a late reply to a timed-out call can bring the id, and keeps the newer question", async () => {
  const live = page(5);
  const asked = live.ask();
  live.state(2, { source_id: ME });
  assert.deepEqual(await asked, { kind: "unconfirmed" });
  live.reply(0, 1);
  await Promise.resolve();
  live.answer(2);
  live.state(2, { source_id: OTHER });
  assert.deepEqual(live.seen(), ["query 2 other", "query 2 mine", "answer 2 to Q2", "query 2 other"]);
});

test("a changed id clears the answers shown under the old one", async () => {
  const live = page();
  await live.start();
  live.answer(1);
  live.query.receive({ type: "connection_info", data: { connection_id: OTHER } });
  live.answer(1);
  // Hearing the same id again changes nothing.
  live.query.receive({ type: "connection_info", data: { connection_id: OTHER } });
  live.answer(1, OTHER);
  assert.deepEqual(live.seen(), ["answer 1 to Q1", "query 1", "answer 1 to Q1"]);
});

for (const [name, state] of [["another source", { source_id: OTHER }], ["no known source", { blocked_by: "unknown_sender" }]] as const) {
  test(`this page's own late answer isn't shown once the model reports ${name}`, async () => {
    const live = page();
    await live.start();
    live.state(1, { source_id: ME });
    live.state(1, state);
    live.seen();
    live.answer(1);
    assert.deepEqual(live.seen(), []);
  });
}

test("a page that doesn't know its own id shows no answers", async () => {
  const live = page();
  const asked = live.ask();
  live.reply(0, 1, null);
  await asked;
  live.state(1, { source_id: OTHER });
  live.answer(1, OTHER);
  live.query.receive({ type: "video_decision", data: { revision: 1, source_id: null } });
  assert.deepEqual(live.seen(), ["query 1", "query 1 other"]);
});

test("answers to a newer unknown question end the old one until the model says what it is", async () => {
  const live = page();
  await live.start();
  live.answer(1);
  live.answer(5);
  assert.equal(live.query.active, undefined);
  live.answer(1); // Late, from the question that's over.
  live.state(1); // So is this.
  live.answer(5); // Still unnamed, and already reported.
  assert.deepEqual(live.seen(), ["answer 1 to Q1", "unknown"]);
  live.state(5);
  live.answer(1);
  live.answer(5);
  assert.deepEqual(live.seen(), ["query 5", "answer 5 to Q5"]);
});

test("a reply can name an unknown question when the broadcast is missing", async () => {
  const live = page();
  await live.start();
  const asked = live.ask();
  live.answer(2);
  live.reply(1, 2);
  assert.deepEqual(await asked, { kind: "accepted" });
  live.answer(2);
  assert.deepEqual(live.seen(), ["unknown", "query 2", "answer 2 to Q2"]);
});

test("a reply for a question that another task ended doesn't bring it back", async () => {
  const live = page();
  await live.start();
  const asked = live.ask();
  live.answer(2);
  live.query.receive({ type: "state_update", data: { task: "packing", revision: 1 } });
  live.reply(1, 2);
  assert.deepEqual(await asked, { kind: "accepted" });
  live.answer(2);
  assert.deepEqual(live.seen(), ["unknown", "none"]);
});

test("a refusal and a timeout after an unknown question leave it unknown", async () => {
  const live = page(5);
  await live.start();
  live.answer(5);
  const refused = live.ask();
  live.fail(1, "invalid_question");
  assert.equal((await refused).kind, "refused");
  assert.equal((await live.ask()).kind, "unconfirmed");
  live.answer(1);
  assert.deepEqual(live.seen(), ["unknown"]);
  live.reply(2, 6);
  await new Promise(resolve => setImmediate(resolve));
  live.answer(6);
  assert.deepEqual(live.seen(), ["query 6", "answer 6 to Q6"]);
});
