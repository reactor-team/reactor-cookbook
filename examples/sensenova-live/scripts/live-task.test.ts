// Checks how one session moves between pictures and tasks. Nothing here talks to a model.
import assert from "node:assert/strict";
import { test } from "node:test";
import { LiveTask, type Job } from "../src/live-task.ts";
import { drawTag } from "../src/program.ts";
import type { Message } from "../src/video-query.ts";

const question = (text: string): Job => ({ kind: "video", command: "set_video_question", data: { question: text } });
/** The page waits out a whole window. Tests move the clock instead. */
const now = performance.now.bind(performance);
let ahead = 0;
performance.now = () => now() + ahead;
const skip = (ms: number) => { ahead += ms; };
const flush = () => new Promise(resolve => setTimeout(resolve, 5));

/** Each command waits until the test settles it, so late and lost replies can be tried. */
function setup(times = { command: 200, tag: 100 }) {
  const calls: { command: string; data: Record<string, unknown>; reply: (message?: Message) => void }[] = [];
  const seen: unknown[][] = [];
  const log = (name: string) => (...values: unknown[]) => { seen.push([name, ...values]); };
  let turn: number | undefined;
  const task = new LiveTask((command, data) => new Promise(reply => { calls.push({ command, data, reply }); }), {
    mark: next => { turn = next; }, onQuery: query => log("query")(query?.text), onUnknownQuery: log("unknown"),
    onVideo: (query, _, answer) => log("video")(query.text, answer.revision), onInspection: result => log("inspection")(result.choice), onAim: (result, tag) => log("aim")(result.choice, tag),
    onSettling: query => log("settling")(query.text), onItems: log("items"), onChecklist: result => log("checklist")(result.visible), onLost: log("lost"),
  }, times);
  task.receive({ type: "connection_info", data: { connection_id: 7 } });
  const look = (frame_turn = turn, choice = "pass") => task.receive({ type: "visual_decision",
    data: { task: "inspection", choice, probability: 1, inference_ms: 0, frame_turn } });
  const aim = (frame_turn: number | null | undefined = turn, choice = "fire", inference_ms = 0) => task.receive({ type: "visual_decision",
    data: { task: "arena", choice, probability: 1, inference_ms, frame_turn } });
  const video = (revision: number, text: string) => task.receive({ type: "state_update",
    data: { task: "video", question: text, option_descriptions: {}, window_seconds: 8, revision, source_id: 7, blocked_by: null } });
  const answer = (revision: number, duration_seconds = 7.5, inference_ms = 200) =>
    task.receive({ type: "video_decision", data: { revision, source_id: 7, duration_seconds, inference_ms } });
  const checked = (revision: number, items: string[], visible: string[]) =>
    task.receive({ type: "checklist_result", data: { items, visible, unclear: false, revision, inference_ms: 100 } });
  const given = (task_: string) => task.receive({ type: "state_update", data: { task: task_ } });
  const settle = async (message?: Message) => { calls.at(-1)!.reply(message); await flush(); };
  const taskSet = (name: string) => ({ type: "task_set", data: { task: name } });
  const accepted = (revision: number, text: string) => ({ type: "video_question_set", data: { revision, question: text, window_seconds: 8, connection_id: 7 } });
  /** Gets a job all the way to its first answer. */
  const run = async (job: Job, revision = 1) => {
    const started = task.start(job);
    await settle(taskSet("inspection"));
    look();
    await flush();
    if (job.kind === "video") {
      const text = job.data.question as string;
      video(revision, text);
      await settle(accepted(revision, text));
    } else if (job.kind === "checklist") {
      await settle(taskSet("packing"));
      await settle({ type: "checklist_set", data: { items: job.items, revision } });
    }
    assert.deepEqual(await started, { kind: "running" });
    skip(9000);
  };
  return { task, calls, seen, look, aim, video, answer, checked, given, settle, accepted, taskSet, run, turn: () => turn };
}

test("the question waits until the model has seen the new picture", async () => {
  const { task, calls, seen, look, video, answer, settle, taskSet, turn } = setup({ command: 1000, tag: 1000 });
  const started = task.start(question("A"));
  const first = turn();
  assert.ok(first);
  await settle(taskSet("inspection"));
  assert.equal(calls.length, 1, "The command's reply doesn't show which picture the model has");
  look(first + 1);
  await flush();
  assert.equal(calls.length, 1, "Another tag is another picture");
  look();
  await flush();
  assert.equal(turn(), undefined, "The tag must be off before the question");
  assert.equal(calls[1].command, "set_video_question");
  video(1, "A");
  await settle({ type: "video_question_set", data: { revision: 1, question: "A", window_seconds: 8 } });
  assert.deepEqual(await started, { kind: "running" });
  skip(9000);
  answer(1);
  assert.deepEqual(seen, [["query", "A"], ["video", "A", 1]]);
});

test("video answers wait for a whole window after a change, and only then", async () => {
  const { task, seen, video, answer, run, settle, accepted } = setup({ command: 1000, tag: 1000 });
  await run(question("A"));
  skip(-9000);
  const last = () => seen.at(-1);
  answer(1, 2);
  assert.deepEqual(last(), ["settling", "A"]);
  // The model's own length isn't enough: an old frame could be the first one in it.
  skip(8200);
  answer(1);
  assert.deepEqual(last(), ["settling", "A"], "The oldest frame could still be from before the change");
  // Nor is the time alone, if little of the new picture came in.
  skip(800);
  answer(1, 3);
  assert.deepEqual(last(), ["settling", "A"]);
  // An answer is as old as the frames behind it, so its own time counts.
  answer(1, 7.5, 700);
  assert.deepEqual(last(), ["settling", "A"]);
  answer(1);
  assert.deepEqual(last(), ["video", "A", 1]);

  // Another question about the same picture needs no wait.
  const asked = task.ask("set_video_question", { question: "B" });
  video(2, "B");
  await settle(accepted(2, "B"));
  await asked;
  answer(2, 1);
  assert.deepEqual(last(), ["video", "B", 2]);
  answer(1);
  assert.deepEqual(last(), ["video", "B", 2], "A late answer to the last question showed");

  // Another connection's video may have filled the window, so this page's starts over.
  const from = (source_id: number) => task.receive({ type: "state_update",
    data: { task: "video", question: "B", option_descriptions: {}, window_seconds: 8, revision: 2, source_id, blocked_by: null } });
  from(8);
  const before = seen.length;
  answer(2);
  assert.equal(seen.length, before);
  from(7);
  answer(2);
  assert.deepEqual(last(), ["settling", "B"]);
});

test("answers stop at once on a change, and an earlier start gives way", async () => {
  const { task, calls, seen, look, video, answer, taskSet, turn } = setup({ command: 1000, tag: 1000 });
  const first = task.start(question("A"));
  const second = task.start({ kind: "inspection" });
  assert.deepEqual([calls.length, calls[1].command], [2, "set_task"]);
  calls[0].reply(taskSet("inspection"));
  assert.deepEqual(await first, { kind: "replaced" });
  // The model can still be saying what it had before it took the command.
  video(1, "A");
  answer(1);
  assert.deepEqual(seen, [], "Nothing about the last task may show");
  calls[1].reply(taskSet("inspection"));
  look();
  assert.deepEqual(await second, { kind: "running" });
  look();
  assert.deepEqual(seen.at(-1), ["inspection", "pass"]);
  const before = seen.length;
  const last = turn();
  const looked = task.look();
  look(last);
  assert.equal(seen.length, before, "The last carton's answer counted for the new one");
  look();
  assert.equal(seen.length, before + 1);
  assert.deepEqual(await looked, { kind: "running" });
  task.idle();
  look();
  assert.equal(seen.length, before + 1, "An idle task passed on an answer");
});

test("nothing goes on without the tag, even if the model took the task", async () => {
  for (const job of [question("A"), { kind: "inspection" }, { kind: "checklist", items: ["Mug"] }] as Job[]) {
    const { task, calls, seen, look, video, answer, checked, settle, taskSet, turn } = setup();
    const started = task.start(job);
    const wanted = turn()!;
    await settle(taskSet("inspection"));
    look(wanted + 1);
    const outcome = await started;
    assert.equal(outcome.kind, "failed", job.kind);
    assert.match((outcome as { reason: string }).reason, /didn’t confirm that it saw the new picture/);
    assert.equal(calls.length, 1, "A command went out without proof that the new picture arrived");
    // The tag is too late now, and so is anything else.
    look(wanted);
    video(1, "A");
    skip(9000);
    answer(1);
    checked(1, ["Mug"], ["Mug"]);
    await flush();
    assert.deepEqual([calls.length, seen], [1, []], job.kind);
  }

  // The next carton needs its own tag too, and the last one to be chosen decides.
  const { task, seen, look, run, turn } = setup();
  await run({ kind: "inspection" });
  const first = task.look(), second = task.look();
  look();
  assert.deepEqual([(await first).kind, (await second).kind], ["replaced", "running"]);
  const old = turn();
  const third = task.look();
  look(old);
  assert.equal((await third).kind, "failed");
  const before = seen.length;
  look(old! + 1);
  assert.equal(seen.length, before);

  const dead = setup();
  assert.equal((await dead.task.start(question("A"))).kind, "failed");
  assert.equal(dead.calls.length, 1, "A question went out though nothing showed that the model was listening");
});

test("a refusal gives the model's own reason", async () => {
  const { task, calls, settle } = setup();
  const started = task.start({ kind: "inspection" });
  task.fail({ code: "no_active_session", message: "command 'set_task' failed (no_active_session): Start a session first." });
  await settle();
  assert.deepEqual(await started, { kind: "failed", reason: "Start a session first." });
  assert.equal(calls.length, 1);
});

test("a checklist follows the revision the model accepted", async () => {
  const { task, calls, seen, look, checked: result, settle, taskSet } = setup({ command: 1000, tag: 1000 });
  const started = task.start({ kind: "checklist", items: ["Mug"] });
  await settle(taskSet("inspection"));
  look();
  await flush();
  assert.deepEqual(calls[1].data, { task: "packing" });
  await settle(taskSet("packing"));
  // The model still has the list from an earlier visit, and may check it before the new one lands.
  result(4, ["Keys"], ["Keys"]);
  assert.deepEqual(seen, []);
  await settle({ type: "checklist_set", data: { items: ["Mug"], revision: 5 } });
  assert.deepEqual(await started, { kind: "running" });
  result(5, ["Mug"], ["Mug"]);
  assert.deepEqual(seen, [["items", ["Mug"]]], "This frame could be from before the change");
  skip(1200);
  result(4, ["Keys"], ["Keys"]);
  result(5, ["Mug"], ["Mug"]);
  assert.deepEqual(seen, [["items", ["Mug"]], ["checklist", ["Mug"]]]);
});

test("each arena answer is about the picture that carried its tag", async () => {
  const { task, calls, seen, look, aim, given, settle, taskSet, turn } = setup();
  const started = task.start({ kind: "arena" }), first = turn()!;
  assert.deepEqual([calls[0].command, calls[0].data], ["set_task", { task: "arena" }]);
  await settle(taskSet("arena"));
  // The picture goes on moving, so by the time an answer comes, it's about an earlier tag.
  for (let picture = 0; picture < 5; picture++) task.advance();
  assert.equal(turn(), first + 5);
  look(first);
  assert.deepEqual(seen, [], "An answer from another task counted");
  aim(first, "left");
  aim(first + 3, "right");
  assert.deepEqual(await started, { kind: "running" });
  assert.deepEqual(seen.splice(0), [["aim", "left", first], ["aim", "right", first + 3]]);
  aim(first + 9);
  aim(0);
  aim(null);
  assert.deepEqual(seen, [], "An answer about no picture of this page's counted");
  skip(1600);
  aim(first + 5);
  assert.deepEqual(seen, [], "An answer about a picture from long ago counted");
  // Another task ends it, and nothing late gets in.
  given("arena");
  assert.deepEqual(seen, []);
  given("inspection");
  aim();
  assert.deepEqual(seen.splice(0), [["lost"]]);
  const before = turn();
  task.advance();
  assert.equal(turn(), before, "A task that's over went on drawing tags");
});

test("a picture counts once, in order, and not before the model could have answered", async () => {
  const { task, seen, look, aim, settle, taskSet, turn } = setup();
  const started = task.start({ kind: "arena" }), first = turn()!;
  await settle(taskSet("arena"));
  for (let picture = 0; picture < 4; picture++) task.advance();
  aim(first + 2, "left");
  aim(first + 2, "left");
  aim(first + 1, "right");
  assert.deepEqual(await started, { kind: "running" });
  assert.deepEqual(seen.splice(0), [["aim", "left", first + 2]], "A repeated or older answer counted");
  aim(first + 4, "wait", 140);
  assert.deepEqual(seen, [], "An answer counted though its picture is newer than the model's work on it");
  skip(150);
  aim(first + 4, "wait", 140);
  assert.deepEqual(seen.splice(0), [["aim", "wait", first + 4]], "Turning one down must not turn down the real one");

  // The same goes for a box, whose tag stays up.
  const boxes = task.start({ kind: "inspection" });
  await settle(taskSet("inspection"));
  const early = () => task.receive({ type: "visual_decision", data: { task: "inspection", choice: "pass", probability: 1, inference_ms: 170, frame_turn: turn() } });
  early();
  assert.deepEqual(seen, []);
  skip(180);
  early();
  assert.deepEqual(await boxes, { kind: "running" });
  assert.deepEqual(seen.splice(0), [["inspection", "pass"]]);
  look();
  assert.equal(seen.length, 1);
});

test("numbers run out rather than come round again while nothing is answered", async () => {
  const { task, seen, aim, settle, taskSet, turn } = setup();
  const next = (from: number, by: number) => (from + by - 1) % 255 + 1;
  const started = task.start({ kind: "arena" });
  await settle(taskSet("arena"));
  aim();
  await started;
  seen.length = 0;
  const answered = turn()!;
  for (let picture = 0; picture < 600; picture++) task.advance();
  assert.equal(turn(), next(answered, 127), "Tags went on though nothing was answered");

  // Trying again, or going to another demo and back, doesn't free any.
  task.idle();
  const again = task.start({ kind: "arena" }), held = turn()!;
  for (let picture = 0; picture < 600; picture++) task.advance();
  assert.deepEqual([held, turn()], [next(answered, 128), held]);
  // The answers that were on their way are about the job before, and stay out.
  for (let back = 1; back < 128; back++) aim(next(answered, back));
  assert.deepEqual([seen, turn()], [[], held]);
  // One about the picture that's up shows that the model is back. It's old by now, so it only does that.
  skip(5000);
  aim();
  await settle(taskSet("arena"));
  assert.deepEqual([await again, seen], [{ kind: "running" }, []]);
  task.advance();
  assert.equal(turn(), next(held, 1), "Tags didn't go on after an answer");
  aim(turn(), "left");
  assert.deepEqual(seen, [["aim", "left", next(held, 1)]]);
});

test("known limit: a very late answer that also comes out of order passes for one about a newer picture", async () => {
  // The page and the docs say so. If this fails because it can't happen any more, change them too.
  const { task, seen, aim, settle, taskSet, turn } = setup();
  const started = task.start({ kind: "arena" }), first = turn()!;
  await settle(taskSet("arena"));
  aim(first, "left");
  await started;
  // The model answers every picture but one, and that answer is held up while newer ones get through.
  task.advance();
  const held = turn()!;
  for (let picture = 1; picture <= 255; picture++) {
    skip(70);
    task.advance();
    if (picture < 255) aim(turn(), "left");
  }
  assert.equal(turn(), held);
  skip(200);
  seen.length = 0;
  aim(held, "fire", 140);
  assert.deepEqual(seen, [["aim", "fire", held]]);
});

test("whatever the delay, no answer is taken for one about a later picture while they come in order", async () => {
  // The model looks at the newest picture four times a second, and its messages stay in order. The
  // connection holds them up for anything from nothing to 40 seconds, around the 17 in which 255
  // pictures go by.
  for (const stall of [0, 700, 5000, 15_000, 16_500, 17_000, 17_500, 18_000, 18_500, 19_000, 34_000, 35_000, 40_000]) {
    const { task, seen, aim, settle, taskSet, turn } = setup({ command: 1e6, tag: 1e6 });
    void task.start({ kind: "arena" });
    await settle(taskSet("arena"));
    const pictures = [turn()!], waiting: { due: number; picture: number }[] = [];
    let shown = 0, late = 0;
    for (let ms = 0; ms < 75_000; ms += 10) {
      if (ms % 70 === 0) {
        const before = turn();
        task.advance();
        if (turn() !== before) pictures.push(turn()!);
      }
      if (ms % 250 === 0) {
        const held = ms >= 5000 && ms < 5000 + stall ? 5000 + stall : ms;
        waiting.push({ due: held + 200, picture: pictures.length - 1 });
      }
      while (waiting[0]?.due <= ms) {
        const { picture } = waiting.shift()!;
        seen.length = 0;
        aim(pictures[picture], "fire", 140);
        if (!seen.length) { late++; continue; }
        shown++;
        assert.equal(pictures.lastIndexOf(pictures[picture]), picture, `After ${stall} ms, an answer about picture ${picture} was taken for a later one`);
      }
      skip(10);
    }
    assert.ok(shown > (70_000 - stall) / 250 * .9, `After ${stall} ms, only ${shown} answers showed and ${late} didn't`);
  }
});

test("a deployment that refuses arena, or never sees the tag, says so", async () => {
  const { task, settle, taskSet, turn } = setup();
  const refused = task.start({ kind: "arena" });
  task.fail({ code: "invalid_task", message: "command 'set_task' failed (invalid_task): Unknown task." });
  await settle();
  assert.deepEqual(await refused, { kind: "failed", reason: "Unknown task." });
  const unseen = task.start({ kind: "arena" });
  await settle(taskSet("arena"));
  const result = await unseen;
  assert.ok(result.kind === "failed" && result.reason.includes("didn’t confirm that it saw the new picture"));
  assert.equal(turn(), undefined);
});

test("a job that's lost is over before the page hears of it", async () => {
  const jobs: { job: Job; other: string; late: (tools: ReturnType<typeof setup>) => void }[] = [
    { job: { kind: "inspection" }, other: "packing", late: ({ look }) => look() },
    { job: { kind: "checklist", items: ["Mug"] }, other: "inspection", late: ({ checked }) => { checked(1, ["Mug"], ["Mug"]); checked(2, ["Keys"], ["Keys"]); } },
    { job: question("A"), other: "packing", late: ({ answer, video }) => { answer(1); video(1, "A"); answer(1); } },
  ];
  for (const { job, other, late } of jobs) {
    const tools = setup({ command: 1000, tag: 1000 });
    const { task, seen, calls, given, run, turn, settle, taskSet, look } = tools;
    await run(job);
    late(tools);
    assert.ok(seen.some(([name]) => name === { inspection: "inspection", checklist: "checklist", video: "video" }[job.kind]), "The answer doesn't show before");
    const tag = turn();
    seen.length = 0;
    given(other);
    assert.deepEqual(seen, [["lost"]], job.kind);
    assert.equal(turn(), undefined);
    if (job.kind === "inspection") look(tag);
    late(tools);
    given(other);
    assert.deepEqual(seen, [["lost"]], `A late answer followed the news that the ${job.kind} job was lost`);

    // Trying again is a whole new start, tag first.
    const sent = calls.length;
    const again = task.start(job);
    late(tools);
    assert.ok(job.kind === "inspection" || seen.length === 1);
    assert.deepEqual([calls.length, calls.at(-1)!.data], [sent + 1, { task: "inspection" }]);
    task.idle();
    await settle(taskSet("inspection"));
    assert.deepEqual(await again, { kind: "replaced" });
  }
});

test("a question this page never sent ends the job, and its answers stay out", async () => {
  const { seen, video, answer, run } = setup({ command: 1000, tag: 1000 });
  await run(question("A"));
  answer(1);
  seen.length = 0;
  answer(8);
  assert.deepEqual(seen, [["unknown"]]);
  answer(8);
  answer(1);
  video(8, "Someone else's");
  skip(9000);
  answer(8);
  assert.deepEqual(seen, [["unknown"]]);
});

test("a change lost halfway stops there", async () => {
  const { task, calls, seen, look, video, given, settle, accepted, taskSet } = setup({ command: 1000, tag: 1000 });
  const started = task.start(question("A"));
  await settle(taskSet("inspection"));
  look();
  await flush();
  video(1, "A");
  given("packing");
  await settle(accepted(1, "A"));
  assert.deepEqual(await started, { kind: "replaced" });
  assert.deepEqual([calls.length, seen], [2, [["query", "A"], ["lost"]]]);
});

test("after a reconnection, answers need the new tag, the new connection and a new window", async () => {
  const { task, seen, answer, run, settle, taskSet, look, accepted } = setup({ command: 1000, tag: 1000 });
  await run(question("A"));
  answer(1);
  seen.length = 0;
  task.idle(); // The page does this when the connection drops.
  answer(1);
  task.receive({ type: "connection_info", data: { connection_id: 9 } });
  const started = task.start(question("A"));
  answer(1);
  assert.deepEqual(seen, []);
  await settle(taskSet("inspection"));
  task.receive({ type: "state_update", data: { task: "inspection" } });
  look();
  await flush();
  task.receive({ type: "state_update", data: { task: "video", question: "A", option_descriptions: {}, window_seconds: 8, revision: 2, source_id: 9, blocked_by: null } });
  await settle({ ...accepted(2, "A"), data: { ...accepted(2, "A").data, connection_id: 9 } });
  assert.deepEqual(await started, { kind: "running" });
  const from = (source_id: number) => task.receive({ type: "video_decision", data: { revision: 2, source_id, duration_seconds: 7.5, inference_ms: 200 } });
  from(9);
  assert.deepEqual(seen.at(-1), ["settling", "A"]);
  skip(9000);
  const before = seen.length;
  from(7);
  assert.equal(seen.length, before, "The old connection's answer showed");
  from(9);
  assert.deepEqual(seen.at(-1), ["video", "A", 2]);
});

/** The package's own reading of the tag, in models/sensenova-decision-4b. */
function readTag(pixel: (x: number, y: number) => number[], width: number, height: number) {
  const row = Math.floor(328 * height / 336);
  const [red, green, blue] = pixel(Math.floor(8 * width / 448), row);
  if (red < 170 || green > 110 || blue < 170) return undefined;
  let turn = 0;
  for (let bit = 0; bit < 8; bit++) {
    const color = pixel(Math.floor((24 + 16 * bit) * width / 448), row);
    if (Math.min(...color) >= 170) turn |= 1 << bit;
    else if (Math.max(...color) > 90) return undefined;
  }
  return turn;
}

test("the model's sample points read back every tag at every size sent", () => {
  for (const [width, height] of [[960, 540], [448, 336], [768, 432], [640, 480], [640, 360], [360, 640], [480, 640]]) {
    for (let turn = 1; turn <= 255; turn++) {
      const squares: [string, number, number, number, number][] = [];
      const ctx = { fillStyle: "", fillRect(x: number, y: number, w: number, h: number) { squares.push([this.fillStyle, x, y, w, h]); } };
      drawTag(ctx, width, height, turn);
      const pixel = (x: number, y: number) => {
        const color = squares.findLast(([, left, top, w, h]) => x >= left && x < left + w && y >= top && y < top + h)?.[0] ?? "#808080";
        return [1, 3, 5].map(at => parseInt(color.slice(at, at + 2), 16));
      };
      assert.equal(readTag(pixel, width, height), turn, `${turn} at ${width} by ${height}`);
    }
  }
});
