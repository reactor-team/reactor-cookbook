// Checks how Chase turns answers into movement and how it scores them. The answers here come from the
// ball's real place, so this says nothing about the model.
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { checkRun, describeSource, saveRun, visitThenSave } from "./chase-run.mjs";
import { Chase, drawChase, fits, Follower, GONE, LIFT, RADIUS, REACH, WIDE, type Aim, type Judged, type Run, type Sight } from "../src/chase.ts";

const sees = (offset: number): Aim => Math.abs(offset) > WIDE / 2 + RADIUS ? "wait" : Math.abs(offset) < RADIUS ? "fire" : offset < 0 ? "left" : "right";

/** Answers every `gap` ms about the picture from `delay` ms before, as a slower or faster model would. */
function follow(ball: (ms: number) => number, { delay = 300, gap = 270, ms = 12_000, start = 0 } = {}) {
  const follower = new Follower(), views: number[] = [];
  follower.reset(start);
  let view = start;
  for (let now = 0; now < ms; now += 10) {
    views.push(view);
    if (now % gap === 0 && now >= delay) {
      const then = (now - delay) / 10;
      follower.hear(sees(ball(now - delay) - views[then]), views[then], view);
    }
    view += Math.max(-19, Math.min(19, (follower.goal - view) * (1 - Math.exp(-.07))));
  }
  return views;
}

test("the view finds a ball that rests anywhere, and stays on it", () => {
  for (const delay of [200, 400, 700]) for (let at = -REACH; at <= REACH; at += 124) {
    const views = follow(() => at, { delay });
    assert.ok(views.slice(-100).every(view => Math.abs(view - at) < RADIUS * 1.6), `ball at ${at} with ${delay} ms: the view ends at ${views.at(-1)}`);
  }
});

test("a ball out of view is found from either side", () => {
  for (const [start, at] of [[REACH, -REACH], [-REACH, REACH], [0, REACH], [0, -REACH]]) {
    const views = follow(() => at, { start, ms: 15_000 });
    assert.ok(Math.abs(views.at(-1)! - at) < RADIUS * 1.6, `from ${start} to ${at}: ${views.at(-1)}`);
  }
});

test("a slow ball stays in view", () => {
  const views = follow(ms => Math.sin(ms / 3000) * 700, { ms: 30_000 });
  const lost = views.filter((view, at) => Math.abs(Math.sin(at * 10 / 3000) * 700 - view) > WIDE / 2).length;
  assert.ok(lost / views.length < .05, `out of view ${(lost / views.length * 100).toFixed(0)}% of the time`);
});

test("the score is fair at the edges and strict away from them", () => {
  for (const [choice, from, to, right] of [
    ["fire", 0, 0, true], ["fire", 70, 70, true], ["fire", 80, 80, false], ["fire", -80, -80, false], ["fire", 80, 200, false], ["fire", 60, 200, true], ["fire", 150, 150, false], ["fire", -150, 40, true],
    ["left", -200, -200, true], ["left", 200, 200, false], ["left", 0, 0, false], ["left", -60, -60, true],
    ["right", 200, 200, true], ["right", -200, -200, false], ["right", 700, 700, false], ["right", 540, 540, true], ["left", -540, -540, true], ["left", 540, 540, false],
    ["wait", 700, 700, true], ["wait", -700, -700, true], ["wait", 0, 0, false], ["wait", 300, 300, false],
    // Half of the ball shows at the edge of the picture, and a sliver of it further out.
    ["wait", 445, 445, false], ["wait", 480, 480, false], ["wait", -480, -480, false], ["wait", 550, 550, false], ["wait", -550, -550, false],
    // It was gone for part of the time that the tag was up.
    ["wait", 400, 600, true], ["wait", -600, -400, true], ["right", 400, 600, true],
  ] as [Aim, number, number, boolean][]) assert.equal(fits(choice, from, to), right, `${choice} from ${from} to ${to}`);
});

test("“Not in view” is right only when the drawing has none of the ball in it", () => {
  for (const speed of [0, 900, 1700]) for (let offset = -1300; offset <= 1300; offset += 4) for (const view of [0, 900]) {
    // The drawing is made with circles, so where they go says what shows.
    let x = 0, wide = 1, reach = 0;
    const stack: [number, number][] = [], nothing = () => {};
    drawChase({ save: () => stack.push([x, wide]), restore: () => { [x, wide] = stack.pop()!; },
      translate: (by: number) => { x += by; }, scale: (by: number) => { wide *= by; },
      arc: (_x: number, _y: number, radius: number) => { reach = Math.max(reach, radius * wide); middle = x; },
      createRadialGradient: () => ({ addColorStop: nothing }), fillRect: nothing, beginPath: nothing, fill: nothing, moveTo: nothing, lineTo: nothing, stroke: nothing,
    } as unknown as CanvasRenderingContext2D, { x: view + offset, y: 0, speed }, view, WIDE * 1.5);
    const shows = middle + reach > 0 && middle - reach < WIDE;
    assert.ok(reach >= RADIUS);
    if (shows) assert.equal(fits("wait", offset, offset), false, `${offset} at ${speed}: the ball shows from ${middle - reach} to ${middle + reach}`);
    if (Math.abs(offset) >= GONE) assert.ok(!shows && fits("wait", offset, offset), String(offset));
    // Some answer is right wherever the ball is.
    assert.ok((["left", "right", "fire", "wait"] as const).some(choice => fits(choice, offset, offset)), String(offset));
  }
});
let middle = 0;

test("the ball never leaves the middle by more than the crosshair can reach", () => {
  const chase = new Chase();
  chase.auto = false;
  chase.start(true);
  let most = 0;
  const run = (ticks: number) => { while (ticks--) { chase.source.tick!(16); most = Math.max(most, Math.abs(chase.state.y)); } };
  for (const vy of [260, -280, 700, -700, 5000]) { chase.throw(300, vy); run(200); }
  const { x, view } = chase.state;
  chase.press(WIDE / 2 + x - view, 257);
  chase.drag(WIDE / 2 + x - view, 500);
  run(60);
  assert.ok(most > LIFT * .7 && most <= LIFT, String(most));
  assert.ok(LIFT < RADIUS);
});

test("Pause holds everything, no answer counts, and Play goes on", () => {
  const chase = new Chase(), sight: Sight = { choice: "right", probability: 1, inference_ms: 1 };
  const run = (ticks: number) => { while (ticks--) chase.source.tick!(16); };
  chase.start(true);
  chase.throw(900, 200);
  chase.note(1);
  chase.hear(sight, 1);
  run(10);
  const moving = chase.state;
  assert.ok(moving.x > 50 && moving.view > 5);
  chase.rest();
  run(300);
  assert.deepEqual(chase.state, moving, "Something moved while paused");
  assert.equal(chase.hear(sight, 1), undefined, "An answer counted while paused");
  chase.auto = true;
  chase.wake();
  run(5);
  assert.ok(chase.state.x > moving.x, "The ball didn't go on");
  // A catch isn't timed across the pause.
  chase.note(2);
  assert.equal(chase.hear({ ...sight, choice: "fire" }, 2)!.caught, undefined);

  // The visitor can move the ball while it's paused, and that plays out without another throw.
  chase.rest();
  const held = chase.state;
  chase.throw(-900);
  assert.equal(chase.still, false);
  run(1200);
  const rested = chase.state;
  assert.ok(rested.x < held.x - 300);
  run(300);
  assert.ok(Math.abs(chase.state.x - rested.x) < 1, "It threw the ball by itself");
  // Started with nothing to move by itself, the ball is where the view is.
  chase.start(true);
  assert.equal(chase.state.x, chase.state.view);
});

test("answers count only for a picture that was sent, in a live session", () => {
  const chase = new Chase(), sight: Sight = { choice: "fire", probability: 1, inference_ms: 1 };
  chase.start(false);
  chase.note(1);
  assert.equal(chase.hear(sight, 1), undefined, "Without a session nothing is judged");
  chase.start(true);
  assert.equal(chase.hear(sight, 1), undefined, "A tag from before the session counted");
  chase.note(2);
  assert.equal(chase.hear(sight, 3), undefined);
  const first = chase.hear(sight, 2)!;
  assert.deepEqual([first.right, first.caught], [true, undefined], "A catch needs a throw");
  // An answer about a picture from before the throw isn't a catch.
  chase.throw(0);
  assert.equal(chase.hear(sight, 2)!.caught, undefined);
  chase.source.tick!(16);
  const later = performance.now() + 5;
  while (performance.now() < later);
  chase.note(4);
  assert.ok(chase.hear(sight, 4)!.caught! >= 5);
  chase.stop();
  assert.equal(chase.hear(sight, 4), undefined);
});

const heardAt = (at: number, frame: number, choice: Aim, from: number, to = from) =>
  ({ at, frame, choice, probability: .9, inference_ms: 100, right: fits(choice, from, to), elapsed: at - frame * 66, from, to });

test("a recorded run keeps the scores it got live, though its frames alone would give others", () => {
  // The ball goes onto the crosshair and back off it while one picture is up.
  const live = new Chase(), run: Run = { source: describeSource("test", "0.0.0"), frames: [], answers: [] };
  live.auto = false;
  live.start(true);
  const hold = (x: number, ticks: number) => { live.drag(WIDE / 2 + x, 257); while (ticks--) live.source.tick!(16); };
  const frame = () => run.frames.push([run.frames.length * 66, live.state.x, live.state.y, live.state.view]);
  live.press(WIDE / 2, 257);
  hold(110, 30);
  live.note(1);
  frame();
  hold(20, 3);
  hold(110, 30);
  live.note(2);
  frame();
  frame();
  // One right, though both frames have the ball off the crosshair, and one wrong.
  for (const [at, turn, choice] of [[100, 1, "fire"], [120, 2, "wait"]] as const) {
    const sight: Sight = { choice, probability: 1 / 3, inference_ms: 100 }, { right, elapsed, from, to } = live.hear(sight, turn)!;
    run.answers.push({ ...sight, right, elapsed, from, to, at, frame: turn - 1 });
  }
  const [near, far] = run.frames.map(([, x, , view]) => x - view);
  assert.ok(near > RADIUS && far > RADIUS && run.answers[0].from < RADIUS, String([near, far, run.answers[0].from]));
  assert.deepEqual([fits("fire", Math.min(near, far), Math.max(near, far)), run.answers.map(({ right }) => right)], [false, [true, false]]);

  const saved = JSON.parse(JSON.stringify(run)) as Run, chase = new Chase(), heard: Judged[] = [];
  checkRun(saved);
  chase.play(saved, (_, judged) => heard.push(judged));
  for (let ms = 0; ms < 130; ms += 10) chase.source.tick!(10);
  assert.deepEqual(heard, run.answers);
  chase.rest();
  const { x } = chase.state;
  for (let ms = 0; ms < 2000; ms += 16) chase.source.tick!(16);
  assert.deepEqual([chase.state.x, heard.length], [x, 2], "Pause holds a recording too");
});

test("a run is saved only after the whole visit and a confirmed close, and all at once", async () => {
  const folder = mkdtempSync(join(tmpdir(), "chase-run-")), file = join(folder, "chase-run.json");
  const run = { frames: [[0, 0, 0, 0], [66, 200, 0, 0]], answers: [heardAt(100, 0, "fire", 0), heardAt(150, 1, "wait", 200)] };
  const source = describeSource("B200", "0.7.0"), steps: string[] = [];
  const go = (visit: () => unknown, close: () => void = () => {}) => visitThenSave(async () => { steps.push("visit"); return visit(); },
    async () => { steps.push("close"); close(); }, async (got: unknown) => { steps.push("save"); await saveRun(file, source, got); });
  const fail = (words: string) => () => { throw new Error(words); };
  const { error } = console;
  console.error = () => {};
  try {
    await assert.rejects(go(fail("tour")), /^Error: tour$/);
    await assert.rejects(go(() => run, fail("not closed")), /^Error: not closed$/);
    await assert.rejects(go(fail("tour"), fail("not closed")), /^Error: tour$/, "The first failure must be the one that's reported");
    assert.deepEqual([steps.splice(0), readdirSync(folder)], [["visit", "close", "visit", "close", "visit", "close"], []]);
    // A score that doesn't follow from its bounds, an answer about no frame, or nothing at all.
    for (const broken of [{ ...run, answers: [{ ...run.answers[1], right: true }] }, { ...run, answers: [heardAt(100, 7, "fire", 0)] }, { ...run, answers: [] }]) {
      await assert.rejects(go(() => broken));
    }
    assert.deepEqual(readdirSync(folder), []);
    steps.length = 0;
    await go(() => run);
    assert.deepEqual([steps, readdirSync(folder)], [["visit", "close", "save"], ["chase-run.json"]]);
    const saved = JSON.parse(readFileSync(file, "utf8"));
    assert.deepEqual([saved.frames, saved.answers], [run.frames, run.answers], "The wrong answer must be kept");
    assert.match(saved.source.note, /typed in the GPU and model package version. The script didn't check them/);
    // A later failure leaves the last good one.
    await assert.rejects(go(() => run, fail("not closed")));
    assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), saved);
  } finally { console.error = error; rmSync(folder, { recursive: true }); }
  for (const [gpu, version] of [["", "0.7.0"], ["<b>", "0.7.0"], ["B200", "latest"], ["0.7.0", "B200"], ["B200", undefined]]) assert.throws(() => describeSource(gpu, version));
});

test("the recording on the page, if there is one, has scores that its own bounds give", { skip: !existsSync("src/chase-run.json") }, () => {
  const run = JSON.parse(readFileSync("src/chase-run.json", "utf8"));
  checkRun(run);
  assert.ok(run.source.note && !/test|mock|stand/i.test(run.source.gpu), "Only a real run may be on the page");
});

test("a recorded run plays every answer once, in order, with its own place and time", () => {
  const run: Run = { source: { model_package: "test", gpu: "test", recorded: "2026-01-01" },
    frames: Array.from({ length: 31 }, (_, at) => [at * 66, at * 20, 0, 0]),
    answers: [heardAt(300, 0, "fire", 0), heardAt(700, 6, "right", 120), heardAt(1100, 12, "left", 240), heardAt(1500, 18, "right", 360)] };
  const chase = new Chase(), heard: [Sight, Judged][] = [];
  let again = 0;
  chase.play(run, (sight, judged) => heard.push([sight, judged]), () => { again++; });
  for (let ms = 0; ms < 1900; ms += 16) chase.source.tick!(16);
  assert.deepEqual(heard.map(([sight]) => sight.choice), ["fire", "right", "left", "right"]);
  // The wrong one stays wrong.
  assert.deepEqual(heard.map(([, judged]) => judged.right), [true, true, false, true]);
  assert.deepEqual(heard.map(([, judged]) => judged.elapsed), run.answers.map(({ at, frame }) => at - run.frames[frame][0]));
  const { x } = chase.state;
  assert.ok(Math.abs(x - 1900 / 66 * 20) < 12, String(x));
  // Then it starts over, and says so before the first answer comes again.
  assert.equal(again, 0);
  for (let ms = 0; ms < 500; ms += 16) chase.source.tick!(16);
  assert.deepEqual([heard.length, again], [5, 1]);
  chase.auto = false;
  for (let ms = 0; ms < 1900; ms += 16) chase.source.tick!(16);
  assert.equal(heard.length, 5, "Pause holds the recording");
});
