// Checks how Chase turns answers into movement and how it scores them. The answers here come from the
// ball's real place, so this says nothing about the model.
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { checkRun, describeSource, saveRun, visitThenSave } from "./chase-run.mjs";
import { Chase, fits, Follower, RADIUS, REACH, WIDE, type Aim, type Judged, type Run, type Sight } from "../src/chase.ts";

const sees = (offset: number): Aim => Math.abs(offset) < RADIUS * .8 ? "fire" : offset < 0 ? "left" : "right";

/** Answers every `gap` ms about the picture from `delay` ms before, as a slower or faster model would. */
function follow(ball: (ms: number) => number, { delay = 300, gap = 270, ms = 12_000, start = 0 } = {}) {
  const follower = new Follower(), places: number[] = [];
  follower.reset(start, 0);
  for (let now = 0; now < ms; now += 10) {
    places.push(follower.x);
    if (now % gap === 0 && now >= delay) {
      const then = (now - delay) / 10;
      follower.hear(sees(ball(now - delay) - places[then]), places[then], now - delay);
    }
    follower.move(.01, now);
  }
  return places;
}

test("the crosshair finds a ball that rests anywhere, and holds still on it", () => {
  for (const delay of [200, 400, 700]) for (const start of [-REACH, 0, REACH]) for (let at = -REACH; at <= REACH; at += 19) {
    const places = follow(() => at, { delay, start }).slice(-200), where = `ball at ${at} from ${start} with ${delay} ms`;
    assert.ok(places.every(place => Math.abs(place - at) < RADIUS), `${where}: it ends at ${places.at(-1)}`);
    assert.ok(Math.max(...places) - Math.min(...places) < 20, `${where}: it sways between ${Math.min(...places)} and ${Math.max(...places)}`);
  }
});

test("the ball and the crosshair move smoothly, however the ball is sent", () => {
  const { now: real } = performance;
  let now = 0;
  performance.now = () => now;
  try {
    for (const send of ["by itself", "buttons", "taps"]) {
      const chase = new Chase(), due: [number, number, Aim][] = [], balls: number[] = [], crosshairs: number[] = [];
      chase.auto = send === "by itself";
      chase.start(true);
      let turn = 0;
      for (let step = 1; step < 60 * 60; step++) {
        now += 1000 / 60;
        chase.source.tick!(1000 / 60);
        if (send === "buttons" && step % 200 === 30) chase.push(step % 800 < 400 ? -1 : 1);
        // From one end to the other, which takes the ball about three seconds.
        if (send === "taps" && step % 400 === 30) { chase.press(step % 800 === 30 ? 60 : WIDE - 60); chase.release(); }
        const { ball, crosshair } = chase.state;
        balls.push(ball);
        crosshairs.push(crosshair);
        if (step % 16 === 0) { chase.note(turn = turn % 255 + 1); due.push([now + 340, turn, sees(ball - crosshair)]); }
        while (due[0]?.[0] <= now) { const [, about, choice] = due.shift()!; chase.hear({ choice, probability: 1, inference_ms: 1 }, about); }
      }
      // How much the speed changes in a twentieth of a second, in pixels a second.
      const kick = (places: number[]) => Math.max(...places.slice(4).map((_, at) => Math.abs((places[at + 4] - places[at + 3]) - (places[at + 1] - places[at])) * 60));
      /** How often it turns back, leaving out the slowest drifting. */
      const turns = (places: number[]) => places.slice(1).map((place, at) => (place - places[at]) * 60).filter(speed => Math.abs(speed) > 40).filter((speed, at, all) => at && speed * all[at - 1] < 0).length;
      assert.ok(kick(balls) < 160, `${send}: the ball jerks by ${kick(balls)}`);
      assert.ok(kick(crosshairs) < 260, `${send}: the crosshair jerks by ${kick(crosshairs)}`);
      assert.ok(turns(crosshairs) <= turns(balls) * 1.5, `${send}: the crosshair turned back ${turns(crosshairs)} times, and the ball ${turns(balls)}`);
      assert.ok(balls.every(ball => Math.abs(ball) <= REACH) && Math.max(...balls) - Math.min(...balls) > 290, `${send}: the ball went too far or hardly moved`);
      const on = balls.filter((ball, at) => Math.abs(ball - crosshairs[at]) < RADIUS).length / balls.length;
      assert.ok(on > .4, `${send}: on the ball ${(on * 100).toFixed(0)}% of the time`);
    }
  } finally { performance.now = real; }
});

test("the crosshair is on the ball within two seconds of it stopping, on every move and not only the first", () => {
  for (const delay of [250, 340, 450]) {
    // One end to the other and back, at an even speed for two and a half seconds, then five seconds of rest.
    const ball = (ms: number) => { const leg = Math.floor(ms / 7500), part = Math.min(1, ms % 7500 / 2500); return REACH * (leg % 2 ? 1 - 2 * part : 2 * part - 1); };
    const places = follow(ball, { delay, ms: 45_000, start: -REACH });
    for (let leg = 0; leg < 6; leg++) for (let ms = leg * 7500 + 4500; ms < leg * 7500 + 7500; ms += 10) {
      assert.ok(Math.abs(places[ms / 10] - ball(ms)) < RADIUS, `${delay} ms, move ${leg + 1}: ${Math.round(Math.abs(places[ms / 10] - ball(ms)))} px off, ${ms % 7500 - 2500} ms after the ball stopped`);
    }
  }
});

test("the score is fair at the edges and strict away from them", () => {
  for (const [choice, from, to, right] of [
    ["fire", 0, 0, true], ["fire", 70, 70, true], ["fire", 80, 80, false], ["fire", -80, -80, false], ["fire", 80, 200, false], ["fire", 60, 200, true], ["fire", 150, 150, false], ["fire", -150, 90, true],
    ["left", -200, -200, true], ["left", 200, 200, false], ["left", 0, 0, false], ["left", -60, -60, true], ["left", -30, -30, false],
    ["right", 200, 200, true], ["right", -200, -200, false], ["right", 700, 700, true], ["right", -20, 60, true],
    // The ball always shows, so this is always wrong.
    ["wait", 700, 700, false], ["wait", 0, 0, false], ["wait", -300, 300, false],
  ] as [Aim, number, number, boolean][]) assert.equal(fits(choice, from, to), right, `${choice} from ${from} to ${to}`);
});

test("the ball stays in the picture and in the hand", () => {
  const chase = new Chase(), run = (ticks: number) => { while (ticks--) chase.source.tick!(16); };
  chase.auto = false;
  chase.start(true);
  chase.press(WIDE / 2);
  chase.drag(WIDE / 2 + 200);
  run(40);
  assert.ok(Math.abs(chase.state.ball - 200) < 1, "It didn't come along with the pointer");
  chase.drag(5000);
  run(60);
  assert.ok(Math.abs(chase.state.ball - REACH) < 1);
  // Let go, it stays there, and a pointer that isn't holding it does nothing.
  chase.release();
  chase.drag(0);
  run(200);
  assert.ok(Math.abs(chase.state.ball - REACH) < 1);
  for (let presses = 0; presses < 5; presses++) chase.push(-1);
  run(600);
  assert.ok(Math.abs(chase.state.ball + REACH) < 1);
});

test("Pause holds everything, no answer counts, and Play goes on", () => {
  const chase = new Chase(), sight: Sight = { choice: "right", probability: 1, inference_ms: 1 };
  const run = (ticks: number) => { while (ticks--) chase.source.tick!(16); };
  chase.start(true);
  chase.push(1);
  chase.note(1);
  chase.hear(sight, 1);
  run(15);
  const moving = chase.state;
  assert.ok(moving.ball > 10 && moving.crosshair > 5);
  chase.rest();
  run(300);
  assert.deepEqual(chase.state, moving, "Something moved while paused");
  assert.equal(chase.hear(sight, 1), undefined, "An answer counted while paused");
  chase.auto = true;
  chase.wake();
  run(5);
  assert.ok(chase.state.ball > moving.ball, "The ball didn't go on");

  // The visitor can move the ball while it's paused, and that plays out without another move.
  chase.rest();
  const held = chase.state;
  chase.push(-1);
  assert.equal(chase.still, false);
  run(1200);
  const rested = chase.state;
  assert.ok(rested.ball < held.ball - 10);
  run(300);
  assert.ok(Math.abs(chase.state.ball - rested.ball) < 1, "It moved the ball by itself");
  // Started with nothing to move by itself, the ball is where the crosshair is.
  chase.start(true);
  assert.equal(chase.state.ball, chase.state.crosshair);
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
  assert.equal(chase.hear(sight, 2)!.right, true);
  chase.stop();
  assert.equal(chase.hear(sight, 2), undefined);
});

const heardAt = (at: number, frame: number, choice: Aim, from: number, to = from) =>
  ({ at, frame, choice, probability: .9, inference_ms: 100, right: fits(choice, from, to), elapsed: at - frame * 66, from, to });

test("a recorded run keeps the scores it got live, though its frames alone would give others", () => {
  // The ball goes onto the crosshair and back off it while one picture is up.
  const live = new Chase(), run: Run = { source: describeSource("test", "0.0.0"), frames: [], answers: [] };
  live.auto = false;
  live.start(true);
  const hold = (x: number, ticks: number) => { live.drag(WIDE / 2 + x); while (ticks--) live.source.tick!(16); };
  const frame = () => run.frames.push([run.frames.length * 66, live.state.ball, live.state.crosshair]);
  live.press(WIDE / 2);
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
  const [near, far] = run.frames.map(([, ball, crosshair]) => ball - crosshair);
  assert.ok(near > RADIUS && far > RADIUS && run.answers[0].from < RADIUS, String([near, far, run.answers[0].from]));
  assert.deepEqual([fits("fire", Math.min(near, far), Math.max(near, far)), run.answers.map(({ right }) => right)], [false, [true, false]]);

  const saved = JSON.parse(JSON.stringify(run)) as Run, chase = new Chase(), heard: Judged[] = [];
  checkRun(saved);
  chase.play(saved, (_, judged) => heard.push(judged));
  for (let ms = 0; ms < 130; ms += 10) chase.source.tick!(10);
  assert.deepEqual(heard, run.answers);
  chase.rest();
  const { ball } = chase.state;
  for (let ms = 0; ms < 2000; ms += 16) chase.source.tick!(16);
  assert.deepEqual([chase.state.ball, heard.length], [ball, 2], "Pause holds a recording too");
});

test("a run is saved only after the whole visit and a confirmed close, and all at once", async () => {
  const folder = mkdtempSync(join(tmpdir(), "chase-run-")), file = join(folder, "chase-run.json");
  const run = { frames: [[0, 0, 0], [66, 200, 0]], answers: [heardAt(100, 0, "fire", 0), heardAt(150, 1, "wait", 200)] };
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
    frames: Array.from({ length: 31 }, (_, at) => [at * 66, at * 20, 0]),
    answers: [heardAt(300, 0, "fire", 0), heardAt(700, 6, "right", 120), heardAt(1100, 12, "left", 240), heardAt(1500, 18, "right", 360)] };
  const chase = new Chase(), heard: [Sight, Judged][] = [];
  let again = 0;
  chase.play(run, (sight, judged) => heard.push([sight, judged]), () => { again++; });
  for (let ms = 0; ms < 1900; ms += 16) chase.source.tick!(16);
  assert.deepEqual(heard.map(([sight]) => sight.choice), ["fire", "right", "left", "right"]);
  // The wrong one stays wrong.
  assert.deepEqual(heard.map(([, judged]) => judged.right), [true, true, false, true]);
  assert.deepEqual(heard.map(([, judged]) => judged.elapsed), run.answers.map(({ at, frame }) => at - run.frames[frame][0]));
  const { ball } = chase.state;
  assert.ok(Math.abs(ball - 1900 / 66 * 20) < 12, String(ball));
  // Then it starts over, and says so before the first answer comes again.
  assert.equal(again, 0);
  for (let ms = 0; ms < 500; ms += 16) chase.source.tick!(16);
  assert.deepEqual([heard.length, again], [5, 1]);
  chase.auto = false;
  for (let ms = 0; ms < 1900; ms += 16) chase.source.tick!(16);
  assert.equal(heard.length, 5, "Pause holds the recording");
});
