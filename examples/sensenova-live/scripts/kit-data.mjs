// Turns the captures in ../benchmark into the files the demo plays back. It
// leaves out each session's warm-up scenes, which the study doesn't score, and
// keeps every other reply, including wrong and late ones.
//
//   node scripts/kit-data.mjs           write public/kit and print the delay table
//   node scripts/kit-data.mjs --check   check public/kit against the captures
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { captures, HEIGHT, names, pixels, png, pngRows, read, WIDTH } from "./evidence.mjs";

const COLUMNS = 8;
const CHOICES = ["both", "mug", "notebook", "neither", "unclear"];
const out = new URL("../public/kit/", import.meta.url);

// One sheet holds all 32 frames, exactly as they were sent to the model.
const sheetHeight = HEIGHT * names.length / COLUMNS;
const sheet = Buffer.alloc(WIDTH * COLUMNS * sheetHeight * 3);
names.forEach((name, index) => {
  const rgb = pixels(name);
  const left = index % COLUMNS * WIDTH, top = Math.floor(index / COLUMNS) * HEIGHT;
  for (let y = 0; y < HEIGHT; y++) {
    rgb.copy(sheet, ((top + y) * WIDTH * COLUMNS + left) * 3, y * WIDTH * 3, (y + 1) * WIDTH * 3);
  }
});

const ms = seconds => Math.round(seconds * 1e4) / 10;
const sessions = captures.flatMap(capture => capture.sessions.map(session => {
  assert.equal(session.mode, "main");
  const scenes = session.scenes.filter(scene => !scene.warmup).sort((a, b) => a.id - b.id);
  // A scene starts when its first frame is sent, the same rule the study uses.
  const starts = new Map(scenes.map(scene => [scene.id,
    Math.min(...session.frames.filter(frame => frame.scene === scene.id).map(frame => frame.sent_s))]));
  const origin = starts.get(scenes[0].id);
  const frames = new Map(session.frames.map(frame => [frame.capture_time_us, frame]));
  const measured = new Set(scenes.map(scene => scene.id));
  const replies = [];
  for (const reply of [...session.decisions].sort((a, b) => a.received_s - b.received_s)) {
    const frame = frames.get(reply.capture_time_us);
    assert.ok(frame, "Reply without a source frame");
    if (!measured.has(frame.scene)) continue;
    // [sent, received, choice, model step], in ms from the first scored frame.
    replies.push([ms(frame.sent_s - origin), ms(reply.received_s - origin), CHOICES.indexOf(reply.choice), ms(reply.step_ms / 1000)]);
  }
  assert.ok(replies.every(reply => reply[2] >= 0));
  return {
    gpu: capture.gpu, start: capture.start, seed: session.seed, recorded: session.started_utc,
    scenes: scenes.map(scene => [ms(starts.get(scene.id) - origin), names.indexOf(scene.fixture), CHOICES.indexOf(scene.expected)]),
    end: ms(scenes.at(-1).end_s - origin), replies,
  };
}));
const recording = JSON.stringify({
  image: captures[0].image, weights: captures[0].weights, fps: captures[0].fps,
  choices: CHOICES, frames: names, columns: COLUMNS, sessions,
});

if (process.argv.includes("--check")) {
  assert.equal(readFileSync(new URL("replies.json", out), "utf8"), recording, "public/kit/replies.json differs from the captures");
  // Compressed bytes can differ between zlib versions, so compare the pixels.
  const file = readFileSync(new URL("frames.png", out));
  assert.equal(file.toString("latin1", 37, 41), "IDAT");
  assert.ok(inflateSync(file.subarray(41, 41 + file.readUInt32BE(33))).equals(pngRows(WIDTH * COLUMNS, sheetHeight, sheet)),
    "public/kit/frames.png differs from the frames that were sent");
  // Every published catch-up time must follow from the captures.
  const rows = read("results/scenes.csv").trim().split(/\r?\n/).slice(1).map(line => line.split(","));
  for (const [, start, seed, id, fixture, , , , latency] of rows) {
    const session = captures.find(capture => capture.start === start).sessions.find(run => run.seed === Number(seed));
    const scene = session.scenes.find(row => row.id === Number(id));
    assert.equal(scene.fixture, fixture);
    const sent = new Map(session.frames.filter(frame => frame.scene === scene.id).map(frame => [frame.capture_time_us, frame.sent_s]));
    const correct = session.decisions.filter(reply => sent.has(reply.capture_time_us) && reply.choice === scene.expected);
    const first = Math.min(...correct.map(reply => reply.received_s));
    assert.ok(first <= scene.end_s);
    assert.ok(Math.abs((first - Math.min(...sent.values())) * 1000 - latency) < 1e-6, `${start} ${seed} scene ${id}`);
  }
  const replies = sessions.reduce((sum, session) => sum + session.replies.length, 0);
  assert.deepEqual([rows.length, sessions.length, replies], [384, 12, 3270]);
  console.log(`Passed recording check: ${names.length} frames, ${sessions.length} sessions, ${rows.length} scene changes, ${replies} replies.`);
} else {
  mkdirSync(out, { recursive: true });
  writeFileSync(new URL("frames.png", out), png(WIDTH * COLUMNS, sheetHeight, sheet, 9));
  writeFileSync(new URL("replies.json", out), recording);

  for (const gpu of ["NVIDIA_B200", "NVIDIA_RTX6000_PRO"]) {
    const runs = sessions.filter(session => session.gpu === gpu);
    console.log(gpu, runs.length, "sessions", runs.reduce((sum, run) => sum + run.replies.length, 0), "replies");
    for (const delay of [0, 100, 250, 500, 1000, 1500, 2000]) {
      let right = 0, total = 0;
      for (const run of runs) {
        let next = 0, shown = -1, scene = 0;
        for (let t = 0; t < run.end; t += 5) {
          while (next < run.replies.length && run.replies[next][1] + delay <= t) shown = run.replies[next++][2];
          while (scene + 1 < run.scenes.length && run.scenes[scene + 1][0] <= t) scene++;
          right += shown === run.scenes[scene][2];
          total++;
        }
      }
      console.log("  same replies,", delay, "ms later -> checklist right", (100 * right / total).toFixed(1) + "% of the time");
    }
  }
}
