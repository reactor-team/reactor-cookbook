// The production line (src/client/broadcast.ts), run without a GPU, a browser or a language model.
// A stand-in for the TV gives it plans and shots, takes the clips it sends, and plays the video
// model's part by hand: built, started, finished. `npm test` runs it.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Broadcast } from "../src/client/broadcast.ts";

/** Let everything that is waiting on a promise run. */
const settle = async () => {
  for (let i = 0; i < 20; i++) await new Promise((go) => setImmediate(go));
};

const chapter = (n, more = {}) => ({
  section: n, dark: false, title: `Chapter ${n}`, beat: `Beat ${n}.`, camera: `Glide ${n}.`, line: `This is the line of chapter ${n}, which says a little about it and then stops.`,
  picture: null, cut: true, host: false, music: "under", heading: null, pictureSrc: null, pictureCaption: null, ...more,
});
const plan = (chapters, more = {}) => ({
  show: "The Test Show", format: "test card", look: "Live-action test film.", bible: "A narrator, off screen.", voice: "a woman in her forties, a narrator, with a calm voice",
  hook: "", parts: [""], facts: [], story: "", narration: "", chapters, next: "", ...more,
});
const shotOf = (n) => ({ subject: "", summary: `Summary ${n}`, shot: `The director's shot for chapter ${n}.`, manner: "calmly", soundscape: "Wind.", music: "N/A" });

/** A feed that already holds everything: the plan, the script editor's pass (or none), and a shot per chapter. */
function feedOf(p, { script = null, shots = () => true } = {}) {
  const order = script?.order ?? p.chapters.map((_, i) => i);
  return {
    plan: Promise.resolve({ answer: { plan: p, serious: false, model: "test", ms: 0 }, at: 0 }),
    script: Promise.resolve(script && { ...script, ms: 0 }),
    // A shot is written for the chapter that airs at `index`: after the script's pass, plan chapter order[index].
    shot: async (index) => (shots(index) ? { type: "shot", index, shot: shotOf(p.chapters[order[index]].section), cached: false, ms: 0 } : null),
  };
}

/** The TV's side, as far as the line needs it, and a record of what the line did with it. */
function tv(feeds, { related = null, host = null } = {}) {
  const sent = [];
  const told = [];
  const events = [];
  const stage = {
    page: { slug: "Test", title: "Test", lang: "en", part: 1 },
    vibe: "auto",
    feed: (article, part) => feeds[`${article.slug}/${part}`],
    related: async () => related,
    ready: () => true,
    enqueue: async (params) => {
      sent.push(params);
      return { clip: { clip_id: `clip${sent.length}` } };
    },
    picture: async (src) => `file:${src}`,
    host: () => host,
    disconnect: () => events.push("disconnect"),
    playedOut: async () => {},
    paused: () => false,
    say: (line) => told.push(line),
    track: (event) => events.push(event),
    onProgramme: () => events.push("programme"),
    onChapters: () => {},
    onClipStarted: () => {},
    onClipOver: () => {},
    onLateReel: () => {},
    onPartEnded: (part) => events.push(`part ${part?.n} ended`),
    onEnded: () => events.push("ended"),
  };
  const b = new Broadcast(stage);
  /** The video model builds, plays and finishes clip `n`. */
  const air = async (n) => {
    const clip = { clip_id: `clip${n}` };
    b.handle({ type: "clip_generated", clip });
    b.handle({ type: "clip_started", clip });
    await settle();
    b.handle({ type: "clip_finished", clip });
    await settle();
  };
  return { b, sent, told, events, air };
}

test("chapters are sent two ahead of the one on air, in order, and the episode ends", async () => {
  const p = plan([chapter(1), chapter(2), chapter(3), chapter(4)]);
  const { b, sent, events, air } = tv({ "Test/1": feedOf(p) });
  await b.start();
  await settle();
  assert.equal(sent.length, 0, "nothing is sent before the session is open");
  b.goLive();
  await settle();
  assert.equal(sent.length, 2, "two clips are queued ahead");
  assert.match(sent[0].prompt, /The director's shot for chapter 1\./);
  assert.match(sent[0].prompt, /<d>\[English\] This is the line of chapter 1/);
  assert.match(sent[0].prompt, /Live-action test film\./, "the plan's look is in the prompt");
  assert.match(sent[0].prompt, /a woman in her forties, a narrator, with a calm voice \(S1\), says in an off-screen voiceover, calmly:/, "the plan's voice speaks the line, off screen");
  assert.deepEqual(b.snapshot().states, ["building", "building", "writing", "waiting"]);
  await air(1);
  assert.equal(sent.length, 3, "a clip going on air makes room for the next");
  assert.equal(b.snapshot().states[0], "aired");
  await air(2);
  await air(3);
  assert.equal(b.snapshot().phase, "live");
  await air(4);
  assert.equal(b.snapshot().phase, "ended");
  assert.ok(events.includes("ended") && events.includes("part 1 ended") && events.includes("episode_ended"));
  b.dispose();
});

test("the script editor's order and lines are in place before chapter 2 is sent", async () => {
  const p = plan([chapter(1), chapter(2), chapter(3)]);
  const script = { order: [0, 2, 1], lines: [p.chapters[0].line, "A new line for the chapter that was third, written by the editor to follow the first.", "And a new line for the chapter that was second, which now closes the episode."] };
  const { b, sent } = tv({ "Test/1": feedOf(p, { script }) });
  await b.start();
  b.goLive();
  await settle();
  assert.match(sent[1].prompt, /The director's shot for chapter 3\./, "the second clip is the chapter the editor put second");
  assert.match(sent[1].prompt, /A new line for the chapter that was third/);
  assert.deepEqual(b.snapshot().plan.chapters.map((c) => c.title), ["Chapter 1", "Chapter 3", "Chapter 2"]);
  b.dispose();
});

test("a chapter that continues a shot waits for that clip, and carries on from the one before if it fails", async () => {
  const p = plan([chapter(1), chapter(2, { cut: false }), chapter(3, { cut: false })]);
  const { b, sent } = tv({ "Test/1": feedOf(p) });
  await b.start();
  b.goLive();
  await settle();
  assert.equal(sent.length, 1, "chapter 2 waits for chapter 1's clip to be built");
  b.handle({ type: "clip_generated", clip: { clip_id: "clip1" } });
  await settle();
  assert.equal(sent.length, 2);
  assert.equal(sent[1].continue_from_clip_id, "clip1");
  assert.match(sent[1].prompt, /\[video continuation\]/);
  // Chapter 2's clip fails to build: chapter 3 continues chapter 1's instead.
  b.handle({ type: "clip_started", clip: { clip_id: "clip1" } });
  b.handle({ type: "clip_failed", clip: { clip_id: "clip2", continue_from_clip_id: "clip1" }, reason: "out of luck" });
  await settle();
  assert.equal(sent.length, 3);
  assert.equal(sent[2].continue_from_clip_id, "clip1");
  assert.equal(b.snapshot().states[1], "failed");
  b.dispose();
});

test("the host's caught face and the article's picture go with the clip", async () => {
  const p = plan([chapter(1, { host: true, pictureSrc: "https://upload.wikimedia.org/x.jpg", pictureCaption: "An x." })]);
  const { b, sent } = tv({ "Test/1": feedOf(p) }, { host: "file:host" });
  await b.start();
  b.goLive();
  await settle();
  assert.deepEqual(sent[0].reference_images, ["file:host", "file:https://upload.wikimedia.org/x.jpg"]);
  assert.match(sent[0].prompt, /<Subject 1> is the host from <Picture 1>/);
  assert.match(sent[0].prompt, /from <Picture 2>/);
  b.dispose();
});

test("a chapter whose director failed is filmed from the plan's beat and camera path", async () => {
  const p = plan([chapter(1), chapter(2)]);
  const { b, sent } = tv({ "Test/1": feedOf(p, { shots: (i) => i === 0 }) });
  await b.start();
  b.goLive();
  await settle();
  assert.match(sent[1].prompt, /Beat 2\. Glide 2\./);
  b.dispose();
});

test("the next part is planned ahead but filmed only after Continue", async () => {
  const one = plan([chapter(1), chapter(2)], { next: "The story of part two." });
  const two = plan([chapter(3), chapter(4)]);
  const { b, sent, events, air } = tv({ "Test/1": feedOf(one), "Test/2": feedOf(two) });
  await b.start();
  b.goLive();
  await settle();
  await air(1);
  assert.equal(b.snapshot().parts.length, 2, "part 2 joins on as part 1 starts");
  assert.equal(b.snapshot().plan.chapters.length, 4);
  await air(2);
  assert.equal(sent.length, 2, "nothing of part 2 is sent before the viewer says so");
  assert.equal(b.snapshot().onBreak, true);
  assert.equal(b.snapshot().phase, "live", "the session stays open at the break");
  assert.ok(events.includes("part 1 ended"));
  b.goOn();
  await settle();
  assert.equal(sent.length, 4);
  assert.match(sent[2].prompt, /The director's shot for chapter 3\./);
  assert.equal(sent[2].continue_from_clip_id, undefined, "a part starts on a cut");
  assert.equal(b.snapshot().onBreak, false);
  b.dispose();
});

test("after the last part the channel goes on to a related article, as a new programme", async () => {
  const one = plan([chapter(1)]);
  const other = plan([chapter(5)], { show: "Another Show" });
  const { b, events, air } = tv({ "Test/1": feedOf(one), "Other/1": feedOf(other) }, { related: { slug: "Other", title: "Other" } });
  await b.start();
  b.goLive();
  await settle();
  await air(1);
  const s = b.snapshot();
  assert.equal(s.nextUp?.title, "Other");
  assert.equal(s.parts[1]?.plan.show, "Another Show");
  assert.equal(s.onBreak, true);
  assert.equal(b.chapterNumber(1), 1, "the next article's chapters are numbered from 1");
  assert.equal(events.filter((e) => e === "programme").length, 2, "its host is cast afresh");
  b.dispose();
});

test("no plan: start() rejects with the reason", async () => {
  const feed = { plan: Promise.reject(new Error("That article wandered off.")), script: Promise.resolve(null), shot: async () => null };
  const { b } = tv({ "Test/1": feed });
  await assert.rejects(b.start(), /wandered off/);
  b.dispose();
});
