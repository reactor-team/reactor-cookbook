// Live-session checks for ui-check.mjs: one session across every demo, admission, reconnecting and
// the layout while it runs. The SDK is a stand-in, so these cover the page's handling of a session
// and say nothing about the model.
import assert from "node:assert/strict";
import { join } from "node:path";
import { fakeCamera } from "./browser.mjs";
import { checkRun } from "./chase-run.mjs";
import { tour } from "./live-tour.mjs";

/**
 * Keeps the state that the model package keeps, and answers commands the way it does. During
 * `inspection` and `arena` it reads the turn tag from the canvas behind the published track, at the
 * model's own sample points. No video is encoded, so this can't show that the tag survives a real
 * connection. For `arena` it finds the orange ball and the white crosshair in the canvas's pixels and answers 150 ms later,
 * which exercises the page's steering but says nothing about how well the model would do it.
 * Tests send every other answer themselves.
 *
 * window.answers makes it answer checklists and video questions itself, from the canvas's colors and
 * the first option, for live-tour.mjs. window.hold keeps commands waiting for window.answer(), window.failures[command] fails one,
 * window.aim fixes the `arena` answer, window.blind stops the tag being read, and window.nextRevision sets the next video revision.
 * window.skip(ms) moves the page's clock on, so a test needn't sit through a whole window.
 */
export const SDK = String.raw`const now = performance.now.bind(performance);
let ahead = 0;
performance.now = () => now() + ahead;
window.skip = ms => { ahead += ms; };
export class Reactor {
  constructor(options) {
    Object.assign(this, { options, handlers: {}, commands: [], published: 0, reconnects: 0, inspected: 0,
      state: { task: "packing" }, items: undefined, listRevision: 0, queryRevision: 0 });
    window.reactor = this;
    window.failures ??= {};
    this.timer = setInterval(() => this.look(), 50);
  }
  on(name, handler) { this.handlers[name] = handler; }
  tell(type, data) { this.handlers.message({ type, data }); }
  getLastError() { return this.lastError; }
  async connect(jwt, options) {
    window.joined = [jwt, options.sessionId];
    this.jwt = jwt;
    this.handlers.statusChanged("ready");
    this.tell("connection_info", { connection_id: 7 });
  }
  async reconnect() {
    this.reconnects++;
    if (window.noReconnect) throw new Error("gone");
    this.handlers.statusChanged("ready");
  }
  drop() { this.track = undefined; this.handlers.statusChanged("disconnected"); }
  tag() {
    const canvas = this.track?.canvas;
    if (!canvas) return null;
    const { width, height } = canvas, row = Math.floor(328 * height / 336);
    const pixel = x => canvas.getContext("2d").getImageData(Math.floor(x * width / 448), row, 1, 1).data;
    const [r, g, b] = pixel(8);
    if (r < 170 || g > 110 || b < 170) return null;
    let turn = 0;
    for (let bit = 0; bit < 8; bit++) if (Math.min(...pixel(24 + 16 * bit).slice(0, 3)) >= 170) turn |= 1 << bit;
    return turn;
  }
  aim() {
    const small = new OffscreenCanvas(96, 54).getContext("2d");
    small.drawImage(this.track.canvas, 0, 0, 96, 54);
    const { data } = small.getImageData(0, 0, 96, 51);
    let sum = 0, count = 0, white = 0, whites = 0;
    for (let at = 0; at < data.length; at += 4) if (data[at] > 190 && data[at + 1] < 150 && data[at + 2] < 70) { sum += at / 4 % 96; count++; }
    // One full-size row above the ball, which only the crosshair crosses. It's too thin to look for in the small picture.
    const { width, height } = this.track.canvas, row = this.track.canvas.getContext("2d").getImageData(0, Math.round(height * 167 / 540), width, 1).data;
    for (let at = 0; at < row.length; at += 4) if (Math.min(row[at], row[at + 1], row[at + 2]) > 200) { white += at / 4 * 96 / width; whites++; }
    if (count < 6 || !whites) return "wait";
    const off = sum / count - white / whites;
    return Math.abs(off) < 6 ? "fire" : off < 0 ? "left" : "right";
  }
  colors() {
    const small = new OffscreenCanvas(64, 48).getContext("2d");
    small.drawImage(this.track.canvas, 0, 0, 64, 48);
    const { data } = small.getImageData(0, 0, 64, 45);
    let mug = 0, notebook = 0;
    for (let at = 0; at < data.length; at += 4) {
      if (data[at + 2] > data[at] + 50) mug++;
      if (data[at] > data[at + 1] + 80) notebook++;
    }
    return { Mug: mug > 20, Notebook: notebook > 20 };
  }
  volunteer() {
    const { state } = this;
    if (state.task === "packing" && state.items) {
      const there = this.colors();
      this.tell("checklist_result", { items: state.items, visible: state.items.filter(item => there[item]), unclear: false, revision: state.revision, inference_ms: 168.4 });
    } else if (state.task === "video" && state.source_id !== null) {
      const result = { revision: state.revision, source_id: 7, frames: 16, duration_seconds: state.window_seconds * .94, max_gap_seconds: .3, clock: "approximate", inference_ms: 181.6 };
      if (state.options) this.tell("video_decision", { ...result, choice: state.options[0], probabilities: Object.fromEntries(state.options.map((label, at) => [label, at ? .1 : .7])) });
      else this.tell("video_event_result", { ...result, present_probability: .1, start_seconds: 1, end_seconds: 2, predicted_iou: .5 });
    }
  }
  look() {
    const { task } = this.state;
    if (window.answers && this.track && !this.closed && !(this.ticks = (this.ticks ?? 0) + 1 & 7)) this.volunteer();
    if (this.closed || task !== "inspection" && task !== "arena" || window.blind) return;
    const frame_turn = this.tag();
    if (frame_turn === null) return;
    this.inspected++;
    if (task === "arena") {
      if (this.inspected % 5) return;
      const choice = window.aim ?? this.aim();
      setTimeout(() => { if (!this.closed && this.state.task === "arena") this.tell("visual_decision", { task: "arena", choice, probability: .9, inference_ms: 140.4, frame_turn }); }, 150);
      return;
    }
    this.tell("visual_decision", { task: "inspection", choice: window.choice ?? "pass", probability: .9, inference_ms: 171.2, frame_turn });
  }
  async sendCommand(name, args) {
    this.commands.push([name, args, this.tag()]);
    if (window.hold) await new Promise(done => { window.answer = done; });
    const failure = window.failures[name];
    if (failure) { this.handlers.error({ operation: "sendCommand", ...failure }); return undefined; }
    if (name === "set_task") {
      this.state = args.task === "packing" && this.items ? { task: "packing", items: this.items, revision: this.listRevision } : { task: args.task };
      this.tell("state_update", this.state);
      return { type: "task_set", data: { task: args.task } };
    }
    if (name === "set_checklist") {
      if (this.state.task !== "packing") { this.handlers.error({ operation: "sendCommand", code: "wrong_task", message: "Select packing before setting a checklist." }); return undefined; }
      const items = args.items.split("\n");
      if (JSON.stringify(items) !== JSON.stringify(this.items)) { this.items = items; this.listRevision++; }
      this.state = { task: "packing", items, revision: this.listRevision };
      this.tell("state_update", this.state);
      return { type: "checklist_set", data: { items, revision: this.listRevision } };
    }
    const { options, ...asked } = args;
    const same = this.state.task === "video" && JSON.stringify(this.asked) === JSON.stringify(args);
    this.asked = args;
    if (!same) this.queryRevision = window.nextRevision ?? this.queryRevision + 1;
    const pairs = options?.split("\n").map(row => { const [label, meaning = label] = row.split(": "); return [label, meaning]; });
    const data = { ...asked, revision: this.queryRevision, ...(pairs && { options: pairs.map(([label]) => label), option_descriptions: Object.fromEntries(pairs) }) };
    this.state = { ...data, task: "video", source_id: null, blocked_by: null };
    this.tell("state_update", this.state);
    // The model names the sender when the first frame of the new window is in.
    const { state } = this;
    setTimeout(() => { if (this.state === state && this.track) this.tell("state_update", this.state = { ...state, source_id: 7 }); });
    return { type: name.replace("set_", "") + "_set", data: { ...data, connection_id: 7 } };
  }
  async publishTrack(name, track) {
    if (window.holdTrack) await new Promise((done, fail) => { window.publishing = { done, fail: () => fail(new Error("The video could not be sent.")) }; });
    this.track = track; this.trackName = name; this.published++;
  }
  async disconnect() { this.closed = true; clearInterval(this.timer); await new Promise(done => { window.closeReactor = done; }); }
}`;

export const json = (body, status = 200, headers = {}) =>
  ({ status, headers, contentType: "application/json", body: JSON.stringify(body) });
export const online = (extra = {}) => json({ live: true, sessionSeconds: 60, ahead: 0, retryAfter: 0, ...extra });
/** The server's side of the line. With nobody ahead, it's the visitor's turn at once. */
export function createLine({ ahead = 0, sessionSeconds = 900 } = {}) {
  let latest;
  const say = (message, socket = latest) => socket.send(JSON.stringify(message));
  const line = { heard: [], joins: 0, say, drop: () => latest.close(),
    // Longer than a real turn, because skipping a window uses up its time too.
    start: socket => say({ type: "started", jwt: "jwt", sessionId: "session", model: "your-org/sensenova-decision-4b", sessionSeconds }, socket) };
  line.api = {
    "/api/join": () => { line.joins++; return json({ ticket: "ticket" }); },
    "/api/line": socket => {
      latest = socket;
      socket.onMessage(text => {
        if (text === "ping") return socket.send("pong");
        const { type, ticket } = JSON.parse(text);
        assert.equal(ticket, "ticket");
        line.heard.push(type);
        if (type === "hello") say(ahead ? { type: "waiting", place: ahead, seconds: ahead * 68 } : { type: "called", seconds: 30 }, socket);
        if (type === "start") line.start(socket);
      });
    },
  };
  return line;
}
export const ready = { "/api/config": online(), ...createLine().api };

export const text = (page, id) => page.locator(id).textContent();
export const status = (page, words) => page.locator("#live-status").filter({ hasText: words }).waitFor({ state: "attached" });
export const tell = (page, type, data) => page.evaluate(([type, data]) => reactor.tell(type, data), [type, data]);
export const commands = page => page.evaluate(() => reactor.commands.map(([name, args]) => [name, args]));
export const names = page => page.evaluate(() => reactor.commands.map(([name, args]) => args.task ? `${name} ${args.task}` : name));
export const forget = page => page.evaluate(() => { reactor.commands.length = 0; });
/** Waits until the last command out is this one, and its reply is on the page. */
export async function until(page, name) {
  await page.waitForFunction(name => { const last = window.reactor?.commands.at(-1); return last && (last[0] === name || last[1].task === name); }, name);
  await page.waitForTimeout(60);
}
const times = { source_id: 7, frames: 16, duration_seconds: 7.5, max_gap_seconds: .52, clock: "approximate",
  window_start_us: null, window_end_us: null, inference_ms: 181.6 };
/** Moves past the wait that follows a change of picture. */
export async function settle(page) {
  await page.waitForFunction(() => reactor.state.task !== "video" || reactor.state.source_id !== null);
  await page.waitForTimeout(30);
  await page.evaluate(() => skip(10_000));
}
/** Answers the question that the stand-in has now, unless `extra` names another revision. */
export async function decide(page, choice, extra = {}) {
  // The model always names the sender before its first result.
  await page.waitForFunction(() => reactor.closed || reactor.state.source_id !== null);
  await page.evaluate(([choice, times, extra]) => {
  const labels = extra.labels ?? reactor.state.options ?? [choice, "other"];
  reactor.tell("video_decision", { ...times, revision: reactor.queryRevision, choice, probability: .7,
    probabilities: Object.fromEntries(labels.map(label => [label, label === choice ? .7 : .1])), ...extra });
  }, [choice, times, extra]);
}
export const happened = (page, extra = {}) => page.evaluate(([times, extra]) => reactor.tell("video_event_result", { ...times,
  revision: reactor.queryRevision, present_probability: .81, start_seconds: 2.5, end_seconds: 5, predicted_iou: .6, ...extra }), [times, extra]);
const checked = (page, visible, extra = {}) => page.evaluate(([visible, extra]) => reactor.tell("checklist_result", { items: reactor.items,
  visible, unclear: false, revision: reactor.listRevision, inference_ms: 168.4, ...extra }), [visible, extra]);

export const verdict = page => text(page, "#verdict-answer");
const answered = page => page.locator("#verdict").getAttribute("data-answered");
const states = page => page.locator("#live-items li b").allTextContents();
const itemNames = page => page.locator("#live-items li span").allTextContents();
export const panel = (page, name) => page.locator("#live-panel").getByRole("button", { name, exact: true });
const said = (page, words) => page.locator("#verdict-answer").filter({ hasText: words }).waitFor();
/** Whether the page called the answer right, and what it says the box is. Empty if it says neither. */
const result = page => page.locator("#verdict-result:visible > *").allTextContents();
const facts = page => page.locator("#tally dd").allTextContents();
/** Each demo, and the commands that move the model to it. */
const VIDEO = ["set_task inspection", "set_video_question"], PACKING = ["set_task inspection", "set_task packing", "set_checklist"];

/** One session, every demo, there and back. */
async function checkSwitching(open) {
  const line = createLine();
  const { page, close } = await open({ "/api/config": online(), ...line.api }, "/?demo=cartons");
  await said(page, "Intact and closed");
  assert.equal(await text(page, "#verdict-state"), "Recorded");
  await page.evaluate(() => { window.holdTrack = true; });
  await page.locator("#start:enabled").click();
  await page.waitForFunction(() => window.publishing);
  assert.deepEqual([await answered(page), await text(page, "#verdict-state")], ["false", "Waiting"], "A recorded answer stayed up in a live session");
  await page.evaluate(() => publishing.done());
  await until(page, "inspection");
  await said(page, "Intact and closed");
  assert.deepEqual(await page.evaluate(() => [reactor.options.modelName, reactor.jwt, reactor.trackName, reactor.track.kind, reactor.track.canvas.id]),
    ["your-org/sensenova-decision-4b", "jwt", "camera", "video", "program"], "What's on the stage must be what's sent");
  assert.deepEqual(await names(page), ["set_task inspection"]);
  assert.deepEqual([await text(page, "#verdict-state"), await text(page, "#live-source"), await result(page)], ["Live", "AI-generated photos", ["Correct", "The box is intact and closed"]]);
  assert.equal(await text(page, "#live-said"), "Intact and closed. Correct. The box is intact and closed", "The result must be read out with the answer");
  const turn = await page.evaluate(() => reactor.tag());
  await page.evaluate(() => { window.blind = true; });
  const boxes = page.locator("#live-boxes button");
  assert.deepEqual(await boxes.allTextContents(), ["Sealed", "Torn", "Sealed, tall", "Open"]);
  await boxes.nth(1).click();
  await tell(page, "visual_decision", { task: "inspection", choice: "pass", probability: 1, inference_ms: 1, frame_turn: turn });
  assert.deepEqual([await answered(page), await result(page)], ["false", []], "An answer about the last box showed under this one");
  assert.notEqual(await page.evaluate(() => reactor.tag()), turn);
  assert.deepEqual(await facts(page), ["1", "0"]);
  // A wrong live answer is shown as it came, and called wrong.
  await page.evaluate(() => { window.choice = "pass"; window.blind = false; });
  await said(page, "Intact and closed");
  assert.deepEqual(await result(page), ["Wrong", "The box is torn"]);
  await page.evaluate(() => { window.choice = "review"; });
  await said(page, "Can’t tell");
  assert.deepEqual(await result(page), ["Wrong", "The box is torn"]);
  await page.evaluate(() => { window.choice = "reject"; });
  await said(page, "Damaged or open");
  assert.deepEqual(await result(page), ["Correct", "The box is torn"]);
  assert.equal((await names(page)).length, 1, "Another box needs a new tag, not a new command");

  await forget(page);
  await page.locator("#tab-checklist").click();
  await until(page, "set_checklist");
  assert.deepEqual(await names(page), PACKING);
  assert.equal((await commands(page))[2][1].items, "Mug\nNotebook");
  assert.equal(await page.evaluate(() => reactor.commands[2][2]), null, "The tag must be off the picture before the list");
  await checked(page, ["Mug", "Notebook"]);
  assert.deepEqual([await answered(page), await result(page)], ["false", []], "The first moment after a change isn't trusted");
  await settle(page);
  await checked(page, ["Mug"], { revision: 0 });
  assert.equal(await answered(page), "false", "A result for another list showed");
  await checked(page, ["Mug", "Notebook"]);
  assert.equal(await text(page, "#verdict-note"), "Matches the picture");
  await panel(page, "Remove mug").click();
  await checked(page, ["Mug", "Notebook"]);
  assert.deepEqual([await states(page), await text(page, "#verdict-note"), await facts(page)], [["In view", "In view"], "Doesn’t match the picture", []]);
  await checked(page, ["Notebook"]);
  assert.deepEqual([await states(page), await text(page, "#verdict-note")], [["Missing", "In view"], "Matches the picture"]);
  assert.deepEqual(await facts(page), [], "The only time shown is the model's own");
  await panel(page, "Add mug").click();
  await checked(page, ["Mug", "Notebook"]);
  assert.deepEqual([await states(page), await text(page, "#verdict-note"), await facts(page)], [["In view", "In view"], "Matches the picture", []]);

  await forget(page);
  await page.locator("#tab-chase").click();
  await said(page, "On target");
  assert.deepEqual(await names(page), ["set_task arena"]);
  await checked(page, ["Mug"]);
  assert.equal(await verdict(page), "On target", "A late checklist showed under the ball");

  // The camera needs a click of its own. Until then nothing is sent, and the session waits.
  await forget(page);
  await page.locator("#tab-camera").click();
  await page.locator("#start:enabled").filter({ hasText: "Turn on camera" }).waitFor();
  assert.ok(await page.locator("#live-empty").isVisible() && await page.locator("#program").isHidden());
  await page.waitForTimeout(400);
  assert.deepEqual([await names(page), await page.evaluate(() => !!window.testCamera), await answered(page)], [[], false, "false"]);
  await page.locator("#start").click();
  await until(page, "set_video_question");
  assert.deepEqual(await names(page), VIDEO);
  assert.equal(await text(page, "#live-source"), "Your camera");
  await decide(page, "waving");
  assert.equal(await answered(page), "false", "An answer showed while the last picture could still be in the window");
  await settle(page);
  await decide(page, "waving");
  assert.equal(await verdict(page), "Waving");
  await forget(page);
  await panel(page, "Checklist").click();
  await until(page, "set_checklist");
  assert.deepEqual(await names(page), PACKING);
  await settle(page);
  await checked(page, ["Phone"]);
  assert.deepEqual(await states(page), ["Missing", "In view", "Missing"]);

  // Quick changes end on the last one, whatever was under way, with the camera off.
  await forget(page);
  for (const tab of ["chase", "cartons", "chase", "checklist"]) await page.locator("#tab-" + tab).click();
  assert.equal(await page.evaluate(() => testCamera.active), false, "The camera stayed on in another demo");
  await until(page, "set_checklist");
  await settle(page);
  await checked(page, ["Notebook"]);
  assert.deepEqual(await states(page), ["Missing", "In view"]);
  assert.deepEqual(await page.evaluate(() => [reactor.published, reactor.closed]), [1, undefined]);
  assert.deepEqual([line.joins, line.heard], [1, ["hello", "start"]], "Changing demos asked for another turn");

  await page.locator("#tab-chase").click();
  await said(page, "On target");
  await page.locator("#stop").click();
  assert.equal(await page.evaluate(() => document.activeElement.id), "live-status", "Stop took the keyboard's place with it");
  assert.deepEqual([await answered(page), await page.evaluate(() => [reactor.closed, reactor.track.readyState])], ["false", [true, "ended"]]);
  await page.waitForTimeout(400);
  assert.deepEqual([await answered(page), await text(page, "#verdict-state")], ["false", "Not live"], "The ball got an answer without a session");
  await close();
  console.log("Passed every demo in one session, late and wrong answers, the camera's own click and quick changes with a stand-in SDK.");
}

/** The ball. The stand-in finds it in the canvas's own pixels, so this covers the steering loop end to end. */
export async function checkChase(open, root, shots) {
  const { page, close } = await open({ root, path: "/?demo=chase", setup: fakeCamera, api: ready });
  await page.evaluate(() => {
    window.sent = [];
    document.querySelector("#program").addEventListener("sent", event => { sent.push(event.detail); });
  });
  const last = () => page.evaluate(() => sent.at(-1));
  const settled = () => page.waitForFunction(() => sent.length > 40 && Math.abs(sent.at(-1).ball - sent.at(-1).crosshair) < 76 &&
    ["ball", "crosshair"].every(what => Math.abs(sent.at(-1)[what] - sent.at(-15)[what]) < 3), undefined, { timeout: 15_000 })
    .catch(async error => { throw new Error("The crosshair didn't settle on the ball: " + JSON.stringify(await page.evaluate(() => sent.filter((_, at) => !(at % 8)).slice(-24).map(({ ball, crosshair }) => [Math.round(ball), Math.round(crosshair)]))), { cause: error }); });
  assert.deepEqual([await page.locator(".controls").isVisible(), await text(page, "#hint")], [false, "The model moves the crosshair to the ball."], "Without a session nothing would follow the visitor's ball");
  await page.locator("#start:enabled").click();
  await said(page, "On target");
  assert.deepEqual([await page.locator(".controls").isVisible(), await text(page, "#hint")], [true, "Move the ball. The model moves the crosshair to it."]);
  const { ball, crosshair } = await last();
  assert.equal(ball, crosshair, "With reduced motion the ball waits for the visitor, on the crosshair");

  // Moved to either side, it's followed by the model's answers alone.
  for (const [press, side] of [[() => page.locator("[data-push='1']").click(), 1], [() => page.locator("[data-push='-1']").press("ArrowLeft"), -1]]) {
    const from = await last();
    await press();
    await page.waitForFunction(([ball, side]) => (sent.at(-1).ball - ball) * side > 250, [from.ball, side]);
    await settled();
    assert.ok(((await last()).crosshair - from.crosshair) * side > 100, "The crosshair didn't follow the ball");
  }
  // Dragged by hand, and then sent to where the picture is pressed.
  const { x, y, width, height } = await page.locator(".crop").boundingBox(), across = at => x + width * (.5 + at / 960);
  const start = await last();
  await page.mouse.move(across(start.ball), y + height / 2);
  await page.mouse.down();
  await page.mouse.move(across(start.ball + 120), y + height / 2, { steps: 4 });
  await page.waitForFunction(from => Math.abs(sent.at(-1).ball - from - 120) < 8, start.ball);
  await page.mouse.up();
  await page.mouse.click(across(-300), y + height / 2);
  await page.waitForFunction(() => Math.abs(sent.at(-1).ball + 300) < 8);

  // Every picture has a tag of its own, and they go round without a gap.
  const turns = await page.evaluate(() => sent.map(({ turn }) => turn));
  assert.ok(turns.every((turn, index) => !index || turn === turns[index - 1] % 255 + 1), "A tag was skipped or used twice");

  // Wrong answers are shown and counted. One about no picture, or an old one, does nothing.
  await settled();
  // The note is read with its answer: the next one takes its place soon after.
  const note = await page.evaluate(() => new Promise(done => {
    const read = id => document.getElementById(id).textContent;
    new MutationObserver((_, observer) => {
      if (!read("verdict-answer").includes("Not in view")) return;
      observer.disconnect();
      done(read("verdict-note"));
    }).observe(document.getElementById("verdict"), { childList: true, characterData: true, subtree: true });
    window.aim = "wait";
  }));
  assert.match(note, /^Wrong, it was in view$/);
  await page.evaluate(() => { window.blind = true; });
  await page.waitForTimeout(400);
  const [count, view] = [(await facts(page))[0], await page.evaluate(() => sent.length)];
  const [right, all] = count.split(" of ").map(Number);
  assert.ok(right < all && right > 5, count);
  await page.waitForTimeout(1600);
  for (const frame_turn of [await page.evaluate(at => sent[at - 1].turn, view), null, 0]) {
    await tell(page, "visual_decision", { task: "arena", choice: "fire", probability: 1, inference_ms: 1, frame_turn });
  }
  await tell(page, "visual_decision", { task: "inspection", choice: "pass", probability: 1, inference_ms: 1, frame_turn: (await last()).turn });
  assert.equal((await facts(page))[0], count, "An answer about an old picture counted");
  // With nothing to go on, the crosshair stops, and the last answer comes down.
  await status(page, "Waiting for a fresh answer");
  assert.equal(await answered(page), "false");
  assert.ok(await page.evaluate(() => Math.abs(sent.at(-1).crosshair - sent.at(-8).crosshair) < 1), "The crosshair went on without an answer");
  await page.evaluate(() => { window.aim = undefined; window.blind = false; });
  await page.locator("#verdict[data-answered=true]").waitFor();
  if (shots) await page.screenshot({ path: join(shots, "live-chase-loop.png") });
  await close();
  console.log("Passed moving the ball by button, key, hand and press, steering by answers alone, tags, wrong, old and missing answers in Chase with a stand-in SDK.");
}

/** Pause in a live session: the picture and the count hold, whatever the model goes on saying. */
export async function checkPause(open, root) {
  const { page, close } = await open({ root, path: "/?demo=chase", setup: fakeCamera, api: ready, reducedMotion: "no-preference" });
  await page.evaluate(() => {
    window.sent = [];
    document.querySelector("#program").addEventListener("sent", event => { sent.push(event.detail); });
  });
  const pause = page.locator("#pause"), state = () => text(page, "#verdict-state");
  const snapshot = () => page.evaluate(() => ({ sent: sent.length, turn: reactor.tag(), picture: document.querySelector("#program").toDataURL(),
    count: document.querySelector("#tally").textContent, verdict: document.querySelector("#verdict").textContent, state: document.querySelector("#verdict-state").textContent }));
  const holds = async why => {
    await page.waitForTimeout(150); // The last drawing may still be on its way to the screen.
    const before = await snapshot(), asked = await page.evaluate(() => reactor.inspected);
    assert.equal(before.state, "Paused", why);
    await page.waitForTimeout(3000); // Longer than an answer stays up without a newer one.
    assert.deepEqual(await snapshot(), before, why);
    assert.ok(await page.evaluate(() => reactor.inspected) > asked + 20, "The model should still be getting the picture");
  };
  await page.locator("#start:enabled").click();
  await page.locator("#verdict[data-answered=true]").waitFor();
  assert.equal(await pause.textContent(), "Pause");

  // While the ball is moving, with answers on their way.
  await page.locator("[data-push='1']").click();
  await page.waitForFunction(() => sent.length > 9 && Math.abs(sent.at(-1).ball - sent.at(-5).ball) > 30);
  await pause.click();
  assert.deepEqual([await pause.textContent(), await answered(page), await verdict(page)], ["Play", "false", "Paused"]);
  await holds("Something went on after Pause");
  // Not even a new, well-formed answer about the newest picture counts.
  const count = await text(page, "#tally");
  await tell(page, "visual_decision", { task: "arena", choice: "fire", probability: 1, inference_ms: 1, frame_turn: await page.evaluate(() => sent.at(-1).turn) });
  assert.deepEqual([await text(page, "#tally"), await answered(page)], [count, "false"]);

  const { length, ball } = await page.evaluate(() => ({ length: sent.length, ball: sent.at(-1).ball }));
  await pause.click();
  await page.locator("#verdict[data-answered=true]").waitFor();
  assert.deepEqual([await pause.textContent(), await state()], ["Pause", "Live"]);
  await page.waitForFunction(([length, ball]) => sent.length > length + 5 && Math.abs(sent.at(-1).ball - ball) > 5, [length, ball]);
  assert.equal(await page.evaluate(length => sent[length].turn === sent[length - 1].turn % 255 + 1, length), true);

  // Moving the ball goes on too, and then nothing else moves by itself.
  await pause.click();
  await holds("The second Pause didn't hold");
  await page.locator("[data-push='-1']").click();
  await page.locator("#verdict[data-answered=true]").waitFor();
  assert.deepEqual([await pause.textContent(), await state()], ["Play", "Live"]);

  // A lost task says so. Pause and Play mustn't cover that up.
  await tell(page, "state_update", { task: "signal" });
  await status(page, "The model was given another task.");
  for (let press = 0; press < 2; press++) {
    await pause.click();
    assert.deepEqual([await state(), await verdict(page)], ["Stopped", "No answer"]);
  }
  // Paused while the task starts.
  await page.evaluate(() => { window.hold = true; });
  await page.locator("#retry").click();
  await page.waitForFunction(() => window.answer);
  if (await pause.textContent() === "Play") await pause.click();
  await pause.click();
  await page.evaluate(() => { window.hold = false; answer(); });
  await holds("Pausing during a change didn't hold");
  // Another demo isn't paused in Chase's sense, and coming back starts fresh.
  await page.locator("#tab-cartons").click();
  await said(page, "Intact and closed");
  await page.locator("#tab-chase").click();
  await said(page, "On target");
  await close();
  console.log("Passed Pause in a live Chase session: while the ball moves, twice, after a lost task and during a change, with a stand-in SDK.");
}

/** Things that go wrong while changing, none of which may end the session. */
async function checkTrouble(open) {
  await Promise.all([
    (async () => {
      const { page, close } = await open(ready, "/?demo=cartons");
      await page.evaluate(() => { window.failures = { set_task: { code: "command_timeout", message: "No reply came." } }; });
      await page.locator("#start:enabled").click();
      await status(page, "No reply came.");
      assert.deepEqual([await answered(page), await text(page, "#verdict-state"), await text(page, "#verdict-note")], ["false", "Stopped", "No reply came."]);
      assert.ok(await page.locator("#stop").isVisible(), "A refused command ended the session");
      await page.evaluate(() => { window.failures = {}; });
      await page.locator("#retry").click();
      await said(page, "Intact and closed");
      assert.ok(await page.locator("#retry").isHidden());

      // An answer with nothing newer behind it is taken down.
      await page.evaluate(() => { window.blind = true; });
      await status(page, "Waiting for a fresh answer");
      assert.equal(await answered(page), "false");
      await page.evaluate(() => { window.blind = false; });
      await said(page, "Intact and closed");

      // Something else gave the model another task. Nothing that comes after that may show.
      const turn = await page.evaluate(() => reactor.tag());
      await page.evaluate(turn => {
        window.blind = true;
        reactor.tell("state_update", { task: "signal" });
        reactor.tell("visual_decision", { task: "inspection", choice: "pass", probability: 1, inference_ms: 1, frame_turn: turn });
      }, turn);
      await status(page, "The model was given another task.");
      assert.equal(await answered(page), "false", "A late answer followed the news that the task was lost");
      await page.evaluate(() => { window.blind = false; });
      await page.locator("#retry").click();
      await said(page, "Intact and closed");

      // A dropped connection gets the same track and the task again.
      await forget(page);
      await page.evaluate(() => reactor.drop());
      await until(page, "inspection");
      await said(page, "Intact and closed");
      assert.deepEqual(await page.evaluate(() => [reactor.reconnects, reactor.published, reactor.closed]), [1, 2, undefined]);
      // An error that isn't about the connection leaves the session alone.
      await page.evaluate(() => reactor.handlers.error({ operation: "schema", code: "schema_failed", message: "No schema" }));
      assert.ok(await page.locator("#stop").isVisible());

      // A hidden page sends nothing and starts over when it's back.
      await forget(page);
      const hide = hidden => page.evaluate(hidden => {
        Object.defineProperty(document, "hidden", { configurable: true, value: hidden });
        document.dispatchEvent(new Event("visibilitychange"));
      }, hidden);
      await hide(true);
      await status(page, "Paused while the page is hidden");
      assert.equal(await answered(page), "false");
      assert.deepEqual(await names(page), []);
      await hide(false);
      await until(page, "inspection");
      await said(page, "Intact and closed");

      await page.evaluate(() => { window.noReconnect = true; reactor.lastError = { code: "ice_failed" }; reactor.drop(); });
      await status(page, "The connection ended (ice_failed)");
      assert.equal(await page.evaluate(() => reactor.closed), true);
      await close();
    })(),
    (async () => {
      // A deployment that doesn't know Chase's task leaves the other demos working.
      const { page, close } = await open(ready, "/?demo=chase");
      await page.evaluate(() => { window.failures = { set_task: { code: "invalid_task", message: "command 'set_task' failed (invalid_task): Unknown task." } }; });
      await page.locator("#start:enabled").click();
      await status(page, "Unknown task.");
      assert.deepEqual([await verdict(page), await text(page, "#verdict-note")], ["No answer", "Unknown task."]);
      await page.evaluate(() => { window.failures = {}; });
      await page.locator("#tab-cartons").click();
      await said(page, "Intact and closed");
      // Without the tag there's no proof that the model has the new picture, so the change stops.
      await page.evaluate(() => { window.blind = true; });
      await page.locator("#live-boxes button").nth(2).click();
      await status(page, "didn’t confirm that it saw the new picture");
      assert.equal(await verdict(page), "No answer");
      await forget(page);
      await page.locator("#tab-checklist").click();
      await status(page, "didn’t confirm that it saw the new picture");
      assert.deepEqual(await names(page), ["set_task inspection"], "A list went out without the tag");
      await page.evaluate(() => { window.blind = false; });
      await page.locator("#retry").click();
      await until(page, "set_checklist");
      await settle(page);
      await checked(page, ["Mug", "Notebook"]);
      assert.equal(await text(page, "#verdict-note"), "Matches the picture");
      // After a failure the button still does what it says, and the model starts again on that picture.
      await page.evaluate(() => reactor.tell("state_update", { task: "signal" }));
      await status(page, "The model was given another task.");
      await forget(page);
      await panel(page, "Remove mug").click();
      await until(page, "set_checklist");
      await settle(page);
      await checked(page, ["Notebook"]);
      assert.equal(await text(page, "#verdict-note"), "Matches the picture");
      assert.ok(await panel(page, "Add mug").isVisible() && await page.locator("#retry").isHidden());
      await close();
    })(),
    (async () => {
      // A picture that stands still can't back a live answer.
      const { page, close } = await open(ready);
      await page.locator("#start:enabled").click();
      await until(page, "set_video_question");
      await settle(page);
      await decide(page, "waving");
      assert.equal(await answered(page), "true");
      const track = name => page.evaluate(name => testCamera.getVideoTracks()[0].dispatchEvent(new Event(name)), name);
      await track("mute");
      await status(page, "The camera paused.");
      await decide(page, "waving");
      assert.equal(await verdict(page), "No answer");
      await forget(page);
      await track("unmute");
      await until(page, "set_video_question");
      await settle(page);
      await decide(page, "pointing");
      assert.equal(await verdict(page), "Pointing");
      await page.evaluate(() => document.querySelector("#camera").pause());
      await status(page, "The video stopped moving");
      await decide(page, "pointing");
      assert.equal(await verdict(page), "No answer");
      await close();
    })(),
  ]);
  console.log("Passed refused tasks, a missing tag, a lost task, a frozen picture, reconnecting and a hidden page with a stand-in SDK.");
}

/** The checklist on the camera, where the visitor can change it while it runs. */
async function checkUpdates(open) {
  const { page, close } = await open(ready);
  const submit = async second => {
    await page.getByLabel("Object 2").fill(second);
    await page.getByRole("button", { name: "Update list" }).click();
  };
  const lists = async () => (await commands(page)).filter(([name]) => name === "set_checklist").map(([, args]) => args.items.split("\n")[1]);
  await page.locator("#start:enabled").click();
  await until(page, "set_checklist");
  await settle(page);
  await checked(page, ["Mug"]);
  assert.deepEqual(await states(page), ["In view", "Missing", "Missing"]);
  assert.equal(await text(page, "#live-step"), "168 ms");
  assert.equal(await verdict(page), "✓ Mug   − Phone   − Keys");
  await checked(page, [], { unclear: true });
  assert.deepEqual(await states(page), ["Unclear", "Unclear", "Unclear"]);

  // Edits made while a command is out wait their turn, and only the newest is sent.
  await page.evaluate(() => { window.hold = true; });
  for (const item of ["Spoon", "Fork", "Plate"]) await submit(item);
  assert.deepEqual(await lists(), ["Phone", "Spoon"], "Two updates were out at once");
  assert.deepEqual(await itemNames(page), ["Mug", "Phone", "Keys"], "The list in force stays until a new one is confirmed");
  await page.getByText("Waiting for a fresh answer").first().waitFor();
  assert.deepEqual(await itemNames(page), ["Mug", "Phone", "Keys"], "An old answer running out showed a list the model hasn't confirmed");
  await page.evaluate(() => answer());
  await page.waitForFunction(() => reactor.commands.filter(([name]) => name === "set_checklist").length === 3);
  assert.deepEqual(await itemNames(page), ["Mug", "Spoon", "Keys"]);
  await page.evaluate(() => { window.hold = false; answer(); });
  await page.locator("#live-items").filter({ hasText: "Plate" }).waitFor();
  assert.deepEqual(await lists(), ["Phone", "Spoon", "Plate"]);
  await checked(page, ["Mug"], { items: ["Mug", "Spoon", "Keys"], revision: 2 });
  assert.deepEqual(await states(page), ["Not checked", "Not checked", "Not checked"], "An older revision came back");

  await page.evaluate(() => { window.failures = { set_checklist: { code: "invalid_checklist", message: "Use object names for the checklist." } }; });
  await submit("Bowl");
  await page.locator("#items-error").filter({ hasText: "The model didn’t accept that list. Use object names" }).waitFor();
  await checked(page, ["Plate"]);
  assert.deepEqual(await states(page), ["Missing", "In view", "Missing"], "A refused list replaced the one in force");
  // If a command timed out but the model applied it, its results say so and the page follows.
  await checked(page, [], { items: ["Mug", "Bowl", "Keys"], revision: 4 });
  assert.deepEqual(await itemNames(page), ["Mug", "Bowl", "Keys"]);
  await submit("");
  await page.getByLabel("Object 1").fill("");
  await page.getByLabel("Object 3").fill("");
  await page.getByRole("button", { name: "Update list" }).click();
  await page.locator("#items-error").filter({ hasText: "Name at least one object." }).waitFor();

  // Stopping with a command out drops its answer and the edit queued behind it.
  await page.evaluate(() => { window.failures = {}; window.hold = true; });
  await submit("Cup");
  await submit("Jar");
  const sent = (await lists()).length;
  await page.locator("#stop").click();
  assert.equal(await page.evaluate(() => testCamera.active), false, "The camera must stop at once");
  assert.ok(await page.locator("#start").isDisabled(), "Start must wait for the session to close");
  await page.evaluate(() => answer());
  assert.equal((await lists()).length, sent);
  await page.evaluate(() => closeReactor());
  await page.locator("#start:enabled").waitFor();
  await close();
  console.log("Passed overlapping edits, a refused list, late results and stop checks with a stand-in SDK.");
}

/** The line for a turn: waiting in it, being called, and every way out of it. */
async function checkWaiting(open, shots) {
  const words = async (page, expected) => { await status(page, expected); assert.equal((await text(page, "#live-status")).trim(), expected); };
  const shown = page => page.locator(".dock button:visible").allTextContents();
  const queue = (options, config = {}) => { const line = createLine(options); return { line, api: { "/api/config": online(config), ...line.api } }; };
  await Promise.all([
    ...[[1280, 800], [390, 844], [320, 568], [667, 375]].map(async ([width, height]) => {
      const { line, api } = queue({ ahead: 3 }, { ahead: 3 });
      const { page, close } = await open(api, "/?demo=cartons", { width, height });
      const where = `at ${width} by ${height}`;
      const fits = async (name, expected) => {
        assert.deepEqual(await shown(page), expected, `${name} ${where}`);
        const { wide, boxes } = await page.evaluate(() => ({ wide: document.documentElement.scrollWidth > innerWidth,
          boxes: [...document.querySelectorAll(".dock > :is(button:not([hidden]), .say)")].map(node => node.getBoundingClientRect().toJSON()) }));
        assert.ok(!wide, `${name} overflows ${where}`);
        for (const { top, bottom } of boxes) assert.ok(top >= 0 && bottom <= height, `${name}: the dock runs from ${top} to ${bottom} ${where}`);
        if (shots) await page.screenshot({ path: join(shots, `line-${name}-${width}.png`) });
      };
      const title = await page.title();
      await words(page, "3 people ahead of you. Turns last up to 60 seconds.");
      await fits("busy", ["Join the line"]);
      await page.locator("#start").click();
      await words(page, "You’re number 3 in line, about 3 minutes.");
      await fits("waiting", ["Leave the line"]);
      // The recorded demos go on, and moving between them doesn't cost the visitor their place.
      for (const demo of ["chase", "cartons", "camera", "checklist"]) {
        await page.locator("#tab-" + demo).click();
        // These two play what was recorded even for a visitor who asks for less motion.
        if (demo === "cartons" || demo === "checklist") await page.locator("#verdict-state", { hasText: "Recorded" }).waitFor();
        assert.deepEqual(await shown(page), ["Leave the line"], demo);
      }
      assert.deepEqual([line.joins, line.heard, await page.evaluate(() => [!!window.testCamera, !!window.reactor])], [1, ["hello"], [false, false]]);
      line.say({ type: "waiting", place: 1, seconds: 20 });
      await words(page, "You’re next, less than a minute.");
      line.say({ type: "called", seconds: 30 });
      await words(page, "It’s your turn. Press Start.");
      assert.ok((await page.title()).startsWith("Your turn"), "The tab must say so, since the visitor may be in another one");
      const [first, second] = await shown(page);
      assert.match(first, /^Start your turn \((30|29|28)\)$/);
      assert.equal(second, "Leave the line");
      await page.evaluate(() => document.fonts.ready);
      await fits("called", [first, second]);
      await page.locator("#start").click();
      await until(page, "set_checklist");
      assert.deepEqual([line.heard, await page.evaluate(() => joined), await page.title()], [["hello", "start"], ["jwt", "session"], title]);
      await page.locator("#stop").click();
      assert.ok(await page.locator("#start").isDisabled(), "Start must wait for the session to close");
      await page.waitForFunction(() => window.closeReactor);
      assert.deepEqual(line.heard, ["hello", "start", "leave"], "The next visitor has to wait for a turn that's over");
      await page.evaluate(() => closeReactor());
      await page.locator("#start:enabled").waitFor();
      await words(page, "Stopped");
      await close();
    }),
    (async () => {
      // Leaves, joins again, misses the turn, and joins once more.
      const { line, api } = queue({ ahead: 1 }, { ahead: 1 });
      const { page, close } = await open(api, "/?demo=cartons");
      await words(page, "1 person ahead of you. Turns last up to 60 seconds.");
      await page.locator("#start:enabled").click();
      await status(page, "You’re next, about a minute.");
      await page.locator("#stop").click();
      await words(page, "You left the line");
      assert.deepEqual(line.heard, ["hello", "leave"]);
      await page.locator("#start:enabled").click();
      await status(page, "You’re next");
      line.say({ type: "called", seconds: 2 });
      await status(page, "It’s your turn");
      line.say({ type: "ended", reason: "missed" });
      await words(page, "Your turn went to the next person. Join again when you’re ready.");
      await page.locator("#start:enabled").click();
      await status(page, "You’re next");
      assert.equal(line.joins, 3);
      await close();
    })(),
    (async () => {
      // The connection drops twice: in line, and at the moment the visitor presses Start.
      const { line, api } = queue({ ahead: 2 });
      const { page, close } = await open(api, "/?demo=cartons");
      await page.locator("#start:enabled").click();
      await status(page, "You’re number 2 in line, about 2 minutes.");
      line.drop();
      await page.waitForTimeout(700);
      assert.deepEqual([line.heard, line.joins], [["hello", "hello"], 1], "A dropped connection cost the visitor their place");
      line.say({ type: "called", seconds: 30 });
      await status(page, "It’s your turn");
      line.drop();
      await page.locator("#start").click();
      await page.waitForTimeout(700);
      line.say({ type: "called", seconds: 28 });
      await until(page, "inspection");
      assert.deepEqual(line.heard, ["hello", "hello", "hello", "start"]);
      // The server ends the turn, whatever the page's own clock says.
      line.say({ type: "ended", reason: "time" });
      await words(page, "Time’s up");
      await page.waitForFunction(() => reactor.closed);
      await close();
    })(),
    (async () => {
      // The model doesn't start.
      const { line, api } = queue();
      line.start = () => line.say({ type: "ended", reason: "failed" });
      const { page, close } = await open(api, "/?demo=cartons");
      await words(page, "Your turn lasts up to 60 seconds, for all four demos.");
      await page.locator("#start:enabled").click();
      await words(page, "The model didn’t start. Try again in a minute.");
      await page.locator("#start:enabled").waitFor();
      await close();
    })(),
    (async () => {
      const { page, close } = await open({ "/api/config": online(), "/api/join": json({ error: "The line is full. Try again in a few minutes." }, 429) });
      await page.locator("#start:enabled").click();
      await words(page, "The line is full. Try again in a few minutes.");
      assert.equal(await page.evaluate(() => !!window.testCamera), false);
      await page.locator("#start:enabled").waitFor();
      await close();
    })(),
    (async () => {
      const { page, close } = await open({ "/api/config": online({ retryAfter: 5 * 3600 }) });
      await page.getByText("Opens in 5 h").waitFor();
      await status(page, "Today’s live turns are used up.");
      assert.ok(await page.locator("#start").isDisabled());
      await close();
    })(),
  ]);
  console.log("Passed joining the line, waiting on four screens, being called, leaving, missing a turn, dropped connections, a full line and the daily limit with a stand-in server.");
}

/** On every screen the picture and the model's answer are in view together before anyone scrolls, and
 * they stay there while the visitor uses the controls and what's under them. */
async function checkInView(open, shots, seen) {
  const demos = [["cartons", "inspection"], ["chase", "arena"], ["checklist", "set_checklist"], ["camera", "set_video_question"]];
  await Promise.all([[320, 568], [390, 844], [773, 978], [667, 375], [1024, 768], [1280, 800], [1440, 900], [1920, 1080]].map(async ([width, height]) => {
    const { page, close } = await open(ready, "/?demo=cartons", { width, height });
    const jump = selector => page.locator(selector).evaluate(node => node.click()); // A real click could scroll.
    const state = () => text(page, "#verdict-state");
    const onScreen = async (selector, where) => {
      const { top, bottom } = await page.locator(selector).evaluate(node => node.getBoundingClientRect().toJSON());
      assert.ok(top >= 0 && bottom <= height, `${where}: ${selector} runs from ${top} to ${bottom}`);
    };
    await page.evaluate(() => document.fonts.ready);
    for (const [demo, command] of demos) {
      const where = `live ${demo} at ${width} by ${height}`;
      await jump("#tab-" + demo);
      await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
      if (demo === "cartons" || demo === "camera") {
        await page.locator("#start:enabled").waitFor();
        await seen(page, where + ", before it starts");
        await onScreen("#start", where);
        await jump("#start");
      }
      await until(page, command);
      if (demo === "camera" || demo === "checklist") assert.equal(await state(), "Waiting", where);
      await seen(page, where + ", waiting");
      await settle(page);
      if (demo === "camera") await decide(page, "no hand in view");
      if (demo === "checklist") await checked(page, ["Mug"]);
      await page.locator("#verdict[data-answered=true]").waitFor();
      assert.equal(await state(), "Live", where);
      await seen(page, where + ", answered");
      await onScreen("#stop", where);
      if (demo === "chase") {
        await page.evaluate(() => { window.aim = "wait"; });
        await page.locator("#verdict-note", { hasText: "Wrong, it was in view" }).waitFor();
        await seen(page, where + ", with a wrong answer");
        if (shots) await page.screenshot({ path: join(shots, `live-chase-wrong-${width}.png`) });
        await jump("#pause");
        await jump("#pause");
        assert.equal(await state(), "Paused", where);
        await seen(page, where + ", paused");
        if (shots) await page.screenshot({ path: join(shots, `live-chase-paused-${width}.png`) });
        await page.evaluate(() => { window.aim = undefined; });
        await jump("[data-push='1']");
        await page.locator("#verdict[data-answered=true]").waitFor();
      }
      if (shots) await page.screenshot({ path: join(shots, `live-${demo}-${width}.png`) });
      // Any control the visitor goes to must show with the picture, not under it.
      const controls = page.locator("#live-panel :is(button, summary):visible:enabled");
      for (const [name, control] of [["last", controls.last()], ["first", controls.first()]]) {
        await control.evaluate(node => { document.documentElement.style.scrollBehavior = "auto"; node.focus(); });
        const [stage, answer] = await page.locator("#stage, #verdict").evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
        assert.ok(stage.top >= -1 && answer.bottom <= height + 1, `${where}, at the ${name} control: the picture starts at ${stage.top} and its answer ends at ${answer.bottom}`);
        assert.ok(await control.evaluate(node => {
          const box = node.getBoundingClientRect(), at = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
          return node === at || node.contains(at);
        }), `${where}: something covers the ${name} control`);
      }
      const small = await page.locator("#live-panel :is(button, input, select, textarea, summary):visible").evaluateAll(nodes =>
        nodes.filter(node => node.getBoundingClientRect().height < 44).map(node => node.id || node.textContent));
      assert.deepEqual(small, [], `Small controls in ${where}`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${where} overflows`);
    }
    // The most answers there can be, about as long as the model’s limit on text allows. The list may scroll, but nothing else gives way.
    await panel(page, "Your own").evaluate(node => node.click());
    await page.locator("#video-question").fill("Which of these is it?");
    await page.locator("#video-options").evaluate((node, value) => { node.value = value; node.dispatchEvent(new Event("input", { bubbles: true })); },
      Array.from({ length: 8 }, (_, at) => `answer ${at} with a longer name`).join("\n"));
    await forget(page);
    await page.locator("#ask:enabled").waitFor();
    await jump("#ask");
    await until(page, "set_video_question").catch(async error => { throw new Error(`The long list wasn't asked: ${await text(page, "#video-error")}`, { cause: error }); });
    await jump("#video-edit > summary");
    await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
    await settle(page);
    await decide(page, "answer 0 with a longer name");
    const kept = await page.evaluate(() => {
      const panel = document.querySelector("#verdict").getBoundingClientRect(), time = document.querySelector(".speed").getBoundingClientRect();
      return { time: !time.height || time.top >= panel.top && time.bottom <= panel.bottom + 1, open: document.querySelector("#video-edit").open };
    });
    assert.deepEqual(kept, { time: true, open: false }, `The model time with eight long answers at ${width} by ${height}`);
    if (shots) await page.screenshot({ path: join(shots, `live-long-${width}.png`) });
    // The longest answer, a low estimate and an open form.
    await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
    await jump("[data-live=event]");
    await until(page, "set_video_event");
    await settle(page);
    await happened(page);
    await seen(page, `a live event at ${width} by ${height}`);
    await onScreen("#stop", "a live event");
    await jump("#stop");
    await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
    assert.deepEqual([await state(), await answered(page)], ["Not live", "false"], "An answer outlived its session");
    await close();
  }));
  console.log("Passed the live picture and its answer in view together, without scrolling, on eight screens in every demo, and with the longest list of answers.");
}

/** The tour that smoke.mjs takes of a real deployment, on the stand-in. This is a check of the tour. */
export async function checkTour(open, root) {
  // From the same first click as the real one. A shortcut here once hid a tour that couldn't finish.
  const { page, close } = await open({ root, path: "/?demo=camera", setup: fakeCamera, api: ready });
  await page.evaluate(() => {
    window.answers = true;
    window.judged = [];
    document.querySelector("#program").addEventListener("answer", ({ detail }) => { judged.push(detail); });
  });
  const said = [], { frames, answers } = await tour(page, { chaseSeconds: 8, log: line => said.push(line) });
  // Every answer is in what it prints, the wrong ones too. The stand-in passes every box.
  for (const [box, note] of [["Sealed", "Correct. The box is intact and closed"], ["Torn", "Wrong. The box is torn"],
    ["Sealed, tall", "Correct. The box is intact and closed"], ["Open", "Wrong. The box is open"]]) {
    assert.ok(said.some(line => line.startsWith(`cartons, ${box}: Intact and closed 0.90 (${note}), `)), box + "\n" + said.join("\n"));
  }
  const matrix = said.find(line => line.startsWith("chase, by where the ball was: "));
  assert.equal([...matrix.matchAll(/: (\d+)/g)].reduce((sum, [, count]) => sum + Number(count), 0), answers.length, matrix);
  const wrong = Number(said.find(line => / answers about /.test(line)).match(/, (\d+) wrong/)[1]);
  assert.equal(said.filter(line => /^chase, wrong at \d/.test(line)).length, wrong, said.join("\n"));
  assert.ok(said.includes("chase, paused: nothing moved and nothing counted for 2 s, and moving the ball went on"), said.join("\n"));
  // Each change is reported with its own answer and time, not those of the change before.
  assert.deepEqual(said.filter(line => / changed: /.test(line)), [
    ["Mug", "− Mug ✓ Notebook"], ["Notebook", "− Mug − Notebook"], ["Mug", "✓ Mug − Notebook"], ["Notebook", "✓ Mug ✓ Notebook"],
  ].map(([item, list]) => `checklist, ${item} changed: ${list}, right`), said.join("\n"));
  assert.ok(said.some(line => /^camera, .*: 0\.10 \(Its estimate/.test(line)), said.join("\n"));
  for (const start of ["camera, Mug and Notebook: Missing,Missing, ", "camera, checklist of Mug and Notebook: − Mug ✓ Notebook, ",
    "camera, What is the person doing with their hand? (last 4 s): Waving 0.70 (", "camera, Which way does the hand move across the picture? (last 4 s): Left to right 0.70 ("]) {
    assert.ok(said.some(line => line.startsWith(start)), start + "\n" + said.join("\n"));
  }
  assert.ok(frames.length > 60 && frames.every((frame, at) => frame.length === 3 && frame.every(Number.isFinite) && (!at || frame[0] >= frames[at - 1][0])));
  checkRun({ frames, answers });
  assert.ok(answers.every(({ elapsed }) => elapsed > 0 && elapsed < 1500));
  // Each score and its bounds are the ones the page gave, to the last digit.
  const keep = ({ choice, probability, inference_ms, right, elapsed, from, to }) => ({ choice, probability, inference_ms, right, elapsed, from, to });
  const judged = (await page.evaluate(() => window.judged)).map(keep), first = judged.findIndex(({ elapsed }) => elapsed === answers[0].elapsed);
  assert.deepEqual(answers.map(keep), judged.slice(first, first + answers.length));
  await close();
  console.log("Passed the live tour of all four demos, and the Chase recording it makes, with a stand-in SDK.");
}

export async function checkSessions(open, root, shots, seen) {
  const visit = (api, path = "/?demo=camera", size = {}) => open({ root, path, setup: fakeCamera, api, ...size });
  const checklist = async api => {
    const opened = await visit(api);
    await panel(opened.page, "Checklist").click();
    return opened;
  };
  await Promise.all([checkSwitching(visit), checkTrouble(visit), checkUpdates(checklist), checkWaiting(visit, shots), checkInView(visit, shots, seen)]);
}
