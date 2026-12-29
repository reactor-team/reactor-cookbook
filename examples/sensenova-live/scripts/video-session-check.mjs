// Checks questions about the visitor's own camera for ui-check.mjs. The SDK is a stand-in and every
// answer here is made up, so these cover the page and say nothing about the model.
import assert from "node:assert/strict";
import { join } from "node:path";
import { fakeCamera } from "./browser.mjs";
import { commands, createLine, decide, forget, happened, names, panel, ready, SDK, settle, status, tell, text, until, verdict } from "./session-check.mjs";

const LABELS = ["waving", "thumbs up", "pointing", "victory sign", "rock horns", "OK sign", "something else", "no hand in view"];
const error = (page, words) => page.locator("#video-error").filter({ hasText: words }).waitFor();
const asked = (page, words) => page.locator("#verdict-asked").filter({ hasText: words }).waitFor();
const chosen = page => page.locator('#video-answers [aria-current="true"] span').allTextContents();
const refusal = { set_video_question: { code: "invalid_question", message: "command 'set_video_question' failed (invalid_question): Use plain text." } };

/** Nothing from a session may still look current once it's over. */
async function checkCleared(page) {
  assert.equal(await page.locator("#verdict").getAttribute("data-answered"), "false");
  assert.equal(await page.locator("#video-answers li").count(), 0);
  assert.ok(await page.locator("#video-times").isHidden());
  assert.deepEqual([await text(page, "#verdict-score"), await text(page, "#video-covered"), await text(page, "#live-step"), await text(page, "#live-said")], ["", "—", "—", ""]);
  assert.ok(await page.locator("#time-left").isHidden());
}
async function begin(open, api = {}) {
  const opened = await open({ ...ready, ...api });
  await opened.page.locator("#start:enabled").click();
  await until(opened.page, "set_video_question");
  await settle(opened.page);
  return opened;
}

async function checkQuestions(open, shot) {
  const { page, close } = await begin(open);
  assert.deepEqual((await commands(page))[1], ["set_video_question",
    { question: "What is the person doing with their hand?", options: LABELS.join("\n"), window_seconds: 4 }]);
  assert.equal(await text(page, "#verdict-asked"), "What is the person doing with their hand? (last 4 s)");
  await tell(page, "checklist_result", { items: ["Mug"], visible: ["Mug"], unclear: false, revision: 9, inference_ms: 1 });
  assert.equal(await text(page, "#live-step"), "—", "A checklist result showed during a video question");

  await decide(page, "waving");
  assert.deepEqual(await page.locator("#video-answers li").allTextContents(),
    ["waving0.70", ...LABELS.slice(1).map(label => label + "0.10")]);
  assert.deepEqual([await verdict(page), await text(page, "#verdict-score"), await text(page, "#verdict-note")], ["Waving", "0.70", "7.5 s of video"]);
  assert.deepEqual([await text(page, "#video-covered"), await text(page, "#video-gap"), await text(page, "#video-clock"), await text(page, "#live-step")],
    ["7.5 s", "0.5 s", "Approximate", "182 ms"]);
  assert.equal(await text(page, "#live-said"), "Waving");
  // Every row is readable on black, and its bar stays in the space under the text.
  for (const [color, bar, space] of await page.locator("#video-answers li").evaluateAll(rows =>
    rows.map(row => [getComputedStyle(row).color, parseFloat(getComputedStyle(row, "::after").height), parseFloat(getComputedStyle(row).paddingBottom)]))) {
    assert.ok(color.match(/\d+/g).slice(0, 3).every(part => part > 160) && bar < space, `Unreadable answer: ${color}, with a ${bar}px bar in ${space}px`);
  }
  await shot(page, "live-question");

  // Answers from another connection, or to an earlier question, never replace this page's.
  await decide(page, "pointing", { source_id: 8 });
  await decide(page, "pointing", { revision: 0 });
  assert.deepEqual(await chosen(page), ["waving"]);
  // Screen readers hear one answer every few seconds, not every update.
  await decide(page, "thumbs up");
  assert.deepEqual([await verdict(page), await text(page, "#live-said")], ["Thumbs up", "Waving"]);

  // A sample asks at once, with its own answers, and the picture goes on without a new tag.
  await forget(page);
  await panel(page, "Hand direction").click();
  await asked(page, "Which way does the hand move across the picture? (last 4 s)");
  assert.deepEqual(await names(page), ["set_video_question"]);
  assert.equal(await panel(page, "Hand direction").getAttribute("aria-pressed"), "true");
  assert.match(await text(page, "#sample-answers"), /^Answers: left to right, right to left/);
  await decide(page, "waving", { revision: 1, labels: LABELS });
  await checkUnanswered(page, "A late answer to the old question showed");
  await decide(page, "left to right");
  assert.equal(await verdict(page), "Left to right");

  // Mistakes the model would refuse are caught here and cost no command.
  await panel(page, "Your own").click();
  assert.equal(await page.evaluate(() => document.activeElement.id), "video-question");
  assert.equal((await commands(page)).length, 1, "Opening the form asked something");
  const options = page.locator("#video-options");
  for (const [value, words] of [["only one", "two to eight"], [Array(9).fill(0).map((_, i) => "answer " + i).join("\n"), "two to eight"],
    ["yes\nYES", "different label"], ["yes\n" + "n".repeat(33), "32 characters"], ["yes\n<no>", "angle brackets"],
    ["yes: " + "é".repeat(230) + "\nno", "too long"]]) {
    await options.fill(value);
    await page.locator("#ask").click();
    await error(page, words);
  }
  assert.equal((await commands(page)).length, 1);
  assert.equal(await verdict(page), "Left to right", "A mistake in the form took the answer down");

  // While a new question is out, the old one keeps its name and its answers.
  await options.fill("yes: a hand is waving\nno");
  await page.locator("#video-question").fill("Is someone waving?");
  await page.locator("#video-window").selectOption("8");
  await page.evaluate(() => { window.hold = true; });
  await page.locator("#video-question").press("Enter");
  await error(page, "still for the last request");
  assert.ok(await page.locator("#ask").isDisabled(), "Two questions could be out at once");
  assert.match(await text(page, "#verdict-asked"), /^Which way does the hand move/);
  await page.evaluate(() => { window.hold = false; answer(); });
  await asked(page, "Is someone waving? (last 8 s)");
  await page.locator("#ask:enabled").waitFor();
  assert.equal(await text(page, "#video-error"), "");
  await decide(page, "yes");
  assert.deepEqual(await chosen(page), ["yes: a hand is waving"]);

  // The visitor's own words are still there after a sample.
  await panel(page, "Nod or shake").click();
  await asked(page, "How does the person move their head?");
  await panel(page, "Your own").click();
  assert.deepEqual([await page.locator("#video-question").inputValue(), await options.inputValue()], ["Is someone waving?", "yes: a hand is waving\nno"]);
  await page.locator("#ask").click();
  await asked(page, "Is someone waving? (last 8 s)");
  await decide(page, "yes");

  // A refusal changes nothing.
  await page.evaluate(failures => { window.failures = failures; }, refusal);
  await page.locator("#ask").click();
  await error(page, "The model refused that. Use plain text.");
  assert.equal(await verdict(page), "Yes");
  assert.ok(await page.locator("#stop").isVisible());
  // Any other failure proves nothing, and a late confirmation still counts.
  await page.evaluate(() => { window.failures = { set_video_question: { code: "command_timeout", message: "No reply" } }; });
  await page.locator("#ask").click();
  await error(page, "hasn’t confirmed that");
  await tell(page, "state_update", { task: "video", question: "Late one?", options: ["yes", "no"],
    option_descriptions: { yes: "yes", no: "no" }, window_seconds: 4, revision: 19, source_id: 7, blocked_by: null });
  assert.equal(await text(page, "#verdict-asked"), "Late one? (last 4 s)");
  assert.equal(await text(page, "#video-error"), "");

  // An answer with nothing newer behind it is taken down.
  await decide(page, "yes", { revision: 19, labels: ["yes", "no"] });
  assert.deepEqual(await chosen(page), ["yes"]);
  await status(page, "Waiting for a fresh answer");
  await checkUnanswered(page, "A stale answer stayed");

  // Stopping with a command out drops its answer.
  await page.evaluate(() => { window.failures = {}; window.hold = true; });
  await page.locator("#ask").click();
  await page.locator("#stop").click();
  assert.deepEqual(await page.evaluate(() => [testCamera.active, reactor.closed]), [false, true]);
  await page.evaluate(() => answer());
  await decide(page, "yes", { revision: 19, labels: ["yes", "no"] });
  await status(page, "Stopped");
  await checkCleared(page);
  await page.evaluate(() => closeReactor());
  await page.locator("#start:enabled").waitFor();
  await close();
  console.log("Passed camera questions, samples, input limits, late, refused and unconfirmed commands, stale answers and stop with a stand-in SDK.");
}
async function checkUnanswered(page, message) {
  assert.deepEqual([await page.locator("#verdict").getAttribute("data-answered"), await page.locator("#video-answers li").count()], ["false", 0], message);
}

/** The whole path by keyboard, on events. */
async function checkEvents(open, shot) {
  const { page, close } = await open(ready);
  const press = async (key, times = 1) => { for (let time = 0; time < times; time++) await page.keyboard.press(key); };
  const focused = () => page.evaluate(() => document.activeElement.id || document.activeElement.textContent);
  await page.locator("#start:enabled").waitFor();
  await page.locator("#tab-camera").focus();
  await press("Tab", 2);
  await press("Space");
  assert.equal(await panel(page, "Event").getAttribute("aria-pressed"), "true");
  assert.equal(await focused(), "Event", "Choosing took the keyboard's place");
  assert.ok(await page.locator("#items-form").isHidden());
  await press("Tab", 5); // Past Checklist and the three samples.
  assert.equal(await focused(), "Your own");
  await press("Enter");
  assert.equal(await focused(), "video-event");
  assert.ok(await page.locator("#video-options").isHidden());
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.type("Someone claps");
  await press("Enter");
  assert.ok(await page.evaluate(() => !window.reactor), "Asking must not start a session");
  assert.equal(await panel(page, "Your own").getAttribute("aria-pressed"), "true");
  await page.locator("#start").focus();
  await press("Enter");
  await until(page, "set_video_event");
  assert.deepEqual((await commands(page))[1], ["set_video_event", { event: "Someone claps", window_seconds: 4 }]);
  await settle(page);

  await happened(page);
  await page.locator("#live-panel details", { has: page.locator("#video-times") }).evaluate(node => { node.open = true; });
  const facts = () => page.locator("#video-times dd:visible").allTextContents();
  assert.deepEqual(await facts(), ["0.81", "about 5.0 to 2.5 s before the last frame", "0.60"]);
  assert.deepEqual([await verdict(page), await text(page, "#verdict-score")], ["0.81", ""]);
  assert.equal(await text(page, "#verdict-note"), "Its estimate, from 0 to 1, that it happened. If so: about 5.0 to 2.5 s before the last frame");
  const bar = await page.locator("#video-bar").evaluate(node => [node.style.left, node.style.width].map(parseFloat));
  assert.ok(Math.abs(bar[0] - 100 / 3) < .01 && Math.abs(bar[1] - 100 / 3) < .01);
  await shot(page, "live-camera-event");
  // The model gives times for an event that isn't there, so its low estimate has to lead.
  await happened(page, { clock: "capture", present_probability: .02 });
  assert.deepEqual(await facts(), ["0.02", "5.0 to 2.5 s before the last frame", "0.60"]);
  assert.equal(await verdict(page), "0.02");
  assert.equal(await text(page, "#video-clock"), "From the sender");

  // From an event to a question without a new session.
  await forget(page);
  await panel(page, "Question").click();
  await asked(page, "What is the person");
  await until(page, "set_video_question");
  await happened(page, { revision: 1 });
  assert.ok(await page.locator("#video-times").isHidden(), "A late event result showed under a question");

  // Another connection's video takes over, then one nobody can name, then this one again.
  const camera = source => tell(page, "state_update", { task: "video", question: "Which way?", options: LABELS,
    option_descriptions: {}, window_seconds: 8, revision: 2, blocked_by: null, ...source });
  await settle(page);
  await decide(page, "waving");
  await camera({ source_id: 8 });
  await status(page, "another connection");
  await decide(page, "waving");
  await decide(page, "waving", { source_id: 8 });
  await checkUnanswered(page, "Another connection's video was shown as this one's");
  await camera({ source_id: null, blocked_by: "unknown_sender" });
  await status(page, "can’t tell which connection");
  await camera({ source_id: 7 });
  await decide(page, "pointing");
  await checkUnanswered(page, "This page's video needs a whole window of its own after another's");
  await settle(page);
  await decide(page, "pointing");
  assert.deepEqual(await chosen(page), ["pointing"]);

  // The model can be moved to another task, or to a question this page never sent.
  await tell(page, "state_update", { task: "packing", revision: 3 });
  await status(page, "given another task");
  await checkUnanswered(page, "An answer stayed after the model left the question");
  await page.locator("#retry").click();
  await until(page, "set_video_question");
  await settle(page);
  await decide(page, "waving");
  assert.deepEqual(await chosen(page), ["waving"]);
  await decide(page, "waving", { revision: 8 });
  await status(page, "didn’t ask");
  await decide(page, "waving", { revision: 3 });
  await checkUnanswered(page, "The question on the page was over, and its late answer came back");
  await page.evaluate(() => { window.nextRevision = 11; });
  await page.locator("#retry").click();
  await until(page, "set_video_question");
  await settle(page);
  await decide(page, "pointing");
  assert.deepEqual(await chosen(page), ["pointing"]);

  // The camera can go away on its own. The session stays, for the other demos or another try.
  await forget(page);
  await page.evaluate(() => testCamera.getVideoTracks()[0].dispatchEvent(new Event("ended")));
  await status(page, "The camera stopped");
  await checkUnanswered(page, "An answer stayed after the camera stopped");
  assert.equal(await page.evaluate(() => reactor.closed), undefined);
  await page.locator("#start:enabled").filter({ hasText: "Turn on camera" }).click();
  await until(page, "set_video_question");
  await close();
  console.log("Passed camera events, keyboard use, sender changes, task changes and a stopped camera with a stand-in SDK.");
}

/** Nothing can be asked until the video is sent, and a stop is a stop at any point. */
async function checkStartup(open) {
  const pending = async () => {
    const opened = await open(ready);
    await opened.page.evaluate(() => { window.holdTrack = true; });
    await opened.page.locator("#start:enabled").click();
    await opened.page.waitForFunction(() => window.publishing);
    assert.ok(await opened.page.locator("#ask").isDisabled(), "Ask opened during startup");
    // Even a submit that gets past the button sends nothing.
    await opened.page.evaluate(() => document.querySelector("#video-form").dispatchEvent(new Event("submit", { cancelable: true })));
    assert.deepEqual(await commands(opened.page), []);
    return opened;
  };
  const over = async (page, message) => {
    await status(page, message);
    assert.deepEqual(await page.evaluate(() => [testCamera.active, reactor.closed]), [false, true]);
    assert.ok(await page.locator("#ask").isDisabled());
    await checkCleared(page);
  };
  await Promise.all([
    (async () => {
      const { page, close } = await pending();
      // A sample chosen while connecting is the question the session starts with.
      await panel(page, "Pick up or put down").click();
      await page.evaluate(() => publishing.done());
      await until(page, "set_video_question");
      assert.equal((await commands(page))[1][1].question, "What happens to the object?");
      await close();
    })(),
    ...[["fail", "The video could not be sent."], ["done", "Stopped"]].map(async ([end, message]) => {
      const { page, close } = await pending();
      if (end === "done") await page.locator("#stop").click();
      await page.evaluate(end => publishing[end](), end);
      await page.waitForTimeout(100);
      await over(page, message);
      assert.deepEqual(await commands(page), [], "Something was asked after the session ended");
      await close();
    }),
    (async () => {
      // A refused first question leaves the session up, so it can be fixed and sent again.
      const { page, close } = await open(ready);
      await page.evaluate(failures => { window.failures = failures; }, refusal);
      await page.locator("#start:enabled").click();
      await status(page, "Use plain text.");
      await page.evaluate(() => { window.failures = {}; });
      await page.locator("#ask:enabled").click();
      await until(page, "set_video_question");
      await settle(page);
      await decide(page, "waving");
      assert.equal(await verdict(page), "Waving");
      await close();
    })(),
    (async () => {
      const { page, close } = await open(ready);
      await page.evaluate(() => Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
        value: async () => { throw new DOMException("no", "NotAllowedError"); } }));
      await page.locator("#start:enabled").click();
      await status(page, "Camera access was blocked.");
      assert.ok(await page.evaluate(() => !window.reactor), "A session opened without a camera to send");
      await page.locator("#start:enabled").waitFor();
      await close();
    })(),
    (async () => {
      // Stopping while the camera prompt is up must not leave the camera on.
      const { page, close } = await open(ready);
      await page.evaluate(() => {
        const real = navigator.mediaDevices.getUserMedia;
        Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
          value: async () => { await new Promise(done => { window.allow = done; }); return real(); } });
      });
      await page.locator("#start:enabled").click();
      await page.waitForFunction(() => window.allow);
      await page.locator("#stop").click();
      await page.evaluate(() => allow());
      await page.waitForFunction(() => window.testCamera && !testCamera.active);
      assert.ok(await page.evaluate(() => !window.reactor));
      await close();
    })(),
  ]);
  console.log("Passed camera startup with an early choice, a refusal, a failed track, a blocked camera and early stops with a stand-in SDK.");
}

async function checkEndings(open) {
  const ended = async (message, act, api) => {
    const { page, close } = await begin(open, api);
    await decide(page, "waving");
    await act(page);
    await status(page, message);
    assert.deepEqual(await page.evaluate(() => [testCamera.active, reactor.closed, document.querySelector("#camera").srcObject]), [false, true, null]);
    await decide(page, "waving");
    await checkCleared(page);
    await close();
  };
  const moderate = action => page => page.evaluate(action => reactor.handlers.runtimeMessage({ type: "moderation",
    data: { action, input_kind: "text", command: "set_video_question" } }), action);
  await Promise.all([
    ended("Time’s up", async () => {}, createLine({ sessionSeconds: 3 }).api),
    ended("The connection ended", page => page.evaluate(() => { window.noReconnect = true; reactor.drop(); })),
    ended("content check ended the session", async page => {
      await moderate("warn")(page);
      await error(page, "content check flagged that text");
      assert.ok(await page.locator("#stop").isVisible(), "A warning doesn't end the session");
      await moderate("terminate")(page);
    }),
  ]);
  console.log("Passed camera sessions ending by time, by a lost connection and by the content check with a stand-in SDK.");
}

export { SDK };
export async function checkVideoSessions(open, root, shots) {
  const visit = api => open({ root, path: "/?demo=camera", setup: fakeCamera, api });
  const shot = async (page, name) => {
    for (const [width, height] of [[1280, 900], [390, 844]]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(300); // The benchmark chart redraws after a resize.
      const wide = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth ? []
        : [...document.querySelectorAll("body *")].filter(node => node.getBoundingClientRect().right > innerWidth + 1).map(node => node.id || node.className || node.tagName));
      assert.deepEqual(wide, [], `${name} overflows at ${width}`);
      if (shots) await page.screenshot({ path: join(shots, `${name}-${width}.png`), fullPage: true });
    }
    await page.setViewportSize({ width: 1280, height: 900 });
  };
  await Promise.all([checkQuestions(visit, shot), checkEvents(visit, shot), checkStartup(visit), checkEndings(visit)]);
}
