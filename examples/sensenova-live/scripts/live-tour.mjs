// Drives one live session through every demo, the way a visitor would, and prints every answer. It
// says whether each one was right but doesn't fail on a wrong one: it checks that each demo gets
// answers and that the model reads the turn tag off the video. smoke.mjs runs this against a real
// deployment, and ui-check.mjs runs all of it, from the first click, against a stand-in. That only
// shows that the page and the tour work.
import assert from "node:assert/strict";
import { RADIUS } from "../src/chase.ts";

const words = (page, id) => page.locator(id).textContent();

/** Keeps every answer the page shows, with what was on the page at the time. */
const collect = page => page.evaluate(() => {
  const get = id => document.getElementById(id), kept = window.shown = [];
  const pressed = selector => [...document.querySelectorAll(selector + "[aria-pressed=true]")].map(node => node.textContent.trim());
  // The page writes the model's time last with every answer, so each change to it is one answer.
  new MutationObserver(() => {
    const { answered, state } = get("verdict").dataset, demo = document.querySelector("[role=tab][aria-selected=true]").id.slice(4);
    if (answered !== "true" || state !== "live" || demo === "chase") return;
    const mode = document.querySelector("[data-live][aria-pressed=true]").dataset.live;
    const about = { cartons: () => pressed("#live-boxes button").join(), checklist: () => "with " + ([...document.querySelectorAll("[data-item][data-there=true]")].map(node => node.dataset.item).join(" and ") || "nothing"),
      camera: () => mode !== "checklist" ? get("verdict-asked").textContent :
        "checklist of " + [...document.querySelectorAll("#live-items span")].map(node => node.textContent).join(" and ") }[demo]();
    const note = [...get("verdict-result").children, get("verdict-note")].map(node => node.textContent).filter(Boolean).join(". ");
    kept.push([demo + ", " + about, get("verdict-answer").textContent.replace(/\s+/g, " "), get("verdict-score").textContent, note, get("live-step").textContent]);
  }).observe(get("live-step"), { childList: true });
});

/** Prints what `collect` has kept since the last time, one line for each different answer. More can
 * still come about what's on the page now, so that waits for the next time, unless this is the `end`. */
async function report(page, log, end = false) {
  const lines = new Map(), kept = await page.evaluate(end => {
    const { shown } = window, now = shown.at(-1)?.[0];
    return shown.splice(0, end ? shown.length : shown.findLastIndex(([about]) => about !== now) + 1);
  }, end);
  for (const [about, answer, score, note, step] of kept) {
    const key = [about, answer, note.replace(/[\d.]+/g, "")].join("|"), line = lines.get(key) ?? { about, answer, note, scores: [], steps: [] };
    if (score) line.scores.push(Number(score));
    line.steps.push(parseInt(step));
    lines.set(key, line);
  }
  const range = (values, digits) => [...new Set([Math.min(...values), Math.max(...values)].map(value => value.toFixed(digits)))].join(" to ");
  for (const { about, answer, note, scores, steps } of lines.values()) {
    log(`${about}: ${answer}${scores.length ? " " + range(scores, 2) : ""}${note && ` (${note})`}, ${steps.length === 1 ? "once" : steps.length + " times"}, ${range(steps, 0)} ms in the model`);
  }
}

/** Every picture that Chase sends and every answer it gets, as `src/chase-run.json` keeps them. */
async function recordChase(page, seconds, log) {
  await page.evaluate(() => {
    const canvas = document.querySelector("#program"), frames = [], answers = [], byTurn = new Map(), began = performance.now();
    window.tour = { frames, answers };
    const round = value => Math.round(value * 10) / 10;
    canvas.addEventListener("sent", ({ detail: { turn, at, ball, crosshair } }) => {
      byTurn.set(turn, frames.length);
      frames.push([Math.round(at - began), round(ball), round(crosshair)]);
    });
    canvas.addEventListener("answer", ({ detail: { turn, at, choice, probability, inference_ms, right, elapsed, from, to } }) => {
      if (!byTurn.has(turn)) return; // About a picture from before the recording began.
      // The score and what it rests on, as they were. Rounding could change either.
      answers.push({ at: Math.round(at - began), frame: byTurn.get(turn), choice, probability, inference_ms, right, elapsed, from, to });
    });
  });
  // Moves the ball both ways and lets it settle between them.
  const until = Date.now() + seconds * 1000;
  for (let turn = 0; Date.now() < until; turn++) {
    await page.locator(`[data-push="${[1, -1, -1, 1][turn % 4]}"]`).click();
    await page.waitForTimeout(Math.min(3500, Math.max(0, until - Date.now())));
  }
  const { frames, answers } = await page.evaluate(() => window.tour);
  // Where the ball was when its picture went up. It can move a little before the next one does.
  const counts = {}, off = ({ frame }) => frames[frame][1] - frames[frame][2];
  const place = offset => Math.abs(offset) < RADIUS ? "on the crosshair" : offset < 0 ? "to the left" : "to the right";
  for (const answer of answers) {
    const of = counts[place(off(answer))] ??= {};
    of[answer.choice] = (of[answer.choice] ?? 0) + 1;
  }
  const wrong = answers.filter(({ right }) => !right), waits = answers.map(({ elapsed }) => elapsed).sort((a, b) => a - b);
  log(`chase: ${answers.length} answers about ${frames.length} pictures in ${seconds} s, ${wrong.length} wrong`);
  log("chase, by where the ball was: " + Object.entries(counts).map(([where, of]) => `${where} (${Object.entries(of).map(([choice, count]) => choice + ": " + count).join(", ")})`).join("; "));
  wrong.forEach(answer => {
    log(`chase, wrong at ${(answer.at / 1000).toFixed(1)} s: ${answer.choice} ${answer.probability.toFixed(2)}, with the ball ${Math.round(Math.abs(off(answer)))} px ${off(answer) < 0 ? "left" : "right"} of the crosshair`);
  });
  // The picture goes out up to a fifteenth of a second after the page draws it.
  log(`chase: about ${Math.round(waits[waits.length >> 1] / 10) * 10} ms from picture to answer, the median`);
  return { frames, answers };
}

/** Pauses while the ball is moving. The model goes on answering, and the page must not. */
async function pauseChase(page, log) {
  const pause = page.locator("#pause"), held = () => page.evaluate(() => [window.tour.frames.length, window.tour.answers.length, document.querySelector("#tally").textContent]);
  if (await pause.textContent() === "Play") await pause.click();
  await page.locator("[data-push='1']").click();
  await page.waitForTimeout(400);
  await pause.click();
  const before = await held();
  await page.waitForTimeout(2000);
  assert.deepEqual([await words(page, "#verdict-state"), await held()], ["Paused", before], "Chase went on after Pause");
  await page.locator("[data-push='-1']").click();
  await page.locator("#verdict[data-answered=true][data-state=live]").waitFor({ timeout: 10_000 });
  log("chase, paused: nothing moved and nothing counted for 2 s, and moving the ball went on");
}

/** Starts the session on the camera's checklist, and changes what the camera shows. Camera is still
 * in that mode when the tour comes back to it. */
async function openSession(page, log) {
  await page.locator("[data-live=checklist]").click();
  await page.getByLabel("Object 2").fill("Notebook");
  await page.getByLabel("Object 3").fill("");
  await page.locator("#start:enabled").click();
  for (const [frame, expected] of [[0, "In view,In view"], [8, "In view,Missing"], [16, "Missing,Missing"], [24, "Missing,In view"]]) {
    await page.evaluate(frame => { window.testFrame = frame; }, frame);
    const started = performance.now();
    await page.waitForFunction(expected => [...document.querySelectorAll("#live-items b")].map(node => node.textContent).join() === expected,
      expected, { timeout: 40_000, polling: 20 });
    log(`camera, Mug and Notebook: ${expected}, ${Math.round(performance.now() - started)} ms after the change, ${await words(page, "#live-step")} in the model`);
  }
}

/** Clicks something that changes the picture or the task, and checks that nothing of the last answer is left. */
async function change(page, selector) {
  const left = await page.locator(selector).evaluate(node => {
    node.click();
    const get = id => document.getElementById(id);
    return { answered: get("verdict").dataset.answered, score: get("verdict-score").textContent, said: get("live-said").textContent, step: get("live-step").textContent,
      bars: get("video-answers").children.length, times: !get("video-times").hidden,
      seen: [...document.querySelectorAll("#live-items b")].filter(state => state.textContent !== "Not checked").length };
  });
  assert.deepEqual(left, { answered: "false", score: "", said: "", step: "—", bars: 0, times: false, seen: 0 }, "The last answer was still up after " + selector);
}

/** `page` shows Camera, with the fake camera from browser.mjs and no session yet. This opens one and
 * leaves it open. Returns the Chase recording. */
export async function tour(page, { chaseSeconds = 21, log = console.log } = {}) {
  await collect(page);
  // If the tour fails, what came before is still worth printing, and the failure is what counts.
  try {
    await openSession(page, log);
    return await visit(page, chaseSeconds, log);
  } catch (error) {
    await page.evaluate(() => {
      const say = id => document.getElementById(id).textContent.trim(), on = selector => document.querySelector(selector)?.textContent.trim();
      return `stopped on ${on("[role=tab][aria-selected=true]")}, with Camera set to ${on("[data-live][aria-pressed=true]")}. ` +
        `${say("verdict-state")}: “${say("verdict-asked")}” ${say("verdict-answer")}. ${say("verdict-note")} Status: ${say("live-status")}`;
    }).then(log, () => {});
    throw error;
  } finally { await report(page, log, true).catch(() => {}); }
}

async function visit(page, chaseSeconds, log) {
  /** Waits for an answer, and a little longer for more about the same thing. */
  const answer = async () => {
    await page.locator("#verdict[data-answered=true][data-state=live]").waitFor({ timeout: 40_000 });
    await page.waitForTimeout(1200);
    await report(page, log);
    for (const id of ["#video-error", "#items-error"]) assert.equal(await words(page, id), "");
  };
  // The page needn't move by itself, so each answer below is about something this chose.
  if (await words(page, "#pause") === "Pause") await page.locator("#pause").evaluate(node => node.click());

  await change(page, "#tab-cartons");
  const boxes = page.locator("#live-boxes button");
  // The boxes come with their photos. Counting them any sooner finds none, and skips them all.
  await boxes.first().waitFor();
  assert.equal(await boxes.count(), 4);
  for (let box = 0; box < await boxes.count(); box++) {
    await boxes.nth(box).click();
    await page.waitForTimeout(100);
    await answer();
  }

  await change(page, "#tab-checklist");
  await answer();
  for (const item of ["Mug", "Notebook", "Mug", "Notebook"]) {
    await page.locator("[data-item]", { hasText: item }).click();
    // The last list stays up until the next one comes, so compare the list with the table, not just the note.
    const right = await page.waitForFunction(() => {
      const list = document.querySelector("#verdict-answer").textContent;
      return [...document.querySelectorAll("[data-item]")].every(({ dataset: { item, there } }) =>
        list.includes((there === "true" ? "✓ " : "− ") + item[0].toUpperCase() + item.slice(1)));
    }, undefined, { timeout: 15_000 }).then(() => true, () => false);
    log(`checklist, ${item} changed: ${(await words(page, "#verdict-answer")).replace(/\s+/g, " ")}, ${right ? "right" : "NOT RIGHT within 15 s"}`);
    await answer();
  }

  await change(page, "#tab-chase");
  await page.locator("#verdict[data-answered=true][data-state=live]").waitFor({ timeout: 40_000 });
  const run = await recordChase(page, chaseSeconds, log);
  assert.ok(run.answers.length > chaseSeconds, "Chase got less than one answer a second");
  await pauseChase(page, log);

  await change(page, "#tab-camera");
  // The camera went off when the tour left it, and needs its own click again.
  await page.locator("#start:enabled", { hasText: "Turn on camera" }).click();
  assert.equal(await page.locator("[data-live=checklist]").getAttribute("aria-pressed"), "true", "Camera forgot what it was last used for");
  assert.ok(await page.locator("#samples").isHidden() && await page.locator("#live-items").isVisible());
  await answer();

  /** Waits until the page shows an answer to what's in the form, not to what was asked before. */
  const asked = async (field, sample) => {
    assert.equal(await page.locator(`[data-sample="${sample}"]`).getAttribute("aria-pressed"), "true");
    await page.waitForFunction(field => document.getElementById("verdict").dataset.answered === "true" &&
      document.getElementById("verdict-asked").textContent.startsWith(document.getElementById(field).value + " (last "), field, { timeout: 40_000 });
    await answer();
  };
  await change(page, "[data-live=question]");
  for (const sample of [0, 1]) {
    // The first is chosen already.
    if (sample) await page.locator(`[data-sample="${sample}"]`).click();
    await asked("video-question", sample);
    const said = await words(page, "#verdict-answer"), offered = (await page.locator("#video-options").inputValue()).split("\n");
    assert.ok(offered.includes(said[0].toLowerCase() + said.slice(1)), said + " isn't one of the answers offered");
    assert.equal(await page.locator("#video-answers li").count(), offered.length);
  }
  await change(page, "[data-live=event]");
  await asked("video-event", 0);

  // And back, which shows that the session still moves between tasks.
  await change(page, "#tab-cartons");
  await answer();
  return run;
}
