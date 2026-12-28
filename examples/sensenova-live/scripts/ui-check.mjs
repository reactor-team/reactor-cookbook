// Checks the page in a real browser without a server, an API key or a GPU.
// Live-session checks use a stand-in for the Reactor SDK, so they cover this
// page's handling of a session. They say nothing about the model.
//
//   node scripts/ui-check.mjs [folder for screenshots, or -] [groups, such as layout,sessions]
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";
import { build } from "vite";
import { launch } from "./browser.mjs";
import { checkChase, checkPause, checkSessions, checkTour, createLine, SDK } from "./session-check.mjs";
import { checkVideoSessions } from "./video-session-check.mjs";

const shots = process.argv[2] === "-" ? undefined : process.argv[2];
const origin = "https://sensenova.test";
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".png": "image/png", ".webp": "image/webp", ".mp4": "video/mp4", ".woff2": "font/woff2", ".woff": "font/woff" };
const recording = JSON.parse(await readFile("dist/kit/replies.json", "utf8"));
const work = await mkdtemp(join(tmpdir(), "sensenova-ui-"));

await writeFile(join(work, "sdk.js"), SDK);
await build({ logLevel: "warn", build: { outDir: join(work, "site"), emptyOutDir: true },
  resolve: { alias: { "@reactor-team/js-sdk": join(work, "sdk.js") } } });

async function open({ width = 1280, height = 900, path = "/", api = {}, root = "dist", reducedMotion = "reduce", setup } = {}) {
  // One browser per page, since a sandboxed single-process Chromium exits with its last page.
  const browser = await launch();
  const page = await browser.newPage({ viewport: { width, height }, reducedMotion });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", async route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const answer = api[url.pathname];
    if (answer) return route.fulfill(typeof answer === "function" ? answer(route.request()) : answer);
    const file = join(root, url.pathname === "/" ? "index.html" : url.pathname);
    if (!existsSync(file)) return route.fulfill({ status: 404, body: "" });
    return route.fulfill({ contentType: types[extname(file)] ?? "application/octet-stream", body: await readFile(file) });
  });
  if (api["/api/line"]) await page.routeWebSocket(url => url.pathname === "/api/line", api["/api/line"]);
  if (setup) await page.addInitScript(setup);
  await page.goto(origin + path);
  return { page, async close() { assert.deepEqual(errors, []); await browser.close(); } };
}
const offline = { "/api/config": { contentType: "application/json",
  body: JSON.stringify({ live: false, sessionSeconds: 60, ahead: 0, retryAfter: 0 }) } };
const online = { "/api/config": { contentType: "application/json",
  body: JSON.stringify({ live: true, sessionSeconds: 60, ahead: 0, retryAfter: 0 }) } };

/** Finds the robot and reads the lamp in a 768 by 432 picture, then checks both against the
 * drawing script. The robot moves 4.8 pixels a frame, so being one frame out fails. */
function checkPicture({ robot, red }, source, what) {
  assert.ok(Math.abs(robot - (154 + 460 * source / 96)) < 2, `${what}: robot at ${robot}, not frame ${source}`);
  assert.equal(red, source >= 30 && source < 60, `${what}: wrong lamp for frame ${source}`);
}
const measure = `(picture, left = 0, top = 0) => {
  const ctx = new OffscreenCanvas(768, 432).getContext("2d");
  ctx.drawImage(picture, left, top, 768, 432, 0, 0, 768, 432);
  // This row crosses only the robot's dark lower edge, which is centred one pixel right of its middle.
  const row = ctx.getImageData(0, 291, 768, 1).data;
  const dark = Array.from({ length: 768 }, (_, x) => x).filter(x => row[x * 4] + row[x * 4 + 1] + row[x * 4 + 2] < 300);
  const [r, g] = ctx.getImageData(684, 96, 1, 1).data;
  return { robot: (dark[0] + dark.at(-1) + 1) / 2 - 1, red: r > 180 && g < 120 };
}`;

/** The commands must work on the download, and the code must run as printed against a stand-in
 * that answers like the model package. Anything unpublished must say so and must not be a link.
 *
 * Once the example and the model are on the cookbook's main branch, update "Get the code" in
 * index.html: link the Cookbook button to examples/sensenova-live, change both "Coming soon"
 * labels and the notes that say the model package isn't published, then change the checks here.
 * Deploy the page again after that. The note on what has run stays until more has. */
async function checkExamples(page) {
  const { scripts } = JSON.parse(await readFile("package.json", "utf8"));
  const commands = await page.locator("#example-run").textContent();
  for (const line of commands.split("\n").filter(line => line && line[0] !== "#")) {
    assert.match(line, /^(unzip sensenova-cookbook\.zip|cd sensenova-live|pnpm install --frozen-lockfile|pnpm (build|preview).*)$/);
    const script = line.match(/^pnpm (build|preview)/)?.[1];
    if (script) assert.ok(scripts[script], line);
    assert.ok((await readFile("README.md", "utf8")).includes(line) || line.startsWith("unzip") || line.startsWith("cd"), `${line} isn't in the README`);
  }
  const outside = await page.locator("a[href^=http]").evaluateAll(nodes => nodes.map(node => node.href));
  assert.ok(outside.includes("https://github.com/reactor-team/reactor-cookbook/tree/main/examples"));
  assert.ok(!outside.some(link => /reactor-cookbook.*sensenova/.test(link)), "The Cookbook example isn't published, so nothing may link to it");
  assert.deepEqual(await page.locator(".status dt + dd").allTextContents(), ["Available now", "Coming soon", "Coming soon"]);
  for (const [button, id, command, type] of [
    ["Ask about video", "question", "set_video_question", "video_decision"],
  ]) {
    await page.getByRole("button", { name: button }).click();
    assert.equal(await page.locator(".example pre:visible").count(), 1, "Only one example may show");
    const code = await page.locator("#example-" + id).textContent();
    assert.match(code, /isn't published yet[\s\S]*stand-in for the model\. One B200 session also ran all four\n\/\/ demos, on synthetic or fixed inputs\. That doesn't measure accuracy\./);
    // The guide teaches the same code, without the three lines on its status.
    const guide = (await readFile("docs/live-camera.md", "utf8")).match(/```js\n([\s\S]*?)\n```/)[1];
    assert.equal(code.split("\n").slice(3).join("\n"), guide, "docs/live-camera.md has different code");
    const before = { task: "video", question: "Before", revision: 1, source_id: 7 }, asked = { task: "video", question: "Asked", revision: 2, source_id: 7 };
    for (const [outcome, failure, notice] of [
      ["accepted"],
      ["refused", "invalid_question", "refused"],
      ["taken without a reply", "command_timeout", "unconfirmed"],
      ["never taken", "command_timeout", "unconfirmed"],
      ["failed without a code", undefined, "unconfirmed"],
    ]) {
      const calls = [], notices = [], handlers = {};
      let screen; // The answer a reader's page would have up
      const receive = (type, data) => handlers.message({ type, data });
      const result = (revision, source_id = 7) => receive(type, { revision, source_id, choice: "unclear", probability: 1 });
      const reactor = {
        on(name, handler) { calls.push(name); handlers[name] = handler; },
        async sendCommand(name, data) {
          calls.push(name);
          assert.ok(data.window_seconds >= 4 && data.window_seconds <= 30);
          assert.ok(data.options.split("\n").length >= 2 && data.options.split("\n").length <= 8);
          receive("state_update", before);
          result(1);
          assert.equal(screen, undefined, "An answer showed before the page knew its own connection");
          receive("connection_info", { connection_id: 7 });
          result(1, 8);
          assert.equal(screen, undefined, "Another connection's answer to the same question showed");
          result(1);
          assert.deepEqual(screen, ["Before", "unclear", 1]);
          if (outcome === "accepted") {
            receive("state_update", asked); // The model broadcasts before it replies.
            return { type: "video_question_set", data: asked };
          }
          if (failure) handlers.error({ operation: "sendCommand", code: failure });
        },
      };
      await new Function("reactor", "show", "clearAnswer", "notify", `return (async () => { ${code}\n })()`)(
        reactor, (...values) => { screen = values; }, () => { screen = undefined; }, value => notices.push(value));
      assert.deepEqual(calls, ["message", "error", command], "Subscribe first, then send one command");
      assert.deepEqual(notices, notice ? [notice] : [], outcome);
      // A failed command alone leaves the old answer up. The model moving on takes it down.
      assert.deepEqual(screen, outcome === "accepted" ? undefined : ["Before", "unclear", 1], outcome);
      if (outcome === "taken without a reply") {
        receive("state_update", asked);
        assert.equal(screen, undefined, "The old answer stayed up after the model took the new question");
      }
      const taken = outcome === "accepted" || outcome === "taken without a reply";
      if (taken) {
        result(1);
        assert.equal(screen, undefined, "A late answer to the old question came back");
      }
      result(taken ? 2 : 1);
      const answer = [taken ? "Asked" : "Before", "unclear", 1];
      result(taken ? 1 : 2);
      assert.deepEqual(screen, answer, outcome);
      receive("state_update", { ...(taken ? asked : before) });
      assert.deepEqual(screen, answer, "The same question was sent again, so its answer stays");
      // Another connection's video takes over the same question, and then this one's comes back.
      const revision = taken ? 2 : 1;
      result(revision, 8);
      assert.deepEqual(screen, answer);
      receive("state_update", { ...(taken ? asked : before), source_id: 8 });
      assert.equal(screen, undefined, "The answer stayed up after the video's source changed");
      result(revision, 8);
      result(revision);
      assert.equal(screen, undefined, "An answer showed while another connection's video was in use");
      receive("state_update", { ...(taken ? asked : before) });
      result(revision);
      assert.deepEqual(screen, answer);
      receive("connection_info", { connection_id: 9 });
      result(revision);
      assert.equal(screen, undefined, "An answer to an earlier connection showed after reconnecting");
      receive("connection_info", { connection_id: 7 });
      result(revision);
      assert.deepEqual(screen, answer);
      // Same number as the question, but it counts checklists.
      receive("state_update", { task: "packing", revision: taken ? 2 : 1 });
      assert.equal(screen, undefined, "The answer stayed up after the model left the question");
      result(taken ? 2 : 1);
      assert.equal(screen, undefined, "The model has left the question");
    }
  }
}

/** The page may show only recorded results, and says how the recorded run really went. */
async function checkRecordings() {
  const read = async file => JSON.parse(await readFile(join("dist", file), "utf8"));
  const { cartons } = await read("cartons/replies.json");
  const { page, close } = await open({ api: offline, path: "/?demo=cartons" });
  await page.locator('#experience[data-ready="true"]').waitFor();
  await checkVideoEvidence(page);
  await checkExamples(page);

  // Four boxes, each with exactly the answers it got, in order and at their own times.
  const says = id => page.locator(id).textContent();
  for (const [at, index] of [0, 3, 2, 5].entries()) {
    const box = cartons[index], button = page.locator("#live-boxes button").nth(at);
    // The recording waits while it's off the screen, and the checks above have scrolled down.
    await button.scrollIntoViewIfNeeded();
    // Listening and clicking are one step, or the last answer about the box that's there could come in between.
    await button.evaluate(box => {
      window.replies = [];
      window.watching?.disconnect();
      const note = document.querySelector("#verdict-note");
      window.watching = new MutationObserver(() => { if (note.textContent) replies.push([document.querySelector("#verdict-answer").textContent, note.textContent, document.querySelector("#live-step").textContent,
        ...[...document.querySelectorAll("#verdict-result:not([hidden], [data-right='']) > *")].map(node => node.textContent)]); });
      watching.observe(note, { childList: true });
      box.click();
    });
    await page.waitForFunction(count => replies.length === count, box.looks.length);
    const replies = await page.evaluate(() => replies);
    // What the model said, in the page's words, and apart from that whether it was right.
    const words = { pass: "Intact and closed", reject: "Damaged or open", review: "Can’t tell" };
    const fact = "The box is " + (box.expected === "pass" ? "intact and closed" : box.name.toLowerCase());
    assert.deepEqual(replies.map(([answer]) => answer), box.looks.map(look => words[look.answer]), box.name);
    assert.deepEqual(replies.map(reply => reply.slice(3)), box.looks.map(look => [look.answer === box.expected ? "Correct" : "Wrong", fact]), box.name);
    assert.deepEqual(replies.map(([, , step]) => step), box.looks.map(look => Math.round(look.step_ms) + " ms"));
    for (const [, note] of replies) assert.match(note, /^Checked (once|\d+ times, same answer each time)$/);
    assert.equal(await says("#verdict-state"), "Recorded");
    assert.equal(await button.getAttribute("aria-pressed"), "true");
  }
  assert.deepEqual(await page.locator("#tally dd").allTextContents(), ["3", "1"], "The box from before the first click and three more have left");
  // The boxes that aren't shown are counted, with what went wrong.
  const looks = cartons.flatMap(box => box.looks.map(look => look.answer === box.expected)), wrong = looks.filter(right => !right).length;
  const missed = cartons.filter(box => box.looks.some(look => look.answer !== box.expected));
  assert.deepEqual(missed.map(box => box.name), ["Crushed"]);
  assert.equal(await says("#carton-facts"), `The recorded run had six boxes and ${looks.length} answers. ${looks.length - wrong} were right. The ${wrong} wrong ones were all about a crushed box, which isn’t one of the four here.`);
  if (shots) await page.screenshot({ path: join(shots, "cartons-played.png") });
  await close();

  // A recording that won't load must say so and leave the rest of the page working.
  const broken = await open({ api: { ...offline, "/cartons/replies.json": { status: 500, body: "" } }, path: "/?demo=cartons" });
  await broken.page.locator("#load-error:visible").waitFor();
  await broken.page.locator("#tab-checklist").click();
  await broken.page.locator("#verdict-state", { hasText: "Recorded" }).waitFor();
  await broken.close();
  console.log("Passed carton replies, the count of every box, clip hashes, sampled frames, code examples and a failed load.");
}

/** The page no longer plays the two test clips, but docs/recordings.md still reports on them. The files
 * must stay the ones that were tested, and show what the report says. */
async function checkVideoEvidence(page) {
  const runs = Object.fromEntries((await readFile("dist/video/results.jsonl", "utf8")).trim().split("\n")
    .map(line => JSON.parse(line)).filter(run => run.name).map(run => [run.name, run]));
  const files = { forward: "robot-right-alert.mp4", reverse: "robot-reversed-alert.mp4" }, hashes = {};
  for (const [name, file] of Object.entries(files)) hashes[name] = createHash("sha256").update(await readFile(join("dist/video", file))).digest("hex");
  for (const [name, run] of Object.entries(runs)) {
    assert.equal(run.clip_sha256, hashes[name === "reverse_direction" ? "reverse" : "forward"], name + " ran on another file");
    // Sixteen frames over 7.5 s with no gap above 0.5 s can only be one every half second.
    assert.deepEqual([run.result.frames, run.result.duration, run.result.max_gap, run.result.start_us], [16, 7.5, .5, 0]);
  }
  const sheet = await page.evaluate(`(async () => {
    const sheet = new Image();
    sheet.src = "/video/inputs.webp";
    await sheet.decode();
    return Array.from({ length: 32 }, (_, index) => (${measure})(sheet, index % 4 * 768, Math.floor(index / 4) * 432));
  })()`);
  for (const [name, file] of Object.entries(files)) {
    const played = await page.evaluate(`(async () => {
      const video = document.createElement("video");
      video.muted = true;
      // From memory, since these routes don't answer the range requests that seeking needs.
      video.src = URL.createObjectURL(await (await fetch("/video/${file}")).blob());
      document.body.append(video);
      await new Promise(resolve => video.addEventListener("loadeddata", resolve, { once: true }));
      const found = [];
      for (let frame = 0; frame < 16; frame++) {
        const seeked = new Promise(resolve => video.addEventListener("seeked", resolve, { once: true }));
        // On a busy machine "seeked" can come before the new frame is drawn. The first seek may
        // stay on the same frame, which draws nothing, so don't wait for ever.
        const drawn = new Promise(resolve => { video.requestVideoFrameCallback(resolve); setTimeout(resolve, 1000); });
        video.currentTime = frame / 2 + 1 / 24;
        await Promise.all([seeked, drawn]);
        found.push((${measure})(video));
      }
      video.remove();
      return found;
    })()`);
    for (let frame = 0; frame < 16; frame++) {
      const source = name === "forward" ? frame * 6 : 95 - frame * 6;
      checkPicture(played[frame], source, `${name} clip at ${frame / 2} s`);
      checkPicture(sheet[frame + (name === "forward" ? 0 : 16)], source, `${name} strip, frame ${frame + 1}`);
    }
  }
}

/** Without a session, a change to the table plays a change that was really recorded. */
async function checkReplay() {
  const rows = (await readFile("benchmark/results/scenes.csv", "utf8")).trim().split(/\r?\n/).slice(1).map(line => line.split(","));
  /** How long each recorded change of this kind took, from the published table. */
  const waits = (before, after) => rows.filter((row, at) => row[0] === "NVIDIA_B200" && row[5] === after && row[3] !== "1" && rows[at - 1][5] === before)
    .map(row => (Number(row[8]) / 1000).toFixed(2) + " s");
  const { page, close } = await open({ api: offline, path: "/?demo=kit" });
  await page.locator('#experience[data-ready="true"]').waitFor();
  assert.equal(await page.locator("#tab-checklist").getAttribute("aria-selected"), "true", "An old link must still lead here");
  await page.locator("#verdict-note", { hasText: "Matches the picture" }).waitFor();
  assert.equal(await page.locator("#tally dt").textContent(), "Time to first correct list");
  const mug = page.locator("[data-item=mug]"), notebook = page.locator("[data-item=notebook]");
  /** A thing is in the picture when its button offers to remove it, and the picture's description must agree. */
  const table = async () => {
    const words = [await mug.textContent(), await notebook.textContent()], [cup, book] = words.map(text => text.startsWith("Remove "));
    assert.deepEqual(words, [`${cup ? "Remove" : "Add"} mug`, `${book ? "Remove" : "Add"} notebook`]);
    assert.equal(await page.locator("#program").getAttribute("aria-label"), "A drawn table with " + ([cup && "a mug", book && "a notebook"].filter(Boolean).join(" and ") || "nothing on it"));
    return cup ? book ? "both" : "mug" : book ? "notebook" : "neither";
  };
  let before = await table();
  for (const button of [mug, notebook, mug, mug, notebook, notebook, mug]) {
    await button.click();
    const after = await table();
    const clicked = await button.getAttribute("data-item"), there = (item, at) => at === "both" || at === item;
    for (const item of ["mug", "notebook"]) assert.equal(there(item, before) !== there(item, after), item === clicked, `A click on ${clicked} changed ${before} to ${after}`);
    await page.waitForFunction(() => /^\d/.test(document.querySelector("#tally dd")?.textContent ?? ""));
    const took = await page.locator("#tally dd").textContent();
    assert.ok(waits(before, after).includes(took), `${took} isn't a recorded change from ${before} to ${after}`);
    assert.deepEqual(await page.locator("#live-items b").allTextContents(), ["mug", "notebook"].map(item => after === "both" || after === item ? "In view" : "Missing"));
    // The picture has the pixels of a recorded frame with those things in it.
    const row = await page.evaluate(async () => {
      const sheet = new Image();
      sheet.src = "/kit/frames.png";
      await sheet.decode();
      const shown = document.querySelector("#program").getContext("2d").getImageData(0, 0, 448, 336).data;
      const copy = new OffscreenCanvas(448, 336).getContext("2d");
      for (let frame = 0; frame < 32; frame++) {
        copy.drawImage(sheet, frame % 8 * 448, Math.floor(frame / 8) * 336, 448, 336, 0, 0, 448, 336);
        const { data } = copy.getImageData(0, 0, 448, 336);
        if (data.every((value, index) => value === shown[index])) return Math.floor(frame / 8);
      }
    });
    assert.equal(["both", "mug", "neither", "notebook"][row], after, "The picture isn't the recorded one");
    before = after;
  }
  // Tapping a thing in the picture does the same as its button.
  const box = await page.locator("#program").boundingBox();
  await page.mouse.click(box.x + box.width * .1, box.y + box.height / 2);
  assert.notEqual(await table(), before);
  assert.equal(await page.locator("#verdict-state").textContent() === "Live", false);

  await page.locator("#tab-checklist").focus();
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator("#tab-cartons").getAttribute("aria-selected"), "true");
  assert.equal(new URL(page.url()).searchParams.get("demo"), "cartons");
  await page.keyboard.press("End");
  assert.equal(await page.evaluate(() => document.activeElement.id), "tab-camera");
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator("#tab-chase").getAttribute("aria-selected"), "true");

  // The section opens on one example. The figures wait in two dropdowns.
  for (const [id, inside] of [["#speed-data", "#numbers"], ["#accuracy-data", ".scores"]]) {
    assert.ok(await page.locator(inside).isHidden(), `${id} starts open`);
    await page.locator(id + " summary").focus();
    await page.keyboard.press("Enter");
    await page.locator(inside).waitFor();
  }
  assert.deepEqual(await page.locator("#numbers td").allTextContents(), ["387 ms", "596 ms", "98%", "21%", "170 ms", "167 ms"]);
  assert.ok(await page.locator("#chart svg").evaluate(node => node.getBoundingClientRect().width) > 300, "The chart wasn't drawn when its dropdown opened");
  // The words beside the figures have to say what they don't show.
  assert.match(await page.locator("#speed-data").textContent(), /timed the model’s first correct list\. Its later answers could still be wrong\./);
  assert.match(await page.locator("#accuracy-data").textContent(), /Our speed test used drawings, so it doesn’t show how often the model is right on real footage\..*They weren’t measured on Reactor/s);
  assert.doesNotMatch(await page.locator("main").textContent(), /caught up|right again/i);
  // The GPUs weren't compared under equal conditions. The chart and the table both have to say so.
  for (const place of [".board", ".board .scroll"]) assert.equal(await page.locator(place).getAttribute("aria-describedby"), "gpu-note");
  assert.match(await page.locator(".board #gpu-note:visible").textContent(), /different conditions.*aren’t directly comparable/);
  await checkNoPlaces(page);
  const links = await page.locator("a[href]").evaluateAll(nodes => nodes.map(node => new URL(node.href)).filter(url =>
    url.origin === location.origin).map(url => url.hash ? url.hash : url.pathname));
  for (const link of links) {
    assert.ok(link[0] === "#" ? await page.locator(link).count() : existsSync(join("dist", link)), `Broken link ${link}`);
  }
  assert.ok(existsSync("dist/.assetsignore"), "Hidden files must stay out of the upload");
  assert.ok(links.includes("/sensenova-cookbook.zip") && links.includes("/benchmark.html"));
  await close();
  // Old links to a demo that's gone lead to what does the same thing now.
  for (const [old, mode] of [["direction", "question"], ["event", "event"]]) {
    const { page, close } = await open({ api: offline, path: "/?demo=" + old });
    assert.equal(await page.locator("#tab-camera").getAttribute("aria-selected"), "true");
    assert.equal(await page.locator("[data-live=" + mode + "]").getAttribute("aria-pressed"), "true");
    await close();
  }
  console.log("Passed recorded changes to the table, frame pixels, keyboard tabs, benchmark figures, links and old links.");
}

/** The full replay must show the latencies in the published table, and load nothing. */
async function checkFullReplay() {
  const rows = (await readFile("benchmark/results/scenes.csv", "utf8")).trim().split(/\r?\n/).slice(1).map(line => line.split(","));
  const seeds = [...new Set(rows.map(row => row[2]))].sort((a, b) => a - b);
  const items = { neither: "− Mug   − Notebook", mug: "✓ Mug   − Notebook", notebook: "− Mug   ✓ Notebook", both: "✓ Mug   ✓ Notebook" };
  const { page, close } = await open({ path: "/benchmark.html" });
  assert.equal(await page.locator("#play").textContent(), "Play", "The replay must wait to be played");
  await checkNoPlaces(page);
  assert.deepEqual(await page.locator("#seed option").evaluateAll(nodes => nodes.map(node => node.value)), seeds);
  for (const seed of seeds) {
    await page.locator("#seed").selectOption(seed);
    for (const scene of [1, 2, 17, 32]) {
      for (const key of ["b", "r"]) {
        const row = rows.find(row => row[0] === { b: "NVIDIA_B200", r: "NVIDIA_RTX6000_PRO" }[key] && row[2] === seed && Number(row[3]) === scene);
        const wait = Number(row[8]), start = (scene - 1) * 2500;
        const shown = [page.locator(`#${key} strong`), page.locator(`[data-gpu=${key}] strong`)];
        await page.locator("#seek").fill(String(Math.round((start + wait - 20) / 10) / 100));
        for (const place of shown) assert.equal(await place.textContent(), "…", "An answer must not show before it arrived");
        await page.locator("#seek").fill(String(Math.round((start + wait + 20) / 10) / 100));
        for (const place of shown) assert.equal(await place.textContent(), Math.round(wait) + " ms");
        assert.equal(await page.locator(`#${key} output`).textContent(), items[row[5]]);
      }
    }
  }
  assert.deepEqual(await page.locator("tbody td").allTextContents(), [500, 1000, 2500].flatMap(limit => ["NVIDIA_B200", "NVIDIA_RTX6000_PRO"].map(gpu =>
    rows.filter(row => row[0] === gpu && Number(row[8]) <= limit).length + " of 192")));

  const position = async () => Number(await page.locator("#seek").inputValue());
  await page.locator("#seek").fill("6.2");
  await page.locator("#again").click();
  assert.ok(await position() >= 5 && await position() < 6.2, "Replay picture must go back to the last change");
  await page.waitForTimeout(400);
  await page.locator("#play").click();
  const paused = await position();
  assert.ok(paused > 5.2);
  await page.waitForTimeout(200);
  assert.equal(await position(), paused);
  assert.equal(await page.locator("#play").textContent(), "Resume");
  await page.locator("#seek").fill("79.8");
  await page.locator("#play").click();
  await page.waitForTimeout(700);
  assert.equal(await page.locator("#play").textContent(), "Play again");
  assert.deepEqual(await page.evaluate(() => performance.getEntriesByType("resource").filter(entry => !entry.name.startsWith("data:")).map(entry => entry.name)), []);
  await close();

  for (const [width, height] of [[320, 568], [390, 844], [768, 1024], [1024, 768], [1440, 900]]) {
    const { page, close } = await open({ width, height, path: "/benchmark.html" });
    await page.locator("#seek").fill("30.9");
    const fonts = await page.evaluate(async () => { await document.fonts.ready; return [...document.fonts].map(font => font.status); });
    assert.deepEqual(fonts, ["loaded", "loaded", "loaded", "loaded"]);
    await checkTitle(page, width);
    await page.waitForTimeout(500);
    await checkBackdrop(page, `the full replay at ${width}`);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `The full replay overflows at ${width}`);
    const small = await page.locator("button, input, select, .top a").evaluateAll(nodes =>
      nodes.filter(node => node.getBoundingClientRect().height < 44).map(node => node.id || node.textContent));
    assert.deepEqual(small, [], `Small controls in the full replay at ${width}`);
    assert.deepEqual(await page.locator("button").evaluateAll(nodes =>
      nodes.filter(node => node.scrollWidth > node.clientWidth).map(node => node.id)), [], `Button text spills out at ${width}`);
    if (shots) await page.screenshot({ path: join(shots, `replay-${width}.png`), fullPage: true });
    await close();
  }
  console.log("Passed full replay timings, playback, table, fonts and layout at five widths.");
}

/** Nothing here says where each GPU ran: not the pages, the reports or the recordings. */
async function checkNoPlaces(page) {
  const place = /\b(us|eu|ap)-(east|west|north|south|central)|different regions?|another region/i;
  assert.doesNotMatch(await page.content(), place);
  for (const file of ["README.md", "docs/live-camera.md", "docs/recordings.md", "benchmark/README.md", "benchmark/PROTOCOL.md", "benchmark/results/tables.md",
    "benchmark/results/metrics.json", "benchmark/results/runs.csv", "benchmark/results/scenes.csv", "public/kit/replies.json", "public/cartons/replies.json",
    ...["start-01-b200", "start-02-rtx", "start-03-b200", "start-04-rtx"].map(start => `benchmark/captures/${start}/capture.json`), "benchmark/captures/start-04-rtx/fixed.json"]) {
    assert.doesNotMatch(await readFile(file, "utf8"), place, file);
  }
}

/** The grain behind the title must be drawn, and must stay dark enough to read the words over. */
async function checkBackdrop(page, where) {
  const { dots, bright } = await page.evaluate(() => {
    const canvas = document.querySelector("#backdrop"), box = canvas.getBoundingClientRect();
    const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
    const words = [...document.querySelectorAll(".top a, .intro h1, .intro p")].filter(node => node.clientWidth > 1).map(node => { // A short screen hides the paragraph.
      const range = document.createRange();
      range.selectNodeContents(node);
      return range.getBoundingClientRect();
    });
    let dots = 0, bright = 0;
    for (let index = 0; index < data.length / 4; index++) {
      if (!data[index * 4 + 3]) continue;
      dots++;
      const x = index % canvas.width * box.width / canvas.width, y = Math.floor(index / canvas.width) * box.height / canvas.height;
      if (data[index * 4] > 85 && words.some(word => x >= word.left && x <= word.right && y >= word.top && y <= word.bottom)) bright++;
    }
    return { dots, bright };
  });
  assert.ok(dots > 200, `Nothing is drawn behind the title in ${where}`);
  assert.equal(bright, 0, `Bright grain behind the words in ${where}`);
}

/** With reduced motion nothing starts by itself, and the grain holds still. Otherwise both move. The ball
 * can be played with either way, and never gets an answer without a session or a recording. */
async function checkMotion() {
  for (const reducedMotion of ["reduce", "no-preference"]) {
    const { page, close } = await open({ api: offline, reducedMotion, path: "/?demo=chase" });
    const still = reducedMotion === "reduce";
    await page.waitForTimeout(700);
    const drawn = id => page.locator(id).evaluate(node => node.toDataURL());
    const before = await Promise.all(["#program", "#backdrop"].map(drawn));
    await page.waitForTimeout(1800);
    const after = await Promise.all(["#program", "#backdrop"].map(drawn));
    assert.deepEqual(after.map((picture, at) => picture === before[at]), [still, still], `Movement with ${reducedMotion}`);
    assert.equal(await page.locator("#pause").textContent(), still ? "Play" : "Pause");
    await page.locator("[data-throw='1']").click();
    await page.waitForTimeout(300);
    assert.notEqual(await drawn("#program"), after[0], "The ball didn't move");
    if (still) assert.equal(await drawn("#backdrop"), after[1]);
    if (!existsSync("src/chase-run.json")) {
      assert.deepEqual([await page.locator("#verdict").getAttribute("data-answered"), await page.locator("#verdict-state").textContent()], ["false", "Not live"]);
      assert.equal(await page.locator("#tally div").count(), 0);
    }
    await close();
  }
  // Pause holds a recorded box where it is, with its answers, and Play lets it leave.
  const { page, close } = await open({ api: offline, reducedMotion: "no-preference", path: "/?demo=cartons" });
  const look = () => page.evaluate(() => [document.querySelector("#program").toDataURL(), document.querySelector("#tally").textContent, document.querySelector("#verdict").textContent]);
  await page.locator("#verdict[data-answered=true]").waitFor();
  await page.locator("#pause").click();
  await page.waitForTimeout(400);
  const held = await look();
  await page.waitForTimeout(4500); // A box stays for three seconds.
  const later = await look();
  assert.deepEqual([later[0] === held[0], ...later.slice(1)], [true, ...held.slice(1)], "A paused box went on");
  await page.locator("#pause").click();
  await page.waitForFunction(tally => document.querySelector("#tally").textContent !== tally, held[1]);
  // The table stops changing by itself once the visitor changes it, and the button says so.
  await page.locator("#tab-checklist").click();
  await page.locator("#verdict[data-answered=true]").waitFor();
  assert.equal(await page.locator("#pause").textContent(), "Pause");
  await page.locator("[data-item=mug]").click();
  assert.equal(await page.locator("#pause").textContent(), "Play");
  await page.locator("#pause").click();
  assert.equal(await page.locator("#pause").textContent(), "Pause");
  await close();
  console.log("Passed the ball and the grain, moving and held still, and Pause on recorded boxes and the table.");
}

/** The page opens on the recorded Chase and shows each of its answers once, with its own score, labelled as
 * recorded. When the run starts over so does the count, so it never claims more answers than there are. */
async function checkRecordedChase() {
  if (!existsSync("src/chase-run.json")) return console.log("Skipped the recorded Chase: there isn't one.");
  const { source, answers } = JSON.parse(await readFile("src/chase-run.json", "utf8"));
  const from = new RegExp(`^${source.gpu}, `), words = { left: "Left", right: "Right", fire: "On target", wait: "Not in view" };
  const { page, close } = await open({ api: offline, reducedMotion: "reduce" });
  const label = () => page.evaluate(() => ["#verdict-state", "#live-source"].map(id => document.querySelector(id).textContent));
  await page.locator('#experience[data-ready="true"]').waitFor();
  assert.equal(await page.locator("#tab-chase").getAttribute("aria-selected"), "true");
  await page.waitForTimeout(700);
  assert.deepEqual(await label(), ["Not live", "Drawn scene"], "Nothing recorded is showing yet");
  await page.evaluate(() => {
    const read = id => document.querySelector(id).textContent;
    window.heard = [];
    new MutationObserver(() => {
      const count = document.querySelector("#tally dd")?.textContent;
      if (count && count !== heard.at(-1)?.[3]) heard.push([read("#verdict-state"), read("#live-source"), read("#verdict-answer"), count]);
    }).observe(document.querySelector("#tally"), { childList: true, subtree: true });
  });
  await page.locator("#pause").click();
  await page.waitForFunction(most => heard.length > most, answers.length, { timeout: 90_000 });
  const heard = await page.evaluate(() => window.heard);
  let right = 0;
  const counts = answers.map((answer, at) => `${right += Number(answer.right)} of ${at + 1}`);
  assert.deepEqual(heard.slice(0, answers.length + 1).map(([, , answer, count]) => [answer, count]),
    [...answers, answers[0]].map(({ choice }, at) => [words[choice], counts[at % answers.length]]));
  assert.ok(heard.every(([state, where]) => state === "Recorded" && from.test(where)), "Every recorded answer must be labelled");
  await page.locator("[data-throw='1']").click();
  await page.waitForTimeout(300);
  assert.deepEqual([...await label(), await page.locator("#tally div").count()], ["Not live", "Drawn scene", 0], "The visitor's own ball has no recorded answer");
  await close();
  console.log(`Passed the recorded Chase: ${answers.length} answers, each shown once and labelled, and the count starts over with it.`);
}

/** If the recorded Chase won't load, the page says so by the picture, reads it out and offers another try.
 * The ball still works. A failure that comes late leaves another demo, or a session, alone. */
async function checkMissingChase() {
  const file = (await readdir("dist/assets")).find(name => /^chase-run-.*\.json$/.test(name));
  if (!file) return console.log("Skipped a recorded Chase that won't load: there isn't one.");
  assert.deepEqual(JSON.parse(await readFile(join("dist/assets", file), "utf8")), JSON.parse(await readFile("src/chase-run.json", "utf8")));
  const path = "/assets/" + file, words = "The recording didn’t load. You can still throw.";
  const look = page => page.evaluate(() => [...["#verdict-state", "#live-source", "#verdict-answer", "#verdict-note", "#live-said"].map(id => document.querySelector(id).textContent), document.querySelectorAll("#tally div").length]);
  const missing = ["Not live", "Drawn scene", "Throw the ball", words, words, 0];

  await Promise.all([[320, 568, online], [390, 844, offline], [667, 375, online], [1280, 800, offline]].map(async ([width, height, config]) => {
    // Not found, then a page that isn't the recording, then the real one.
    const replies = [{ status: 404, body: "" }, { contentType: "text/html", body: "<!doctype html>" }];
    const real = { contentType: "application/json", body: await readFile(join("dist/assets", file)) };
    let asked = 0;
    const api = { ...config, [path]: () => replies[asked++] ?? real };
    const { page: broken, close } = await open({ width, height, api, reducedMotion: "no-preference" });
    const retry = broken.locator("#retry"), where = `a missing recording at ${width} by ${height}`;
    await retry.waitFor();
    await broken.locator(config === online ? "#start:enabled" : "#offline").waitFor();
    assert.deepEqual(await look(broken), missing);
    await broken.evaluate(() => document.fonts.ready);
    await checkSeen(broken, where);
    const box = await retry.evaluate(node => node.getBoundingClientRect().toJSON());
    assert.ok(box.top >= 0 && box.bottom <= height && box.height >= 44, `${where}: Try again is off the screen or too small`);
    const said = await broken.locator(".say").evaluate(node => [node.clientWidth, node.scrollHeight - node.clientHeight]);
    assert.ok(said[0] >= 180 && said[1] <= 1, `${where}: the line about sessions is squeezed or cut off: ${said}`);
    if (shots) await broken.screenshot({ path: join(shots, `missing-${width}.png`) });
    // The keyboard can try again, and again.
    await retry.focus();
    await broken.keyboard.press("Enter");
    await broken.waitForFunction(() => document.activeElement?.id === "retry");
    assert.deepEqual([asked, ...await look(broken)], [2, ...missing]);
    // The ball moves, and gets no answer.
    const before = await broken.locator("#program").evaluate(node => node.toDataURL());
    await broken.locator("[data-throw='1']").click();
    await broken.waitForTimeout(300);
    assert.notEqual(await broken.locator("#program").evaluate(node => node.toDataURL()), before, "The ball didn't move");
    assert.deepEqual(await look(broken), missing);
    await retry.click();
    await broken.locator("#verdict-state", { hasText: "Recorded" }).waitFor();
    assert.deepEqual([asked, await retry.isVisible(), (await look(broken))[4]], [3, false, ""]);
    await close();
  }));

  // It fails only once the visitor has moved on.
  for (const to of ["checklist", "session"]) {
    // Joining the line leaves the recording on the page, so this waits for the turn itself.
    const line = createLine();
    line.start = () => {};
    const { page, close } = await open({ api: { ...online, ...line.api }, setup: `{
      const real = window.fetch;
      window.fetch = (...all) => String(all[0]).includes("chase-run") ? new Promise((_, fail) => { window.failRun = () => fail(new TypeError("Failed to fetch")); }) : real(...all);
    }` });
    await page.waitForFunction(() => window.failRun);
    if (to === "checklist") {
      await page.locator("#tab-checklist").click();
      await page.locator("#verdict-state", { hasText: "Recorded" }).waitFor();
    } else {
      await page.locator("#start:enabled").click();
      await page.locator("#live-status", { hasText: "Connecting to Reactor" }).waitFor();
    }
    await page.evaluate(() => window.failRun());
    await page.waitForTimeout(300);
    const [state, , , note, said] = await look(page);
    assert.deepEqual([state, await page.locator("#retry").isVisible(), note === words, said], [to === "checklist" ? "Recorded" : "Waiting", false, false, ""], to);
    await close();
  }
  console.log("Passed a recorded Chase that won't load: said, retried by keyboard and pointer, and kept out of other demos and sessions.");
}

/** The title is set in Reactor's typeface and sits in the middle of the page at every width. */
async function checkTitle(page, width, sizes = ["44px", "32px"]) {
  const title = await page.evaluate(async () => {
    await document.fonts.ready;
    const node = document.querySelector("h1"), range = document.createRange();
    range.selectNodeContents(node);
    const { left, right } = range.getBoundingClientRect(), style = getComputedStyle(node);
    return { middle: (left + right) / 2, page: document.documentElement.clientWidth / 2, size: style.fontSize,
      family: style.fontFamily.split(",")[0].replaceAll('"', ""), loaded: document.fonts.check("700 28px Aeonik") };
  });
  assert.ok(Math.abs(title.middle - title.page) <= 1, `The title is off centre at ${width}: ${title.middle}, not ${title.page}`);
  assert.deepEqual([title.family, title.loaded, title.size], ["Aeonik", true, sizes[width <= 560 ? 1 : 0]]);
}

/** Every demo offers a live session, or says there is none here. Neither asks for one unprompted. */
async function checkTryLive() {
  // The static preview has no server, so its config request finds nothing.
  for (const [api, width, height, ready] of [[{}, 773, 978, false], [offline, 390, 844, false], [online, 1280, 900, true]]) {
    const { page, close } = await open({ api, width, height });
    const asked = [];
    page.on("request", request => { if (request.url().includes("/api/join")) asked.push(request.url()); });
    await page.locator('#experience[data-ready="true"]').waitFor();
    await page.locator(ready ? "#start:enabled" : "#offline").waitFor();
    for (const demo of ["chase", "checklist", "cartons", "camera"]) {
      await page.locator("#tab-" + demo).click();
      assert.deepEqual([await page.locator("#start").isVisible(), await page.locator("#offline").isVisible()], [ready, !ready], demo);
      assert.notEqual(await page.locator("#verdict-state").textContent(), "Live");
    }
    if (ready) assert.equal(await page.locator("#start").textContent(), "Test it live");
    assert.deepEqual(asked, [], "Looking around must not ask for a session");
    await close();
  }
  console.log("Passed the live button on every demo, on and off.");
}

/** The speed section's example must be a change that was really recorded, at its real time. */
async function checkStory() {
  const rows = (await readFile("benchmark/results/scenes.csv", "utf8")).trim().split(/\r?\n/).slice(1).map(line => line.split(","));
  const changes = rows.filter((row, index) => row[0] === "NVIDIA_B200" && row[5] === "both" && row[3] !== "1" && rows[index - 1][5] === "notebook");
  for (const width of [390, 773, 1280]) {
    const { page, close } = await open({ api: offline, width });
    await page.locator('#experience[data-ready="true"]').waitFor();
    const time = await page.locator("#example-time").textContent();
    assert.ok(changes.some(row => Math.round(Number(row[8])) + " ms" === time), `${time} isn't a recorded notebook to both change`);
    for (const view of ["cartons", "checklist"]) {
      await page.locator("#tab-" + view).click();
      await page.locator("#verdict-state", { hasText: "Recorded" }).waitFor();
      assert.match(await page.locator("#live-source").textContent(), /^B200, Dec \d\d, 2026$/);
    }
    if (shots) await page.locator("#measured").screenshot({ path: join(shots, `measured-${width}.png`) });
    for (const summary of await page.locator("#measured summary").all()) {
      assert.ok(await summary.evaluate(node => node.getBoundingClientRect().height) >= 44, `A dropdown is hard to tap at ${width}`);
      await summary.click();
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `The open dropdowns overflow at ${width}`);
    if (shots) await page.locator("#measured").screenshot({ path: join(shots, `measured-open-${width}.png`) });
    await close();
  }
  console.log("Passed the recorded example and the pre-recorded labels.");
}

/** Nobody should have to scroll to see what the model said. On a page that has just opened, and
 * hasn't moved, the picture and its answer are both whole on the screen, and neither covers the other. */
export async function checkSeen(page, where) {
  assert.equal(await page.evaluate(() => scrollY), 0, `${where}: the page moved`);
  const found = await page.evaluate(() => {
    const unit = [...document.querySelectorAll(".unit")].find(node => node.getBoundingClientRect().height);
    const box = node => node.getBoundingClientRect().toJSON();
    const says = [...unit.querySelectorAll(".state, #live-source, .asked, .said, .result, .result > *, .after, .items li, .tally div, [data-answered=true] .speed dt, [data-answered=true] .speed dd")].filter(node => node.textContent && node.getBoundingClientRect().height);
    const spilt = says.filter(node => node.scrollWidth > node.clientWidth + 1 && getComputedStyle(node).display !== "inline").map(node => node.textContent);
    const score = unit.querySelector("#verdict-score");
    if (score?.textContent && score.getBoundingClientRect().height > 40) spilt.push("The score takes two lines");
    const hidden = says.filter(node => {
      const { left, top, height } = box(node), at = document.elementFromPoint(left + 4, top + height / 2);
      return !at || !(node.contains(at) || at.contains(node));
    }).map(node => node.textContent);
    return { stage: box(unit.querySelector(".stage")), answer: box(unit.querySelector(".answer")), says: says.map(box), spilt, hidden, wide: innerWidth, high: innerHeight };
  });
  const { stage, answer, says, wide, high } = found;
  assert.deepEqual([found.spilt, found.hidden], [[], []], `${where}: cut off or covered`);
  for (const [name, box] of [["picture", stage], ...says.map(box => ["answer", box])]) {
    assert.ok(box.top >= 0 && box.bottom <= high && box.left >= 0 && box.right <= wide + 1, `${where}: the ${name} runs from ${box.top} to ${box.bottom} of ${high}`);
  }
  assert.ok(stage.height >= 90 && stage.width >= 280, `${where}: the picture is only ${stage.width} by ${stage.height}`);
  assert.ok(answer.top >= stage.bottom - 1 || answer.left >= stage.right - 1, `${where}: the answer covers the picture`);
}
const SCREENS = [[320, 568], [390, 844], [773, 978], [667, 375], [844, 390], [1024, 768], [1280, 800], [1440, 900]];

async function checkFirstView() {
  await Promise.all(SCREENS.map(async ([width, height]) => {
    for (const view of ["chase", "checklist", "cartons", "camera"]) {
      const { page, close } = await open({ width, height, api: online, path: "/?demo=" + view, reducedMotion: "no-preference" });
      await page.locator('#experience[data-ready="true"]').waitFor();
      await page.evaluate(() => document.fonts.ready);
      await page.locator("#start:enabled").waitFor();
      const where = `${view} at ${width} by ${height}`;
      // While it plays, which is when it matters.
      if (view === "checklist" || view === "cartons") await page.locator("#verdict[data-answered=true]").waitFor();
      await checkSeen(page, where);
      assert.deepEqual(await page.locator(".controls .pair button:visible").evaluateAll(nodes =>
        nodes.filter(node => node.scrollWidth > node.clientWidth).map(node => node.textContent)), [], `${where}: button text spills out`);
      for (const id of view === "camera" ? ["#start"] : ["#start", "#pause"]) {
        const { top, bottom } = await page.locator(id).evaluate(node => node.getBoundingClientRect().toJSON());
        assert.ok(top >= 0 && bottom <= height, `${where}: ${id} is off the screen`);
      }
      if (shots) await page.screenshot({ path: join(shots, `first-${view}-${width}.png`) });
      // Opening the details and reading to their end leaves the picture and the answer in place.
      await page.locator(".panel > .more > summary").evaluate(node => node.click());
      await page.locator(".panel > .more").evaluate(node => { document.documentElement.style.scrollBehavior = "auto"; node.scrollIntoView({ block: "end" }); });
      const [unit, answer] = await page.locator("#live-viewer, #verdict").evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
      assert.ok(unit.top >= -1 && answer.bottom <= height, `${where}: the unit left the screen with the details open: ${unit.top} to ${answer.bottom}`);
      await close();
    }
  }));
  console.log("Passed the picture and its answer in view together, without scrolling, on eight screens.");
}

async function checkLayout() {
  await Promise.all([[320, 568], [390, 844], [768, 1024], [1024, 768], [1440, 900]].map(async ([width, height]) => {
    for (const view of ["chase", "checklist", "cartons", "camera"]) {
      const { page, close } = await open({ width, height, api: online, path: "/?demo=" + view });
      await page.locator('#experience[data-ready="true"]').waitFor();
      await page.evaluate(() => document.fonts.ready);
      await page.locator("#start:enabled").waitFor();
      const fits = async what => {
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${what} overflows at ${width}`);
        const small = await page.locator("button:visible, input:visible, select:visible, textarea:visible").evaluateAll(nodes =>
          nodes.filter(node => node.getBoundingClientRect().height < 44).map(node => node.id || node.textContent));
        assert.deepEqual(small, [], `Small controls in ${what} at ${width}`);
        assert.deepEqual(await page.locator(".tabs button, .controls button:visible, .dock button:visible").evaluateAll(nodes =>
          nodes.filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.textContent)), [], `Button text spills out in ${what} at ${width}`);
      };
      await fits(view);
      await checkTitle(page, width, ["44px", height <= 640 ? "24px" : "32px"]);
      await page.waitForTimeout(500);
      await checkBackdrop(page, `${view} at ${width}`);
      if (view === "camera") for (const mode of ["Checklist", "Event", "Question"]) {
        await page.locator("#live-panel").getByRole("button", { name: mode, exact: true }).click();
        await fits(mode);
        if (mode === "Checklist") continue;
        // Writing a question leaves the picture on the screen, and the field out from under it.
        await page.getByRole("button", { name: "Your own" }).click();
        await fits(mode + ", with its form open");
        const field = page.locator(mode === "Event" ? "#video-event" : "#video-options");
        await field.evaluate(node => { document.documentElement.style.scrollBehavior = "auto"; node.blur(); node.focus(); });
        await page.waitForTimeout(150);
        const [picture, box] = [await page.locator("#stage").boundingBox(), await field.boundingBox()];
        assert.ok(picture.y >= -1 && box.y + 44 <= height, `The ${mode} form at ${width}: the picture is at ${picture.y} and the field at ${box.y}`);
        assert.ok(await field.evaluate(node => { const box = node.getBoundingClientRect(); return document.elementFromPoint(box.left + 20, box.top + 20) === node; }), `The ${mode} field is covered at ${width}: ${await field.evaluate(node => { const box = node.getBoundingClientRect(), at = document.elementFromPoint(box.left + 20, box.top + 20); return [box.top, box.bottom, at?.id, at?.className, document.querySelector("#live-viewer").offsetHeight, getComputedStyle(node).scrollMarginTop].join(" "); })}`);
        if (shots && mode === "Question") await page.screenshot({ path: join(shots, `camera-form-${width}.png`) });
      }
      // The footer's links, like every other target, take a finger.
      assert.ok(await page.locator("footer a").evaluateAll(nodes => nodes.every(node => node.getBoundingClientRect().height >= 44)), `Small footer links at ${width}`);
      await page.evaluate(() => scrollTo(0, 0));
      if (shots && view === "cartons") await page.screenshot({ path: join(shots, `page-${width}.png`), fullPage: true });
      await close();
    }
  }));
  console.log("Passed layout, the open question form and touch target checks at five widths.");
}

try {
  const groups = { recordings: checkRecordings, replay: checkReplay, fullreplay: checkFullReplay, firstview: checkFirstView, layout: checkLayout, motion: checkMotion,
    chaserun: () => Promise.all([checkRecordedChase(), checkMissingChase()]), trylive: checkTryLive, story: checkStory, sessions: () => checkSessions(open, join(work, "site"), shots, checkSeen),
    chase: () => Promise.all([checkChase(open, join(work, "site"), shots), checkPause(open, join(work, "site"))]), tour: () => checkTour(open, join(work, "site")), video: () => checkVideoSessions(open, join(work, "site"), shots) };
  const chosen = process.argv[3]?.split(",") ?? Object.keys(groups);
  for (const name of chosen) assert.ok(groups[name], `No group called ${name}`);
  // The groups share nothing, so they run side by side. Only three at a time, because each opens several
  // browsers, and answers on the page run out in 2.5 seconds of real time.
  const waiting = [...chosen];
  await Promise.all([1, 2, 3].map(async () => { while (waiting.length) await groups[waiting.shift()](); }));
} finally {
  await rm(work, { recursive: true, force: true });
}
