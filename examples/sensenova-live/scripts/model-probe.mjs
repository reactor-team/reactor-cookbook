// Shows the real weights the pictures this page draws, without a Reactor session. They have no turn
// tag, which a live session adds at the bottom.
//
//   pnpm build
//   node scripts/model-probe.mjs <folder>                      only draws the pictures
//   node scripts/model-probe.mjs <folder> <python> --weights <folder> --source <folder> [--device mps]
//
// The ball is drawn at fixed places: across the picture both ways, near the edge of the crosshair,
// above and below it, and out of view. The four boxes come from the built page itself. Everything
// the model says is kept in <folder>/answers.json, right or wrong. See scripts/decide.py for the
// packages Python needs. Times are for this computer and say nothing about Reactor.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { createInterface } from "node:readline";
import { transformWithEsbuild } from "vite";
import { launch } from "./browser.mjs";

const [folder, python, ...options] = process.argv.slice(2);
assert.ok(folder, "Name a folder for the pictures and answers.");
assert.ok(existsSync("dist/index.html"), "Run pnpm build first.");
await mkdir(folder, { recursive: true });

/** Where the ball is from the crosshair, across and down. Undefined is out of view. */
const PLACES = [[-440, 0], [-360, 60], [-260, 0], [-180, -90], [-120, 0], [-90, 0], [-60, 0], [-30, 0], [0, 0], [0, 90], [0, -90],
  [30, 0], [60, 0], [90, 0], [120, 0], [180, 90], [260, 0], [360, -60], [440, 0], [900, 0], [-900, 0]];
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".webp": "image/webp", ".png": "image/png", ".woff2": "font/woff2" };

const { code } = await transformWithEsbuild(await readFile("src/chase.ts", "utf8"), "chase.ts", { target: "es2022" });
const browser = await launch(), pictures = [];
try {
  const page = await browser.newPage({ reducedMotion: "reduce" });
  await page.route("**/*", async route => {
    const { pathname } = new URL(route.request().url());
    if (pathname === "/chase.js") return route.fulfill({ contentType: "text/javascript", body: code });
    const file = join("dist", pathname === "/" ? "index.html" : pathname);
    return existsSync(file) ? route.fulfill({ contentType: types[extname(file)] ?? "application/octet-stream", body: await readFile(file) }) : route.fulfill({ status: 404, body: "" });
  });
  await page.goto("https://sensenova.test/?demo=cartons");
  const shoot = async (name, task, expected, draw, argument) => {
    const { width, height, rgb, png } = await page.evaluate(draw, argument);
    await writeFile(join(folder, name + ".png"), Buffer.from(png.split(",")[1], "base64"));
    pictures.push({ name, task, expected, width, height, rgb: Buffer.from(rgb, "base64") });
  };
  await page.evaluate(() => {
    window.read = canvas => {
      const { width, height } = canvas, { data } = canvas.getContext("2d").getImageData(0, 0, width, height);
      let text = "";
      for (let at = 0; at < data.length; at += 4) text += String.fromCharCode(data[at], data[at + 1], data[at + 2]);
      return { width, height, rgb: btoa(text), png: canvas.toDataURL() };
    };
  });
  for (const [x, y] of PLACES) {
    const expected = await page.evaluate(async x => {
      const { fits } = await import("/chase.js");
      return ["left", "right", "fire", "wait"].filter(choice => fits(choice, x, x));
    }, x);
    await shoot(`ball ${x} ${y}`, "arena", expected, async ([x, y]) => {
      const { drawChase, WIDE, HIGH } = await import("/chase.js");
      const canvas = document.createElement("canvas");
      canvas.width = WIDE;
      canvas.height = HIGH;
      drawChase(canvas.getContext("2d"), { x, y, speed: 0 }, 0, WIDE * 1.5);
      return window.read(canvas);
    }, [x, y]);
  }
  const { cartons } = JSON.parse(await readFile("dist/cartons/replies.json", "utf8"));
  const boxes = page.locator("#live-boxes button");
  await boxes.first().waitFor();
  for (let at = 0; at < await boxes.count(); at++) {
    const name = await boxes.nth(at).textContent();
    await boxes.nth(at).click();
    await page.waitForTimeout(200);
    await shoot("box " + name.toLowerCase(), "inspection", [cartons.find(box => box.name === name).expected], () => window.read(document.querySelector("#program")));
  }
} finally {
  await browser.close();
}
console.log(`Drew ${pictures.length} pictures in ${folder}`);

if (python) {
  const child = spawn(python, ["scripts/decide.py", ...options], { stdio: ["pipe", "pipe", "inherit"] });
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  const next = async () => {
    const { value, done } = await lines.next();
    assert.ok(!done, "The model stopped before it answered");
    return JSON.parse(value);
  };
  const { device } = await next(), answers = [];
  for (const { name, task, expected, width, height, rgb } of pictures) {
    child.stdin.write(JSON.stringify({ task, width, height }) + "\n");
    child.stdin.write(rgb);
    const answer = await next(), right = expected.includes(answer.choice);
    answers.push({ name, task, expected, ...answer, right });
    console.log(`${right ? "right" : "WRONG"}  ${name}: ${answer.choice} ${answer.probability.toFixed(3)}, expected ${expected.join(" or ")}`);
  }
  child.stdin.end();
  await writeFile(join(folder, "answers.json"), JSON.stringify({ device, answers }, null, 1) + "\n");
  console.log(`${answers.filter(({ right }) => right).length} of ${answers.length} right. Every answer is in ${join(folder, "answers.json")}`);
}
