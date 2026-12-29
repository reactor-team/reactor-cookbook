// Builds dist/benchmark.html, the full benchmark replay, from ../benchmark.
// The page carries its pictures, fonts and timings, so it loads nothing else.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import ts from "typescript";
import { HEIGHT, pixels, png, read, sha256, WIDTH } from "./evidence.mjs";

const local = path => new URL("../" + path, import.meta.url);

const pictures = {}, runs = {};
const lines = read("results/scenes.csv").trim().split(/\r?\n/);
assert.equal(lines.shift(), "gpu,start,seed,scene,fixture,expected,start_s,outcome,latency_ms");
assert.equal(lines.length, 384);
for (const line of lines) {
  const [gpu, , seed, index, name, expected, , outcome, latency] = line.split(",");
  const key = { NVIDIA_B200: "b", NVIDIA_RTX6000_PRO: "r" }[gpu];
  assert.ok(key);
  assert.equal(outcome, "scene_ontime");
  assert.equal(expected, name.split("-")[0]);
  assert.ok(Number(latency) > 0 && Number(latency) <= 2500);
  pictures[name] ??= "data:image/png;base64," + png(WIDTH, HEIGHT, pixels(name)).toString("base64");
  const scene = (runs[seed] ??= [])[index - 1] ??= { name };
  assert.equal(scene.name, name, "Both GPUs must have seen the same frame");
  assert.equal(scene[key], undefined);
  scene[key] = Number(latency);
}
const scenes = Object.values(runs).flat();
assert.equal(Object.keys(pictures).length, 32);
assert.equal(scenes.length, 192);
// The counts the report publishes, within 500 ms and within one second.
for (const [key, counts] of [["b", [189, 192]], ["r", [41, 138]]]) {
  assert.deepEqual([500, 1000].map(limit => scenes.filter(scene => scene[key] <= limit).length), counts);
}

const font = (name, weight, path) =>
  `@font-face{font-family:"${name}";font-weight:${weight};src:url(data:font/woff2;base64,${readFileSync(local(path), "base64")}) format("woff2")}`;
const theme = [
  font("Aeonik", 400, "public/fonts/aeonik/aeonik-regular.woff2"),
  font("Aeonik", 500, "public/fonts/aeonik/aeonik-medium.woff2"),
  font("Aeonik", 700, "public/fonts/aeonik/aeonik-bold.woff2"),
  font("IBM Plex Mono", 400, "node_modules/@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2"),
  readFileSync(local("src/benchmark.css"), "utf8"),
].join("\n");

function replace(text, from, to) {
  assert.equal(text.split(from).length, 2, `Expected one ${from} in benchmark/replay.html`);
  return text.replace(from, () => to);
}
let page = replace(read("replay.html"), "/*DATA*/", JSON.stringify({ pictures, runs }));
page = replace(page, "/*STYLE*/", theme);
// The backdrop is the main page's own, as plain JavaScript.
page = replace(page, "/*GRAIN*/", ts.transpile(readFileSync(local("src/grain.ts"), "utf8"), { target: ts.ScriptTarget.ESNext }).replace(/^export /gm, ""));
page = replace(page, 'src="LOGO"', `src="data:image/png;base64,${readFileSync(local("public/reactor-lockup.png"), "base64")}"`);
page = replace(page, "STYLE_HASH", sha256(theme, "base64"));
page = replace(page, "SCRIPT_HASH", sha256(page.match(/<script>([\s\S]+?)<\/script>/)[1], "base64"));
writeFileSync(local("dist/benchmark.html"), page);
console.log("Created dist/benchmark.html from 32 verified frames and 384 scene changes");
