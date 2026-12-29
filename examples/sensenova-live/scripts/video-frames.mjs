// Rebuilds public/video/inputs.webp, the 16 sampled frames of each tested clip, in a browser.
// The model got one frame every half second from 0 to 7.5 s. The two clips are decoded
// separately, because the reversed one is its own encoded file. ui-check.mjs verifies the result.
//
//   node scripts/video-frames.mjs [chromium|webkit]
import { readFileSync, writeFileSync } from "node:fs";
import * as playwright from "playwright";

const FPS = 12, FRAMES = 16, COLUMNS = 4, WIDTH = 768, HEIGHT = 432;
const local = path => new URL("../public/video/" + path, import.meta.url);
const clips = ["robot-right-alert.mp4", "robot-reversed-alert.mp4"].map(file => readFileSync(local(file)).toString("base64"));
const engine = process.argv[2] ?? "chromium";
const browser = await playwright[engine].launch({
  executablePath: engine === "chromium" ? process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE : undefined,
  args: engine === "chromium" ? process.env.PLAYWRIGHT_CHROMIUM_ARGS?.split(" ") : undefined,
});
const page = await browser.newPage();
const sheet = await page.evaluate(async ({ clips, FPS, FRAMES, COLUMNS, WIDTH, HEIGHT }) => {
  const canvas = document.createElement("canvas");
  canvas.width = WIDTH * COLUMNS;
  canvas.height = HEIGHT * clips.length * FRAMES / COLUMNS;
  const ctx = canvas.getContext("2d");
  for (const [number, clip] of clips.entries()) {
    const video = document.createElement("video");
    const once = name => new Promise((resolve, reject) => {
      video.addEventListener(name, resolve, { once: true });
      video.addEventListener("error", () => reject(new Error(video.error.message)), { once: true });
      setTimeout(() => reject(new Error("Timed out waiting for " + name)), 10_000);
    });
    const loaded = once("loadeddata");
    video.muted = true;
    video.src = "data:video/mp4;base64," + clip;
    await loaded;
    if (video.videoWidth !== WIDTH || video.videoHeight !== HEIGHT) throw new Error("Unexpected clip size");
    for (let frame = 0; frame < FRAMES; frame++) {
      const seeked = once("seeked");
      // The middle of the frame that starts at this time, so rounding can't land on a neighbour.
      video.currentTime = frame / 2 + .5 / FPS;
      await seeked;
      const index = number * FRAMES + frame;
      ctx.drawImage(video, index % COLUMNS * WIDTH, Math.floor(index / COLUMNS) * HEIGHT);
    }
  }
  return canvas.toDataURL("image/webp", .85);
}, { clips, FPS, FRAMES, COLUMNS, WIDTH, HEIGHT });
await browser.close();
writeFileSync(local("inputs.webp"), Buffer.from(sheet.split(",")[1], "base64"));
console.log(`Wrote ${clips.length * FRAMES} frames to public/video/inputs.webp`);
