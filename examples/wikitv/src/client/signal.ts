// Tuning in: while the showrunner plans the episode, the Wikipedia page turns
// into an old analog TV tuning in a weak channel. It starts in light snow,
// drained of colour and flickering, and clears steadily
// as the tuner homes in. The page always shows through. When the episode is
// ready the set locks onto it and the page comes back clean to move into the
// TV.
//
// Everything is driven by one "signal strength" from 0 (nothing) to 1
// (locked), and every frame changes only transforms and opacities: the
// compositor moves and fades layers the browser has already drawn, so nothing
// is painted again while it runs. (An SVG filter on the page, the first way
// this was built, made the browser redraw the whole page on the CPU every
// frame, and it stuttered on large screens.)
//
// - The page itself only jitters a pixel or two sideways now and then.
// - Over it: snow (one noise picture, made once, shifted to a new random
//   place each frame, which reads as fresh noise), a grey layer that drains
//   the colour (a saturation blend), a dark layer that flickers, scanlines
//   and a slow hum bar.

import { freezePage } from "./transitions";

const LOCK = 900; // ms from "found it" to a clean picture

/** Snow, the colour drain, the flicker, scanlines and the hum bar, over everything. */
function makeOverlay() {
  const layer = document.createElement("div");
  layer.className = "wtv-signal";
  layer.innerHTML = `<i class="wtv-signal-dim"></i><canvas></canvas><i class="wtv-signal-hum"></i><i class="wtv-signal-lines"></i>`;
  // The colour drain blends with the page, so it sits beside the other layers,
  // not inside them (their layer is a group of its own, and a blend inside it
  // would only reach its neighbours).
  const wash = document.createElement("i");
  wash.className = "wtv-signal-wash";
  const root = document.getElementById("wtv-root")!;
  root.append(wash, layer);
  const q = (c: string) => layer.querySelector<HTMLElement>(c)!;
  return {
    layer,
    canvas: layer.querySelector("canvas")!,
    wash,
    dim: q(".wtv-signal-dim"),
    hum: q(".wtv-signal-hum"),
    lines: q(".wtv-signal-lines"),
  };
}

/** How far, in snow pixels, a picture of snow reaches past the screen on every side, so it can be moved around. */
export const SNOW_PAD = 48;
/** How many screen pixels one pixel of snow covers: coarse, like the real thing. */
export const SNOW_PIXEL = 4;

/**
 * One picture of snow, made once, and shown SNOW_PIXEL times larger. Snow comes in streaks: a row's brightness carries along
 * it. Also used by the TV's own snow (Static.tsx).
 */
export function drawSnow(canvas: HTMLCanvasElement, w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const img = new ImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    let carry = Math.random();
    for (let x = 0; x < w; x++) {
      carry = 0.55 * carry + 0.45 * Math.random();
      const v = (40 + carry * 200) | 0;
      const i = (y * w + x) * 4;
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = Math.min(255, v + 18);
      d[i + 3] = 255;
    }
  }
  canvas.getContext("2d")!.putImageData(img, 0, 0);
}

/**
 * Move the picture of snow to a random place (in whole snow pixels), sometimes
 * mirrored, so each frame looks like new noise. Only a transform changes, so
 * nothing is drawn again.
 */
export function moveSnow(canvas: HTMLCanvasElement) {
  const x = -((Math.random() * 2 * SNOW_PAD) | 0) * SNOW_PIXEL;
  const y = -((Math.random() * 2 * SNOW_PAD) | 0) * SNOW_PIXEL;
  // Mirrored, it turns about its left edge, so it moves its own width back.
  const mirror = Math.random() < 0.5;
  const back = mirror ? canvas.width * SNOW_PIXEL : 0;
  canvas.style.transform = `translate3d(${x + back}px, ${y}px, 0) scale(${mirror ? -SNOW_PIXEL : SNOW_PIXEL}, ${SNOW_PIXEL})`;
}

/**
 * How well the set is receiving `t` ms after tuning started, from 0 to 1. It
 * drops out at once, then clears steadily as the tuner homes in: most of the
 * way in about ten seconds, with the needle wavering and the odd brief dip on
 * the way.
 */
function strength(t: number, dips: number[]): number {
  if (t < 260) return 1 - 0.85 * (t / 260);
  const closer = 1 - Math.exp(-(t - 260) / 6500); // the tuner homing in, 0 → 1
  const waver = 0.03 * Math.sin(t / 410 + Math.sin(t / 977)) * (1 - closer * 0.6);
  let s = 0.15 + 0.78 * closer + waver;
  for (const at of dips) {
    const d = t - at;
    if (d > 0 && d < 600) s -= 0.1 * (1 - closer) * Math.sin((Math.PI * d) / 600);
  }
  return Math.max(0, Math.min(0.94, s));
}

/**
 * Tune the page in like a weak analog channel until the returned function is
 * called. That function locks onto the signal, brings the page back clean,
 * then resolves.
 */
export function startTuning(): () => Promise<void> {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return async () => {};
  const page = document.getElementById("wtv-page");
  if (!page) return async () => {};
  // Freezing a long article lays all of it out, and the snow takes a moment to
  // make. Let the tap show on screen first, then start. A tab in the background
  // gets no frame: there the effect never starts and there is nothing to stop.
  let lock: (() => Promise<void>) | null = null;
  let called = false;
  requestAnimationFrame(() =>
    setTimeout(() => {
      if (!called) lock = tune(page);
    }, 0),
  );
  return async () => {
    called = true;
    await lock?.();
  };
}

function tune(page: HTMLElement): () => Promise<void> {
  freezePage();
  const overlay = makeOverlay();
  const H = window.innerHeight;

  drawSnow(overlay.canvas, Math.ceil(window.innerWidth / SNOW_PIXEL) + 2 * SNOW_PAD, Math.ceil(H / SNOW_PIXEL) + 2 * SNOW_PAD);
  page.style.willChange = "transform";

  // Moments the signal dips, at random, rarer as it gets closer.
  const dips: number[] = [];
  for (let t = 1400; t < 60000; t += 2200 + Math.random() * 3000 + t * 0.15) dips.push(t);

  const t0 = performance.now();
  let lockAt = 0;
  let lockFrom = 0;
  let frame = 0;
  let finished = false;
  let resolveDone: () => void = () => {};
  const done = new Promise<void>((r) => (resolveDone = r));

  const paint = (now: number) => {
    let s: number;
    if (!lockAt) s = strength(now - t0, dips);
    else {
      const k = Math.min(1, (now - lockAt) / LOCK);
      s = lockFrom + (1 - lockFrom) * (1 - (1 - k) ** 3);
    }
    const bad = 1 - s;

    // The page: now and then a pixel or two sideways, as the sync slips.
    const slip = Math.random() < 0.12 * bad ? (Math.random() - 0.5) * 4 * bad : 0;
    page.style.transform = slip ? `translate3d(${slip.toFixed(1)}px, 0, 0)` : "";

    moveSnow(overlay.canvas);
    // Never thicker than the page can show through.
    overlay.canvas.style.opacity = (0.36 * bad ** 1.3).toFixed(3);
    overlay.wash.style.opacity = (0.5 * bad).toFixed(3);
    overlay.dim.style.opacity = (bad * (0.06 + 0.03 * Math.sin(now / 45))).toFixed(3);
    // The hum bar drifts slowly down the picture.
    overlay.hum.style.transform = `translate3d(0, ${(((now - t0) * 0.07) % (H * 1.4)) - H * 0.2}px, 0)`;
    overlay.hum.style.opacity = (0.3 * bad).toFixed(3);
    overlay.lines.style.opacity = (0.06 + 0.16 * bad).toFixed(3);
    return s;
  };

  const tick = (now: number) => {
    const s = paint(now);
    if (lockAt && s >= 0.999) return finish();
    frame = requestAnimationFrame(tick);
  };
  const finish = () => {
    if (finished) return;
    finished = true;
    cancelAnimationFrame(frame);
    page.style.transform = "";
    page.style.willChange = "";
    overlay.layer.remove();
    overlay.wash.remove();
    resolveDone();
  };
  frame = requestAnimationFrame(tick);

  return async () => {
    if (!lockAt) {
      lockAt = performance.now();
      lockFrom = strength(lockAt - t0, []);
      // A background tab gets no animation frames: finish on a timer as well.
      setTimeout(finish, LOCK + 600);
    }
    await done;
  };
}
