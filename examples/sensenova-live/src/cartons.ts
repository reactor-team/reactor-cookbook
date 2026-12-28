/**
 * Cartons: a sorting belt. A box rides in, the model says pass, reject or review, and the box leaves
 * the way it said.
 *
 * Without a live session it plays the replies from one recorded run. The page shows four of that
 * run's six boxes. "How this works" counts all six, and public/cartons/replies.json has every reply.
 */
import type { Source } from "./program";

interface Look { answer: string; seen_ms: number; reply_ms: number; step_ms: number }
export interface Carton { name: string; expected: string; looks: Look[] }
export interface CartonRun { source: { gpu: string; recorded: string; model_package: string }; cartons: Carton[] }

/** Two whole boxes and two damaged ones, by their place in the run and in photos.webp. */
export const SHOWN = [0, 3, 2, 5];
export const place = (index: number) => `${index % 3 * 50}% ${Math.floor(index / 3) * 100}%`;

const WIDE = 960, HIGH = 540;
const FLOOR = HIGH * 20 / 21, SIDE = 430, REST_X = (WIDE - SIDE) / 2, REST_Y = (FLOOR - SIDE) / 2;
const TRAVEL_MS = 620, LEAVE_MS = 460;
/** In the recorded run a box took this long to ride in, and its clock had started by then. */
const RECORDED_TRAVEL_MS = 400;
/** How long a live answer is shown before its box leaves. */
const HOLD_MS = 2200;
const RECORDED_HOLD_MS = 900;

export function createBelt(sheet: HTMLImageElement, run: CartonRun, view: {
  /** Another box is on its way. Answers about the last one are over. */
  onSend(index: number): void;
  /** The box is still, and all of it is in the picture. */
  onArrive(index: number): void;
  /** A recorded reply, and how many there have been for this box. */
  onReply(look: Look, count: number): void;
  onSorted(answer: string): void;
}) {
  // The belt takes the photos' own background, so a box rides on it and not on a tile.
  const size = sheet.naturalWidth / 3;
  const belt = (() => {
    const ctx = new OffscreenCanvas(SHOWN.length, 1).getContext("2d")!;
    SHOWN.forEach((box, at) => ctx.drawImage(sheet, (box % 3 + .02) * size, (Math.floor(box / 3) + .3) * size, size * .03, size * .4, at, 0, 1, 1));
    const { data } = ctx.getImageData(0, 0, SHOWN.length, 1);
    return [0, 1, 2].map(part => Math.round(SHOWN.reduce((sum, _, at) => sum + data[at * 4 + part], 0) / SHOWN.length));
  })();
  const color = `rgb(${belt.join(" ")})`;
  const photos = run.cartons.map((_, index) => {
    const tile = document.createElement("canvas");
    tile.width = tile.height = SIDE;
    const ctx = tile.getContext("2d")!;
    ctx.drawImage(sheet, index % 3 * size, Math.floor(index / 3) * size, size, size, 0, 0, SIDE, SIDE);
    // Grey that's lighter than the belt is background, and becomes belt. Cardboard and shadows stay.
    const photo = ctx.getImageData(0, 0, SIDE, SIDE), { data } = photo;
    for (let at = 0; at < data.length; at += 4) {
      const tint = Math.max(data[at], data[at + 1], data[at + 2]) - Math.min(data[at], data[at + 1], data[at + 2]);
      const keep = Math.max(0, Math.min(1, (tint - 8) / 14));
      for (let part = 0; part < 3; part++) data[at + part] = data[at + part] * keep + Math.min(data[at + part], belt[part]) * (1 - keep);
    }
    ctx.putImageData(photo, 0, 0);
    ctx.globalCompositeOperation = "destination-in";
    for (const [x, y] of [[SIDE, 0], [0, SIDE]]) {
      const mask = ctx.createLinearGradient(0, 0, x, y);
      for (const [at, shade] of [[0, "transparent"], [.07, "#000"], [.93, "#000"], [1, "transparent"]] as const) mask.addColorStop(at, shade);
      ctx.fillStyle = mask;
      ctx.fillRect(0, 0, SIDE, SIDE);
    }
    return tile;
  });

  let index = SHOWN[0], next: number | undefined;
  let phase: "in" | "rest" | "out" = "rest", since = 0;
  let answer: string | undefined, answeredAt = 0, replies = 0;
  let auto = true, live = false, still = false, offset = 0;
  /** Paused, so a recording waits too. A box that's riding still comes to rest. */
  let frozen = false;

  const source: Source = {
    smooth: true,
    size: () => [WIDE, HIGH],
    tick,
    draw(ctx) {
      ctx.fillStyle = color;
      ctx.fillRect(0, 0, WIDE, HIGH);
      // Cleats on both rails show the belt running, clear of the box.
      ctx.fillStyle = "#8a8468";
      for (const y of [12, FLOOR - 18]) {
        for (let x = offset % 80 - 80; x < WIDE; x += 80) ctx.fillRect(x, y, 34, 6);
      }
      const part = phase === "in" ? Math.min(1, since / TRAVEL_MS) : phase === "out" ? Math.min(1, since / LEAVE_MS) : 1;
      let x = 0, y = 0, tilt = 0;
      if (phase === "in") x = -((1 - part) ** 3) * (REST_X + SIDE);
      // A box goes on along the belt if it passed, drops off if not, and is lifted out for a person to check.
      else if (phase === "out") {
        const far = part ** 2;
        if (answer === "reject") { y = far * FLOOR; tilt = far * .35; }
        else if (answer === "review") y = -far * FLOOR;
        else x = far * (REST_X + SIDE);
      }
      ctx.save();
      ctx.translate(REST_X + SIDE / 2 + x, REST_Y + SIDE / 2 + y);
      ctx.rotate(tilt);
      ctx.drawImage(photos[index], -SIDE / 2, -SIDE / 2);
      ctx.restore();
    },
  };

  function enter(box: number) {
    index = box;
    answer = undefined;
    replies = 0;
    since = 0;
    phase = still ? "rest" : "in";
    if (phase === "rest") view.onArrive(index);
  }

  function send(box: number) {
    view.onSend(box);
    frozen = false;
    next = box;
    if (phase === "out") return;
    // An unanswered box wasn't sorted, so it just makes way.
    if (answer !== undefined) view.onSorted(answer);
    if (answer === undefined || still) return enter(box);
    phase = "out";
    since = 0;
  }

  function tick(ms: number) {
    if (frozen && !live && phase === "rest") return;
    since += Math.min(ms, 100);
    if (phase === "in") {
      offset += Math.max(0, 1 - since / TRAVEL_MS) ** 2 * ms * 1.6;
      if (since < TRAVEL_MS) return;
      since = 0;
      phase = "rest";
      view.onArrive(index);
    } else if (phase === "out") {
      offset += answer === "pass" ? ms * 1.4 : 0;
      if (since < LEAVE_MS) return;
      enter(next!);
    } else {
      const { looks } = run.cartons[index];
      while (!live && looks[replies] && looks[replies].seen_ms + looks[replies].reply_ms - RECORDED_TRAVEL_MS <= since) {
        answer = looks[replies].answer;
        answeredAt = since;
        view.onReply(looks[replies], ++replies);
      }
      const done = live ? answer !== undefined && since - answeredAt > HOLD_MS : replies === looks.length && since - answeredAt > RECORDED_HOLD_MS;
      if (auto && done) send(SHOWN[(SHOWN.indexOf(index) + 1) % SHOWN.length]);
    }
  }

  return {
    source, send,
    /** Puts the current box down, with nothing said about it yet. `cuts` leaves out the riding in and out. */
    start(isLive: boolean, moving: boolean, cuts: boolean) {
      live = isLive;
      auto = moving;
      still = cuts;
      frozen = false;
      phase = "rest";
      answer = undefined;
      replies = since = 0;
    },
    /** A live answer about the box that's resting there. */
    hear(choice: string) {
      if (answer === undefined) answeredAt = since;
      answer = choice;
    },
    color,
    get resting() { return phase === "rest"; },
    get index() { return index; },
    set auto(moving: boolean) { auto = moving; frozen = !moving; },
  };
}
