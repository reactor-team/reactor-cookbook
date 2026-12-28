/**
 * Chase: throw the ball, and the model turns the view to follow it.
 *
 * The model is shown the picture on the page and says where the ball is from the crosshair. That
 * answer is the only thing that moves the view. The page knows where the ball really is, because it
 * draws it, but uses that for the score and never to steer.
 */
import type { Source } from "./program";

/** The model package's `arena` answers, in the order it lists them. */
export type Aim = "left" | "right" | "fire" | "wait";
export interface Sight { choice: Aim; probability: number; inference_ms: number }
/** One picture that was sent: when, where the ball was, and which way the view was turned. */
interface Seen { at: number; x: number; y: number; view: number; from: number; to: number }
/** What the page says about one answer. */
export interface Judged {
  right: boolean; elapsed: number; caught?: number;
  /** How far the ball got to each side of the crosshair while the picture was up. `right` rests on this. */
  from: number; to: number;
}

/** An answer in a recording, scored when it arrived. `at` is that moment, and `frame` is the one it's about. */
export interface Heard extends Sight, Judged { at: number; frame: number }
/** One recorded live run. `frames` are [ms, ball x, ball y, view]. They're too few to score an answer
 * by, because the ball can go somewhere and back between two of them. So each answer keeps its score. */
export interface Run {
  source: { model_package: string; gpu: string; recorded: string; note?: string };
  rules?: typeof RULES;
  frames: [number, number, number, number][];
  answers: Heard[];
}

export const WIDE = 960, HIGH = 540;
/** The strip at the bottom belongs to the turn tag, so the scene is centred in the rest. */
const MIDDLE = HIGH * 20 / 21 / 2;
export const RADIUS = 76;
/** A fast ball is drawn up to this much wider. Its glow reaches further than the ball itself. */
const STRETCH = .12, GLOW = 1.7;
/** Any further to one side than this, and none of the ball is in the picture. */
export const GONE = WIDE / 2 + RADIUS * (1 + STRETCH);
/** The ball stays this close to the middle, so that when it's level with the crosshair, it's on it. */
export const LIFT = 60;
/** Live, the world is three views wide. Without a model nothing turns the view, so it's one. */
const LIVE_WORLD = WIDE * 1.5, STILL_WORLD = WIDE / 2;
/** The view can turn as far as the ball can roll, so a ball by the wall can be caught too. */
export const REACH = LIVE_WORLD - RADIUS;
/** Looking for the ball, it turns round once the wall is in view. */
const SEARCH = LIVE_WORLD - WIDE / 2;
const THROWS = [760, -980, 620, -720, 1080, -640];
const FASTEST = 1700;
const REST_MS = 1300;
/** With no answer for this long, the view stops rather than going on a guess. */
const BLIND_MS = 1200;
/** How far the view turns on an answer. After "on target" the steps are shorter: the answers still on
 * their way are about pictures from before the view stopped, and long steps would swing it past the
 * ball again and again. */
const STEP = { first: 230, near: 160, least: 60, search: 620 };
const clamp = (value: number, most: number) => Math.max(-most, Math.min(most, value));

/** Turns answers into a place to look. It has nothing to go on but the answers and the page's own
 * record of where the view was in the picture each one is about. */
export class Follower {
  goal = 0;
  private step = STEP.first;
  private side = 0;

  reset(view: number) { this.goal = view; this.step = STEP.first; this.side = 0; }

  hear(choice: Aim, seenFrom: number, view: number) {
    if (choice === "fire") {
      this.goal = seenFrom;
      this.step = STEP.near;
      this.side = 0;
    } else if (choice === "wait") {
      // Nothing in view. Keep looking the way it last went, and turn round once a picture taken at
      // the end shows nothing. The view itself may have got there since, with the ball now in it.
      if (!this.side) this.side = view > 0 ? -1 : 1;
      if (Math.abs(seenFrom) > SEARCH - 20 && Math.sign(seenFrom) === this.side) this.side *= -1;
      this.goal = clamp(view + this.side * STEP.search, SEARCH);
    } else {
      const side = choice === "left" ? -1 : 1;
      // The opposite of the last answer means the view went past it.
      if (this.side && side !== this.side) this.step = Math.max(STEP.least, this.step * .5);
      this.side = side;
      this.goal = clamp(seenFrom + side * this.step, REACH);
    }
  }
}

/** Pixels from the middle of the crosshair to the middle of the ball. A recording keeps the ones it was scored by. */
export const RULES = { on_ball: RADIUS, out_of_view: GONE, off_center: RADIUS * .5, glow_in_view: WIDE / 2 + RADIUS * GLOW };

/**
 * Whether an answer fits the picture it's about, by the rules in the model's own prompt:
 *
 * - `fire`: the middle of the crosshair is on the ball. Only the distance to the side counts.
 * - `wait`: none of the ball is in the picture.
 * - `left` and `right`: the ball, or at least its glow, is in the picture and off to that side.
 *
 * Two answers fit where one rule turns into the next: on the outer half of the ball, and where only
 * the glow shows. A tag stays up for about a fifteenth of a second while things move, and nothing says
 * which moment the model saw. `from` and `to` are the ball's furthest places in that time, and an
 * answer is right if it fitted anywhere between them. So this favors the model a little.
 */
export function fits(choice: Aim, from: number, to: number) {
  const near = Math.min(Math.abs(from), Math.abs(to)) * (Math.sign(from) === Math.sign(to) ? 1 : 0);
  const far = Math.max(Math.abs(from), Math.abs(to));
  if (choice === "fire") return near < RULES.on_ball;
  if (choice === "wait") return far >= RULES.out_of_view;
  const reach = choice === "left" ? -Math.min(from, to) : Math.max(from, to);
  return reach > RULES.off_center && near < RULES.glow_in_view;
}

export function drawChase(ctx: CanvasRenderingContext2D, ball: { x: number; y: number; speed: number }, view: number, world: number) {
  ctx.fillStyle = "#0b0b0a";
  ctx.fillRect(0, 0, WIDE, HIGH);
  // Dots fixed to the world, so that a turn of the view can be seen.
  const gap = 48, left = view - WIDE / 2;
  ctx.fillStyle = "#38362a";
  for (let x = Math.ceil(left / gap) * gap; x < left + WIDE; x += gap) {
    if (Math.abs(x) > world) continue;
    for (let y = MIDDLE % gap; y < HIGH; y += gap) ctx.fillRect(x - left - 1.5, y - 1.5, 3, 3);
  }
  ctx.fillStyle = "#c7c099";
  for (const side of [-1, 1]) ctx.fillRect(side * world - left - (side > 0 ? 6 : 0), 0, 6, HIGH);

  ctx.save();
  ctx.translate(ball.x - left, MIDDLE + ball.y);
  const glow = ctx.createRadialGradient(0, 0, RADIUS * .8, 0, 0, RADIUS * GLOW);
  glow.addColorStop(0, "#ff5200b0");
  glow.addColorStop(1, "#ff520000");
  ctx.fillStyle = glow;
  ctx.fillRect(-RADIUS * GLOW, -RADIUS * GLOW, RADIUS * GLOW * 2, RADIUS * GLOW * 2);
  const stretch = 1 + Math.min(STRETCH, ball.speed / 12_000);
  ctx.scale(stretch, 1 / stretch);
  // Circles only: an orange shield with a pale rim, a dark gap, and a bright middle.
  for (const [radius, color] of [[1, "#fff4a1"], [.95, "#ff4a00"], [.66, "#210e08"], [.55, "#ff7a1a"], [.28, "#fffbea"]] as const) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, RADIUS * radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();

  // The crosshair belongs to the view, so it never moves in the picture.
  ctx.save();
  ctx.translate(WIDE / 2, MIDDLE);
  for (const [color, width] of [["#0b0b0a", 11], ["#ffffff", 5]] as const) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x * 16, y * 16); ctx.lineTo(x * 52, y * 52); }
    ctx.stroke();
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(-3, -3, 6, 6);
  ctx.restore();
}

export class Chase {
  /** The page may throw the ball itself. */
  auto = true;
  live = false;
  /** Paused: nothing moves and no answer counts, until `wake()` or the visitor moves the ball. */
  still = false;
  readonly source: Source;
  private x = 0;
  private y = 0;
  private vx = 0;
  private vy = 0;
  private view = 0;
  private world = STILL_WORLD;
  private resting = 0;
  private throws = 0;
  private held: { x: number; y: number; at: number; vx: number; vy: number } | undefined;
  private thrownAt: number | undefined;
  private heardAt = 0;
  private readonly follower = new Follower();
  private readonly seen = new Map<number, Seen>();
  private marked: Seen | undefined;
  private replay: { run: Run; time: number; next: number; hear: (sight: Sight, judged: Judged) => void; again: () => void } | undefined;

  constructor() {
    this.source = {
      smooth: true,
      size: () => [WIDE, HIGH],
      tick: ms => this.tick(ms),
      draw: ctx => drawChase(ctx, { x: this.x, y: this.y, speed: this.held ? 0 : Math.abs(this.vx) }, this.view, this.world),
    };
  }

  /** Where everything is, for the live test that records a run. */
  get state() { return { x: this.x, y: this.y, view: this.view }; }

  start(live: boolean) {
    this.stop();
    this.live = live;
    this.world = live ? LIVE_WORLD : STILL_WORLD;
    if (!live) this.view = 0;
    this.x = clamp(this.x, this.world - RADIUS);
    // If nothing is to move by itself, the view mustn't have to look for the ball either.
    if (!this.auto) { this.x = this.view; this.y = 0; }
    this.follower.reset(this.view);
    this.heardAt = performance.now();
    this.resting = REST_MS * .6;
  }

  stop() {
    this.replay = undefined;
    this.live = this.still = false;
    this.seen.clear();
    this.marked = this.thrownAt = this.held = undefined;
    this.vx = this.vy = 0;
  }

  /** Remembers the picture that carries this tag. The tag stays up for a few drawings after it. */
  note(turn: number) {
    const now = performance.now(), offset = this.x - this.view;
    this.marked = { at: now, x: this.x, y: this.y, view: this.view, from: offset, to: offset };
    this.seen.delete(turn);
    this.seen.set(turn, this.marked);
    if (this.seen.size > 60) this.seen.delete(this.seen.keys().next().value!);
  }

  hear({ choice }: Sight, turn: number): Judged | undefined {
    const seen = this.seen.get(turn);
    if (!seen || !this.live || this.still) return;
    const now = performance.now();
    this.heardAt = now;
    this.follower.hear(choice, seen.view, this.view);
    const { from, to } = seen, right = fits(choice, from, to);
    let caught: number | undefined;
    // It counts from the throw, and only for a picture taken after it.
    if (choice === "fire" && right && this.thrownAt !== undefined && seen.at > this.thrownAt) {
      caught = now - this.thrownAt;
      this.thrownAt = undefined;
    }
    return { right, elapsed: now - seen.at, caught, from, to };
  }

  /** Plays a recorded run in place of the visitor's ball, over and over. `again` is told each time it starts over. */
  play(run: Run, hear: (sight: Sight, judged: Judged) => void, again = () => {}) {
    this.stop();
    this.world = LIVE_WORLD;
    this.replay = { run, time: 0, next: 0, hear, again };
  }
  get replaying() { return !!this.replay; }

  /** Holds the ball, the view and a recorded run where they are. A catch isn't timed across a pause. */
  rest() {
    this.auto = false;
    if (this.replay) return;
    this.still = true;
    this.held = this.thrownAt = undefined;
    this.follower.goal = this.view;
  }
  /** Goes on from where `rest()` left it. */
  wake() {
    if (!this.still) return;
    this.still = false;
    this.heardAt = performance.now();
  }

  throw(vx: number, vy = 0) {
    this.wake();
    this.held = undefined;
    this.vx = clamp(vx, FASTEST);
    this.vy = clamp(vy, 700);
    this.resting = 0;
    this.thrownAt = performance.now();
  }
  push(side: number) { this.throw(side * (780 + this.throws++ % 3 * 160), this.throws % 2 ? 260 : -260); }

  /** Whether the visitor has the ball, or has just thrown it. */
  get thrown() { return !!this.held || this.thrownAt !== undefined; }

  /** Picks up the ball, or throws it to a place away from it. Positions are in the picture's own pixels. */
  press(x: number, y: number) {
    const at = this.place(x, y), far = Math.hypot(at.x - this.x, at.y - this.y);
    // At this speed, friction brings the ball to rest about where the visitor pressed.
    if (far > RADIUS * 1.6) return this.throw((at.x - this.x) * .95, (at.y - this.y) * 3);
    this.wake();
    this.held = { ...this.place(x, y), at: performance.now(), vx: 0, vy: 0 };
    this.vx = this.vy = 0;
  }
  drag(x: number, y: number) {
    if (!this.held) return;
    const now = performance.now(), next = this.place(x, y), seconds = Math.max(8, now - this.held.at) / 1000;
    const ease = .5;
    this.held = { ...next, at: now,
      vx: this.held.vx * ease + (next.x - this.held.x) / seconds * (1 - ease),
      vy: this.held.vy * ease + (next.y - this.held.y) / seconds * (1 - ease) };
  }
  release() {
    const { held } = this;
    if (!held) return;
    // A pointer that stopped before it let go puts the ball down rather than throwing it.
    const still = performance.now() - held.at > 90;
    this.throw(still ? 0 : held.vx, still ? 0 : held.vy);
  }

  private place(x: number, y: number) {
    return { x: clamp(x - WIDE / 2 + this.view, this.world - RADIUS), y: clamp(y - MIDDLE, LIFT) };
  }

  private tick(ms: number) {
    const seconds = Math.min(ms, 50) / 1000;
    if (this.replay) return this.playOn(seconds * 1000);
    if (this.still) return;
    if (this.held) {
      const pull = 1 - Math.exp(-seconds * 28);
      this.x += (this.held.x - this.x) * pull;
      this.y += (this.held.y - this.y) * pull;
    } else {
      this.x += this.vx * seconds;
      this.vx *= Math.exp(-seconds * .75);
      const wall = this.world - RADIUS;
      if (Math.abs(this.x) > wall) { this.x = clamp(this.x, wall); this.vx *= -.86; }
      // A spring keeps the ball level enough that left and right are what matter.
      this.vy += (-30 * this.y - 2.4 * this.vy) * seconds;
      this.y += this.vy * seconds;
      if (Math.abs(this.y) > LIFT) { this.y = clamp(this.y, LIFT); this.vy *= -.5; }
      this.resting = Math.abs(this.vx) < 60 ? this.resting + seconds * 1000 : 0;
      if (this.auto && this.resting > REST_MS) this.throw(THROWS[this.throws++ % THROWS.length], this.throws % 2 ? 280 : -280);
    }
    if (this.live) {
      if (performance.now() - this.heardAt > BLIND_MS) this.follower.goal = this.view;
      this.view += clamp((this.follower.goal - this.view) * (1 - Math.exp(-seconds * 7)), 1900 * seconds);
    }
    if (this.marked) {
      const offset = this.x - this.view;
      this.marked.from = Math.min(this.marked.from, offset);
      this.marked.to = Math.max(this.marked.to, offset);
    }
  }

  private playOn(ms: number) {
    const replay = this.replay!, { frames, answers } = replay.run;
    if (this.auto) replay.time += ms;
    if (replay.time > frames.at(-1)![0]) { replay.time = replay.next = 0; replay.again(); }
    const after = Math.max(1, frames.findIndex(([at]) => at > replay.time));
    const [from, to] = [frames[after - 1], frames[after]];
    const part = clamp((replay.time - from[0]) / (to[0] - from[0]), 1);
    [this.x, this.y, this.view] = [1, 2, 3].map(at => from[at] + (to[at] - from[at]) * part);
    while (answers[replay.next]?.at <= replay.time) {
      const answer = answers[replay.next++];
      replay.hear(answer, answer);
    }
  }
}
