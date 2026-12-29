/**
 * Chase: move the ball, and the model moves the crosshair to it.
 *
 * The model is shown the picture on the page and says which way the ball is from the crosshair. That
 * answer is the only thing that moves the crosshair. The page knows where the ball really is, because
 * it draws it, but uses that for the score and never to steer.
 */
import type { Source } from "./program";

/** The model package's `arena` answers, in the order it lists them. */
export type Aim = "left" | "right" | "fire" | "wait";
export interface Sight { choice: Aim; probability: number; inference_ms: number }
/** One picture that was sent: when, where the crosshair was, and how far off the ball was. */
interface Seen { at: number; crosshair: number; from: number; to: number }
/** What the page says about one answer. */
export interface Judged {
  right: boolean; elapsed: number;
  /** How far the ball got to each side of the crosshair while the picture was up. `right` rests on this. */
  from: number; to: number;
}

/** An answer in a recording, scored when it arrived. `at` is that moment, and `frame` is the one it's about. */
export interface Heard extends Sight, Judged { at: number; frame: number }
/** One recorded live run. `frames` are [ms, ball, crosshair]. They're too few to score an answer
 * by, because things can go somewhere and back between two of them. So each answer keeps its score. */
export interface Run {
  source: { model_package: string; gpu: string; recorded: string; note?: string };
  rules?: typeof RULES;
  frames: [number, number, number][];
  answers: Heard[];
}

export const WIDE = 960, HIGH = 540;
/** The strip at the bottom belongs to the turn tag, so the scene is centred in the rest. */
const MIDDLE = HIGH * 20 / 21 / 2;
export const RADIUS = 76;
/** How far the ball and the crosshair can go to each side. All of the ball always shows. */
export const REACH = WIDE / 2 - RADIUS - 24;
/** Where the page puts the ball by itself, and how long it then rests. */
const PLACES = [290, -230, 90, -330, 330, -60];
const REST_MS = 1300;
/** The ball eases off and eases to a stop, without overshooting. This is how quickly, per second: by itself, and in the hand. */
const ROLL = 1.6, HELD = 16;
const PUSH = 300;
/** With no answer for this long, the crosshair stops rather than going on a guess. */
const BLIND_MS = 1200;
/** How the crosshair follows, tuned in a simulation with a third of a second from picture to answer. An
 * answer says which side the ball is on but not how far, so `step` is a guess at that. The rest say how
 * much of the difference to believe, for the ball's place and for its speed. */
const FOLLOW = { step: 190, least: 48, shrink: .52, grow: 1.13, place: .97, speed: 4.2, hit: .44, back: .36, fade: 6.4, fastest: 1200, turn: 2.6 };
const clamp = (value: number, most: number) => Math.max(-most, Math.min(most, value));

/** Turns answers into movement of the crosshair. It has nothing to go on but the answers and the page's
 * own record of where the crosshair was, and when, in the picture each one is about. From those it guesses
 * where the ball is and how fast it's going, so the crosshair can glide along with it between answers. */
export class Follower {
  x = 0;
  private pace = 0;
  /** Where it takes the ball to be, how fast that's changing, and when it was so, in milliseconds. */
  private place = 0;
  private drift = 0;
  private at = 0;
  private side = 0;
  /** How far off the ball is taken to be. It shrinks each time the crosshair goes past it, and grows back while it's behind. */
  private step = FOLLOW.step;

  /** Holds the crosshair still, here. */
  reset(x: number, now: number) {
    this.x = this.place = x;
    this.pace = this.drift = this.side = 0;
    this.step = FOLLOW.step;
    this.at = now;
  }

  hear(choice: Aim, seenFrom: number, seenAt: number) {
    // The ball is always in the picture, so "wait" says nothing about where it is.
    if (choice === "wait") return;
    const seconds = clamp(Math.max(.2, (seenAt - this.at) / 1000), 1), hit = choice === "fire";
    const guess = this.place + this.drift * seconds;
    this.drift *= Math.exp(-seconds * FOLLOW.fade);
    this.at = seenAt;
    if (!hit) {
      const side = choice === "left" ? -1 : 1;
      this.step = side === -this.side ? Math.max(FOLLOW.least, this.step * FOLLOW.shrink) : Math.min(FOLLOW.step, this.step * FOLLOW.grow);
      this.side = side;
    }
    const off = seenFrom + (hit ? 0 : this.side * this.step) - guess;
    // Already further to that side than the step: the answer fits the guess, so only ease back a little.
    const fits = !hit && off * this.side <= 0;
    this.place = clamp(guess + off * (fits ? FOLLOW.back : hit ? FOLLOW.hit : FOLLOW.place), REACH);
    if (!fits) this.drift += off * (hit ? FOLLOW.hit : FOLLOW.speed) / seconds;
    this.drift = clamp(this.drift, FOLLOW.fastest);
  }

  /** Moves towards the guess, speeding up and slowing down smoothly. `blind` brings it to a stop. */
  move(seconds: number, now: number, blind = false) {
    const since = clamp((now - this.at) / 1000, .9);
    const goal = blind ? this.x : clamp(this.place + this.drift * (1 - Math.exp(-since * FOLLOW.fade)) / FOLLOW.fade, REACH);
    this.pace += (FOLLOW.turn ** 2 * (goal - this.x) - 2 * FOLLOW.turn * this.pace) * seconds;
    this.x += this.pace * seconds;
  }
}

/** Pixels from the middle of the crosshair to the middle of the ball. A recording keeps the ones it was scored by. */
export const RULES = { on_ball: RADIUS, off_center: RADIUS * .5 };

/**
 * Whether an answer fits the picture it's about, by the rules in the model's own prompt:
 *
 * - `fire`: the middle of the crosshair is on the ball.
 * - `left` and `right`: the ball is off to that side.
 * - `wait` means that there's no ball in the picture, and there always is one, so it's always wrong.
 *
 * Two answers fit on the outer half of the ball, where one rule turns into the next. A tag stays up for
 * about a fifteenth of a second while things move, and nothing says which moment the model saw. `from`
 * and `to` are the ball's furthest places in that time, and an answer is right if it fitted anywhere
 * between them. So this favors the model a little.
 */
export function fits(choice: Aim, from: number, to: number) {
  if (choice === "wait") return false;
  if (choice === "fire") return from * to <= 0 || Math.min(Math.abs(from), Math.abs(to)) < RULES.on_ball;
  return (choice === "left" ? -Math.min(from, to) : Math.max(from, to)) > RULES.off_center;
}

export function drawChase(ctx: CanvasRenderingContext2D, ball: number, crosshair: number) {
  ctx.fillStyle = "#0b0b0a";
  ctx.fillRect(0, 0, WIDE, HIGH);
  // The line that both of them move along.
  ctx.fillStyle = "#38362a";
  ctx.fillRect(WIDE / 2 - REACH, MIDDLE - 2, REACH * 2, 4);

  ctx.save();
  ctx.translate(WIDE / 2 + ball, MIDDLE);
  // Circles only: an orange shield with a pale rim, a dark gap, and a bright middle.
  for (const [radius, color] of [[1, "#fff4a1"], [.95, "#ff4a00"], [.66, "#210e08"], [.55, "#ff7a1a"], [.28, "#fffbea"]] as const) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, RADIUS * radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();

  // Longer than the ball, so it shows on top of it.
  ctx.save();
  ctx.translate(WIDE / 2 + crosshair, MIDDLE);
  for (const [color, width] of [["#0b0b0a", 13], ["#ffffff", 6]] as const) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x * 18, y * 18); ctx.lineTo(x * 104, y * 104); }
    ctx.stroke();
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(-4, -4, 8, 8);
  ctx.restore();
}

export class Chase {
  /** The page may move the ball itself. */
  auto = true;
  live = false;
  /** Paused: nothing moves and no answer counts, until `wake()` or the visitor moves the ball. */
  still = false;
  readonly source: Source;
  private ball = 0;
  private speed = 0;
  /** Where the ball is going. */
  private goal = 0;
  private held = false;
  private crosshair = 0;
  private resting = 0;
  private moves = 0;
  private heardAt = 0;
  private readonly follower = new Follower();
  private readonly seen = new Map<number, Seen>();
  private marked: Seen | undefined;
  private replay: { run: Run; time: number; next: number; hear: (sight: Sight, judged: Judged) => void; again: () => void } | undefined;

  constructor() {
    this.source = { smooth: true, size: () => [WIDE, HIGH], tick: ms => this.tick(ms), draw: ctx => drawChase(ctx, this.ball, this.crosshair) };
  }

  /** Where both are, from the middle of the picture, for the live test that records a run. */
  get state() { return { ball: this.ball, crosshair: this.crosshair }; }

  start(live: boolean) {
    this.stop();
    this.live = live;
    // If nothing is to move by itself, the crosshair mustn't have to look for the ball either.
    if (!this.auto) this.ball = this.goal = this.crosshair;
    this.heardAt = performance.now();
    this.follower.reset(this.crosshair, this.heardAt);
    this.resting = REST_MS * .6;
  }

  stop() {
    this.replay = this.marked = undefined;
    this.live = this.still = this.held = false;
    this.seen.clear();
    this.speed = 0;
    this.goal = this.ball;
  }

  /** Remembers the picture that carries this tag. The tag stays up for a few drawings after it. */
  note(turn: number) {
    const off = this.ball - this.crosshair;
    this.marked = { at: performance.now(), crosshair: this.crosshair, from: off, to: off };
    this.seen.delete(turn);
    this.seen.set(turn, this.marked);
    if (this.seen.size > 60) this.seen.delete(this.seen.keys().next().value!);
  }

  hear({ choice }: Sight, turn: number): Judged | undefined {
    const seen = this.seen.get(turn);
    if (!seen || !this.live || this.still) return;
    this.heardAt = performance.now();
    this.follower.hear(choice, seen.crosshair, seen.at);
    return { right: fits(choice, seen.from, seen.to), elapsed: this.heardAt - seen.at, from: seen.from, to: seen.to };
  }

  /** Plays a recorded run in place of the visitor's ball, over and over. `again` is told each time it starts over. */
  play(run: Run, hear: (sight: Sight, judged: Judged) => void, again = () => {}) {
    this.stop();
    this.replay = { run, time: 0, next: 0, hear, again };
  }

  /** Holds the ball, the crosshair and a recorded run where they are. */
  rest() {
    this.auto = false;
    if (this.replay) return;
    this.still = true;
    this.held = false;
    this.follower.reset(this.crosshair, performance.now());
  }
  /** Goes on from where `rest()` left it. */
  wake() {
    if (!this.still) return;
    this.still = false;
    this.heardAt = performance.now();
  }

  /** Sends the ball to a place. */
  private send(to: number) {
    this.wake();
    this.goal = clamp(to, REACH);
    this.resting = 0;
  }
  push(side: number) { this.send(this.goal + side * PUSH); }

  /** Picks up the ball, or sends it to a place away from it. Places are in the picture's own pixels. */
  press(x: number) {
    this.held = Math.abs(x - WIDE / 2 - this.ball) < RADIUS * 1.6;
    this.send(x - WIDE / 2);
  }
  drag(x: number) { if (this.held) this.send(x - WIDE / 2); }
  release() { this.held = false; }

  private tick(ms: number) {
    const seconds = Math.min(ms, 50) / 1000;
    if (this.replay) return this.playOn(seconds * 1000);
    if (this.still) return;
    if (this.held) {
      this.speed = (this.goal - this.ball) * HELD;
    } else {
      this.speed += (ROLL ** 2 * (this.goal - this.ball) - 2 * ROLL * this.speed) * seconds;
      this.resting = Math.abs(this.goal - this.ball) < RADIUS / 2 ? this.resting + seconds * 1000 : 0;
      if (this.auto && this.resting > REST_MS) this.send(PLACES[this.moves++ % PLACES.length]);
    }
    this.ball = clamp(this.ball + this.speed * seconds, REACH);
    if (this.live) {
      const now = performance.now();
      this.follower.move(seconds, now, now - this.heardAt > BLIND_MS);
      this.crosshair = this.follower.x;
    }
    if (this.marked) {
      const off = this.ball - this.crosshair;
      this.marked.from = Math.min(this.marked.from, off);
      this.marked.to = Math.max(this.marked.to, off);
    }
  }

  private playOn(ms: number) {
    const replay = this.replay!, { frames, answers } = replay.run;
    if (this.auto) replay.time += ms;
    if (replay.time > frames.at(-1)![0]) { replay.time = replay.next = 0; replay.again(); }
    const after = Math.max(1, frames.findIndex(([at]) => at > replay.time));
    const [from, to] = [frames[after - 1], frames[after]];
    const part = clamp((replay.time - from[0]) / (to[0] - from[0]), 1);
    [this.ball, this.crosshair] = [1, 2].map(at => from[at] + (to[at] - from[at]) * part);
    while (answers[replay.next]?.at <= replay.time) {
      const answer = answers[replay.next++];
      replay.hear(answer, answer);
    }
  }
}
