/**
 * Moves one live session between pictures and tasks, and passes on only the answers that belong to
 * the picture on the page.
 *
 * The page sends one video track for the whole session, so the model can't tell when the picture on
 * it changes. Frames of the last picture can still be on their way when a command arrives. So each
 * change goes through two steps before an answer shows:
 *
 * 1. A tag is drawn on the new picture. The model's `inspection` task reads it and sends it back as
 *    `frame_turn`. The real command goes out only after that. If the tag doesn't come back, the
 *    change fails and nothing is shown.
 * 2. Video answers are held back until a whole window has gone by since the model took the question,
 *    to reduce the chance that old frames are still in it. A checklist looks at one frame at a
 *    time, and waits a second.
 *
 * This reduces mixing between the last picture and the new one, but doesn't guarantee that they stay
 * separate. The tag shows that one new frame arrived. Nothing documented promises that frames arrive
 * in order, so an old one, or a delayed answer based on one, can still come after the wait. Only
 * `inspection` and `arena` answers carry a tag.
 *
 * `arena` pictures never stop moving, so they get a new tag from `advance()` about 15 times a second.
 * An answer is matched to the drawings that had its tag, not to one instant.
 *
 * A tag is one of 255 numbers, so numbers come round again. An `arena` answer counts only if:
 *
 * - its number is on one of the last 255 pictures, and that one went up less than 1.5 seconds ago
 * - it's about a newer picture than the last answer, so no picture counts twice
 * - the picture had been up for at least as long as the model says it worked on it
 *
 * And `advance()` stops at 127 pictures after the last answered one, even across jobs. So it uses a
 * number again only once a picture at least 128 newer than its last one has been answered. To be
 * mistaken for a new answer, an old one has to come 255 pictures late, about 17 seconds, and after
 * that newer answer. That takes messages out of order, and nothing we found promises their order or a
 * longest delay. So this is best effort. Only a longer number, sent back by the model, could rule it out.
 *
 * None of this says who drew a picture. `visual_decision` doesn't name its sender, so if another
 * client in the session sends video with tags, its answers can pass for this page's.
 */
import { VideoQuery, type Answer, type Message, type Outcome, type Query } from "./video-query.ts";

export type Job =
  | { kind: "video"; command: string; data: Record<string, unknown> }
  | { kind: "inspection" }
  | { kind: "arena" }
  | { kind: "checklist"; items: string[] };

/** An answer about one tagged picture. */
export interface Inspection { choice: string; probability: number; inference_ms: number }
export interface Checklist { items: string[]; visible: string[]; unclear: boolean; revision: number; inference_ms: number }

export type Started =
  /** The model has seen the new picture and has its task. Its first answers may still be held back. */
  | { kind: "running" }
  /** Something else was started, or the task was put down, before this finished. */
  | { kind: "replaced" }
  | { kind: "failed"; reason: string };

interface View {
  /** Draw this tag on the picture from now on, or none. */
  mark(turn: number | undefined): void;
  onQuery(query: Query): void;
  onVideo(query: Query, type: string, answer: Answer): void;
  /** Answers are arriving, but the window could still hold frames from before the change. */
  onSettling(query: Query): void;
  onInspection(result: Inspection): void;
  /** `turn` is the tag of the picture this is about, one of those that `mark` was given lately. */
  onAim(result: Inspection, turn: number): void;
  /** The model has a new list, with nothing checked against it yet. */
  onItems(items: string[]): void;
  onChecklist(result: Checklist): void;
  /** Something other than this page gave the model another task. This job is already over. */
  onLost(): void;
  /** The model is answering a question this page never sent. This job is already over. */
  onUnknownQuery(): void;
}
type Send = (command: string, data: Record<string, unknown>) => Promise<Message | undefined>;
interface Failure { code: string; message: string }

const UNCONFIRMED = "The model hasn’t confirmed that.";
const UNSEEN = "The model didn’t confirm that it saw the new picture, so there’s no answer. Try again.";
/** The model spreads 16 frames over the window. One step more, and the oldest has left. */
const WHOLE_WINDOW = 17 / 16;
/** Those 16 frames span 15/16 of the window. This leaves room for a few late ones. */
const FULL = 0.8;
/** How long after the model took a list the frame behind a checklist answer must have been read. */
const CHECKLIST_SETTLE_MS = 1000;
/** An `arena` answer that comes later than this is about a picture nobody is looking at. */
const TRAIL_MS = 1500;
/** Half of the numbers. With fewer pictures than this unanswered, each number means one of them. */
const AHEAD = 127;
const said = (failure: Failure | undefined) =>
  failure?.message.replace(/^command '[^']*' failed \([^)]*\): /, "") ?? UNCONFIRMED;

export class LiveTask {
  /** The tag on the picture now. Inspection answers with any other tag are about an earlier one. */
  private turn = 0;
  private taggedAt = 0;
  /** How many pictures this session has tagged, and which of them the newest tagged answer was about.
   * A new job doesn't start these over, or trying again and again would use up the numbers. */
  private tagged = 0;
  private answered = 0;
  /** The last picture of this `arena` job to carry each number, and when it went up. */
  private readonly trail = new Map<number, { picture: number; at: number }>();
  private run = 0;
  private job: Job | undefined;
  /** The model has this job, so its answers count. */
  private running = false;
  /** The model has confirmed this job's task. Until then, what it says about its task is old news. */
  private confirmed = false;
  /** The wait after the last change is over. Old frames or delayed answers can still come. */
  private settled = false;
  /** When the model took what it's working on now. */
  private since = 0;
  /** The revision of the checklist the model last confirmed. */
  private revision = 0;
  private wanted: string[] | undefined;
  private syncing: Promise<void> | undefined;
  private tagWaits: ((seen: boolean) => void)[] = [];
  private failures: Failure[] = [];
  private readonly query: VideoQuery;
  private readonly send: Send;
  private readonly view: View;
  private readonly times: { command: number; tag: number };

  constructor(send: Send, view: View, times = { command: 10_000, tag: 6_000 }) {
    this.send = send;
    this.view = view;
    this.times = times;
    const onVideo = () => this.job?.kind === "video" && this.running;
    this.query = new VideoQuery(async (command, data) => {
      const { reply, failure } = await this.call(command, data);
      if (failure) this.query.fail(failure);
      return reply;
    }, {
      onQuery: query => {
        if (!onVideo()) return;
        if (!query) return this.lose(() => view.onLost());
        // Another sender's frames start the wait again, even if this page's come back.
        if (query.camera === "other" || query.camera === "unknown") this.settled = false;
        if (!this.settled) this.since = performance.now();
        view.onQuery(query);
      },
      onUnknownQuery: () => { if (onVideo()) this.lose(() => view.onUnknownQuery()); },
      onAnswer: (query, type, answer) => {
        if (!onVideo()) return;
        this.settled ||= this.age(answer.inference_ms) >= query.windowSeconds * WHOLE_WINDOW * 1000 &&
          answer.duration_seconds >= query.windowSeconds * FULL;
        if (this.settled) view.onVideo(query, type, answer);
        else view.onSettling(query);
      },
    }, times.command);
  }

  /** The question the model is answering now. */
  get active(): Query | undefined { return this.query.active; }
  /** Whether answers show as they come, rather than being held back after a change. */
  get isSettled(): boolean { return this.settled; }

  /** Start a job on the picture that is on the page now. The picture must already have changed. */
  async start(job: Job): Promise<Started> {
    const run = this.reset();
    this.job = job;
    this.retag();
    const { turn } = this;
    // These answers carry the tag themselves, so they can be shown from the start.
    const tagged = job.kind === "inspection" || job.kind === "arena";
    this.running = tagged;
    const tag = this.waitForTag();
    const { reply, failure } = await this.limited("set_task", { task: job.kind === "arena" ? "arena" : "inspection" });
    if (run !== this.run) return { kind: "replaced" };
    if (!reply) return this.stop(said(failure));
    this.confirmed = tagged;
    const seen = await this.inTime(tag);
    if (run !== this.run) return { kind: "replaced" };
    // `look()` has changed the picture since, and waits for its own tag.
    if (job.kind === "inspection" && turn !== this.turn) return { kind: "running" };
    // The reply says that the model has the task, not that it has seen the new picture.
    if (!seen) return this.stop(UNSEEN);
    if (tagged) return { kind: "running" };
    this.view.mark(undefined);

    if (job.kind === "video") {
      this.running = true;
      const outcome = await this.query.ask(job.command, job.data);
      if (run !== this.run) return { kind: "replaced" };
      if (outcome.kind === "refused") return this.stop(outcome.reason);
      if (!this.query.active) return this.stop(outcome.kind === "unconfirmed" ? outcome.reason ?? UNCONFIRMED : UNCONFIRMED);
      return { kind: "running" };
    }
    const packing = await this.limited("set_task", { task: "packing" });
    if (run !== this.run) return { kind: "replaced" };
    if (!packing.reply) return this.stop(said(packing.failure));
    this.revision = 0;
    try {
      await this.setItems(job.items);
    } catch (error) {
      return run === this.run ? this.stop((error as Error).message) : { kind: "replaced" };
    }
    return run === this.run ? { kind: "running" } : { kind: "replaced" };
  }

  /** The inspection picture changed. Answers about the last one stop counting at once. */
  async look(): Promise<Started> {
    const { run } = this;
    this.retag();
    const { turn } = this;
    const seen = await this.inTime(this.waitForTag());
    if (run !== this.run || turn !== this.turn) return { kind: "replaced" };
    return seen ? { kind: "running" } : this.stop(UNSEEN);
  }

  /** The next `arena` picture is ready. Call this just before drawing it, about 15 times a second. If
   * answers stop, the tag stays as it is after a while, and moves on again with the next answer. */
  advance(): void {
    if (this.job?.kind === "arena" && this.tagged - this.answered < AHEAD) this.retag();
  }

  /** Ask something else about the same picture. The model starts an empty window for it. */
  ask(command: string, data: Record<string, unknown>): Promise<Outcome> {
    this.job = { kind: "video", command, data };
    return this.query.ask(command, data);
  }

  /** Sends one list at a time. Lists given meanwhile collapse into the newest. */
  setItems(items: string[]): Promise<void> {
    this.wanted = items;
    const run = this.run;
    if (this.syncing) return this.syncing;
    const syncing: Promise<void> = (async () => {
      let refused: string | undefined;
      while (this.wanted && run === this.run) {
        const next = this.wanted;
        this.wanted = undefined;
        const { reply, failure } = await this.limited("set_checklist", { items: next.join("\n") });
        if (run !== this.run) return;
        refused = reply?.type === "checklist_set" ? undefined : said(failure);
        if (!refused) {
          const accepted = reply!.data as { items: string[]; revision: number };
          if (!this.running) this.since = performance.now();
          this.running = this.confirmed = true;
          this.accept(accepted.items, accepted.revision);
        }
      }
      if (refused) throw new Error("The model didn’t accept that list. " + refused);
    })().finally(() => { if (this.syncing === syncing) this.syncing = undefined; });
    return this.syncing = syncing;
  }

  /** Stop showing answers until the next `start()`. */
  idle(): void {
    this.reset();
    this.view.mark(undefined);
  }

  /** Pass on each `error` event with `operation === "sendCommand"`. It comes just before its call resolves. */
  fail(error: Failure): void {
    this.failures.push(error);
  }

  /** Pass on every message from the model. */
  receive(message: Message): void {
    const { type, data } = message;
    this.query.receive(message);
    if (type === "visual_decision") {
      const result = data as Inspection & { task: string; frame_turn: number | null };
      if (this.job?.kind === "arena") {
        const sent = result.frame_turn === null ? undefined : this.trail.get(result.frame_turn);
        if (result.task !== "arena" || !sent || sent.picture <= this.answered) return;
        const age = performance.now() - sent.at;
        // The model can't have finished before it began, so this is about an earlier use of the number.
        if (age < result.inference_ms) return;
        this.answered = sent.picture;
        for (const done of this.tagWaits.splice(0)) done(true);
        if (age <= TRAIL_MS) this.view.onAim(result, result.frame_turn!);
        return;
      }
      if (result.task !== "inspection" || result.frame_turn !== this.turn || performance.now() - this.taggedAt < result.inference_ms) return;
      this.answered = this.tagged;
      for (const done of this.tagWaits.splice(0)) done(true);
      if (this.job?.kind === "inspection" && this.running) this.view.onInspection(result);
    } else if (type === "checklist_result") {
      if (this.job?.kind !== "checklist" || !this.running) return;
      const result = data as Checklist;
      // A result names the list it checked. If a command timed out here but reached the model,
      // this is how the page learns which list is in force.
      this.accept(result.items, result.revision);
      this.settled ||= this.age(result.inference_ms) >= CHECKLIST_SETTLE_MS;
      if (this.settled && result.revision === this.revision) this.view.onChecklist(result);
    } else if (type === "state_update" && this.confirmed) {
      const { task } = data as { task: string };
      const kind = this.job?.kind;
      if ((kind === "inspection" || kind === "arena") && task !== kind || kind === "checklist" && task !== "packing") {
        this.lose(() => this.view.onLost());
      }
    }
  }

  private retag(): void {
    this.turn = this.turn % 255 + 1;
    this.tagged++;
    this.taggedAt = performance.now();
    if (this.job?.kind === "arena") this.trail.set(this.turn, { picture: this.tagged, at: this.taggedAt });
    this.view.mark(this.turn);
  }

  /** Ends the job before anyone hears of it, so none of its late answers can follow the news. */
  private lose(tell: () => void): void {
    this.idle();
    tell();
  }

  private stop(reason: string): Started {
    this.idle();
    return { kind: "failed", reason };
  }

  /** How long after the model took its work it read the frames of an answer, at the latest. */
  private age(inferenceMs: number): number {
    return performance.now() - this.since - inferenceMs;
  }

  /** Revisions only go up, so an older one never replaces a newer one. */
  private accept(items: string[], revision: number): void {
    if (revision <= this.revision) return;
    this.revision = revision;
    this.view.onItems(items);
  }

  private reset(): number {
    this.job = undefined;
    this.running = this.confirmed = this.settled = false;
    this.wanted = this.syncing = undefined;
    this.trail.clear();
    for (const done of this.tagWaits.splice(0)) done(false);
    return ++this.run;
  }

  private waitForTag(): Promise<boolean> {
    return new Promise(resolve => { this.tagWaits.push(resolve); });
  }

  private async inTime(tag: Promise<boolean>): Promise<boolean> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<boolean>(resolve => { timer = setTimeout(() => resolve(false), this.times.tag); });
    try { return await Promise.race([tag, timeout]); } finally { clearTimeout(timer); }
  }

  private async call(command: string, data: Record<string, unknown>) {
    const reply = await this.send(command, data);
    return { reply, failure: reply ? undefined : this.failures.shift() };
  }

  private async limited(command: string, data: Record<string, unknown>): Promise<{ reply?: Message; failure?: Failure }> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<{ reply?: Message; failure?: Failure }>(resolve => { timer = setTimeout(() => resolve({}), this.times.command); });
    try { return await Promise.race([this.call(command, data), timeout]); } finally { clearTimeout(timer); }
  }
}
