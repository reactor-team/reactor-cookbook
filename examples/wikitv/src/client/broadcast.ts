// The production line of a broadcast, from the plan's arrival to the last clip played: which chapter
// is scripted, sent, building and on air, when the next part joins on, the break that asks whether to
// go on, and the end. It is plain code with no React and no page in it. Everything it needs from the
// TV (the video session, the picture on screen, the host's caught face) comes through `Stage`, and
// what it knows is one snapshot the TV draws from (useSyncExternalStore in Episode.tsx). So the whole
// line can be run without a GPU: tests/broadcast.test.mjs drives it with a model that only answers.

import { applyScript, assemblePrompt, clipSeconds, type ClipFormat, type MusicCue, type PlanResponse, type PlannedChapter, type Vibe } from "../shared/show";
import type { Shot } from "../shared/schemas";
import { clipFormat } from "../shared/requests";
import { EPISODE } from "../shared/config";
import type { Feed } from "./feed";
import type { Article } from "./upnext";
import type { Clock, StripState } from "./Player";

export type Plan = PlanResponse["plan"];

/**
 * A run of chapters planned together: part `n` of `article`, and where its chapters start in the
 * running order. The article's later parts join on in the same video session, and after its last
 * part a related article does, as a programme of its own (joinNext). `scripted`: the script
 * editor's pass has been put into its chapters, or there was none.
 */
export type Part = { n: number; plan: Plan; start: number; article: Article; serious: boolean; feed: Feed; scripted: boolean };

/** A picture the video session has been given, to send with a clip. */
export type FileRef = unknown;
type Clip = { clip_id: string; continue_from_clip_id?: string | null };
/** The video model's messages the line listens to; any other is ignored. */
export type ModelMessage = { type: string; clip?: Clip; playout?: { clip_id: string }[]; reason?: string };

/** What the production line needs from the TV, and what it tells it. */
export type Stage = {
  /** The article the TV was opened on, the part to start with, and the show style. */
  page: { slug: string; title: string; lang: string; part: number };
  vibe: Vibe;
  /** The feed of an article's part (episodeFeed in feed.ts). */
  feed(article: Pick<Article, "slug">, part: number): Feed;
  /** An article to go on to after `from`'s last part, or null (relatedArticle in upnext.ts). */
  related(from: string, seen: string[]): Promise<Article | null>;
  /** The video session is open and the picture has its shape: clips can be sent. */
  ready(): boolean;
  /** Queue a clip. Nothing back means the model refused it. */
  enqueue(params: Record<string, unknown>): Promise<{ clip: Clip } | undefined>;
  /** An article picture, given to the video session. Rejects if it can't be loaded. */
  picture(src: string): Promise<FileRef>;
  /** The host's face, caught from an earlier clip of the programme on air, or null. */
  host(): FileRef | null;
  /** Close the video session. */
  disconnect(): void;
  /** Resolves once the picture has held still and the sound has gone quiet: a clip that was sent has also been seen. */
  playedOut(): Promise<void>;
  /** The viewer has paused. */
  paused(): boolean;
  /** A line for the control room's log, and an analytics event. */
  say(line: string): void;
  track(event: string, properties?: Record<string, unknown>): void;
  /** A programme starts (the episode, or the article the channel goes on to): its host is a new face. */
  onProgramme(plan: Plan): void;
  /** Chapters were added to the running order: a part's plan has come. */
  onChapters(chapters: PlannedChapter[]): void;
  /** A clip is on air. `first`: it is the broadcast's first picture. `host`: this programme's host is on screen in it. */
  onClipStarted(id: string, index: number | undefined, at: { first: boolean; host: boolean }): void;
  /** The clip on air has been seen to its end. */
  onClipOver(): void;
  /** A clip ended and the next one is not built yet. */
  onLateReel(): void;
  /** A part has played out, at a break or at the end: its recording can be closed into a file. */
  onPartEnded(part: Part | undefined): void;
  /** The broadcast is over: the end card is up. */
  onEnded(): void;
};

/** What the TV draws. A new object whenever anything in it changes. */
export type Snapshot = {
  phase: "tuning" | "live" | "ended" | "error";
  /** Why the broadcast stopped, when `phase` is "error". */
  error: string | null;
  /** The running order: every part joined on so far, end to end. The show is the first part's. */
  plan: Plan | null;
  parts: Part[];
  /** Played straight: a sober documentary, whatever the style; `plain`: only because the style is a children's show. */
  serious: boolean;
  plain: boolean;
  states: StripState[];
  /** What was sent to the video model for each chapter. */
  sent: Record<number, string>;
  /** The chapter on air, in the running order. */
  onAir: number | null;
  clock: Clock | null;
  waitingForReel: boolean;
  /** A part has ended and the TV asks whether to go on. */
  onBreak: boolean;
  /** How many parts of the running order the viewer has said yes to: the first, and one more for each Continue. */
  approved: number;
  /** The next part, or the next article, is being planned. */
  joining: boolean;
  /** The article the channel would go on to. */
  nextUp: Article | null;
  /** The last part of the first article joined on. */
  lastPart: number;
};

/**
 * How long the TV waits at the end of a part for the viewer to say whether to go on (see takeBreak()). The
 * video session stays open meanwhile, so Continue only has to send the next chapter's prompt. An open session
 * holds a GPU that another viewer may be waiting for, so after this it closes, and Continue starts the next
 * part in a new one. Keep it short: every episode ends on this break, and most viewers have left by then.
 */
export const BREAK_WAIT_MS = 30_000;

/** When chapter `i` starts, in seconds of programme: the lengths of the clips before it. */
export const startOf = (chapters: { line: string }[], i: number) => chapters.slice(0, i).reduce((s, c) => s + clipSeconds(c.line), 0);

/** A chapter scripted and waiting to be sent: its shot, or null if the director failed. */
type Prepared = { index: number; chapter: PlannedChapter; shot: Shot | null };

export class Broadcast {
  private s: Snapshot = { phase: "tuning", error: null, plan: null, parts: [], serious: false, plain: false, states: [], sent: {}, onAir: null, clock: null, waitingForReel: false, onBreak: false, approved: 1, joining: false, nextUp: null, lastPart: 1 };
  private readonly listeners = new Set<() => void>();
  private disposed = false;
  private over = false;
  private readonly watchedAt = performance.now();
  /** When the first picture came up. */
  pictureAt: number | null = null;

  // The production line (see produce): the next chapter to send, the last clip there is, and the clips
  // that were sent, by what has happened to them since.
  private nextIndex = 0;
  private tip: string | null = null;
  private readonly built = new Set<string>();
  private readonly queued = new Set<string>();
  /** Clips the model has been sent that have not finished or failed. With every chapter sent and none left here, the episode is over. */
  private readonly pending = new Set<string>();
  private readonly chapterOf = new Map<string, number>();
  private readonly queuedAt = new Map<string, number>();
  /** The clip on air, from its first frames until the model has sent its last. */
  private airing: string | null = null;
  /** Built clips waiting in the model's playout queue. */
  private reels = 0;
  private readonly waiting = new Set<() => void>();
  /** The next part being joined on: which part it follows, and whether it was. */
  private join: { after: number; done: Promise<boolean> } | null = null;
  /** Where the programme whose host is being looked for starts in the running order. */
  private hostFor = 0;
  /** The break has begun: set at once, before the card is up, so nothing asks twice. */
  private onBreak = false;
  private breakTimer: ReturnType<typeof setTimeout> | undefined;
  private readonly stage: Stage;

  constructor(stage: Stage) {
    this.stage = stage;
    this.s.lastPart = stage.page.part;
  }

  // ---- what the TV reads ----

  readonly subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };
  readonly snapshot = () => this.s;

  private set(patch: Partial<Snapshot>) {
    this.s = { ...this.s, ...patch };
    this.listeners.forEach((tell) => tell());
  }
  private setState(index: number, state: StripState) {
    this.set({ states: this.s.states.map((x, j) => (j === index ? state : x)) });
  }
  /** Move the clock: the TV holds it while the viewer is paused. */
  clock(move: (clock: Clock | null) => Clock | null) {
    this.set({ clock: move(this.s.clock) });
  }
  /** The viewer paused: the wait for a late reel is not shown over it. */
  hideLateReel() {
    this.set({ waitingForReel: false });
  }

  /** The part that chapter `index` of the running order is in, and its place in that part. */
  partOf(index: number): { part: Part; local: number } {
    let part = this.s.parts[0];
    for (const p of this.s.parts) if (p.start <= index) part = p;
    return { part, local: index - part.start };
  }
  /** Chapter `index`'s number in its own article's programme: the channel's next article starts again at 1. */
  chapterNumber(index: number): number {
    const { article } = this.partOf(index).part;
    return index - (this.s.parts.find((p) => p.article.slug === article.slug)?.start ?? 0) + 1;
  }
  /** Which chapter a clip is. */
  chapterOfClip(id: string): number | undefined {
    return this.chapterOf.get(id);
  }
  /** The clip on air. */
  get onAirClip(): string | null {
    return this.airing;
  }
  /** A built clip is waiting and none is on air: Play can start it. */
  get reelWaiting(): boolean {
    return this.reels > 0 && !this.airing;
  }

  // ---- starting and stopping ----

  /** Ask for the plan and start the line. Resolves with the plan once chapter 1 is being scripted; rejects if there is no plan. */
  async start(): Promise<Plan> {
    const { page } = this.stage;
    const t0 = performance.now();
    const article: Article = { slug: page.slug, title: page.title };
    const feed = this.stage.feed(article, page.part);
    const { answer } = await feed.plan;
    const p = answer.plan;
    this.stage.say(`plan (${((answer.ms ?? 0) / 1000).toFixed(1)}s${answer.cached ? ", from the cache" : ""}, ready ${((performance.now() - t0) / 1000).toFixed(1)}s after Watch): ${p.show}, ${p.chapters.length} chapters${answer.serious ? ", played straight" : ""}`);
    if (this.disposed || this.s.phase === "error") return p;
    const part: Part = { n: page.part, plan: p, start: 0, article, serious: Boolean(answer.serious), feed, scripted: false };
    this.set({ parts: [part], plan: p, serious: Boolean(answer.serious), plain: Boolean(answer.plain), states: p.chapters.map(() => "waiting") });
    this.stage.onProgramme(p);
    this.stage.onChapters(p.chapters);
    // Chapter 1 is scripted while the session opens: its director needs the plan, not the GPUs.
    void this.produce();
    return p;
  }

  /** The video session is open: the TV comes on. */
  goLive() {
    if (this.s.phase !== "tuning") return;
    this.set({ phase: "live" });
    this.nudge();
  }

  /** No episode, or the signal was lost: the screen says why. `stage`, when given, is sent to analytics with the reason. */
  fail(message: string, stage?: "live") {
    if (stage) this.stage.track("episode_failed", { message, stage, seconds: this.secondsSince(this.pictureAt) });
    this.set({ phase: "error", error: message });
    this.nudge();
  }

  /** The TV is gone. */
  dispose() {
    this.disposed = true;
    clearTimeout(this.breakTimer);
    this.nudge();
  }

  private secondsSince(t: number | null): number {
    return t === null ? 0 : Math.round((performance.now() - t) / 100) / 10;
  }

  // ---- the model's messages ----

  /** A message from the video model. */
  handle(m: ModelMessage) {
    const id = m.clip?.clip_id;
    if (m.type === "queue_update" && m.playout) {
      this.reels = m.playout.length;
      const ready = new Set(m.playout.map((c) => this.chapterOf.get(c.clip_id)));
      if (this.s.states.some((x, j) => x === "building" && ready.has(j))) this.set({ states: this.s.states.map((x, j) => (x === "building" && ready.has(j) ? "ready" : x)) });
    } else if (m.type === "clip_generated" && id) {
      this.built.add(id);
      const t = this.queuedAt.get(id);
      const i = this.chapterOf.get(id);
      if (i !== undefined) this.setState(i, "ready");
      this.stage.say(`built   ch${(i ?? -1) + 1}  ${t ? ((performance.now() - t) / 1000).toFixed(1) : "?"}s after enqueue`);
      this.nudge();
    } else if (m.type === "clip_started" && id) this.clipStarted(id);
    else if ((m.type === "clip_finished" || m.type === "clip_stopped") && id) {
      // Played to its end, or stopped (the model's stop answers clip_stopped): either way the model has sent all it will of this clip.
      this.clipOver(id);
    } else if (m.type === "clip_failed" && id && m.clip) {
      const i = this.chapterOf.get(id);
      this.pending.delete(id);
      if (this.airing === id) this.airing = null;
      this.queued.delete(id);
      // The next chapter continues from the last clip there is.
      if (this.tip === id) this.tip = m.clip.continue_from_clip_id ?? null;
      if (i !== undefined) this.setState(i, "failed");
      this.stage.say(`FAILED  ch${(i ?? -1) + 1}: ${m.reason}`);
      this.wrapUp();
      this.nudge();
    }
  }

  private clipStarted(id: string) {
    const i = this.chapterOf.get(id);
    this.airing = id;
    this.queued.delete(id);
    this.nudge();
    const first = this.pictureAt === null;
    if (first) {
      this.pictureAt = performance.now();
      this.stage.track("episode_on_air", { seconds_to_picture: this.secondsSince(this.watchedAt), chapters: this.s.plan?.chapters.length, serious: this.s.serious });
    }
    const aired = this.s.plan?.chapters ?? [];
    // Only the host of the programme being cast: the last chapters of the one before carry another face.
    const host = i !== undefined && Boolean(aired[i]?.host) && this.partOf(i).part.start === this.hostFor;
    this.stage.onClipStarted(id, i, { first, host });
    // A part has started: its next part is planned now, so it is ready to play straight on.
    const lastJoined = this.s.parts[this.s.parts.length - 1];
    if (i !== undefined && lastJoined && i === lastJoined.start) void this.joinNext();
    if (i === undefined) this.set({ waitingForReel: false });
    else
      this.set({
        waitingForReel: false,
        onAir: i,
        clock: { chapter: i, startedAt: performance.now(), done: false, seconds: clipSeconds(aired[i]?.line ?? ""), before: startOf(aired, i) },
        states: this.s.states.map((x, j) => (j === i ? "onair" : j < i && x !== "failed" ? "aired" : x)),
      });
    this.stage.say(`on air  ch${(i ?? -1) + 1}`);
  }

  /** The model has sent all of this clip, but the viewer, paused, has not seen its end: it is no longer the one arriving. */
  offAir(id: string) {
    if (this.airing === id) this.airing = null;
  }

  /** A clip has been seen to its end. */
  clipOver(id: string) {
    const i = this.chapterOf.get(id);
    this.pending.delete(id);
    if (this.airing === id) this.airing = null;
    const clock = this.s.clock;
    this.set({
      states: i === undefined ? this.s.states : this.s.states.map((x, j) => (j === i ? "aired" : x)),
      clock: clock && clock.chapter === i ? { ...clock, done: true, heldAt: undefined } : clock,
    });
    this.stage.onClipOver();
    if (!this.wrapUp() && this.reels === 0) void this.lateReel();
  }

  // ---- the end of a part, and of the episode ----

  /**
   * The episode is over once every chapter has been sent, or given up on, and no
   * clip is left to build or play. This is asked whenever a clip ends, fails or
   * can't be sent, because the last thing to happen is not always the last
   * chapter finishing: its clip can fail, or be refused, after the one before it
   * has played. True if the episode is over.
   */
  private wrapUp(): boolean {
    const p = this.s.plan;
    if (this.over) return true;
    // Not after the signal was lost or the TV was closed: then the screen already says why it stopped.
    if (!p || this.disposed || this.s.phase !== "live") return false;
    if (this.onBreak) return true;
    // Every chapter the viewer has said yes to has played, and the next part waits for a yes: ask.
    if (this.pending.size === 0 && this.nextIndex >= this.gate()) {
      this.takeBreak();
      return true;
    }
    if (this.nextIndex < p.chapters.length || this.pending.size > 0) return false;
    // The article goes on in another part, or the channel goes on to another article: it plays straight on, once joined.
    if (this.join?.after !== this.s.parts.length) void this.joinNext();
    if (this.s.joining) return false;
    this.over = true;
    void this.signOff();
    return true;
  }

  /** The first chapter of the first part the viewer hasn't said yes to; nothing from there on is filmed yet. */
  private gate(): number {
    return this.s.parts[this.s.approved]?.start ?? Infinity;
  }

  /**
   * The part has ended, and the next one is waiting for a yes: play out the last second of the clip, then
   * stop on the end card and ask. The video session stays open, the next part is already planned and its
   * first chapter scripted, so Continue only sends that chapter's prompt. The part's recording becomes a
   * file to download. Nobody answering in BREAK_WAIT_MS closes the session.
   */
  private takeBreak() {
    if (this.onBreak) return;
    this.onBreak = true;
    void (async () => {
      await this.stage.playedOut();
      if (this.disposed || !this.onBreak) return;
      const ended = this.s.parts[this.s.approved - 1];
      this.stage.say(`break   end of ${ended ? `"${ended.plan.show}", part ${ended.n}` : "the part"}: waiting for Continue`);
      this.stage.track("part_ended", { part: ended?.n, vibe: this.stage.vibe });
      this.set({ waitingForReel: false, onBreak: true });
      this.stage.onPartEnded(ended);
      clearTimeout(this.breakTimer);
      this.breakTimer = setTimeout(() => this.breakOver(), BREAK_WAIT_MS);
    })();
  }

  /** Nobody said to go on: close the session, which holds a GPU while it waits. Continue then starts a new one. */
  private breakOver() {
    if (!this.onBreak || this.disposed || this.s.phase !== "live") return;
    this.stage.say(`break   no answer in ${BREAK_WAIT_MS / 1000} s: closing the session`);
    this.stage.track("break_timed_out", { part: this.s.parts[this.s.approved - 1]?.n, vibe: this.stage.vibe });
    this.over = true;
    this.set({ phase: "ended" });
    this.nudge();
    this.stage.onEnded();
    this.stage.disconnect();
  }

  /**
   * Continue, at the break, in the session still open: the next part's first chapter, scripted and waiting,
   * is sent now. (Once the session has closed, the card starts the next part afresh instead.)
   */
  goOn() {
    const next = this.s.parts[this.s.approved];
    if (!this.onBreak || this.s.phase !== "live" || !next) return;
    clearTimeout(this.breakTimer);
    this.onBreak = false;
    this.set({ approved: this.s.approved + 1, onBreak: false, waitingForReel: true });
    this.stage.say(`break   continue: ${next.n === 1 ? `"${next.article.title}"` : `part ${next.n}`}`);
    this.stage.track("part_continued", { part: next.n, next_article: next.n === 1, vibe: this.stage.vibe });
    this.nudge();
  }

  /**
   * A clip ended with no built clip waiting behind it. The model has sent the
   * clip, but the network still holds its last second or two. So only when the
   * picture has really stopped, and the next clip still hasn't started: say the
   * reel is late, and hold the recording until it comes.
   */
  private async lateReel() {
    await this.stage.playedOut();
    if (this.disposed || this.airing || this.over || this.s.phase !== "live") return;
    if (!this.stage.paused()) this.set({ waitingForReel: true });
    this.stage.onLateReel();
  }

  /**
   * The last clip has been sent, but the network may still be playing the end
   * of it. Wait until the picture and sound have really stopped, then sign off.
   */
  private async signOff() {
    // No clip ever played (each one failed or was refused): there is no episode to end.
    if (this.pictureAt === null) {
      this.fail("None of this episode's clips could be filmed. Try again in a moment.", "live");
      this.stage.disconnect();
      return;
    }
    const t0 = performance.now();
    await this.stage.playedOut();
    if (this.disposed) return;
    this.stage.say(`that's all, folks (played out ${((performance.now() - t0) / 1000).toFixed(1)}s after the last clip was sent)`);
    this.stage.track("episode_ended", { chapters: this.s.plan?.chapters.length, seconds: this.secondsSince(this.pictureAt) });
    this.set({ onAir: null, phase: "ended" });
    this.nudge();
    this.stage.onEnded();
    this.stage.onPartEnded(this.s.parts[this.s.approved - 1]);
    // Unless the next part has already taken this episode's place: its session is closed by then.
    setTimeout(() => !this.disposed && this.stage.disconnect(), 1500);
  }

  // ---- the production line ----

  /** Something the production line may be waiting for has changed: let it look again. */
  nudge() {
    const all = [...this.waiting];
    this.waiting.clear();
    all.forEach((look) => look());
  }
  /** Wait until `ready()` is true, looking again at every nudge. */
  private async until(ready: () => boolean) {
    while (!ready()) await new Promise<void>((look) => this.waiting.add(look));
  }

  /**
   * The production line, from the plan's arrival to the last chapter sent. One
   * chapter at a time: get its shot (while earlier clips build), wait for room in
   * the queue and, for a continuation, for the clip it continues to be built,
   * then send it.
   */
  private async produce() {
    const stopped = () => this.disposed || this.over || this.s.phase === "error" || this.s.phase === "ended";
    for (;;) {
      if (stopped()) return;
      if (this.nextIndex >= this.s.plan!.chapters.length) {
        // Every chapter is sent. If the article has a next part, its chapters are joined on and filmed next.
        if (!(await this.joinNext())) return;
        continue;
      }
      const next = await this.prepare(this.nextIndex);
      const room = () => this.s.phase === "live" && this.stage.ready() && this.queued.size < EPISODE.clipsAhead;
      // A part the viewer hasn't said yes to waits here, scripted: Continue sends it (see takeBreak()).
      // A chapter that continues a clip waits for that clip to be built; if it fails, `tip` moves back to the one before.
      await this.until(() => stopped() || (room() && next.index < this.gate() && this.canContinue(next)));
      if (stopped()) return;
      await this.send(next);
    }
  }

  /** The clip this chapter carries on from, if it continues the shot before it: a cut, and a part's first chapter, start fresh. */
  private tailFor(next: Prepared): string | null {
    return !next.chapter.cut && this.partOf(next.index).local > 0 ? this.tip : null;
  }
  private canContinue(next: Prepared): boolean {
    const from = this.tailFor(next);
    return !from || this.built.has(from);
  }

  /**
   * Put the script editor's running order and lines into a part, once, before its second chapter is
   * scripted: chapter 1 keeps its place and its line, and is usually on its way to the screen by then.
   * The Worker sends the script before any later shot, so this waits for nothing a shot would not.
   */
  private async takeScript(part: Part) {
    if (part.scripted) return;
    part.scripted = true;
    const edit = await part.feed.script;
    const at = this.s.parts.indexOf(part);
    const n = part.plan.chapters.length;
    if (!edit || at < 0 || edit.order.length !== n) return this.stage.say("script editor: no edit; keeping the plan's script");
    this.stage.say(`script edited (${(edit.ms / 1000).toFixed(1)}s${edit.cached ? ", from the cache" : ""}): order ${edit.order.map((i) => i + 1).join(" ")}`);
    const parts = this.s.parts.map((p) => (p === part ? { ...part, plan: { ...part.plan, chapters: applyScript(part.plan.chapters, edit) } } : p));
    const s = this.s.states;
    this.set({ parts, plan: runningOrder(parts), states: [...s.slice(0, part.start), ...edit.order.map((i) => s[part.start + i] ?? "waiting"), ...s.slice(part.start + n)] });
  }

  /** Script one chapter: its shot from the feed, which the Worker's director wrote. */
  private async prepare(index: number): Promise<Prepared> {
    if (this.partOf(index).local > 0) await this.takeScript(this.partOf(index).part);
    const { part, local } = this.partOf(index);
    // A new programme starts with its own cast.
    if (local === 0 && part.n === 1 && part.start > 0 && this.hostFor !== part.start) {
      this.hostFor = part.start;
      this.stage.onProgramme(part.plan);
    }
    this.setState(index, "writing");
    const t0 = performance.now();
    const made = await part.feed.shot(local);
    if (made) this.stage.say(`script  ch${index + 1} (${((performance.now() - t0) / 1000).toFixed(1)}s wait${made.cached ? ", from the cache" : ""})`);
    else this.stage.say(`director: no shot for ch${index + 1}; improvising`);
    return { index, chapter: part.plan.chapters[local], shot: made?.shot ?? null };
  }

  /** The prompt for a chapter, filmed as `format`: the director's shot, or the plan's own action and camera path. */
  private prompt(next: Prepared, p: Plan, format: ClipFormat): string {
    const c = next.chapter;
    // The planner's own words go into every prompt: a small model overruns what it was asked for.
    return assemblePrompt(next.shot ?? fallbackShot(c, p), { line: c.line, voice: (p.voice ?? "").slice(0, 400), onScreen: c.host, lang: this.stage.page.lang }, format, p.look?.slice(0, 400));
  }

  /** Send a chapter to the video model, with what it is filmed from: the clip it continues, the host's face, the article's picture. */
  private async send(next: Prepared) {
    const { chapter } = next;
    const p = this.partOf(next.index).part.plan;
    const t0 = performance.now();
    const from = this.tailFor(next);
    // Once the host's face has been caught, every chapter that shows the host gets it as <Picture 1>.
    const host = chapter.host ? this.stage.host() : null;
    let format = clipFormat(chapter, from, Boolean(host));
    const images: FileRef[] = host ? [host] : [];
    if (chapter.pictureSrc) {
      try {
        images.push(await this.stage.picture(chapter.pictureSrc));
      } catch {
        this.stage.say(`picture for ch${next.index + 1} failed to load`);
        // The clip is filmed from what it still has.
        format = host || from ? { kind: "ref2va", pictures: images.length, tail: from ? 1 : null, host: Boolean(host) } : { kind: "t2va" };
      }
    }
    let params: Record<string, unknown> = { prompt: this.prompt(next, p, format), seconds: clipSeconds(chapter.line) };
    if (images.length) {
      // The host first (<Picture 1>), then the article picture.
      params.reference_images = images;
      params.reference_order = images.map(() => "image");
    }
    if (from) {
      params.continue_from_clip_id = from;
      params.continue_mode = "latent";
    }
    let reply = await this.stage.enqueue(params).catch(() => undefined);
    if (!reply) {
      this.stage.say(`enqueue refused for ch${next.index + 1}; retrying as a plain clip`);
      params = { prompt: this.prompt(next, p, { kind: "t2va" }), seconds: clipSeconds(chapter.line) };
      reply = await this.stage.enqueue(params).catch(() => undefined);
    }
    this.set({ sent: { ...this.s.sent, [next.index]: describeSent(params) } });
    if (reply) {
      const id = reply.clip.clip_id;
      this.tip = id;
      this.pending.add(id);
      this.chapterOf.set(id, next.index);
      this.queuedAt.set(id, t0);
      this.queued.add(id);
      this.setState(next.index, "building");
      this.stage.say(`queued  ch${next.index + 1} (${format.kind}${from ? " +tail" : ""}${host ? " +host" : ""}${images.length > (host ? 1 : 0) ? " +picture" : ""})`);
    } else {
      this.setState(next.index, "failed");
    }
    this.nextIndex = next.index + 1;
    // If that was the last chapter and it couldn't be sent, no later clip will end the episode.
    this.wrapUp();
  }

  /**
   * Join what comes next on to the end of the running order, in this session, so it plays straight on:
   * the article's next part, or after its last part a related article, as a programme of its own with
   * its own show, host and voice (upnext.ts). Asked for as the part before it starts, so it is ready
   * long before that part ends; once per part. Nothing of it is filmed until the viewer says Continue
   * at the break (see takeBreak()); its first chapter is scripted meanwhile, so only its prompt is left
   * to send. Resolves false when nothing is joined: the episode then ends there.
   */
  joinNext(): Promise<boolean> {
    const last = this.s.parts[this.s.parts.length - 1];
    if (!last) return Promise.resolve(false);
    const after = this.s.parts.length;
    if (this.join?.after === after) return this.join.done;
    this.set({ joining: true });
    const t0 = performance.now();
    const { page, vibe } = this.stage;
    const done = (async () => {
      let article = last.article;
      let n = last.n + 1;
      if (!last.plan.next) {
        const next = await this.stage.related(last.article.title, [page.title, ...this.s.parts.map((p) => p.article.title)]);
        if (this.disposed || this.over || !next) return false;
        this.set({ nextUp: next });
        article = next;
        n = 1;
      }
      const feed = this.stage.feed(article, n);
      const planned = await feed.plan.catch((e: unknown) => (e instanceof Error ? e : new Error("no plan")));
      if (planned instanceof Error || !planned.answer.plan.chapters.length) {
        this.stage.say(`${n === 1 ? `next   "${article.title}"` : `part ${n}`}: ${planned instanceof Error ? planned.message : "no plan"}`);
        return false;
      }
      if (this.disposed || this.over) return false;
      const { answer } = planned;
      const plan = answer.plan;
      // Another article is another programme, with its own topic check. A later part is the same one.
      const serious = n === 1 ? Boolean(answer.serious) : last.serious;
      const parts = [...this.s.parts, { n, plan, start: this.s.plan!.chapters.length, article, serious, feed, scripted: false }];
      this.set({ parts, plan: runningOrder(parts), states: [...this.s.states, ...plan.chapters.map((): StripState => "waiting")], lastPart: article.slug === page.slug ? n : this.s.lastPart });
      this.stage.onChapters(plan.chapters);
      const took = ((performance.now() - t0) / 1000).toFixed(1);
      if (n === 1) {
        this.stage.say(`next   "${article.title}" joined on (${took}s): ${plan.show}, ${plan.chapters.length} chapters, ready for Continue`);
        this.stage.track("next_article_joined", { vibe, serious });
      } else {
        this.stage.say(`part ${n} joined on (${took}s): ${plan.chapters.length} more chapters, ready for Continue`);
        this.stage.track("next_part_joined", { part: n, vibe });
      }
      return true;
    })()
      .catch(() => false)
      .then((ok) => {
        this.set({ joining: false });
        // Joined after the part before it had already ended (a slow plan): the break can start now.
        this.wrapUp();
        this.nudge();
        return ok;
      });
    this.join = { after, done };
    return done;
  }
}

/** The parts' chapters end to end: what the strip, the guide and the clock show. The show is the first part's. */
function runningOrder(parts: Part[]): Plan {
  return { ...parts[0].plan, chapters: parts.flatMap((p) => p.plan.chapters), next: parts[parts.length - 1].plan.next };
}

/** The prompt as sent, with a note of anything else the clip was given. */
function describeSent(params: Record<string, unknown>): string {
  const notes: string[] = [`${params.seconds} seconds`];
  const refs = Array.isArray(params.reference_images) ? params.reference_images.length : 0;
  if (refs) notes.push(`${refs} reference picture${refs > 1 ? "s" : ""}`);
  if (params.continue_from_clip_id) notes.push("continues the previous clip");
  return `${String(params.prompt)}\n\n(${notes.join(", ")})`;
}

/** Music for a chapter with no director's shot: none where the plan leaves the scene to its own sounds. */
function fallbackMusic(c: PlannedChapter): string {
  const silent: (MusicCue | undefined)[] = ["none", "in-scene"];
  if (silent.includes(c.music)) return "N/A";
  return c.dark
    ? "The theme music's instruments, named above, play slow sustained notes from the first second to the last, beneath the voice."
    : "The theme music's instruments, named above, play steadily at the theme's tempo from the first second to the last, beneath the voice.";
}

/** A shot made from the plan alone: the planned action and camera path, if the director failed. */
function fallbackShot(c: PlannedChapter, p: Plan): Shot {
  return {
    subject: "",
    summary: c.title,
    shot: [c.beat, c.camera, p.bible].filter(Boolean).join(" "),
    manner: "",
    soundscape: "The sound of the action against the ambience of the place, under the narration.",
    music: fallbackMusic(c),
  };
}
