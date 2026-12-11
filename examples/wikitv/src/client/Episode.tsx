import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { PikaH3FlexMainVideoView, usePikaH3Flex, usePikaH3FlexMessage, usePikaH3FlexTrack } from "@reactor-models/pika-h3-flex";
import { VIBES, applyScript, clipSeconds, musicBed, spokenLine, type ScriptEdit, type ClipFormat, type MusicCue, type PageData, type PlanResponse, type PlannedChapter, type Vibe } from "../shared/show";
import { Static } from "./Static";
import { MakeYourOwn, PoweredBy } from "./PoweredBy";
import { Icon } from "./icons";
import { FilmStrip, Narration, ProgramTime, holdClock, resumeClock, timecode, type Clock, type StripState as ChapterState } from "./Player";
import { crtOff, crtOn, flip, glide, highlightSection } from "./transitions";
import { HostCatcher, type HostCrop } from "./host";
import { EpisodeRecorder } from "./recorder";
import { Timeshift } from "./timeshift";
import { SharePanel, watchUrl } from "./Share";
import { track } from "./analytics";
import { untilStill } from "./signoff";

import { APP, EPISODE } from "../shared/config";

// Pacing lives in src/shared/config.ts (EPISODE).
const CLIPS_AHEAD = EPISODE.clipsAhead;
/** When chapter `i` starts, in seconds of programme: the lengths of the clips before it. */
const startOf = (chapters: { line: string }[], i: number) => chapters.slice(0, i).reduce((s, c) => s + clipSeconds(c.line), 0);
/** How long chapter 2 waits for the script editor before keeping the planner's script. */
const SCRIPT_WAIT_MS = 12000;
const RECENT_PROMPTS = EPISODE.recentPrompts;

type Plan = PlanResponse["plan"];
type Model = ReturnType<typeof usePikaH3Flex>;
type FileRef = Awaited<ReturnType<Model["uploadFile"]>>;
type Prepared = { index: number; format: ClipFormat; text: string; picture: string | null; from: string | null; host: FileRef | null };
export type Mode = "reading" | "opening" | "theater" | "pip" | "closing";
export type OnAir = { show: string; chapter: number; total: number; title: string } | null;

const JOKES = [
  "Reading every citation so you don't have to",
  "Arguing on the Talk page",
  "Reverting vandalism",
  "Adding [citation needed] to the script",
  "Hiring an over-qualified narrator",
  "Building a set out of infoboxes",
  "Teaching the GPUs to read",
  "Disambiguating",
];

export function Episode(props: {
  page: PageData;
  /** The page's shared audio element, unlocked during the Watch tap. */
  audio: HTMLAudioElement;
  vibe: Vibe;
  /** The viewer picked another show style on the TV. */
  onVibe: (vibe: Vibe) => void;
  mode: Mode;
  /** Start the article's next part: the page mounts a new episode in this one's place. */
  onNextPart: () => void;
  /** The page's language picker, shown beside the show style: picking a language starts the episode again in it. */
  languagePicker: React.ReactNode;
  /** Planning and the Reactor session are both ready: the page can turn into the TV. */
  onReady: () => void;
  onFail: (message: string) => void;
  onAir: (info: OnAir) => void;
  /** The last clip has played out: the end card is up. */
  onEnded: () => void;
  onMode: (mode: "theater" | "pip", scrollTo: number | null) => void;
  onClose: (scrollTo: number | null) => void;
  screenRef: (el: HTMLDivElement | null) => void;
}) {
  const { page, vibe, mode } = props;
  const model = usePikaH3Flex();
  const audioTrack = usePikaH3FlexTrack("main_audio");
  const videoTrack = usePikaH3FlexTrack("main_video");
  const audio = useRef<HTMLAudioElement>(props.audio);
  const audioRef = useRef<MediaStreamTrack | null>(null);
  audioRef.current = audioTrack ?? null;

  const [phase, setPhase] = useState<"tuning" | "live" | "ended" | "error">("tuning");
  const [steps, setSteps] = useState<{ text: string; done: boolean }[]>([{ text: `Reading ${page.title}`, done: false }]);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [serious, setSerious] = useState(false);
  const seriousRef = useRef(false);
  const [states, setStates] = useState<ChapterState[]>([]);
  // What was actually sent to the video model for each chapter, shown in the guide.
  const [sent, setSent] = useState<Record<number, string>>({});
  const [onAir, setOnAir] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [soundBlocked, setSoundBlocked] = useState(false);
  const soundBlockedRef = useRef(false);
  soundBlockedRef.current = soundBlocked;
  const [muted, setMuted] = useState(false);
  const [captions, setCaptions] = useState(true);
  const [joke, setJoke] = useState(0);
  const [waitingForReel, setWaitingForReel] = useState(false);
  // Skip was pressed and the next clip has not started yet.
  const [skipping, setSkipping] = useState(false);
  const skipTimer = useRef(0);
  // Pause (see timeshift.ts): the viewer has paused; the recording of the clip they paused in,
  // which clip that is, what its end still has to do, and whether the recording is playing back.
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(false);
  pausedRef.current = paused;
  const shift = useRef<Timeshift | null>(null);
  const shiftClip = useRef<string | null>(null);
  const afterShift = useRef<(() => void) | null>(null);
  const [replaying, setReplaying] = useState(false);
  // The frozen frame and the recording are shown over the live picture while `holding`.
  const [holding, setHolding] = useState(false);
  const holdCanvas = useRef<HTMLCanvasElement>(null);
  const holdEl = useRef<HTMLVideoElement>(null);
  const [log] = useState(createLog);
  const [ahead, setAhead] = useState<string[]>([]);
  const [enqueuing, setEnqueuing] = useState(false);
  const [tick, setTick] = useState(0);
  const [readyCount, setReadyCount] = useState(0);
  // The episode as a file, recorded while it plays (see recorder.ts).
  const recorder = useRef<EpisodeRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  const [saving, setSaving] = useState(false);
  const [sharing, setSharing] = useState(false);
  const readyRef = useRef(0);

  const planRef = useRef<Plan | null>(null);
  const nextIndex = useRef(0);
  const tip = useRef<string | null>(null);
  const built = useRef(new Set<string>());
  const chapterOf = useRef(new Map<string, number>());
  const queuedAt = useRef(new Map<string, number>());
  const recent = useRef<string[]>([]);
  const prepared = useRef<Prepared | null>(null);
  const preparing = useRef(false);
  /** The script editor's pass over the plan; chapter 2 on waits for it (see editScript). */
  const scripted = useRef<Promise<ScriptEdit | null> | null>(null);
  const uploads = useRef(new Map<string, FileRef>());
  // The show style the chapters still to film are planned in, the style being switched to
  // while its plan is written, and the first chapter of the current style (see restyle).
  const styled = useRef(vibe);
  const [restyling, setRestyling] = useState<Vibe | null>(null);
  const styleFrom = useRef(0);
  // Which style each stretch of chapters is in, for the tag over the title.
  const [styleCuts, setStyleCuts] = useState([{ at: 0, vibe }]);
  const sending = useRef(false);
  // The host's face, caught from their first clips and sent with their later ones (see host.ts).
  const hostCatcher = useRef<HostCatcher | null>(null);
  const hostRef = useRef<{ ref: FileRef; clarity: number } | null>(null);
  const [hostThumb, setHostThumb] = useState<string | null>(null);
  // The player: where the broadcast is, a frame from each chapter that has aired, and the viewer's settings.
  const [clock, setClock] = useState<Clock | null>(null);
  const [frames, setFrames] = useState<Record<number, string>>({});
  // The control room (every chapter's prompt, the script, the log) is a drawer on wide
  // screens, where the film strip carries the chapters; narrower, it is the list under the picture.
  const [guideOpen, setGuideOpen] = useState(() => !matchMedia("(min-width: 1001px)").matches);
  const [stripOpen, setStripOpen] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const chaptersRef = useRef<HTMLOListElement>(null);
  /** Clips the model has been sent that have not finished, been skipped or failed. With every chapter sent and none left here, the episode is over. */
  const pending = useRef(new Set<string>());
  /** Clips that failed to build: a chapter scripted to continue one is scripted again. */
  const lostReels = useRef(new Set<string>());
  /** The clip on air, from its first frames until the model has sent its last. */
  const airing = useRef<string | null>(null);
  const over = useRef(false);
  const started = useRef(false);
  // For analytics: when Watch was pressed, and when the first picture came up.
  const watchedAt = useRef(performance.now());
  const pictureAt = useRef<number | null>(null);
  const secondsSince = (t: number | null) => (t === null ? 0 : Math.round((performance.now() - t) / 100) / 10);
  const lastScroll = useRef<number | null>(null);
  const tvRef = useRef<HTMLDivElement>(null);
  const screenEl = useRef<HTMLDivElement | null>(null);
  const pictureEl = useRef<HTMLDivElement>(null);
  const slotRef = useRef<HTMLDivElement>(null);
  const latest = useRef({ model, props });
  latest.current = { model, props };

  const say = log.add;
  const step = (text: string) => setSteps((s) => [...s.map((x) => ({ ...x, done: true })), { text, done: false }]);
  const setState = (i: number, s: ChapterState) => setStates((all) => all.map((x, j) => (j === i ? s : x)));

  useEffect(() => {
    if (phase !== "tuning") return;
    const id = setInterval(() => setJoke((j) => (j + 1) % JOKES.length), 2200);
    return () => clearInterval(id);
  }, [phase]);

  // Start at once: plan the episode and open the Reactor session in parallel.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void (async () => {
      const planning = fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug: page.slug, lang: page.lang, vibe, part: page.part }),
      }).then(async (res) => {
        const data = (await res.json()) as Partial<PlanResponse> & { error?: string };
        if (!res.ok || !data.plan) throw new Error(data.error ?? "The showrunner failed.");
        say(`plan (${((data.ms ?? 0) / 1000).toFixed(1)}s${data.cached ? ", from the cache" : ""}): ${data.plan.show}, ${data.plan.chapters.length} chapters${data.serious ? ", played straight" : ""}`);
        seriousRef.current = Boolean(data.serious);
        setSerious(Boolean(data.serious));
        return data.plan;
      });
      const connecting = latest.current.model.connect();
      try {
        step("Pitching the episode");
        const p = await planning;
        planRef.current = p;
        scripted.current = editScript(p);
        castHost(p);
        setPlan(p);
        setStates(p.chapters.map(() => "waiting"));
        step("Warming up the GPUs");
        await connecting;
        step(`Filming “${p.chapters[0]?.title ?? "chapter 1"}”`);
        setPhase("live");
        latest.current.props.onReady();
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        setError(message);
        setPhase("error");
        track("episode_failed", { message, stage: "starting" });
        latest.current.props.onFail(message);
      }
    })();
    const leave = () => void latest.current.model.disconnect();
    window.addEventListener("pagehide", leave);
    return () => {
      hostCatcher.current?.stop();
      unmounted.current = true;
      recorder.current?.dispose();
      window.removeEventListener("pagehide", leave);
      void latest.current.model.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (model.status === "ready") {
      const m = latest.current.model;
      void m.setAutoplay({ enabled: true });
      // Hold the last frame instead of flashing black if the next reel is late.
      void m.setFlushOnClipEnd({ enabled: false });
      say("connected to Reactor");
    }
  }, [model.status]);

  useEffect(() => {
    if (model.lastError) say(`error: ${model.lastError.message}`);
  }, [model.lastError]);

  const phaseRef = useRef(phase);
  phaseRef.current = phase;
  useEffect(() => {
    if (model.status === "disconnected" && phaseRef.current === "live") {
      // A refused command (a full queue, say) is also in lastError, and stays there
      // until the next error: it is not why the signal went.
      const last = latest.current.model.lastError;
      fail((last?.operation !== "sendCommand" && last?.message) || "We lost the signal.");
    }
  }, [model.status]);

  /** The broadcast broke after the TV came on: say why on the screen. */
  function fail(message: string) {
    track("episode_failed", { message, stage: "live", seconds: secondsSince(pictureAt.current) });
    setError(message);
    setPhase("error");
  }

  usePikaH3FlexMessage((m) => {
    if (m.type === "queue_update") {
      setReadyCount(m.playout.length);
      readyRef.current = m.playout.length;
      for (const c of m.playout) {
        const i = chapterOf.current.get(c.clip_id);
        if (i !== undefined) setStates((all) => all.map((x, j) => (j === i && x === "building" ? "ready" : x)));
      }
    } else if (m.type === "clip_generated") {
      built.current.add(m.clip.clip_id);
      const t = queuedAt.current.get(m.clip.clip_id);
      const i = chapterOf.current.get(m.clip.clip_id);
      if (i !== undefined) setState(i, "ready");
      say(`built   ch${(i ?? -1) + 1}  ${t ? ((performance.now() - t) / 1000).toFixed(1) : "?"}s after enqueue`);
      setTick((n) => n + 1);
    } else if (m.type === "clip_started") {
      const id = m.clip.clip_id;
      const i = chapterOf.current.get(id);
      airing.current = id;
      setAhead((a) => a.filter((x) => x !== id));
      setWaitingForReel(false);
      setSkipping(false);
      setSteps((st) => st.map((x) => ({ ...x, done: true })));
      record();
      // Paused between chapters, and a clip started all the same: keep it for Play.
      if (pausedRef.current && !shift.current) startShift(id);
      if (pictureAt.current === null) {
        pictureAt.current = performance.now();
        track("episode_on_air", { seconds_to_picture: secondsSince(watchedAt.current), chapters: planRef.current?.chapters.length, serious: seriousRef.current });
      }
      if (i !== undefined) {
        const aired = planRef.current?.chapters ?? [];
        setClock({ chapter: i, startedAt: performance.now(), done: false, seconds: clipSeconds(aired[i]?.line ?? ""), before: startOf(aired, i) });
        // A frame for the chapter's print, unless it was skipped before then: the frame would be the next chapter's.
        setTimeout(() => airing.current === id && grabFrame(i), 3000);
        const video = pictureEl.current?.querySelector("video");
        // After a switch of style, the clips still to air from the old one show the old host.
        if (planRef.current?.chapters[i]?.host && video && i >= styleFrom.current) hostCatcher.current?.watch(video);
        else hostCatcher.current?.stop();
        setOnAir((prev) => {
          if (prev === null && pictureEl.current) crtOn(pictureEl.current);
          return i;
        });
        setStates((all) => all.map((x, j) => (j === i ? "onair" : j < i && x !== "failed" ? "aired" : x)));
      }
      say(`on air  ch${(i ?? -1) + 1}`);
    } else if (m.type === "clip_finished" || m.type === "clip_stopped") {
      // Played to its end, or skipped (Skip is the model's stop, which answers
      // clip_stopped): either way the model has sent all it will of this clip.
      const id = m.clip.clip_id;
      // Paused during this clip: its end is in the recording, and the chapter is over when that has played.
      const held = shift.current;
      if (held && shiftClip.current === id) {
        if (airing.current === id) airing.current = null;
        afterShift.current = () => clipOver(id);
        void untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current).then(() => {
          void held.finish();
          if (shift.current === held) recorder.current?.pause();
        });
        return;
      }
      clipOver(id);
    } else if (m.type === "clip_failed") {
      const id = m.clip.clip_id;
      const i = chapterOf.current.get(id);
      pending.current.delete(id);
      lostReels.current.add(id);
      if (airing.current === id) airing.current = null;
      setAhead((a) => a.filter((x) => x !== id));
      // The next chapter continues from the last clip there is.
      if (tip.current === id) tip.current = m.clip.continue_from_clip_id ?? null;
      if (i !== undefined) setState(i, "failed");
      say(`FAILED  ch${(i ?? -1) + 1}: ${m.reason}`);
      wrapUp();
      setTick((n) => n + 1);
    }
  });

  /** A clip has been seen to its end, or skipped. */
  function clipOver(id: string) {
    const i = chapterOf.current.get(id);
    pending.current.delete(id);
    if (airing.current === id) airing.current = null;
    if (i !== undefined) setState(i, "aired");
    setClock((c) => (c && c.chapter === i ? { ...c, done: true, heldAt: undefined } : c));
    hostCatcher.current?.stop();
    if (!wrapUp() && readyRef.current === 0) void lateReel();
  }

  /**
   * The episode is over once every chapter has been sent, or given up on, and no
   * clip is left to build or play. This is asked whenever a clip ends, fails or
   * can't be sent, because the last thing to happen is not always the last
   * chapter finishing: its clip can fail, or be refused, after the one before it
   * has played. True if the episode is over.
   */
  function wrapUp(): boolean {
    const p = planRef.current;
    if (over.current) return true;
    // Not after the signal was lost or the TV was closed: then the screen already says why it stopped.
    if (!p || unmounted.current || phaseRef.current !== "live") return false;
    if (nextIndex.current < p.chapters.length || pending.current.size > 0) return false;
    over.current = true;
    void signOff();
    return true;
  }

  /**
   * A clip ended with no built clip waiting behind it. The model has sent the
   * clip, but the network still holds its last second or two. So only when the
   * picture has really stopped, and the next clip still hasn't started: say the
   * reel is late, and hold the recording until it comes.
   */
  async function lateReel() {
    await untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current);
    if (unmounted.current || airing.current || over.current || phaseRef.current !== "live") return;
    if (!pausedRef.current) setWaitingForReel(true);
    recorder.current?.pause();
  }

  // Tell the bar what's on, and follow along on the page.
  useEffect(() => {
    const p = planRef.current;
    if (onAir === null || !p) return;
    const c = p.chapters[onAir];
    latest.current.props.onAir({ show: p.show, chapter: onAir + 1, total: p.chapters.length, title: c.title });
    lastScroll.current = highlightSection(c.heading, latest.current.props.mode === "pip");
    // Keep the chapter on air in view in the guide, a row's height from the top.
    const list = chaptersRef.current;
    const row = list?.children[onAir] as HTMLElement | undefined;
    if (list && row) list.scrollTo({ top: Math.max(0, row.offsetTop - list.offsetTop - row.offsetHeight), behavior: guideOpen ? "smooth" : "auto" });
  }, [onAir]);

  // The production line: script the next chapter while earlier clips build,
  // send it once there's room (and, for a continuation, once its source is built).
  useEffect(() => {
    const p = planRef.current;
    if (phase !== "live" || !p || model.status !== "ready" || enqueuing) return;
    if (nextIndex.current >= p.chapters.length) return;
    const next = prepared.current;
    // Not scripted yet, or scripted to continue a clip that has since failed (its
    // prompt and format name that clip's tail): script it, from where things stand now.
    if (!next || next.index !== nextIndex.current || (next.from && lostReels.current.has(next.from))) {
      if (!preparing.current) void prepare(nextIndex.current);
      return;
    }
    if (ahead.length >= CLIPS_AHEAD) return;
    if (next.from && !built.current.has(next.from)) return;
    prepared.current = null;
    void send(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, model.status, enqueuing, ahead.length, tick, plan]);

  /**
   * Ask the script editor to read the whole voiceover against the shots and
   * rewrite it as one script, while chapter 1 builds. Chapter 1 is already being
   * filmed, so it keeps its place and line. Gives up after SCRIPT_WAIT_MS and
   * keeps the planner's script, so a slow editor never holds the episode up.
   */
  async function editScript(p: PlanResponse["plan"], part = page.part): Promise<ScriptEdit | null> {
    const t0 = performance.now();
    try {
      const res = await fetch("/api/script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: page.title,
          lang: page.lang,
          serious: seriousRef.current,
          vibe,
          show: p.show,
          format: p.format,
          voice: p.voice,
          story: p.story,
          // A part of a series runs on from the one before it and into the one after: no welcome, no goodbye.
          joins: { before: part > 1, after: Boolean(p.next) },
          chapters: p.chapters.map((c, i) => ({ title: c.title, beat: c.beat, line: c.line, dark: c.dark, host: c.host, fact: p.facts?.[i] })),
        }),
        // Giving up also drops the request, so the Worker stops paying for an edit nobody will use.
        signal: AbortSignal.timeout(SCRIPT_WAIT_MS),
      });
      const data = (await res.json()) as Partial<ScriptEdit> & { error?: string };
      if (!res.ok || !data.order || !data.lines) throw new Error(data.error ?? String(res.status));
      say(`script edited (${((performance.now() - t0) / 1000).toFixed(1)}s): order ${data.order.map((i) => i + 1).join(" ")}`);
      return { order: data.order, lines: data.lines };
    } catch (e) {
      say(`script editor: ${e instanceof Error ? e.message : e}; keeping the plan's script`);
      return null;
    }
  }

  /** Before chapter 2 is scripted, put the editor's running order and lines into the plan, once. */
  async function takeEditedScript() {
    const pending = scripted.current;
    if (!pending) return;
    scripted.current = null;
    const before = planRef.current;
    const edit = await pending;
    const p = planRef.current;
    // The style was switched meanwhile: the edit was of the old script.
    if (!edit || !p || p !== before || edit.order.length !== p.chapters.length) return;
    const next = { ...p, chapters: applyScript(p.chapters, edit) };
    planRef.current = next;
    setPlan(next);
    setStates((all) => edit.order.map((i) => all[i] ?? "waiting"));
  }

  async function prepare(index: number) {
    preparing.current = true;
    if (index > 0) await takeEditedScript();
    const p = planRef.current!;
    const chapter = p.chapters[index];
    setState(index, "writing");
    // A chapter that continues the same shot carries the last clip's tail; a cut starts fresh.
    const from = !chapter.cut && index > 0 ? tip.current : null;
    const pic = chapter.pictureSrc;
    // Once the host's face has been caught, every chapter that shows the host gets it as <Picture 1>.
    const host = chapter.host ? (hostRef.current?.ref ?? null) : null;
    const pictures = (host ? 1 : 0) + (pic ? 1 : 0);
    const format: ClipFormat = from || pictures ? { kind: "ref2va", pictures, tail: from ? 1 : null, host: Boolean(host) } : { kind: "t2va" };
    const t0 = performance.now();
    let text = "";
    try {
      const res = await fetch("/api/director", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          serious: seriousRef.current,
          title: page.title,
          lang: page.lang,
          show: p.show,
          format: p.format,
          bible: p.bible,
          voice: p.voice,
          chapter,
          number: index + 1,
          total: p.chapters.length,
          picture: chapter.pictureCaption ?? undefined,
          recent: recent.current,
          clip: format,
          nextBeat: p.chapters[index + 1]?.beat,
        }),
      });
      const data = (await res.json()) as { prompt?: string; error?: string };
      if (res.ok && data.prompt) text = data.prompt;
      else say(`director: ${data.error ?? res.status}; improvising`);
    } catch {
      say("director: request failed; improvising");
    }
    // The style was switched while the director wrote: this chapter is scripted again, from the new plan.
    if (planRef.current !== p) {
      preparing.current = false;
      setTick((n) => n + 1);
      return;
    }
    if (!text) text = fallbackPrompt(chapter, p, format, page.lang);
    say(`script  ch${index + 1} (${((performance.now() - t0) / 1000).toFixed(1)}s, ${format.kind}${from ? " +tail" : ""}${host ? " +host" : ""}${pic ? " +picture" : ""})`);
    prepared.current = { index, format, text, picture: pic, from, host };
    preparing.current = false;
    setTick((n) => n + 1);
  }

  async function upload(m: Model, src: string): Promise<FileRef> {
    const cached = uploads.current.get(src);
    if (cached) return cached;
    const res = await fetch(`/api/image?src=${encodeURIComponent(src)}`);
    if (!res.ok) throw new Error("picture unavailable");
    const blob = await res.blob();
    const name = decodeURIComponent(src.split("/").pop() || "picture.jpg");
    const ref = await m.uploadFile(new File([blob], name, { type: blob.type }), { name });
    uploads.current.set(src, ref);
    return ref;
  }

  /** A better crop of the host's face: upload it, and use it for the host's next chapters. */
  async function keepHost(crop: HostCrop, catcher: HostCatcher) {
    try {
      const ref = await latest.current.model.uploadFile(new File([crop.blob], "host.jpg", { type: "image/jpeg" }), { name: "host.jpg" });
      // A new style has a new host: a face caught for the old one is dropped.
      if (hostCatcher.current !== catcher) return;
      hostRef.current = { ref, clarity: crop.clarity };
      setHostThumb(crop.url);
      say(`host    face caught (clarity ${crop.clarity}/3): later chapters keep it`);
    } catch {
      say("host    face caught but upload failed");
    }
  }

  /** Start looking for the face of this plan's host. */
  function castHost(p: Plan) {
    hostCatcher.current?.stop();
    const catcher: HostCatcher = new HostCatcher(p.bible.slice(0, 1500), (crop) => void keepHost(crop, catcher));
    hostCatcher.current = catcher;
    hostRef.current = null;
    setHostThumb(null);
  }

  // The viewer picked another show style while the episode is on.
  useEffect(() => {
    if (vibe !== styled.current) void restyle(vibe);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vibe]);

  /**
   * Tell the rest of the episode in another show style. The chapters already
   * filmed or sent stay as they are. The planner plans the article in the new
   * style (often from the cache), and that plan's chapters, from the same point
   * in the story on, replace the ones not sent yet, with its show, host, cast
   * and look. The first of them is a hard cut, and the director starts fresh.
   */
  async function restyle(v: Vibe) {
    styled.current = v;
    if (!planRef.current || over.current || phaseRef.current !== "live") return;
    setRestyling(v);
    say(`style   switching to ${VIBES[v].label}`);
    const t0 = performance.now();
    try {
      const res = await fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug: page.slug, lang: page.lang, vibe: v, part: page.part }),
      });
      const data = (await res.json()) as Partial<PlanResponse> & { error?: string };
      if (!res.ok || !data.plan) throw new Error(data.error ?? String(res.status));
      const p = planRef.current;
      // Another style was picked meanwhile, or the episode is over.
      if (styled.current !== v || unmounted.current || over.current || !p) return;
      const at = nextIndex.current + (sending.current ? 1 : 0);
      if (at >= p.chapters.length) {
        say("style   every chapter is already filmed: the next episode gets the new style");
        return;
      }
      const to = data.plan.chapters;
      const from = Math.min(to.length - 1, Math.round((at * to.length) / p.chapters.length));
      const rest = to.slice(from).map((c, i) => (i === 0 ? { ...c, cut: true } : c));
      const next = { ...data.plan, chapters: [...p.chapters.slice(0, at), ...rest] };
      planRef.current = next;
      setPlan(next);
      setStates((all) => [...all.slice(0, at), ...rest.map((): ChapterState => "waiting")]);
      seriousRef.current = Boolean(data.serious);
      setSerious(Boolean(data.serious));
      scripted.current = null;
      prepared.current = null;
      recent.current = [];
      styleFrom.current = at;
      setStyleCuts((cuts) => [...cuts, { at, vibe: v }]);
      castHost(next);
      say(`style   ${VIBES[v].label} from ch${at + 1} (${((performance.now() - t0) / 1000).toFixed(1)}s${data.cached ? ", from the cache" : ""}): ${next.show}`);
      setTick((n) => n + 1);
    } catch (e) {
      say(`style   could not switch: ${e instanceof Error ? e.message : e}; the episode carries on as it was`);
    } finally {
      if (styled.current === v) setRestyling(null);
    }
  }

  const unmounted = useRef(false);

  /** Keep a frame of a chapter while it is on air, for its row in the guide. */
  function grabFrame(index: number) {
    const video = pictureEl.current?.querySelector("video");
    if (unmounted.current || !video || !video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = 248;
    canvas.height = Math.round((248 * video.videoHeight) / video.videoWidth);
    canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
    const url = canvas.toDataURL("image/jpeg", 0.75);
    setFrames((f) => ({ ...f, [index]: url }));
  }

  /**
   * The last clip has been sent, but the network may still be playing the end
   * of it. Wait until the picture and sound have really stopped, then sign off.
   */
  async function signOff() {
    // No clip ever played (each one failed or was refused): there is no episode to end.
    if (pictureAt.current === null) {
      fail("None of this episode's clips could be filmed. Try again in a moment.");
      void latest.current.model.disconnect();
      return;
    }
    const t0 = performance.now();
    await untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current);
    if (unmounted.current) return;
    say(`that's all, folks (played out ${((performance.now() - t0) / 1000).toFixed(1)}s after the last clip was sent)`);
    track("episode_ended", { chapters: planRef.current?.chapters.length, seconds: secondsSince(pictureAt.current) });
    setOnAir(null);
    setPhase("ended");
    latest.current.props.onAir(null);
    latest.current.props.onEnded();
    setTimeout(() => void latest.current.model.disconnect(), 1500);
  }

  /** Record from the first clip on; carry on after a wait for a late reel. */
  const startingRecorder = useRef(false);
  function record() {
    if (recorder.current) return recorder.current.resume();
    const video = pictureEl.current?.querySelector("video");
    if (!video || !EpisodeRecorder.supported() || startingRecorder.current) return;
    startingRecorder.current = true;
    EpisodeRecorder.start(video, audioRef.current)
      .then((rec) => {
        if (unmounted.current) return rec.dispose();
        recorder.current = rec;
        setRecording(true);
        say(`saving  recording the episode as ${rec.extension}`);
      })
      .catch((e) => say(`saving  unavailable: ${e instanceof Error ? e.message : e}`));
  }

  /** The recording as a named file, or null if there isn't one. */
  async function episodeFile(): Promise<File | null> {
    const rec = recorder.current;
    const blob = await rec?.file();
    if (!rec || !blob) return null;
    const name = `${APP.name} - ${planRef.current?.show ?? page.title}`.replace(/[\\/:*?"<>|]+/g, "");
    return new File([blob], `${name}.${rec.extension}`, { type: blob.type });
  }

  /** Save the recording to the device. True if the browser was handed a file. */
  async function download(): Promise<boolean> {
    if (!recorder.current || saving) return false;
    setSaving(true);
    try {
      const file = await episodeFile();
      if (!file) return false;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(file);
      a.download = file.name;
      a.click();
      track("episode_downloaded");
      setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
      return true;
    } finally {
      setSaving(false);
    }
  }

  // The episode ended or lost the signal: close the file so it can be downloaded.
  useEffect(() => {
    if (phase === "ended" || phase === "error") void recorder.current?.finish();
  }, [phase]);

  async function send(next: Prepared) {
    setEnqueuing(true);
    sending.current = true;
    const m = latest.current.model;
    const p = planRef.current!;
    const t0 = performance.now();
    const params: Record<string, unknown> = { prompt: next.text, seconds: clipSeconds(p.chapters[next.index].line) };
    if (next.format.kind === "ref2va") {
      // The host first (<Picture 1>), then the article picture.
      const images: FileRef[] = next.host ? [next.host] : [];
      if (next.picture) {
        try {
          images.push(await upload(m, next.picture));
        } catch {
          say(`picture for ch${next.index + 1} failed to load`);
        }
      }
      if (images.length) {
        params.reference_images = images;
        params.reference_order = images.map(() => "image");
      }
      if (next.from) {
        params.continue_from_clip_id = next.from;
        params.continue_mode = "latent";
      }
    }
    if (next.format.kind === "ref2va" && !params.reference_images && !next.from) {
      params.prompt = fallbackPrompt(p.chapters[next.index], p, { kind: "t2va" }, page.lang);
    }
    let reply = await m.enqueue(params as Parameters<Model["enqueue"]>[0]).catch(() => undefined);
    let record = describeSent(params);
    if (!reply) {
      say(`enqueue refused for ch${next.index + 1}; retrying as a plain clip`);
      const plain = { prompt: fallbackPrompt(p.chapters[next.index], p, { kind: "t2va" }, page.lang), seconds: clipSeconds(p.chapters[next.index].line) };
      reply = await m.enqueue(plain).catch(() => undefined);
      record = describeSent(plain);
    }
    setSent((s) => ({ ...s, [next.index]: record }));
    if (reply) {
      const id = reply.clip.clip_id;
      tip.current = id;
      pending.current.add(id);
      chapterOf.current.set(id, next.index);
      queuedAt.current.set(id, t0);
      recent.current = [...recent.current, next.text].slice(-RECENT_PROMPTS);
      setAhead((a) => [...a, id]);
      setState(next.index, "building");
      say(`queued  ch${next.index + 1}`);
    } else {
      setState(next.index, "failed");
    }
    nextIndex.current = next.index + 1;
    sending.current = false;
    setEnqueuing(false);
    // If that was the last chapter and it couldn't be sent, no later clip will end the episode.
    wrapUp();
  }

  // Audio arrives as its own track.
  useEffect(() => {
    const el = audio.current;
    if (!el) return;
    el.removeAttribute("src");
    el.srcObject = audioTrack ? new MediaStream([audioTrack]) : null;
    if (audioTrack) void el.play().then(() => setSoundBlocked(false)).catch(() => setSoundBlocked(true));
  }, [audioTrack]);

  // Silence the shared element when the episode goes away.
  useEffect(() => {
    const el = audio.current;
    return () => {
      el.pause();
      el.srcObject = null;
    };
  }, []);

  function toggleSound() {
    const el = audio.current;
    if (!el) return;
    if (soundBlocked) {
      // Paused: the sound comes back with the picture.
      if (shift.current || pausedRef.current) {
        setSoundBlocked(false);
        setMuted(false);
        return;
      }
      void el.play().then(() => {
        setSoundBlocked(false);
        setMuted(false);
      });
      return;
    }
    el.muted = !el.muted;
    setMuted(el.muted);
  }

  /**
   * Skip the clip on air. The model first plays out what the network already
   * holds (a second or two), so say at once that the tap was heard, and let the
   * key go again if nothing starts.
   */
  function skip() {
    if (skipping) return;
    setSkipping(true);
    window.clearTimeout(skipTimer.current);
    skipTimer.current = window.setTimeout(() => setSkipping(false), 6000);
    if (paused || shift.current) {
      // Skipping out of a pause drops the recording. If its clip is still arriving, stop it;
      // if it has ended, the chapter is over and the broadcast goes on.
      const recorded = Boolean(shift.current);
      const after = afterShift.current;
      afterShift.current = null;
      endShift();
      if (recorded && !after) {
        void model.setAutoplay({ enabled: true });
        void model.stop();
      } else {
        after?.();
        goLive();
      }
    } else void model.stop();
  }
  useEffect(() => () => window.clearTimeout(skipTimer.current), []);

  const canPause = Timeshift.supported();
  /** Freeze the picture on the frame showing, and record the clip on air from here on. */
  function startShift(id: string) {
    const video = pictureEl.current?.querySelector<HTMLVideoElement>(".wtv-video video");
    const canvas = holdCanvas.current;
    if (!video || !videoTrack || !holdEl.current || !canvas) return;
    if (video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d")?.drawImage(video, 0, 0);
    }
    shift.current = new Timeshift(holdEl.current, videoTrack, audioRef.current);
    shiftClip.current = id;
    setHolding(true);
    say(`paused  ch${(chapterOf.current.get(id) ?? -1) + 1}${shift.current.streamed ? "" : " (no playback until the clip ends)"}`);
  }
  /** Let the broadcast go on: the next clip starts, now and after each one. */
  function goLive() {
    const m = latest.current.model;
    if (readyRef.current > 0 && !airing.current) void m.play({});
    void m.setAutoplay({ enabled: true });
  }
  /** Back to the live picture and sound. */
  function endShift() {
    shift.current?.dispose();
    shift.current = null;
    shiftClip.current = null;
    setHolding(false);
    setReplaying(false);
    setPaused(false);
    setClock((c) => resumeClock(c, performance.now()));
    if (!soundBlockedRef.current) void audio.current.play().catch(() => {});
  }
  function pause() {
    if (!live || paused || !canPause || onAir === null) return;
    setPaused(true);
    setClock((c) => holdClock(c, performance.now()));
    setWaitingForReel(false);
    track("episode_paused", { chapter: onAir + 1 });
    if (shift.current) return shift.current.hold();
    void model.setAutoplay({ enabled: false });
    audio.current.pause();
    if (airing.current) startShift(airing.current);
    else say("paused  between chapters");
  }
  function play() {
    if (!paused) return;
    setPaused(false);
    const held = shift.current;
    if (!held) {
      if (!soundBlockedRef.current) void audio.current.play().catch(() => {});
      return goLive();
    }
    if (replaying) return held.unhold();
    setReplaying(true);
    say(held.playable ? "resume  playing back from the pause" : "resume  live (this browser can't play the clip back until it ends)");
    void held.play().then(() => {
      if (shift.current !== held) return;
      // Played to its end, or could not be played: either way, back to the live picture.
      endShift();
      const after = afterShift.current;
      afterShift.current = null;
      after?.();
      goLive();
    });
  }
  // The recording plays at the volume the fader is set to.
  useEffect(() => {
    const el = audio.current;
    const replay = holdEl.current;
    if (!holding || !replay) return;
    const sync = () => {
      replay.volume = el.volume;
      replay.muted = el.muted || soundBlocked;
    };
    sync();
    el.addEventListener("volumechange", sync);
    return () => el.removeEventListener("volumechange", sync);
  }, [holding, soundBlocked]);
  // The episode ended or broke while paused: nothing is left to play back.
  useEffect(() => {
    if (phase === "live") return;
    shift.current?.dispose();
    shift.current = null;
    afterShift.current = null;
    setHolding(false);
    setReplaying(false);
    setPaused(false);
  }, [phase]);
  useEffect(() => () => shift.current?.dispose(), []);

  // Full screen is the whole page, so the guide and the bar come along.
  const canFullscreen = typeof document !== "undefined" && document.fullscreenEnabled;
  useEffect(() => {
    const sync = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", sync);
    return () => {
      document.removeEventListener("fullscreenchange", sync);
      if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    };
  }, []);
  function toggleFullscreen() {
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    else void document.documentElement.requestFullscreen().catch(() => {});
  }

  // Crossing the width where the control room turns from a drawer into the chapter list opens or closes it to match.
  useEffect(() => {
    const wide = matchMedia("(min-width: 1001px)");
    const follow = () => setGuideOpen(!wide.matches);
    wide.addEventListener("change", follow);
    return () => wide.removeEventListener("change", follow);
  }, []);

  // Place the TV: in the theater it fills the stage slot; in read-along it sits in the corner.
  const placed = useRef("");
  const place = useCallback(() => {
    const tv = tvRef.current;
    if (!tv) return;
    let box: Partial<CSSStyleDeclaration>;
    if (latest.current.props.mode === "pip") {
      // Phones: a bit over half the width, clear of the home indicator. Desktop: a corner TV.
      const narrow = window.innerWidth < 700;
      const gap = narrow ? 10 : 20;
      const w = narrow ? Math.round(window.innerWidth * 0.62) : Math.min(420, Math.max(280, window.innerWidth * 0.32));
      box = { left: `${window.innerWidth - w - gap}px`, top: "", bottom: `calc(${gap}px + env(safe-area-inset-bottom, 0px))`, width: `${w}px`, height: "" };
    } else {
      const slot = slotRef.current?.getBoundingClientRect();
      if (!slot) return;
      // In the theater the picture fills the stage edge to edge, whatever its shape.
      box = { left: `${slot.left}px`, top: `${slot.top}px`, bottom: "", width: `${slot.width}px`, height: `${slot.height}px` };
    }
    const key = JSON.stringify(box);
    if (key === placed.current) return;
    placed.current = key;
    // The TV takes its new size in one step. Much inside it is sized from its
    // width, and anything there with a transition would ease after it, laying the
    // player out on every frame: hold transitions off until the new layout is in.
    tv.classList.add("wtv-snap");
    Object.assign(tv.style, box);
    void tv.offsetWidth;
    tv.classList.remove("wtv-snap");
  }, []);

  useLayoutEffect(() => {
    const tv = tvRef.current;
    const before = tv?.getBoundingClientRect();
    place();
    if (tv && before && (mode === "pip" || mode === "theater")) flip(tv, before);
  }, [mode, place]);

  // The control room opens and closes without animating the layout. Its drawer
  // slides over (a transform), the TV takes its new size in one step, and only
  // the picture glides across the gap. Animating the size instead lays out the
  // whole player, type and all, on every frame of the move.
  useLayoutEffect(() => {
    const video = pictureEl.current?.querySelector("video");
    const before = video?.getBoundingClientRect();
    place();
    if (video && before && latest.current.props.mode === "theater") glide(video, before);
  }, [guideOpen, place]);

  useEffect(() => {
    const ro = new ResizeObserver(() => place());
    if (slotRef.current) ro.observe(slotRef.current);
    window.addEventListener("resize", place);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", place);
    };
  }, [place]);

  // Esc closes, P toggles read-along.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && mode === "theater") {
        e.preventDefault();
        searchRef.current?.focus();
        return;
      }
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "Escape") void close();
      if ((e.key === " " || e.key === "k" || e.key === "K") && !e.metaKey && !e.ctrlKey && !e.altKey && (mode === "theater" || mode === "pip")) {
        // Space on a button, link or menu is that control's own key.
        if (e.key === " " && e.target instanceof HTMLElement && e.target.closest("button, a, select, summary")) return;
        e.preventDefault();
        if (paused) play();
        else pause();
      }
      if ((e.key === "p" || e.key === "P") && (mode === "theater" || mode === "pip")) props.onMode(mode === "pip" ? "theater" : "pip", lastScroll.current);
    };
    const onCloseRequest = () => void close();
    window.addEventListener("wtv-close", onCloseRequest);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("wtv-close", onCloseRequest);
    };
  });

  /** Open the control room at a chapter, with its prompt showing. */
  const openChapter = useCallback((i: number) => {
    setGuideOpen(true);
    requestAnimationFrame(() => {
      const row = chaptersRef.current?.children[i] as HTMLElement | undefined;
      const details = row?.querySelector("details");
      if (details) details.open = true;
      row?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  }, []);

  const closing = useRef(false);
  async function close() {
    // Once, and only from a settled screen: a second Esc part-way would run the whole exit again.
    if (closing.current || (mode !== "theater" && mode !== "pip")) return;
    closing.current = true;
    track("episode_closed", { chapters_aired: states.filter((s) => s === "aired" || s === "onair").length, chapters: plan?.chapters.length, seconds: secondsSince(pictureAt.current), ended: phase === "ended" });
    if (pictureEl.current) {
      const off = crtOff(pictureEl.current);
      // In the theater the page starts back while the picture is still closing to a
      // line. Read-along has no page to bring back, so there the picture goes out in full.
      await (mode === "pip" ? off : Promise.race([off, new Promise((r) => setTimeout(r, 240))]));
    }
    props.onClose(lastScroll.current);
  }

  const chapter: PlannedChapter | null = onAir !== null && plan ? plan.chapters[onAir] : null;
  const total = plan?.chapters.length ?? 0;
  // The style of the chapter on air: after a switch, the old one plays out first.
  const airStyle = VIBES[styleCuts.findLast((c) => c.at <= (onAir ?? 0))?.vibe ?? vibe];
  const airedCount = states.filter((s) => s === "aired").length;
  const canSave = recording && (phase === "ended" || phase === "error");
  const showTuning = phase === "tuning" || (phase === "live" && onAir === null && !waitingForReel);

  const live = phase === "live";
  // The article has another story to tell: where its next part plays.
  const nextPart = Boolean(plan?.next);
  // With two chapters to go, the next part is planned and its script edited: both are kept on the server,
  // so when that part starts it has them at once and goes straight to filming.
  const preparedNext = useRef(false);
  useEffect(() => {
    if (!plan?.next || preparedNext.current || onAir === null || onAir < total - 2) return;
    preparedNext.current = true;
    const t0 = performance.now();
    void fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slug: page.slug, lang: page.lang, vibe, part: page.part + 1 }),
    })
      .then((res) => res.json() as Promise<Partial<PlanResponse>>)
      .then((data) => {
        if (!data.plan) return;
        say(`part ${page.part + 1} planned ahead (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
        return editScript(data.plan, page.part + 1);
      })
      .catch(() => {}); // the next part then plans itself when it starts
  }, [plan, onAir, total]);

  // When the episode ends and the article has a next part, that part starts at once: the end card is for the last part.
  useEffect(() => {
    if (phase === "ended" && nextPart) props.onNextPart();
  }, [phase, nextPart]);
  const styleTitle = serious ? `This topic is serious, so ${APP.name} plays it straight whatever the style.` : `Show style: ${VIBES[vibe].label}. Pick another for the chapters still to come.`;
  const stylePicker = (
    <select value={vibe} disabled={!live || serious} onChange={(e) => props.onVibe(e.target.value as Vibe)}>
      {(Object.keys(VIBES) as Vibe[]).map((v) => (
        <option key={v} value={v}>
          {VIBES[v].emoji} {VIBES[v].label}
        </option>
      ))}
    </select>
  );

  return (
    <>
      <div className={`wtv-backdrop wtv-mode-${mode}`} aria-hidden="true" />
      <div className={`wtv-theater wtv-mode-${mode}${guideOpen ? "" : " wtv-guide-off"}`}>
        <div className="wtv-stage">
          <div className="wtv-tv-slot" ref={slotRef} />
        </div>
        <aside className="wtv-guide" aria-label="Episode guide" inert={!guideOpen}>
          <div className="wtv-guide-top">
            <h2>Control room</h2>
            <button type="button" className="wtv-round" onClick={() => setGuideOpen(false)} title="Hide the control room" aria-label="Hide the control room">
              <Icon name="panelClose" size={19} />
            </button>
          </div>
          <div className="wtv-guide-head">
            <div className="wtv-guide-show">
              {hostThumb && <img className="wtv-host-thumb" src={hostThumb} alt="" title="The host's face, kept the same in every chapter" />}
              <span>{plan?.show ?? "Planning…"}</span>
            </div>
            <span className="wtv-guide-meta">
              {plan ? (
                <span className="wtv-meta-list">
                  <span>{plan.format}</span>
                  <span className="wtv-nowrap">{airedCount}/{total} aired</span>
                </span>
              ) : (
                `${VIBES[vibe].emoji} ${VIBES[vibe].label}`
              )}
              {serious && <span className="wtv-straight" title={`This topic is serious, so ${APP.name} ignores the show style and makes a respectful documentary.`}> · played straight</span>}
            </span>
          </div>
          {plan ? (
            <ol className="wtv-chapters" ref={chaptersRef}>
              {plan.chapters.map((c, i) => {
                const still = frames[i] ?? (c.pictureSrc ? `/api/image?src=${encodeURIComponent(c.pictureSrc)}` : null);
                return (
                  <li key={i} className={`wtv-chapter wtv-${states[i]}`}>
                    {/* Open a chapter to read the prompt its clip was filmed from. */}
                    <details className="wtv-ch-details">
                      <summary className="wtv-ch-row" title="Show the prompt sent to the video model">
                        <span className="wtv-ch-num">{String(i + 1).padStart(2, "0")}</span>
                        <span className="wtv-ch-still">
                          {still ? <img src={still} alt="" loading="lazy" /> : <span className="wtv-ch-still-blank" aria-hidden="true">{String(i + 1).padStart(2, "0")}</span>}
                          {states[i] === "onair" && (
                            <span className="wtv-ch-eq" aria-hidden="true">
                              <i /><i /><i /><i /><i />
                            </span>
                          )}
                        </span>
                        <span className="wtv-ch-body">
                          <strong>{c.title}</strong>
                          <span className="wtv-ch-meta">
                            <span className="wtv-ch-time">{timecode(startOf(plan.chapters, i))}</span>
                            <span className="wtv-ch-state">{STATE_LABEL[states[i] ?? "waiting"]}</span>
                          </span>
                        </span>
                      </summary>
                      <div className="wtv-ch-prompt">
                        <span className="wtv-ch-prompt-label">{c.heading ? `From § ${c.heading} · ` : ""}Prompt sent to Pika H3 Flex</span>
                        <pre>{sent[i] ?? "Not written yet: the director writes it shortly before the clip is filmed."}</pre>
                      </div>
                    </details>
                  </li>
                );
              })}
            </ol>
          ) : (
            <p className="wtv-guide-empty">The showrunner is reading the article…</p>
          )}
          <div className="wtv-guide-foot">
            {plan && (
              <details className="wtv-bible">
                <summary>The script</summary>
                <p>{plan.bible}</p>
              </details>
            )}
            <details className="wtv-log">
              <summary>Control room log</summary>
              <ControlRoomLog log={log} />
            </details>
            <div className="wtv-guide-credit">
              <span>Filmed live with Pika H3 Flex on</span>
              <PoweredBy placement="guide" label={null} />
              <MakeYourOwn placement="guide" />
            </div>
          </div>
        </aside>
      </div>

      <div ref={tvRef} className={`wtv-tv wtv-mode-${mode}${paused ? " wtv-paused" : ""}`}>
        <div
          className="wtv-screen"
          ref={(el) => {
            screenEl.current = el;
            props.screenRef(el);
          }}
        >
          <div className="wtv-picture" ref={pictureEl}>
            {/* The view sets object-fit inline (contain), which letterboxes a frame that isn't quite 16:9. */}
            <PikaH3FlexMainVideoView className="wtv-video" muted videoObjectFit="cover" />
            {/* Paused: the frame the picture stopped on, then the recording of the rest of the clip (see timeshift.ts). */}
            <div className="wtv-hold" hidden={!holding} aria-hidden="true">
              <canvas ref={holdCanvas} />
              <video ref={holdEl} playsInline onPlaying={() => setClock((c) => resumeClock(c, performance.now()))} onWaiting={() => setClock((c) => holdClock(c, performance.now()))} />
            </div>
            {live && chapter && (
              <>
                <div className="wtv-shade" aria-hidden="true" />
                <div className={`wtv-now${stripOpen ? "" : " wtv-now-low"}`}>
                  <div className="wtv-now-style" key={`s-${airStyle.label}-${serious}`}>
                    <span aria-hidden="true">{serious ? "🎞️" : airStyle.emoji}</span> {serious ? "Played straight" : airStyle.label}
                  </div>
                  <h1 className="wtv-now-title">{page.title}</h1>
                  {captions && <Narration key={`cc-${onAir}`} line={chapter.line} clock={clock} />}
                  {/* Under the title and the narration, so it stays put while the lines above it change length. */}
                  <div className="wtv-now-kicker" key={`k-${onAir}`}>
                    <span className="wtv-now-eq" aria-hidden="true">
                      <i /><i /><i /><i /><i />
                    </span>
                    <b>Chapter {String(onAir! + 1).padStart(2, "0")}</b>
                    <span className="wtv-now-rule" aria-hidden="true" />
                    <button type="button" className="wtv-now-ch" onClick={() => setStripOpen((o) => !o)} aria-expanded={stripOpen} title={stripOpen ? "Hide the chapters" : "Show the chapters"}>
                      {chapter.title}
                      <span className="wtv-strip-chevron">
                        <Icon name="chevron" size={18} />
                      </span>
                    </button>
                  </div>
                </div>
                {(paused || waitingForReel || skipping || restyling) && (
                  <div className={`wtv-osd-wait${paused && !skipping ? " wtv-osd-paused" : ""}`}>
                    {skipping ? "Skipping to the next chapter…" : paused ? "Paused" : restyling ? `Switching to ${VIBES[restyling].emoji} ${VIBES[restyling].label}…` : "Rolling the next reel…"}
                  </div>
                )}
              </>
            )}
            {showTuning && (
              <div className="wtv-overlay">
                <Static />
                <div className="wtv-tuning">
                  <div className="wtv-tuning-title">Now tuning to{page.part > 1 ? ` part ${page.part}` : ""}</div>
                  <div className="wtv-tuning-article">{page.title}</div>
                  <ul className="wtv-steps">
                    {steps.map((s, i) => (
                      <li key={i} className={s.done ? "done" : "doing"}>
                        <span className="wtv-step-mark">{s.done ? "✓" : <i className="wtv-step-ring" />}</span> {s.text}
                      </li>
                    ))}
                  </ul>
                  <div className="wtv-joke" key={joke}>{JOKES[joke]}…</div>
                </div>
              </div>
            )}
            {phase === "ended" && !nextPart && (
              <div className="wtv-overlay wtv-ended">
                {/* The signal ends the way it began: in snow, which settles to a faint hiss under the card. */}
                <Static />
                <div className="wtv-end-card">
                  <div className="wtv-end-kicker">That&apos;s all, folks</div>
                  <div className="wtv-end-title">{plan?.show}</div>
                  <p>{page.part > 1 ? `Part ${page.part} of an episode` : "An episode"} about <b>{page.title}</b>, from its Wikipedia article.</p>
                  <div className="wtv-end-actions">
                    <button type="button" className="wtv-btn wtv-btn-primary" onClick={() => void close()}>← Back to the article</button>
                    {canSave && (
                      <button type="button" className="wtv-btn" onClick={() => setSharing(true)}>📤 Share</button>
                    )}
                    {canSave && (
                      <button type="button" className="wtv-btn wtv-btn-download" onClick={() => void download()} disabled={saving}>⬇ Download</button>
                    )}
                    <a className="wtv-btn" href={`/wiki/Special:Random?watch=1&vibe=${vibe}`}>🎲 Random article</a>
                  </div>
                  <div className="wtv-end-credit">
                    <PoweredBy placement="end" />
                    <MakeYourOwn placement="end" />
                  </div>
                </div>
              </div>
            )}
            {phase === "error" && (
              <div className="wtv-overlay">
                <Static faint />
                <div className="wtv-end-card">
                  <div className="wtv-end-kicker">Technical difficulties</div>
                  <div className="wtv-end-title">Please stand by</div>
                  <p>{error ?? "Something went wrong."}</p>
                  <div className="wtv-end-actions">
                    <button type="button" className="wtv-btn wtv-btn-primary" onClick={() => void close()}>← Back to the article</button>
                    {canSave && (
                      <button type="button" className="wtv-btn" onClick={() => void download()} disabled={saving}>⬇ Download what aired</button>
                    )}
                  </div>
                </div>
              </div>
            )}
            {live && soundBlocked && (
              <button type="button" className="wtv-unmute" onClick={toggleSound}>🔊 Tap for sound</button>
            )}
          </div>
          <div className="wtv-top">
            {/* The same picker as on the article's bar. On a narrower screen it is the switch beside the volume. */}
            <label className="wtv-vibe" title={styleTitle}>
              <span className="wtv-sr">Show style</span>
              {stylePicker}
            </label>
            {props.languagePicker}
            <form className="wtv-search" action="/w/index.php" method="get" role="search">
              <Icon name="search" size={19} />
              <input ref={searchRef} name="search" type="search" placeholder="Search Wiki" aria-label="Search Wikipedia" autoComplete="off" />
              {page.lang !== "en" && <input type="hidden" name="lang" value={page.lang} />}
              <kbd className="wtv-kbd" aria-hidden="true">⌘K</kbd>
            </form>
            {!guideOpen && (
              <button
                type="button"
                className="wtv-round wtv-top-guide"
                onClick={() => setGuideOpen(true)}
                title="Control room: every chapter's prompt, the script and the log"
                aria-label="Show the control room"
              >
                <Icon name="panelOpen" size={21} />
              </button>
            )}
          </div>
        </div>
        <div className={`wtv-tv-controls${stripOpen ? "" : " wtv-strip-off"}`}>
          {plan && live && (
            <FilmStrip
              id={page.slug}
              titles={plan.chapters.map((c) => c.title)}
              notes={plan.chapters.map((c) => c.line)}
              states={states}
              stills={plan.chapters.map((c, i) => frames[i] ?? (c.pictureSrc ? `/api/image?src=${encodeURIComponent(c.pictureSrc)}` : null))}
              clock={clock}
              next={plan.next ? { part: page.part + 1, teaser: plan.next, go: props.onNextPart } : null}
              onOpen={openChapter}
            />
          )}
          <div className="wtv-transport">
            <div className="wtv-transport-left">
              <span className="wtv-timecode">
                {plan ? <ProgramTime clock={phase === "ended" ? { chapter: total - 1, startedAt: 0, done: true, seconds: 0, before: startOf(plan.chapters, total) } : clock} total={startOf(plan.chapters, total)} /> : <span className="wtv-time"><b>00:00</b></span>}
              </span>
              <Volume audio={props.audio} muted={muted} blocked={soundBlocked} disabled={!live} onMuted={setMuted} onToggle={toggleSound} />
              {/* The show style, and a switch: the chapters not filmed yet are told in the new one. */}
              <label className={`wtv-style${serious ? " wtv-style-off" : ""}`} title={styleTitle}>
                <span className="wtv-sr">Show style</span>
                <span aria-hidden="true">{VIBES[vibe].emoji}</span>
                <span className="wtv-style-name" aria-hidden="true">{serious ? "Played straight" : VIBES[vibe].label}</span>
                {stylePicker}
              </label>
            </div>
            <div className="wtv-transport-mid">
              <button
                type="button"
                className="wtv-key wtv-key-round wtv-key-read"
                onClick={() => props.onMode(mode === "pip" ? "theater" : "pip", lastScroll.current)}
                disabled={mode !== "pip" && mode !== "theater"}
                title={mode === "pip" ? "Back to the big screen (P)" : "Read along with the article (P)"}
                aria-label={mode === "pip" ? "Back to the big screen" : "Read along with the article"}
              >
                <Icon name={mode === "pip" ? "theater" : "read"} size={22} />
              </button>
              <button
                type="button"
                className="wtv-key-main"
                onClick={paused ? play : pause}
                disabled={!live || onAir === null || !canPause}
                title={paused ? "Play (space)" : "Pause (space)"}
                aria-label={paused ? "Play" : "Pause"}
              >
                <Icon name={paused ? "play" : "pause"} size={24} />
              </button>
              <button type="button" className="wtv-key wtv-key-round" disabled={!live || readyCount === 0 || skipping} onClick={skip} title="Skip to the next chapter" aria-label="Skip to the next chapter">
                <Icon name="next" size={22} />
              </button>
            </div>
            <div className="wtv-transport-right">
              <button type="button" className={`wtv-key wtv-key-cc${captions ? " on" : ""}`} onClick={() => setCaptions((c) => !c)} title="Captions" aria-pressed={captions}>
                <span>CC</span>
              </button>
              <button
                type="button"
                className="wtv-key wtv-key-save"
                onClick={() => void download()}
                disabled={!canSave || saving}
                title={canSave ? "Download the episode" : "Download the episode (ready when it ends)"}
                aria-label="Download the episode"
              >
                <Icon name="download" size={24} />
              </button>
              {canFullscreen && (
                <button type="button" className="wtv-key wtv-key-full" onClick={toggleFullscreen} title={fullscreen ? "Leave full screen" : "Full screen"} aria-label={fullscreen ? "Leave full screen" : "Full screen"}>
                  <Icon name={fullscreen ? "windowed" : "fullscreen"} size={24} />
                </button>
              )}
              <button type="button" className="wtv-key wtv-key-close" onClick={() => void close()} title="Turn off (Esc)" aria-label="Turn off">
                <Icon name="close" size={24} />
              </button>
            </div>
          </div>
        </div>
      </div>
      {sharing && canSave && recorder.current && plan && (
        <SharePanel
          info={{ show: plan.show, title: page.title, url: watchUrl(page, vibe), extension: recorder.current.extension }}
          file={episodeFile}
          onDownload={download}
          onClose={() => setSharing(false)}
        />
      )}
    </>
  );
}

/**
 * The control room's log. It lives outside React state, so a new line redraws
 * the log and nothing else: the episode writes several lines per chapter.
 */
function createLog() {
  let lines: string[] = [];
  const listeners = new Set<() => void>();
  return {
    add(line: string) {
      lines = [`${new Date().toLocaleTimeString()}  ${line}`, ...lines].slice(0, 120);
      listeners.forEach((tell) => tell());
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    lines: () => lines,
  };
}

function ControlRoomLog({ log }: { log: ReturnType<typeof createLog> }) {
  const lines = useSyncExternalStore(log.subscribe, log.lines);
  return <pre>{lines.join("\n") || "Nothing yet."}</pre>;
}

/** The volume fader. It keeps its own level, so dragging it redraws the fader and not the whole episode. */
function Volume({ audio, muted, blocked, disabled, onMuted, onToggle }: { audio: HTMLAudioElement; muted: boolean; blocked: boolean; disabled: boolean; onMuted: (muted: boolean) => void; onToggle: () => void }) {
  const [level, setLevel] = useState(() => audio.volume);
  const shown = muted || blocked ? 0 : level;
  // Muted by dragging the fader to nothing: the key brings the sound back at a level you can hear.
  const toggle = () => (!blocked && audio.muted && level === 0 ? change(0.6) : onToggle());
  const silent = shown === 0;
  function change(v: number) {
    setLevel(v);
    audio.volume = v;
    if (audio.muted !== (v === 0)) {
      audio.muted = v === 0;
      onMuted(audio.muted);
    }
  }
  return (
    <div className="wtv-volume">
      <button type="button" className={`wtv-key wtv-key-mute${blocked ? " wtv-key-call" : ""}`} onClick={toggle} disabled={disabled} title={blocked ? "Tap for sound" : silent ? "Sound on" : "Sound off"} aria-label={silent ? "Turn the sound on" : "Turn the sound off"}>
        <Icon name={silent ? "muted" : "sound"} size={24} />
      </button>
      <input
        type="range"
        min={0}
        max={1}
        step={0.05}
        value={shown}
        onChange={(e) => change(Number(e.target.value))}
        aria-label="Volume"
        title="Volume"
        style={{ "--wtv-level": `${shown * 100}%` } as React.CSSProperties}
      />
    </div>
  );
}

const STATE_LABEL: Record<ChapterState, string> = {
  waiting: "up next",
  writing: "✍️ scripting",
  building: "🎬 filming",
  ready: "✅ in the can",
  onair: "on air",
  aired: "aired",
  failed: "😵 lost reel",
};

/** Music for the plain prompt: none where the plan leaves the scene to its own sounds. */
function fallbackMusic(c: PlannedChapter): string {
  const silent: (MusicCue | undefined)[] = ["none", "in-scene"];
  if (silent.includes(c.music)) return "N/A";
  return c.dark
    ? "The theme music's instruments, named above, play slow sustained notes from the first second to the last, beneath the voice."
    : "The theme music's instruments, named above, play steadily at the theme's tempo from the first second to the last, beneath the voice.";
}

/** The prompt as sent, with a note of anything else the clip was given. */
function describeSent(params: Record<string, unknown>): string {
  const notes: string[] = [`${params.seconds} seconds`];
  const refs = Array.isArray(params.reference_images) ? params.reference_images.length : 0;
  if (refs) notes.push(`${refs} reference picture${refs > 1 ? "s" : ""}`);
  if (params.continue_from_clip_id) notes.push("continues the previous clip");
  return `${String(params.prompt)}\n\n(${notes.join(", ")})`;
}

/** A plain prompt for when the director is unavailable. */
function fallbackPrompt(c: PlannedChapter, p: Plan, format: ClipFormat, lang: string): string {
  const line = spokenLine({ line: c.line, voice: p.voice ?? "", onScreen: c.host, subject: format.kind === "ref2va" && Boolean(format.host) && c.host, lang });
  if (format.kind === "t2va") {
    return `integrated_multimodal_description:\n[Shot 1] ${musicBed(fallbackMusic(c))}${line} The line starts in the first second of the shot, with no silent lead-in, and is heard over the whole of the action: ${c.beat} ${p.bible} Slow push in. No on-screen text.\n\noverall_soundscape:\nAmbient sound of the scene under the narration.\n\nnon_diegetic_music:\n${fallbackMusic(c)}`;
  }
  const article = format.pictures > (format.host ? 1 : 0) ? (format.host ? 2 : 1) : 0;
  const subjects = [
    format.host ? "<Subject 1> is the host from <Picture 1>, retaining their face, hair and clothes exactly." : "",
    article ? `<Subject ${article}> is the subject from <Picture ${article}>, retaining its appearance.` : "",
    format.tail ? `<Video ${format.tail}> is the previous clip; this clip continues directly from its final moments.` : "",
  ]
    .filter(Boolean)
    .join("\n");
  return `subject_definitions:\n${subjects}\n\nsummary:\n${format.tail ? "[video continuation]" : "[reference generation]"} ${c.title}.\n\nretention_analysis:\n${format.host ? "<Subject 1>: fully_preserved - the same host as in every other clip.\n" : ""}${article ? `<Subject ${article}>: fully_preserved - retain the defined appearance.\n` : ""}${format.tail ? `<Video ${format.tail}>: continue its final moment.` : ""}\n\ndetailed_description:\n[Shot 1] ${musicBed(fallbackMusic(c))}${line} The line starts in the first second of the shot, with no silent lead-in, and is heard over the whole of the action: ${c.beat} ${p.bible} Slow push in. No on-screen text.\n\noverall_soundscape:\nAmbient sound of the scene under the narration.\n\nnon_diegetic_music:\n${fallbackMusic(c)}`;
}
