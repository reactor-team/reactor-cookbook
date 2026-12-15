import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { PikaH3FlexMainVideoView, PikaH3FlexProvider, usePikaH3Flex, usePikaH3FlexMessage, usePikaH3FlexTrack } from "@reactor-models/pika-h3-flex";
import { applyScript, assemblePrompt, clipSeconds, type ScriptEdit, type ClipFormat, type MusicCue, type PageData, type PlanResponse, type PlannedChapter, type Vibe } from "../shared/show";
import { Static } from "./Static";
import { MakeYourOwn, PoweredBy } from "./PoweredBy";
import { Icon, type IconName } from "./icons";
import { FilmStrip, Narration, ProgramTime, holdClock, resumeClock, timecode, type Clock, type StripState as ChapterState } from "./Player";
import { crtOff, crtOn, flip, glide, highlightSection } from "./transitions";
import { HostCatcher, type HostCrop } from "./host";
import { EpisodeRecorder } from "./recorder";
import { Timeshift } from "./timeshift";
import { ShareLink, sharesVideo, watchUrl } from "./Share";
import { closingBy, takeClosingBy, track, type ClosedBy } from "./analytics";
import { untilStill } from "./signoff";
import { Topics } from "./Topics";
import { ask, askPlan, clipFormat, directorBody, scriptBody, type ShotAnswer } from "./prefetch";
import { relatedArticle, watchHref, type Article } from "./upnext";

import { forgetKey, Refused, reportBusy, status as siteStatus, type Refusal } from "./access";
import { BusyCard, KeyCard } from "./Gate";

import { ACCESS, APP, EPISODE } from "../shared/config";

// Pacing lives in src/shared/config.ts (EPISODE).
const CLIPS_AHEAD = EPISODE.clipsAhead;
/**
 * The control room (every chapter's prompt to the video model, the script, the log) is a tool for
 * whoever works on the app: it is there under `npm run dev`, opened from the menu, and not in a
 * deployed build, where the TV has the whole stage.
 */
const CONTROL_ROOM = import.meta.env.DEV;
/** When chapter `i` starts, in seconds of programme: the lengths of the clips before it. */
const startOf = (chapters: { line: string }[], i: number) => chapters.slice(0, i).reduce((s, c) => s + clipSeconds(c.line), 0);
/** How long chapter 2 waits for the script editor before keeping the planner's script. */
const SCRIPT_WAIT_MS = 12000;
/** How long after a freshly written plan comes the episode asks for the script edit the Worker began with it. */
const EDIT_HEAD_START_MS = 4000;
const RECENT_PROMPTS = EPISODE.recentPrompts;
/**
 * How long the TV waits at the end of a part for the viewer to say whether to go on (see takeBreak()). The
 * video session stays open meanwhile, so Continue only has to send the next chapter's prompt. An open session
 * holds a GPU that another viewer may be waiting for, so after this it closes, and Continue starts the next
 * part in a new one. Keep it short: every episode ends on this break, and most viewers have left by then.
 */
const BREAK_WAIT_MS = 30_000;
/** How many prints are drawn at once (developStills): enough to finish a part's strip well inside its first clip, few enough to leave the connections free. */
const STILLS_AT_ONCE = 2;

type Plan = PlanResponse["plan"];
type Model = ReturnType<typeof usePikaH3Flex>;
type FileRef = Awaited<ReturnType<Model["uploadFile"]>>;
/** A chapter scripted and ready to send: its prompt and what goes with it, and the plan of the part it is in. */
type Prepared = { index: number; plan: Plan; chapter: PlannedChapter; format: ClipFormat; text: string; picture: string | null; from: string | null; host: FileRef | null };
/**
 * One part of the article's series, as this broadcast plays it: its plan (with the script editor's
 * pass) and where its chapters start in the running order. The parts play one after another in the
 * same video session, so the programme runs on from one into the next without a break.
 */
/**
 * A run of chapters planned together: part `n` of `article`. The article's later parts join on in the same
 * session, and after its last part a related article does, as a programme of its own (joinNext).
 */
type Part = { n: number; plan: Plan; start: number; article: Article; serious: boolean };
export type Mode = "opening" | "theater" | "pip" | "closing";
export type OnAir = { show: string; chapter: number; total: number; title: string } | null;

const TAP_HINT_KEY = "wtv_tap_hint_seen";
/**
 * The picture takes the screen's shape: a phone or a tablet held upright asks the model for a 9:16
 * picture, which fills its screen; anything wider, or held sideways, gets 16:9 edge to edge.
 */
const UPRIGHT = "(max-width: 1000px) and (orientation: portrait)";

const JOKES = [
  "Reading every citation so you don't have to",
  "Adding [citation needed] to the script",
  "Hiring an over-qualified narrator",
  "Building a set out of infoboxes",
  "Teaching the GPUs to read",
  "Disambiguating",
];

/** Reactor had no GPU free when the session was opened (429), which a later try may get. */
const noGpu = (e: unknown): boolean => (e as { code?: string } | null)?.code === "RATE_LIMITED" || (e as { status?: number } | null)?.status === 429;
const sleep = (ms: number) => new Promise((go) => setTimeout(go, ms));

function Episode(props: {
  page: PageData;
  /** This episode's session token: the same answer the video session gets (see tokenSource() in access.ts). */
  jwt: () => Promise<string>;
  /**
   * Start this episode again: after no GPU was free, or once the viewer has added their own Reactor key.
   * `sameToken`: no session was made with this episode's token, so the next try uses it again and does
   * not count as another of today's free episodes.
   */
  onRetry: (sameToken?: boolean) => void;
  /** The page's shared audio element, unlocked during the Watch tap. */
  audio: HTMLAudioElement;
  vibe: Vibe;
  /** The viewer picked another show style on the TV. */
  onVibe: (vibe: Vibe) => void;
  mode: Mode;
  /** Start part `n` of the article as a new episode, in this one's place: the strip's last note skips to it. */
  onNextPart: (n: number) => void;
  /** The page's language picker, shown beside the show style: picking a language starts the episode again in it. */
  languagePicker: React.ReactNode;
  /** The same picker's bare select, for the TV's menu. */
  languageSelect: React.ReactNode;
  onAir: (info: OnAir) => void;
  /** The last clip has played out: the end card is up. */
  onEnded: () => void;
  onMode: (mode: "theater" | "pip", scrollTo: number | null) => void;
  onClose: (scrollTo: number | null) => void;
  screenRef: (el: HTMLDivElement | null) => void;
}) {
  const { page, vibe, mode } = props;
  /** The show styles' names and emoji, from the page (their instructions stay on the server). */
  const VIBES = page.styles;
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
  // Played straight only because the style is a children's show and this topic isn't for children.
  const [plain, setPlain] = useState(false);
  const seriousRef = useRef(false);
  const [states, setStates] = useState<ChapterState[]>([]);
  // What was actually sent to the video model for each chapter, shown in the guide.
  const [sent, setSent] = useState<Record<number, string>>({});
  const [onAir, setOnAir] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  // No episode could start, for a reason the TV has a screen for: every GPU is busy (`wait` seconds
  // before another try), or the viewer needs their own Reactor key (see Gate.tsx).
  const [trouble, setTrouble] = useState<{ kind: Refusal; wait: number; sameToken?: boolean } | null>(null);
  const refused = useRef(false);
  /** A line under the tuning steps while a GPU is slow to come. */
  const [notice, setNotice] = useState<string | null>(null);
  /** The viewer's episodes run on their own Reactor key. */
  const [ownKey, setOwnKey] = useState(false);
  const ownKeyRef = useRef(false);
  ownKeyRef.current = ownKey;
  useEffect(() => {
    let live = true;
    void siteStatus().then((s) => {
      if (!live || !s) return;
      setOwnKey(s.ownKey);
      // Known before Watch was pressed: say it while the TV tunes in, not only when it fails.
      if (s.busy) setNotice((n) => n ?? "Lots of people are watching right now. This may take a little longer.");
    });
    return () => {
      live = false;
    };
  }, []);
  const [soundBlocked, setSoundBlocked] = useState(false);
  const soundBlockedRef = useRef(false);
  soundBlockedRef.current = soundBlocked;
  const [muted, setMuted] = useState(false);
  const [captions, setCaptions] = useState(true);
  const [joke, setJoke] = useState(0);
  const [waitingForReel, setWaitingForReel] = useState(false);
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
  // The episode as a file, recorded while it plays (see recorder.ts).
  // Each part is recorded on its own, and closed into a file when it ends: a browser's MP4 writer gives the
  // file only once recording stops, and the episode stops only between parts (see closeRecording()).
  const recorder = useRef<EpisodeRecorder | null>(null);
  const [recordings, setRecordings] = useState<{ file: File; extension: EpisodeRecorder["extension"]; label: string }[]>([]);
  const recordingsRef = useRef(recordings);
  recordingsRef.current = recordings;
  const [saving, setSaving] = useState(false);
  const readyRef = useRef(0);

  /** The running order: every part joined on so far, end to end (see Part). */
  const planRef = useRef<Plan | null>(null);
  const parts = useRef<Part[]>([]);
  // The next part being joined on: which part it follows, and whether it was.
  const joining = useRef<{ after: number; done: Promise<boolean> } | null>(null);
  const joinPending = useRef(false);
  // The article the channel would go on to next, for the end card.
  const [nextUp, setNextUp] = useState<Article | null>(null);
  /**
   * How many parts of the running order the viewer has said yes to: the first, and one more for each
   * Continue. A part after those is planned and its first chapter scripted, but nothing of it is filmed
   * until the viewer says to go on, at the break the TV takes when the part before it ends.
   */
  const approved = useRef(1);
  const [onBreak, setOnBreak] = useState(false);
  const onBreakRef = useRef(false);
  const breakTimer = useRef(0);
  /** Where the part whose host is being looked for starts in the running order. */
  const hostFor = useRef(0);
  /** The last part joined on: the strip's last note and the end card are about what comes after it. */
  const [lastPart, setLastPart] = useState(page.part);
  const nextIndex = useRef(0);
  const tip = useRef<string | null>(null);
  const built = useRef(new Set<string>());
  const chapterOf = useRef(new Map<string, number>());
  const queuedAt = useRef(new Map<string, number>());
  const recent = useRef<string[]>([]);
  // The production line (see produce): the clips sent that have not started yet, and its wait for something to change.
  const queued = useRef(new Set<string>());
  const waiting = useRef(new Set<() => void>());
  /** The script editor's pass over the plan; chapter 2 on waits for it (see editScript). */
  const scripted = useRef<Promise<ScriptEdit | null> | null>(null);
  const uploads = useRef(new Map<string, FileRef>());
  // The host's face, caught from their first clips and sent with their later ones (see host.ts).
  const hostCatcher = useRef<HostCatcher | null>(null);
  const hostRef = useRef<{ ref: FileRef; clarity: number } | null>(null);
  const [hostThumb, setHostThumb] = useState<string | null>(null);
  // The player: where the broadcast is, a frame from each chapter that has aired, and the viewer's settings.
  const [clock, setClock] = useState<Clock | null>(null);
  const [frames, setFrames] = useState<Record<number, string>>({});
  // Each print's picture, drawn from its chapter's beat once the first picture is on air (see developStills),
  // and the picture each print first showed: a print keeps it, so nothing on the strip changes under the viewer.
  const [stills, setStills] = useState<Record<string, string>>({});
  const stillsAsked = useRef(new Set<string>());
  // Opens when the first picture is on air: until then the prints wait, so they take nothing from chapter 1.
  const [firstPicture] = useState(() => {
    let open = () => {};
    const shown = new Promise<void>((resolve) => (open = resolve));
    return { shown, open };
  });
  const printed = useRef(new Map<string, string>());
  // The control room (every chapter's prompt, the script, the log) starts put away: a drawer
  // on wide screens, a list under the picture on narrower ones. A key opens it on both.
  const [guideOpen, setGuideOpen] = useState(false);
  // The control room shows the chapters, or behind its "i" key the script, the log and the credits.
  const [guideAbout, setGuideAbout] = useState(false);
  // Upright on a phone or tablet, a tap on the picture puts the chapter prints away, and a second tap brings them back.
  const [stripOpen, setStripOpen] = useState(true);
  // That is said once, as the episode starts.
  const [tapHint, setTapHint] = useState(false);
  // A phone or tablet held upright asks the model for a 9:16 picture, which fills its screen (UPRIGHT). The
  // picture's shape is fixed before the first clip is queued, so turning the device later does not change it.
  const [tall, setTall] = useState(() => matchMedia(UPRIGHT).matches);
  const shaped = useRef(!tall);
  const tallRef = useRef(tall);
  tallRef.current = tall;
  const [fullscreen, setFullscreen] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const chaptersRef = useRef<HTMLOListElement>(null);
  /** Clips the model has been sent that have not finished or failed. With every chapter sent and none left here, the episode is over. */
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

  // How far the viewer got, for the event sent when the TV is turned off or the page is left.
  const closing = useRef(false);
  const watched = useRef({});
  /** The TV has gone off: say so once, and why (see episode_closed in analytics.ts). */
  const closedSent = useRef(false);
  function sendClosed(by: ClosedBy, leaving = false) {
    if (closedSent.current) return;
    closedSent.current = true;
    track("episode_closed", { by, ...watched.current }, leaving);
  }
  // A link pressed with the TV on takes the viewer to another page: note which kind, for the event sent as the page goes.
  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      const a = e.target instanceof Element ? e.target.closest<HTMLAnchorElement>("a[href]") : null;
      if (!a || a.target === "_blank" || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
      const to = new URL(a.href, location.href);
      // Another site opens in this tab like any address typed in; a link to a section of this page goes nowhere.
      if (to.origin !== location.origin || (to.pathname === location.pathname && to.search === location.search)) return;
      // The article is in #wtv-page (read-along); every other link is on the TV: a topic, the next article.
      closingBy(a.closest("#wtv-page") ? "link" : "next_episode");
    };
    document.addEventListener("click", onClick, true);
    return () => document.removeEventListener("click", onClick, true);
  }, []);
  watched.current = { on_air: pictureAt.current !== null, chapters_aired: states.filter((s) => s === "aired" || s === "onair").length, chapters: plan?.chapters.length, seconds: secondsSince(pictureAt.current), ended: phase === "ended" };

  // Start at once: plan the episode and open the Reactor session in parallel.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void (async () => {
      // Usually asked for already, when the page landed (see prefetch.ts): this gets that answer.
      const t0 = performance.now();
      let editReady = 0;
      const planning = askPlan(page, vibe, page.part).then(({ ok, data, at }) => {
        if (!ok || !data.plan) throw new Error(data.error ?? "The showrunner failed.");
        const waited = ((performance.now() - t0) / 1000).toFixed(1);
        say(`plan (${((data.ms ?? 0) / 1000).toFixed(1)}s${data.cached ? ", from the cache" : ""}, ready ${waited}s after Watch): ${data.plan.show}, ${data.plan.chapters.length} chapters${data.serious ? ", played straight" : ""}`);
        seriousRef.current = Boolean(data.serious);
        setSerious(Boolean(data.serious));
        setPlain(Boolean(data.plain));
        editReady = data.cached ? 0 : at + EDIT_HEAD_START_MS;
        return data.plan;
      });
      // A token that is refused (no free episodes left, Reactor turning sessions away) is shown at
      // once, not when the plan is written.
      const connecting = openSession();
      connecting.catch(refuse);
      try {
        step("Pitching the episode");
        const p = await planning;
        if (refused.current) return;
        parts.current = [{ n: page.part, plan: p, start: 0, article: { slug: page.slug, title: page.title }, serious: Boolean(seriousRef.current) }];
        planRef.current = p;
        // The Worker started the edit as it finished this plan (about 5 s on DeepSeek). For a plan just
        // written, asking at once would start a second one; chapter 2 isn't scripted before then anyway.
        scripted.current = new Promise((go) => setTimeout(go, Math.max(0, editReady - performance.now()))).then(() => editScript(p));
        castHost(p);
        void developStills(p.chapters);
        setPlan(p);
        setStates(p.chapters.map(() => "waiting"));
        // Chapter 1 is scripted while the session opens: its director needs the plan, not the GPUs.
        void produce();
        step("Warming up the GPUs");
        await connecting;
        step(`Filming “${p.chapters[0]?.title ?? "chapter 1"}”`);
        setPhase("live");
      } catch (e) {
        refuse(e);
      }
    })();
    const leave = () => {
      // The tab was closed, or the viewer went to another page, with the TV on: say how far they got.
      sendClosed(takeClosingBy() ?? "left_page", true);
      void latest.current.model.disconnect();
    };
    window.addEventListener("pagehide", leave);
    return () => {
      hostCatcher.current?.stop();
      unmounted.current = true;
      // Started again in this one's place (another style, the next part, another try): App.tsx said which.
      sendClosed(takeClosingBy() ?? "off_key");
      for (const url of Object.values(stillsRef.current)) URL.revokeObjectURL(url);
      nudge();
      recorder.current?.dispose();
      window.removeEventListener("pagehide", leave);
      void latest.current.model.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /**
   * Get the token, then open the video session. With no GPU free, Reactor answers 429: wait and ask
   * again, a few times (ACCESS.retrySeconds), with the same token, since no session was made with it.
   */
  const triedSession = useRef(false);
  /** The wait for a GPU was given up: a session may have been made with the token by then. */
  const gaveUp = useRef(false);
  async function openSession(): Promise<void> {
    await props.jwt();
    const waits: number[] = [...ACCESS.retrySeconds];
    for (;;) {
      triedSession.current = true;
      let giveUp: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          latest.current.model.connect(),
          new Promise<never>((_, reject) => (giveUp = setTimeout(() => {
            gaveUp.current = true;
            reject(new Refused("No GPU came in time.", "busy"));
          }, ACCESS.giveUpSeconds * 1000))),
        ]);
        return;
      } catch (e) {
        const wait = waits.shift();
        if (unmounted.current || !noGpu(e) || wait === undefined) throw e;
        // Other pages say the site is busy from now on.
        if (waits.length === ACCESS.retrySeconds.length - 1) reportBusy();
        const seconds = Math.max(wait, Math.ceil(((e as { retry_after_ms?: number }).retry_after_ms ?? 0) / 1000));
        say(`no GPU free: asking again in ${seconds} s`);
        setNotice(`Every camera is busy: lots of people are watching. Trying again in ${seconds} seconds.`);
        await sleep(seconds * 1000);
        if (unmounted.current || refused.current) throw e;
        setNotice("Every camera is busy: lots of people are watching. Trying again now.");
      } finally {
        clearTimeout(giveUp);
      }
    }
  }

  /** No episode: say why on the screen, with the way on when there is one (a wait, or the viewer's own key). */
  function refuse(e: unknown) {
    if (refused.current || unmounted.current) return;
    refused.current = true;
    const paying = (e as { status?: number } | null)?.status === 402;
    const kind: Refusal | undefined = e instanceof Refused ? e.code : noGpu(e) ? "busy" : paying && ownKeyRef.current ? "funds" : undefined;
    const message = paying && !kind ? `${APP.station} is off the air for now. Try again later.` : e instanceof Error ? e.message : String(e);
    if (kind === "busy") {
      // A session that was asked for and never came. (When the Worker's own token call is refused, it notes that itself.)
      if (triedSession.current) reportBusy();
      const asked = e instanceof Refused ? (e.retryAfter ?? 0) : Math.ceil(((e as { retry_after_ms?: number }).retry_after_ms ?? 0) / 1000);
      // Turned away before a session was made: the token is still good, and Try again uses it.
      setTrouble({ kind, wait: Math.min(120, Math.max(15, asked)), sameToken: !gaveUp.current });
    } else if (kind) setTrouble({ kind, wait: 0 });
    if (triedSession.current) void latest.current.model.disconnect();
    setError(message);
    setPhase("error");
    track(kind ? "episode_refused" : "episode_failed", kind ? { reason: kind } : { message, stage: "starting" });
  }

  // A GPU usually comes in a few seconds. When it doesn't, say what the TV is waiting for.
  useEffect(() => {
    if (model.status === "ready") return setNotice(null);
    if (model.status !== "waiting") return;
    const t = setTimeout(() => setNotice("Lots of people are watching. Waiting for a free GPU…"), ACCESS.slowSeconds * 1000);
    return () => clearTimeout(t);
  }, [model.status]);

  useEffect(() => {
    if (model.status === "ready") {
      const m = latest.current.model;
      void m.setAutoplay({ enabled: true });
      // Hold the last frame instead of flashing black if the next reel is late.
      void m.setFlushOnClipEnd({ enabled: false });
      say("connected to Reactor");
      // The model answers on the call: nothing back means it refused, and the picture stays 16:9.
      if (!shaped.current)
        void m.setCanvas({ aspect: "9:16" }).then((reply) => {
          shaped.current = true;
          if (!reply) setTall(false);
          say(reply ? `picture ${reply.width}x${reply.height}` : "portrait refused: filming 16:9");
          nudge();
        });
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
      nudge();
    } else if (m.type === "clip_started") {
      const id = m.clip.clip_id;
      const i = chapterOf.current.get(id);
      airing.current = id;
      queued.current.delete(id);
      nudge();
      setWaitingForReel(false);
      setSteps((st) => st.map((x) => ({ ...x, done: true })));
      record();
      // Paused between chapters, and a clip started all the same: keep it for Play.
      if (pausedRef.current && !shift.current) startShift(id);
      // A part has started: its next part is planned now, so it is ready to play straight on.
      const lastJoined = parts.current[parts.current.length - 1];
      if (i !== undefined && lastJoined && i === lastJoined.start) void joinNext();
      if (pictureAt.current === null) {
        pictureAt.current = performance.now();
        firstPicture.open();
        track("episode_on_air", { seconds_to_picture: secondsSince(watchedAt.current), chapters: planRef.current?.chapters.length, serious: seriousRef.current });
      }
      if (i !== undefined) {
        const aired = planRef.current?.chapters ?? [];
        setClock({ chapter: i, startedAt: performance.now(), done: false, seconds: clipSeconds(aired[i]?.line ?? ""), before: startOf(aired, i) });
        // A frame for the chapter's print, unless another chapter is on air by then: the frame would be that one's.
        setTimeout(() => airing.current === id && grabFrame(i), 3000);
        const video = pictureEl.current?.querySelector("video");
        // Only the host of the programme being cast: the last chapters of the one before carry another face.
        if (planRef.current?.chapters[i]?.host && video && partOf(i).part.start === hostFor.current) hostCatcher.current?.watch(video);
        else hostCatcher.current?.stop();
        setOnAir((prev) => {
          if (prev === null && pictureEl.current) crtOn(pictureEl.current);
          return i;
        });
        setStates((all) => all.map((x, j) => (j === i ? "onair" : j < i && x !== "failed" ? "aired" : x)));
      }
      say(`on air  ch${(i ?? -1) + 1}`);
    } else if (m.type === "clip_finished" || m.type === "clip_stopped") {
      // Played to its end, or stopped (the model's stop answers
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
      queued.current.delete(id);
      // The next chapter continues from the last clip there is.
      if (tip.current === id) tip.current = m.clip.continue_from_clip_id ?? null;
      if (i !== undefined) setState(i, "failed");
      say(`FAILED  ch${(i ?? -1) + 1}: ${m.reason}`);
      wrapUp();
      nudge();
    }
  });

  /** A clip has been seen to its end. */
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
    if (onBreakRef.current) return true;
    // Every chapter the viewer has said yes to has played, and the next part waits for a yes: ask.
    if (pending.current.size === 0 && nextIndex.current >= gate()) {
      takeBreak();
      return true;
    }
    if (nextIndex.current < p.chapters.length || pending.current.size > 0) return false;
    // The article goes on in another part, or the channel goes on to another article: it plays straight on, once joined.
    if (joining.current?.after !== parts.current.length) void joinNext();
    if (joinPending.current) return false;
    over.current = true;
    void signOff();
    return true;
  }

  /** The first chapter of the first part the viewer hasn't said yes to; nothing from there on is filmed yet. */
  function gate(): number {
    return parts.current[approved.current]?.start ?? Infinity;
  }

  /**
   * The part has ended, and the next one is waiting for a yes: play out the last second of the clip, then
   * stop on the end card and ask. The video session stays open, the next part is already planned and its
   * first chapter scripted, so Continue only sends that chapter's prompt. The part's recording becomes a
   * file to download. Nobody answering in BREAK_WAIT_MS closes the session.
   */
  function takeBreak() {
    if (onBreakRef.current) return;
    onBreakRef.current = true;
    void (async () => {
      await untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current);
      if (unmounted.current || !onBreakRef.current) return;
      const ended = parts.current[approved.current - 1];
      say(`break   end of ${ended ? `"${ended.plan.show}", part ${ended.n}` : "the part"}: waiting for Continue`);
      track("part_ended", { part: ended?.n, vibe });
      hostCatcher.current?.stop();
      setWaitingForReel(false);
      setOnBreak(true);
      void closeRecording(ended);
      window.clearTimeout(breakTimer.current);
      breakTimer.current = window.setTimeout(breakOver, BREAK_WAIT_MS);
    })();
  }

  /** Nobody said to go on: close the session, which holds a GPU while it waits. Continue then starts a new one. */
  function breakOver() {
    if (!onBreakRef.current || unmounted.current || phaseRef.current !== "live") return;
    say(`break   no answer in ${BREAK_WAIT_MS / 1000} s: closing the session`);
    track("break_timed_out", { part: parts.current[approved.current - 1]?.n, vibe });
    over.current = true;
    setPhase("ended");
    latest.current.props.onAir(null);
    latest.current.props.onEnded();
    void latest.current.model.disconnect();
  }

  /**
   * Continue, at the break, in the session still open: the next part's first chapter, scripted and waiting,
   * is sent now. (Once the session has closed, the card starts the next part afresh instead.)
   */
  function goOn() {
    const next = parts.current[approved.current];
    if (!onBreakRef.current || phaseRef.current !== "live" || !next) return;
    window.clearTimeout(breakTimer.current);
    approved.current += 1;
    onBreakRef.current = false;
    setOnBreak(false);
    setWaitingForReel(true);
    say(`break   continue: ${next.n === 1 ? `"${next.article.title}"` : `part ${next.n}`}`);
    track("part_continued", { part: next.n, next_article: next.n === 1, vibe });
    nudge();
  }
  useEffect(() => () => window.clearTimeout(breakTimer.current), []);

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
    const { part } = partOf(onAir);
    latest.current.props.onAir({ show: part.plan.show, chapter: onAir + 1, total: p.chapters.length, title: c.title });
    // The page under the TV is the first article: a chapter of another one has no section on it.
    lastScroll.current = highlightSection(part.article.slug === page.slug ? c.heading : null, latest.current.props.mode === "pip");
    // Keep the chapter on air in view in the guide, a row's height from the top.
    const list = chaptersRef.current;
    const row = list?.children[onAir] as HTMLElement | undefined;
    if (list && row) list.scrollTo({ top: Math.max(0, row.offsetTop - list.offsetTop - row.offsetHeight), behavior: guideOpen ? "smooth" : "auto" });
  }, [onAir]);

  /** Something the production line may be waiting for has changed: let it look again. */
  function nudge() {
    const all = [...waiting.current];
    waiting.current.clear();
    all.forEach((look) => look());
  }
  /** Wait until `ready()` is true, looking again at every nudge. */
  async function until(ready: () => boolean) {
    while (!ready()) await new Promise<void>((look) => waiting.current.add(look));
  }
  // The line also waits for the TV to come on and the session to be ready, and stops when either goes.
  useEffect(nudge, [phase, model.status]);

  /**
   * The production line, from the plan's arrival to the last chapter sent. One
   * chapter at a time: script it (while earlier clips build), wait for room in
   * the queue and, for a continuation, for the clip it continues to be built,
   * then send it.
   */
  async function produce() {
    const stopped = () => unmounted.current || over.current || phaseRef.current === "error" || phaseRef.current === "ended";
    for (;;) {
      if (stopped()) return;
      if (nextIndex.current >= planRef.current!.chapters.length) {
        // Every chapter is sent. If the article has a next part, its chapters are joined on and filmed next.
        if (!(await joinNext())) return;
        continue;
      }
      const next = await prepare(nextIndex.current);
      // Scripted to continue a clip that has since failed (its prompt and format name that clip's tail):
      // script it again, from where things stand now.
      const stale = () => Boolean(next.from && lostReels.current.has(next.from));
      const room = () => phaseRef.current === "live" && latest.current.model.status === "ready" && shaped.current && queued.current.size < CLIPS_AHEAD;
      // A part the viewer hasn't said yes to waits here, scripted: Continue sends it (see takeBreak()).
      await until(() => stopped() || stale() || (room() && next.index < gate() && (!next.from || built.current.has(next.from))));
      if (stopped()) return;
      if (!stale()) await send(next);
    }
  }

  /**
   * The script editor's pass over the plan: the whole voiceover read against the shots and rewritten
   * as one script. The Worker starts it the moment the plan is ready (see followUp() in
   * src/worker/api.ts) and keeps it, so this usually finds it done. Chapter 1 keeps its place and line,
   * and never waits for it; chapter 2 waits at most SCRIPT_WAIT_MS, then keeps the planner's script.
   */
  async function editScript(
    p: PlanResponse["plan"],
    at: { n: number; article: Article; serious: boolean } = { n: page.part, article: { slug: page.slug, title: page.title }, serious: seriousRef.current },
  ): Promise<ScriptEdit | null> {
    const t0 = performance.now();
    try {
      const late = new Promise<never>((_, reject) => setTimeout(() => reject(new Error(`no edit after ${SCRIPT_WAIT_MS / 1000} s`)), SCRIPT_WAIT_MS));
      const { ok, status, data } = await Promise.race([
        ask<Partial<ScriptEdit> & { error?: string; cached?: boolean }>("/api/script", scriptBody({ title: at.article.title, lang: page.lang }, p, at.serious, vibe, at.n)),
        late,
      ]);
      if (!ok || !data.order || !data.lines) throw new Error(data.error ?? String(status));
      say(`script edited (${((performance.now() - t0) / 1000).toFixed(1)}s${data.cached ? ", from the cache" : ""}): order ${data.order.map((i) => i + 1).join(" ")}`);
      return { order: data.order, lines: data.lines };
    } catch (e) {
      say(`script editor: ${e instanceof Error ? e.message : e}; keeping the plan's script`);
      return null;
    }
  }

  /** Before chapter 2 is scripted, put the editor's running order and lines into the first part, once. */
  async function takeEditedScript() {
    const pending = scripted.current;
    if (!pending) return;
    scripted.current = null;
    const edit = await pending;
    const first = parts.current[0];
    if (!edit || !first || edit.order.length !== first.plan.chapters.length) return;
    const n = first.plan.chapters.length;
    parts.current = [{ ...first, plan: { ...first.plan, chapters: applyScript(first.plan.chapters, edit) } }, ...parts.current.slice(1)];
    const all = runningOrder();
    planRef.current = all;
    setPlan(all);
    // The next part may already be joined on: its chapters keep their states, after the first part's.
    setStates((s) => [...edit.order.map((i) => s[i] ?? "waiting"), ...s.slice(n)]);
  }

  /** The parts' chapters end to end: what the strip, the guide and the clock show. The show is the first part's. */
  function runningOrder(): Plan {
    const all = parts.current;
    return { ...all[0].plan, chapters: all.flatMap((p) => p.plan.chapters), next: all[all.length - 1].plan.next };
  }

  /** Chapter `index`'s number in its own article's programme: the channel's next article starts again at 1. */
  function chapterNumber(index: number): number {
    const { article } = partOf(index).part;
    return index - (parts.current.find((p) => p.article.slug === article.slug)?.start ?? 0) + 1;
  }

  /** The part that chapter `index` of the running order is in, and its place in that part. */
  function partOf(index: number): { part: Part; local: number } {
    let part = parts.current[0];
    for (const p of parts.current) if (p.start <= index) part = p;
    return { part, local: index - part.start };
  }

  /**
   * Join what comes next on to the end of the running order, in this session, so it plays straight on:
   * the article's next part, or after its last part a related article, as a programme of its own with
   * its own show, host and voice (upnext.ts). Its plan and the script editor's pass, then its chapters
   * after the last ones. Asked for as the part before it starts, so it is ready long before that part
   * ends; once per part. Nothing of it is filmed until the viewer says Continue at the break (see
   * takeBreak()); its first chapter is scripted meanwhile, so only its prompt is left to send.
   * Resolves false when nothing is joined: the episode then ends there.
   */
  function joinNext(): Promise<boolean> {
    const last = parts.current[parts.current.length - 1];
    if (!last) return Promise.resolve(false);
    const after = parts.current.length;
    if (joining.current?.after === after) return joining.current.done;
    joinPending.current = true;
    const t0 = performance.now();
    const done = (async () => {
      let article = last.article;
      let n = last.n + 1;
      if (!last.plan.next) {
        const seen = [page.title, ...parts.current.map((p) => p.article.title)];
        const next = await relatedArticle(page.lang, last.article.title, seen);
        if (unmounted.current || over.current || !next) return false;
        setNextUp(next);
        article = next;
        n = 1;
      }
      const { ok, data } = await askPlan({ slug: article.slug, lang: page.lang }, vibe, n);
      if (!ok || !data.plan?.chapters.length) {
        say(`${n === 1 ? `next   "${article.title}"` : `part ${n}`}: ${data.error ?? "no plan"}`);
        return false;
      }
      // Another article is another programme. Later parts keep the same show's name, look and voice.
      const fresh = n === 1;
      const serious = fresh ? Boolean(data.serious) : last.serious;
      const edit = await editScript(data.plan, { n, article, serious });
      if (unmounted.current || over.current) return false;
      const plan: Plan = {
        ...data.plan,
        ...(fresh ? {} : { show: last.plan.show, look: last.plan.look, voice: last.plan.voice }),
        chapters: edit ? applyScript(data.plan.chapters, edit) : data.plan.chapters,
      };
      parts.current = [...parts.current, { n, plan, start: planRef.current!.chapters.length, article, serious }];
      const all = runningOrder();
      planRef.current = all;
      setPlan(all);
      setStates((s) => [...s, ...plan.chapters.map((): ChapterState => "waiting")]);
      if (article.slug === page.slug) setLastPart(n);
      void developStills(plan.chapters);
      if (fresh) {
        say(`next   "${article.title}" joined on (${((performance.now() - t0) / 1000).toFixed(1)}s): ${plan.show}, ${plan.chapters.length} chapters, ready for Continue`);
        track("next_article_joined", { vibe, serious });
      } else {
        say(`part ${n} joined on (${((performance.now() - t0) / 1000).toFixed(1)}s): ${plan.chapters.length} more chapters, ready for Continue`);
        track("next_part_joined", { part: n, vibe });
      }
      return true;
    })()
      .catch(() => false)
      .then((ok) => {
        joinPending.current = false;
        // Joined after the part before it had already ended (a slow plan): the break can start now.
        wrapUp();
        nudge();
        return ok;
      });
    joining.current = { after, done };
    return done;
  }

  /** Script one chapter: the director's prompt, and what the clip is sent with. */
  async function prepare(index: number): Promise<Prepared> {
    if (index > 0) await takeEditedScript();
    // Each part is filmed from its own plan; a part starts on a cut.
    const { part, local } = partOf(index);
    const p = part.plan;
    const chapter = p.chapters[local];
    // A new programme starts with its own cast and no shots from the previous article.
    if (local === 0 && part.n === 1 && part.start > 0 && hostFor.current !== part.start) {
      recent.current = [];
      castHost(p, part.start);
    }
    setState(index, "writing");
    // A chapter that continues the same shot carries the last clip's tail; a cut starts fresh.
    const from = !chapter.cut && local > 0 ? tip.current : null;
    const pic = chapter.pictureSrc;
    // Once the host's face has been caught, every chapter that shows the host gets it as <Picture 1>.
    const host = chapter.host ? (hostRef.current?.ref ?? null) : null;
    const format = clipFormat(chapter, from, Boolean(host));
    const t0 = performance.now();
    let text = "";
    let kept = false;
    try {
      // Chapter 1's shot was usually asked for when the page landed (see prefetch.ts), in these same words.
      const { ok, status, data } = await ask<ShotAnswer>("/api/director", directorBody({ title: part.article.title, lang: page.lang }, p, part.serious, local, recent.current, format));
      kept = Boolean(data.cached);
      if (ok && data.prompt) text = data.prompt;
      else say(`director: ${data.error ?? status}; improvising`);
    } catch {
      say("director: request failed; improvising");
    }
    if (!text) text = fallbackPrompt(chapter, p, format, page.lang);
    say(`script  ch${index + 1} (${((performance.now() - t0) / 1000).toFixed(1)}s${kept ? ", from the cache" : ""}, ${format.kind}${from ? " +tail" : ""}${host ? " +host" : ""}${pic ? " +picture" : ""})`);
    return { index, plan: p, chapter, format, text, picture: pic, from, host };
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

  /** Start looking for the face of this plan's host, the host of the part that starts at `start`. */
  function castHost(p: Plan, start = 0) {
    hostFor.current = start;
    hostCatcher.current?.stop();
    const catcher: HostCatcher = new HostCatcher(p.bible.slice(0, 1500), (crop) => void keepHost(crop, catcher));
    hostCatcher.current = catcher;
    hostRef.current = null;
    setHostThumb(null);
  }

  const unmounted = useRef(false);

  const stillsRef = useRef(stills);
  stillsRef.current = stills;
  /**
   * Draw the prints for these chapters: a chapter with no article picture gets one drawn from its beat
   * (/api/still, about 1.5 s each). Nothing waits for them. They start only once the first picture is on
   * air, and STILLS_AT_ONCE at a time in chapter order, so they never hold up a clip's director, script or
   * picture upload (over HTTP/1.1 a page has six connections to its own site). Until its picture comes, a
   * thumbnail shows the chapter's text; a picture that can't be drawn leaves it that way.
   */
  async function developStills(chapters: PlannedChapter[]) {
    const todo = chapters.filter((c) => !c.pictureSrc && c.beat && !stillsAsked.current.has(c.beat));
    if (!todo.length) return;
    todo.forEach((c) => stillsAsked.current.add(c.beat));
    await firstPicture.shown;
    const t0 = performance.now();
    let next = 0;
    let drawn = 0;
    const draw = async () => {
      while (next < todo.length && !unmounted.current) {
        if (await drawStill(todo[next++])) drawn++;
      }
    };
    await Promise.all(Array.from({ length: Math.min(STILLS_AT_ONCE, todo.length) }, draw));
    if (!unmounted.current) say(`prints  ${drawn}/${todo.length} drawn (${((performance.now() - t0) / 1000).toFixed(1)}s, after the first picture)`);
  }

  /** Draw one chapter's print; true once its picture is on the strip. */
  async function drawStill(c: PlannedChapter): Promise<boolean> {
    try {
      const res = await fetch("/api/still", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ beat: c.beat }) });
      if (!res.ok || unmounted.current) return false;
      const url = URL.createObjectURL(await res.blob());
      if (unmounted.current) {
        URL.revokeObjectURL(url);
        return false;
      }
      setStills((s) => ({ ...s, [c.beat]: url }));
      return true;
    } catch {
      return false;
    }
  }

  /** A print's picture: the article's, else the one drawn for it, else a frame from its clip. Once shown, it stays. */
  function printStill(c: PlannedChapter, i: number): string | null {
    const kept = printed.current.get(c.beat);
    if (kept) return kept;
    const still = c.pictureSrc ? `/api/image?src=${encodeURIComponent(c.pictureSrc)}` : (stills[c.beat] ?? frames[i] ?? null);
    if (still) printed.current.set(c.beat, still);
    return still;
  }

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
    void closeRecording(parts.current[approved.current - 1]);
    // Unless the next part has already taken this episode's place: its session is closed by then.
    setTimeout(() => !unmounted.current && void latest.current.model.disconnect(), 1500);
  }

  /** Record from a part's first clip on; carry on after a wait for a late reel. Each part gets a recorder of its own. */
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
        say(`saving  recording the part as ${rec.extension}`);
      })
      .catch((e) => say(`saving  unavailable: ${e instanceof Error ? e.message : e}`))
      .finally(() => (startingRecorder.current = false));
  }

  /**
   * The part on the recorder is over: close its recording into a file, for Download and Share. If the
   * viewer goes on, the next part's first clip starts a new recorder (record()).
   */
  async function closeRecording(part?: Part) {
    const rec = recorder.current;
    recorder.current = null;
    if (!rec) return;
    const blob = await rec.file().catch(() => null);
    if (!blob || unmounted.current) return;
    // "Part 2" only for an article told in parts.
    const inParts = Boolean(part && (part.n > 1 || part.plan.next));
    const label = inParts ? `part ${part!.n}` : "the episode";
    const name = `${APP.name} - ${part?.plan.show ?? page.title}${inParts ? ` - Part ${part!.n}` : ""}`.replace(/[\\/:*?"<>|]+/g, "");
    setRecordings((all) => [...all, { file: new File([blob], `${name}.${rec.extension}`, { type: blob.type }), extension: rec.extension, label }]);
    say(`saving  ${label} is ready to download`);
  }

  /** The recording of the part that ended last, as a named file, or null if there isn't one. */
  async function episodeFile(): Promise<File | null> {
    const all = recordingsRef.current;
    return all[all.length - 1]?.file ?? null;
  }

  /** Save the recording to the device. True if the browser was handed a file. */
  async function download(): Promise<boolean> {
    if (!recordingsRef.current.length || saving) return false;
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

  // The episode lost the signal: close the part's recording so what aired can be downloaded.
  useEffect(() => {
    if (phase === "error") void closeRecording(parts.current[approved.current - 1]);
  }, [phase]);

  async function send(next: Prepared) {
    const m = latest.current.model;
    const { plan: p, chapter } = next;
    const t0 = performance.now();
    let params: Record<string, unknown> = { prompt: next.text, seconds: clipSeconds(chapter.line) };
    if (next.format.kind === "ref2va") {
      // The host first (<Picture 1>), then the article picture.
      const images: FileRef[] = next.host ? [next.host] : [];
      if (next.picture) {
        try {
          images.push(await upload(m, next.picture));
        } catch {
          say(`picture for ch${next.index + 1} failed to load`);
          // The director's prompt names that picture. Without it, the clip gets the plain prompt for what it still has.
          const left: ClipFormat = next.host || next.from ? { ...next.format, pictures: images.length } : { kind: "t2va" };
          params.prompt = fallbackPrompt(chapter, p, left, page.lang);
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
    let reply = await m.enqueue(params as Parameters<Model["enqueue"]>[0]).catch(() => undefined);
    if (!reply) {
      say(`enqueue refused for ch${next.index + 1}; retrying as a plain clip`);
      const plain = { prompt: fallbackPrompt(chapter, p, { kind: "t2va" }, page.lang), seconds: clipSeconds(chapter.line) };
      reply = await m.enqueue(plain).catch(() => undefined);
      params = plain;
    }
    const record = describeSent(params);
    setSent((s) => ({ ...s, [next.index]: record }));
    if (reply) {
      const id = reply.clip.clip_id;
      tip.current = id;
      pending.current.add(id);
      chapterOf.current.set(id, next.index);
      queuedAt.current.set(id, t0);
      recent.current = [...recent.current, String(params.prompt)].slice(-RECENT_PROMPTS);
      queued.current.add(id);
      setState(next.index, "building");
      say(`queued  ch${next.index + 1}`);
    } else {
      setState(next.index, "failed");
    }
    nextIndex.current = next.index + 1;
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
    if (!live || paused || !canPause || onAir === null || onBreakRef.current) return;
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
      const w = narrow ? Math.round(window.innerWidth * (tallRef.current ? 0.5 : 0.62)) : Math.min(420, Math.max(280, window.innerWidth * 0.32));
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
      // Typing in a field is never a shortcut, wherever the event says it came from.
      const typing = (el: unknown) => el instanceof Element && Boolean(el.closest("input, textarea, select, [contenteditable]"));
      if (typing(e.target) || typing(document.activeElement) || e.isComposing) return;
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

  async function close() {
    // Once, and only from a settled screen: a second Esc part-way would run the whole exit again.
    if (closing.current || (mode !== "theater" && mode !== "pip")) return;
    closing.current = true;
    sendClosed("off_key");
    if (pictureEl.current) {
      const off = crtOff(pictureEl.current);
      // In the theater the page starts back while the picture is still closing to a
      // line. Read-along has no page to bring back, so there the picture goes out in full.
      await (mode === "pip" ? off : Promise.race([off, new Promise((r) => setTimeout(r, 240))]));
    }
    props.onClose(lastScroll.current);
  }

  const chapter: PlannedChapter | null = onAir !== null && plan ? plan.chapters[onAir] : null;
  // The programme on air (the channel goes on from article to article), or the first one before anything airs.
  const airPart: Part | undefined = onAir !== null && parts.current.length ? partOf(onAir).part : parts.current[0];
  const airArticle = airPart?.article ?? { slug: page.slug, title: page.title };
  const onFirstArticle = airArticle.slug === page.slug;
  const total = plan?.chapters.length ?? 0;
  const airedCount = states.filter((s) => s === "aired").length;
  // A part's recording is a file once the part has ended: at the break, at the end, or when the signal went.
  const saved = recordings[recordings.length - 1];
  const canSave = Boolean(saved) && (onBreak || phase === "ended" || phase === "error");
  const shareVideo = canSave && sharesVideo(saved!.extension);
  const showTuning = phase === "tuning" || (phase === "live" && onAir === null && !waitingForReel);

  const live = phase === "live";
  const showingPrints = tall && live && onAir !== null;
  useEffect(() => {
    if (!showingPrints) return;
    try {
      if (localStorage.getItem(TAP_HINT_KEY)) return;
      localStorage.setItem(TAP_HINT_KEY, "1");
    } catch {
      return;
    }
    setTapHint(true);
    const t = setTimeout(() => setTapHint(false), 6000);
    return () => clearTimeout(t);
  }, [showingPrints]);
  // The article has another story to tell after the parts joined on so far. It is joined on in this
  // session as the part before it starts (joinNext); if that failed, or the session closed at a break,
  // the end card's Continue starts it as an episode of its own.
  const lastJoined = parts.current[parts.current.length - 1];
  const nextPart = Boolean(lastJoined?.plan.next && lastJoined.article.slug === page.slug);
  // At the break, or at the end: the part that has just ended, and the part waiting for Continue.
  const endedPart: Part | undefined = parts.current[Math.min(approved.current, parts.current.length) - 1] ?? airPart;
  const heldPart: Part | undefined = parts.current[approved.current];
  const showCard = phase === "ended" || (live && onBreak);
  const styleTitle = plain
    ? `${VIBES[vibe].label} is made for children, and this topic isn't one for them, so ${APP.name} tells it as a plain documentary. Pick another style to start the episode over in it.`
    : serious
      ? `This topic is serious, so ${APP.name} plays it straight whatever the style.`
      : `Show style: ${VIBES[vibe].label}. Pick another to start the episode over in that style.`;
  const stylePicker = (
    <select value={vibe} disabled={serious && !plain} onChange={(e) => props.onVibe(e.target.value as Vibe)}>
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
      <div className={`wtv-theater wtv-mode-${mode}${guideOpen ? "" : " wtv-guide-off"}${tall ? " wtv-tall" : ""}`}>
        <div className="wtv-stage">
          <div className="wtv-tv-slot" ref={slotRef} />
        </div>
        {CONTROL_ROOM && (
        <aside className={`wtv-guide${guideAbout ? " wtv-guide-about" : ""}`} aria-label="Episode guide" inert={!guideOpen}>
          <div className="wtv-guide-top">
            <h2>Control room</h2>
            <span className="wtv-guide-keys">
              <button
                type="button"
                className={`wtv-round${guideAbout ? " on" : ""}`}
                onClick={() => setGuideAbout((a) => !a)}
                title={guideAbout ? "Back to the chapters" : "The script, the log and the credits"}
                aria-label="The script, the log and the credits"
                aria-pressed={guideAbout}
              >
                <Icon name="info" size={19} />
              </button>
              <button type="button" className="wtv-round" onClick={() => setGuideOpen(false)} title="Hide the control room" aria-label="Hide the control room">
                <Icon name="panelClose" size={19} />
              </button>
            </span>
          </div>
          <div className="wtv-guide-head">
            <div className="wtv-guide-show">
              {hostThumb && <img className="wtv-host-thumb" src={hostThumb} alt="" title="The host's face, kept the same in every chapter" />}
              <span>{airPart?.plan.show ?? plan?.show ?? "Planning…"}</span>
            </div>
            <span className="wtv-guide-meta">
              {plan ? (
                <span className="wtv-meta-list">
                  <span>{airPart?.plan.format ?? plan.format}</span>
                  <span className="wtv-nowrap">{airedCount}/{total} aired</span>
                </span>
              ) : (
                `${VIBES[vibe].emoji} ${VIBES[vibe].label}`
              )}
              {serious && <span className="wtv-straight" title={plain ? styleTitle : `This topic is serious, so ${APP.name} ignores the show style and makes a respectful documentary.`}> · played straight</span>}
            </span>
          </div>
          {plan ? (
            <ol className="wtv-chapters" ref={chaptersRef}>
              {plan.chapters.map((c, i) => {
                const still = frames[i] ?? (c.pictureSrc ? `/api/image?src=${encodeURIComponent(c.pictureSrc)}` : (stills[c.beat] ?? null));
                const { part } = partOf(i);
                const number = String(chapterNumber(i)).padStart(2, "0");
                return (
                  <li key={i} className={`wtv-chapter wtv-${states[i]}`}>
                    {/* Where the channel goes on to another article: its name and its show, as a heading in the list. */}
                    {i > 0 && part.start === i && part.n === 1 && (
                      <div className="wtv-ch-article">
                        <span>Next on the channel</span>
                        <strong>{part.article.title}</strong>
                        <small>{part.plan.show}</small>
                      </div>
                    )}
                    {/* Open a chapter to read the prompt its clip was filmed from. */}
                    <details className="wtv-ch-details">
                      <summary className="wtv-ch-row" title="Show the prompt sent to the video model">
                        <span className="wtv-ch-num">{number}</span>
                        <span className="wtv-ch-still">
                          {still ? <img src={still} alt="" loading="lazy" /> : <span className="wtv-ch-still-blank" aria-hidden="true">{number}</span>}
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
                <p>{airPart?.plan.bible ?? plan.bible}</p>
              </details>
            )}
            <div className="wtv-log">
              <span className="wtv-log-label">Control room log</span>
              <ControlRoomLog log={log} />
            </div>
            <div className="wtv-guide-credit">
              <span>Filmed live with Pika H3 Flex on</span>
              <PoweredBy placement="guide" label={null} />
              <MakeYourOwn placement="guide" />
            </div>
          </div>
        </aside>
        )}
      </div>

      <div ref={tvRef} className={`wtv-tv wtv-mode-${mode}${paused ? " wtv-paused" : ""}${tall ? " wtv-tall" : ""}${stripOpen ? "" : " wtv-strip-hidden"}`}>
        {/* The TV's body: a light grey bezel around the picture, shaped like a CRT's screen. */}
        <div className="wtv-screen" ref={screenEl}>
          {/* Upright on a phone, a tap on the picture puts the prints away, and a second tap brings them back. */}
          <div
            className="wtv-picture"
            ref={(el) => {
              pictureEl.current = el;
              // The page shrinks into the picture itself, inside the bezel (pageIntoScreen in transitions.ts).
              props.screenRef(el);
            }}
            onClick={(e) => {
              if (!tall || (e.target as Element).closest("a, button")) return;
              setTapHint(false);
              setStripOpen((o) => !o);
            }}
          >
            {/* The view sets object-fit inline (contain), which letterboxes a frame that isn't quite the screen's shape. */}
            <PikaH3FlexMainVideoView className="wtv-video" muted videoObjectFit="cover" />
            {/* Paused: the frame the picture stopped on, then the recording of the rest of the clip (see timeshift.ts). */}
            <div className="wtv-hold" hidden={!holding} aria-hidden="true">
              <canvas ref={holdCanvas} />
              <video ref={holdEl} playsInline onPlaying={() => setClock((c) => resumeClock(c, performance.now()))} onWaiting={() => setClock((c) => holdClock(c, performance.now()))} />
            </div>
            {live && chapter && (
              <>
                <div className="wtv-shade" aria-hidden="true" />
                {/* At the picture's top left, the article's name as Wikipedia heads an article, and the chapter on air. */}
                <div className="wtv-now">
                  <h1 className="wtv-now-title">{airArticle.title}</h1>
                  <div className="wtv-now-from">From Wikipedia, the free encyclopedia</div>
                  <div className="wtv-now-kicker" key={`k-${onAir}`}>
                    <b>Chapter {String(chapterNumber(onAir!)).padStart(2, "0")}</b>
                    <span className="wtv-now-rule" aria-hidden="true" />
                    <span className="wtv-now-ch">{chapter.title}</span>
                  </div>
                </div>
                {/* Not while the next reel is coming: the line on screen is the one before, already said. */}
                {captions && !waitingForReel && <Narration key={`cc-${onAir}`} line={chapter.line} clock={clock} />}
                {(paused || waitingForReel) && (
                  <div className={`wtv-osd-wait${paused ? " wtv-osd-paused" : ""}`}>
                    {paused ? "Paused" : "Rolling the next reel…"}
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
                  <div className="wtv-progress" role="progressbar" aria-label="Tuning in"><i /></div>
                  <ul className="wtv-steps">
                    {steps.map((s, i) => (
                      <li key={i} className={s.done ? "done" : "doing"}>
                        <span className="wtv-step-mark">{s.done ? "✓" : <i className="wtv-step-ring" />}</span> {s.text}
                      </li>
                    ))}
                  </ul>
                  {notice ? <div className="wtv-joke wtv-notice" role="status">{notice}</div> : <div className="wtv-joke" key={joke}>{JOKES[joke]}…</div>}
                </div>
              </div>
            )}
            {showCard && endedPart && (
              <div className="wtv-overlay wtv-ended">
                {/* The signal ends the way it began: in snow, which settles to a faint hiss under the card. */}
                <Static />
                {/* One question first: go on, or not. Then the part to download, the way back, other things to watch, and sharing. */}
                <div className="wtv-end-card">
                  <div className="wtv-end-kicker">{endedPart.plan.next ? `End of part ${endedPart.n}` : heldPart || nextUp || joinPending.current ? "End of the episode" : "That\u2019s all for now"}</div>
                  <div className="wtv-end-title">{endedPart.plan.show}</div>
                  <p>
                    {endedPart.n > 1 || endedPart.plan.next ? `Part ${endedPart.n} of an episode` : "An episode"} about <b>{endedPart.article.title}</b>, from its Wikipedia article.
                    {heldPart ? ` Up next${heldPart.n === 1 ? `, ${heldPart.article.title}` : ""}: ${(heldPart.n > 1 && endedPart.plan.next) || heldPart.plan.hook}` : ""}
                  </p>
                  <div className="wtv-end-actions">
                    {live && onBreak && heldPart ? (
                      // Scripted and waiting in this session: only its first prompt is left to send.
                      <button type="button" className="wtv-btn wtv-btn-primary wtv-end-next" onClick={goOn} autoFocus>
                        <span aria-hidden="true">▶</span>
                        <span className="wtv-end-next-label">{heldPart.n === 1 ? `Watch next: ${heldPart.article.title}` : `Continue: part ${heldPart.n}`}</span>
                      </button>
                    ) : live && onBreak && joinPending.current ? (
                      <button type="button" className="wtv-btn wtv-btn-primary wtv-end-next" disabled>
                        <span className="wtv-end-next-label">Getting the next part ready…</span>
                      </button>
                    ) : heldPart && heldPart.n > 1 && heldPart.article.slug === page.slug ? (
                      // The session closed at the break: the part starts afresh, from its kept plan and shots.
                      <button type="button" className="wtv-btn wtv-btn-primary wtv-end-next" onClick={() => props.onNextPart(heldPart.n)}>
                        <span aria-hidden="true">▶</span>
                        <span className="wtv-end-next-label">Continue: part {heldPart.n}</span>
                      </button>
                    ) : heldPart ? (
                      <a className="wtv-btn wtv-btn-primary wtv-end-next" href={watchHref(heldPart.article, page.lang, vibe)} title={heldPart.article.title}>
                        <span aria-hidden="true">▶</span>
                        <span className="wtv-end-next-label">Watch next: {heldPart.article.title}</span>
                      </a>
                    ) : nextPart ? (
                      // The next part could not be planned in time: it starts as an episode of its own.
                      <button type="button" className="wtv-btn wtv-btn-primary wtv-end-next" onClick={() => props.onNextPart(lastPart + 1)}>
                        <span aria-hidden="true">▶</span>
                        <span className="wtv-end-next-label">Continue: part {lastPart + 1}</span>
                      </button>
                    ) : (
                      nextUp && (
                        <a className="wtv-btn wtv-btn-primary wtv-end-next" href={watchHref(nextUp, page.lang, vibe)} title={nextUp.about ? `${nextUp.title}: ${nextUp.about}` : nextUp.title}>
                          <span aria-hidden="true">▶</span>
                          <span className="wtv-end-next-label">Watch next: {nextUp.title}</span>
                        </a>
                      )
                    )}
                    {/* Where Share hands over the video, the share sheet below is also how it is saved. */}
                    {canSave && !shareVideo && (
                      <button type="button" className="wtv-btn" onClick={() => void download()} disabled={saving}>
                        Download {saved!.label}
                      </button>
                    )}
                    <button type="button" className="wtv-btn wtv-end-back" onClick={() => void close()}>← Back to the article</button>
                  </div>
                  <Topics lang={page.lang} vibe={vibe} except={[page.title, ...parts.current.map((p) => p.article.title), ...(nextUp ? [nextUp.title] : [])]} heading={heldPart || nextUp || nextPart ? "Or watch something else" : "What to watch next"} />
                  <div className="wtv-end-share">
                    <span className="wtv-end-share-label">Share this episode</span>
                    <ShareLink url={watchUrl({ slug: endedPart.article.slug, lang: page.lang }, vibe)} video={shareVideo ? episodeFile : null} />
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
                {trouble?.kind === "busy" ? (
                  <BusyCard wait={trouble.wait} onRetry={() => props.onRetry(trouble.sameToken)} onBack={() => void close()} />
                ) : trouble ? (
                  <KeyCard reason={trouble.kind} message={error ?? ""} onReady={() => props.onRetry()} onBack={() => void close()} />
                ) : (
                <div className="wtv-end-card">
                  <div className="wtv-end-kicker">Technical difficulties</div>
                  <div className="wtv-end-title">Please stand by</div>
                  <p>{error ?? "Something went wrong."}</p>
                  <div className="wtv-end-actions">
                    <button type="button" className="wtv-btn wtv-btn-primary" onClick={() => void close()}>← Back to the article</button>
                    {canSave && (
                      <button type="button" className="wtv-btn" onClick={() => void download()} disabled={saving}>Download what aired</button>
                    )}
                  </div>
                </div>
                )}
              </div>
            )}
            {tapHint && <div className="wtv-tap-hint" aria-live="polite">{stripOpen ? "Tap the picture to hide the chapters" : "Tap the picture to show the chapters"}</div>}
            {live && soundBlocked && (
              <button type="button" className="wtv-unmute" onClick={toggleSound}>🔊 Tap for sound</button>
            )}
          </div>
        </div>
        {/* The same native pickers sit behind their icons when the bar is narrow. */}
        <div className="wtv-top">
          <label className="wtv-vibe" title={styleTitle}>
            <span className="wtv-sr">Show style</span>
            <span className="wtv-vibe-emoji" aria-hidden="true">{serious ? "🎞️" : VIBES[vibe].emoji}</span>
            {stylePicker}
          </label>
          {props.languagePicker}
          <form className="wtv-search" action="/w/index.php" method="get" role="search">
            <Icon name="search" size={18} />
            <input ref={searchRef} name="search" type="search" placeholder="Search Wikipedia" aria-label="Search Wikipedia" autoComplete="off" />
            {page.lang !== "en" && <input type="hidden" name="lang" value={page.lang} />}
            <kbd className="wtv-kbd" aria-hidden="true">⌘K</kbd>
          </form>
        </div>
        {/* The camera body: the keys a viewer needs (pause and the volume) on its left, the chapter prints
            coming out of it, and everything else behind the menu key on its right. */}
        <div className="wtv-tv-controls">
          <div className="wtv-transport">
            <div className="wtv-transport-left">
              <button
                type="button"
                className="wtv-key-main"
                onClick={paused ? play : pause}
                disabled={!live || onAir === null || !canPause || onBreak}
                title={paused ? "Play (space)" : "Pause (space)"}
                aria-label={paused ? "Play" : "Pause"}
              >
                <Icon name={paused ? "play" : "pause"} size={24} />
              </button>
              <Volume audio={props.audio} muted={muted} blocked={soundBlocked} disabled={!live} onMuted={setMuted} onToggle={toggleSound} />
            </div>
            {plan && live && (
              <FilmStrip
                titles={plan.chapters.map((c) => c.title)}
                notes={plan.chapters.map((c) => c.line)}
                states={states}
                stills={plan.chapters.map(printStill)}
                clock={clock}
                next={nextPart && plan.next ? { part: lastPart + 1, teaser: plan.next, go: () => props.onNextPart(lastPart + 1) } : null}
              />
            )}
            <div className="wtv-transport-right">
              <TvMenu
                head={plan ? { show: airPart?.plan.show ?? plan.show, time: <ProgramTime clock={phase === "ended" ? { chapter: total - 1, startedAt: 0, done: true, seconds: 0, before: startOf(plan.chapters, total) } : clock} total={startOf(plan.chapters, total)} /> } : null}
                items={[
                  {
                    icon: mode === "pip" ? "theater" : "read",
                    label: mode === "pip" ? "Back to the big screen" : "Read along with the article",
                    keys: "P",
                    disabled: mode !== "pip" && mode !== "theater",
                    act: () => props.onMode(mode === "pip" ? "theater" : "pip", lastScroll.current),
                  },
                  { icon: "captions", label: "Captions", on: captions, act: () => setCaptions((c) => !c) },
                  ...(CONTROL_ROOM ? [{ icon: (guideOpen ? "panelClose" : "panelOpen") as IconName, label: "Control room", hint: "every prompt, the script, the log (dev only)", on: guideOpen, act: () => setGuideOpen((o) => !o) }] : []),
                  { icon: "download", label: canSave ? `Download ${saved!.label}` : "Download the episode", hint: canSave ? undefined : "ready when this part ends", disabled: !canSave || saving, act: () => void download() },
                  ...(canFullscreen ? [{ icon: (fullscreen ? "windowed" : "fullscreen") as IconName, label: fullscreen ? "Leave full screen" : "Full screen", act: toggleFullscreen }] : []),
                  ...(ownKey ? [{ icon: "close" as IconName, label: "Remove my Reactor key", hint: "episodes are the free ones again", act: () => void forgetKey().then(() => setOwnKey(false)) }] : []),
                  { icon: "power", label: "Turn off", keys: "Esc", act: () => void close() },
                ]}
                pickers={
                  <>
                    <label className="wtv-menu-pick" title={styleTitle}>
                      <span className="wtv-menu-icon" aria-hidden="true">{serious ? "🎞️" : VIBES[vibe].emoji}</span>
                      <span className="wtv-menu-label">Show style</span>
                      {stylePicker}
                    </label>
                    <label className="wtv-menu-pick" title="Language: the article, and its episode, in another language">
                      <span className="wtv-menu-icon" aria-hidden="true">🌐</span>
                      <span className="wtv-menu-label">Language</span>
                      {props.languageSelect}
                    </label>
                  </>
                }
              />
              <button type="button" className="wtv-key wtv-key-round wtv-key-close" onClick={() => void close()} title="Turn off (Esc)" aria-label="Turn off">
                <Icon name="close" size={22} />
              </button>
            </div>
          </div>
        </div>
      </div>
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

type MenuItem = { icon: IconName; label: string; hint?: string; keys?: string; on?: boolean; disabled?: boolean; act: () => void };

/**
 * The menu key at the right of the camera, and the menu it opens upward: everything the TV does
 * besides pause and the volume. Esc or a press outside puts it away; an item puts it away too.
 */
function TvMenu({ head, items, pickers }: { head: { show: string; time: React.ReactNode } | null; items: MenuItem[]; pickers: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const key = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    // Esc puts the menu away, and only the menu: the TV's own Esc (turn off) waits for the next one.
    const esc = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopImmediatePropagation();
      setOpen(false);
      key.current?.focus();
    };
    document.addEventListener("pointerdown", away);
    window.addEventListener("keydown", esc, true);
    return () => {
      document.removeEventListener("pointerdown", away);
      window.removeEventListener("keydown", esc, true);
    };
  }, [open]);
  return (
    <div className="wtv-menu-wrap" ref={box}>
      <button
        ref={key}
        type="button"
        className={`wtv-key wtv-key-round wtv-key-menu${open ? " on" : ""}`}
        onClick={() => setOpen((o) => !o)}
        title="More: read along, captions, download, full screen"
        aria-label="More"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <Icon name="menu" size={22} />
      </button>
      {open && (
        <div className="wtv-menu" role="menu" aria-label="More">
          {head && (
            <div className="wtv-menu-head">
              <span className="wtv-menu-show">{head.show}</span>
              {head.time}
            </div>
          )}
          {items.map((item) => (
            <button
              key={item.label}
              type="button"
              role={item.on === undefined ? "menuitem" : "menuitemcheckbox"}
              aria-checked={item.on}
              className={`wtv-menu-item${item.on ? " on" : ""}`}
              disabled={item.disabled}
              onClick={() => {
                setOpen(false);
                item.act();
              }}
            >
              <span className="wtv-menu-icon" aria-hidden="true">
                <Icon name={item.icon} size={20} />
              </span>
              <span className="wtv-menu-label">
                {item.label}
                {item.hint && <small>{item.hint}</small>}
              </span>
              {item.on !== undefined ? <span className="wtv-menu-switch" aria-hidden="true" /> : item.keys ? <kbd>{item.keys}</kbd> : null}
            </button>
          ))}
          <div className="wtv-menu-pickers">{pickers}</div>
        </div>
      )}
    </div>
  );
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
      <button type="button" className="wtv-key wtv-key-mute" onClick={toggle} disabled={disabled} title={blocked ? "Tap for sound" : silent ? "Sound on" : "Sound off"} aria-label={silent ? "Turn the sound on" : "Turn the sound off"}>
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
  waiting: "Up next",
  writing: "Scripting",
  building: "Filming",
  ready: "Ready",
  onair: "On air",
  aired: "Aired",
  failed: "Lost reel",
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

/** Keep the planned action and camera path even if the director or a reference picture fails. */
function fallbackPrompt(c: PlannedChapter, p: Plan, format: ClipFormat, lang: string): string {
  return assemblePrompt(
    {
      subject: "",
      summary: c.title,
      shot: [c.beat, c.camera, p.bible].filter(Boolean).join(" "),
      manner: "",
      soundscape: "The sound of the action against the ambience of the place, under the narration.",
      music: fallbackMusic(c),
    },
    { line: c.line, voice: p.voice ?? "", onScreen: c.host, lang },
    format,
    p.look,
  );
}

/**
 * The TV with its video session. App.tsx loads this file when it is first
 * needed: it carries the Pika H3 Flex SDK, which a visitor who only reads the
 * article never uses.
 */
export default function Broadcast({ jwt, ...props }: Parameters<typeof Episode>[0]) {
  return (
    <PikaH3FlexProvider jwtToken={jwt}>
      <Episode {...props} jwt={jwt} />
    </PikaH3FlexProvider>
  );
}
