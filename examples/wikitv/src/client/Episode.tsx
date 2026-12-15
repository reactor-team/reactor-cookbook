import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { PikaH3FlexMainVideoView, PikaH3FlexProvider, usePikaH3Flex, usePikaH3FlexMessage, usePikaH3FlexTrack } from "@reactor-models/pika-h3-flex";
import type { PageData, PlannedChapter, Vibe } from "../shared/show";
import { Static } from "./Static";
import { MakeYourOwn, PoweredBy } from "./PoweredBy";
import { Icon, type IconName } from "./icons";
import { FilmStrip, Narration, ProgramTime, holdClock, resumeClock, timecode, type StripState as ChapterState } from "./Player";
import { crtOff, crtOn, flip, glide, highlightSection } from "./transitions";
import { HostCatcher, type HostCrop } from "./host";
import { EpisodeRecorder } from "./recorder";
import { Timeshift } from "./timeshift";
import { ShareLink, sharesVideo, watchUrl } from "./Share";
import { closingBy, takeClosingBy, track, type ClosedBy } from "./analytics";
import { untilStill } from "./signoff";
import { Topics } from "./Topics";
import { Broadcast, startOf, type ModelMessage, type Part, type Plan, type Stage } from "./broadcast";
import { episodeFeed } from "./feed";
import { relatedArticle, watchHref } from "./upnext";

import { forgetKey, Refused, reportBusy, signInResult, signOut, status as siteStatus, type Refusal } from "./access";
import { BusyCard, KeyCard, SignInCard } from "./Gate";

import { ACCESS, APP } from "../shared/config";
import { INDEPENDENT, LICENSE, articleUrl, creditLine, historyUrl } from "../shared/credit";

// The TV: the picture, the player's panel, the end card and the screens that say why no episode
// could start. What plays on it, and when, is the production line's business (Broadcast in
// broadcast.ts): this file opens the video session, hands the line what it needs from the page,
// and draws what the line says is going on. Pacing lives in src/shared/config.ts (EPISODE).

/**
 * The control room (every chapter's prompt to the video model, the script, the log) is a tool for
 * whoever works on the app: it is there under `npm run dev`, opened from the menu, and not in a
 * deployed build, where the TV has the whole stage.
 */
const CONTROL_ROOM = import.meta.env.DEV;
/** How many prints are drawn at once (developStills): enough to finish a part's strip well inside its first clip, few enough to leave the connections free. */
const STILLS_AT_ONCE = 2;

type Model = ReturnType<typeof usePikaH3Flex>;
type Upload = Awaited<ReturnType<Model["uploadFile"]>>;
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

/** How a sign-in that came back to this page went: given to the first TV that asks, and to no other. */
let signInSaid = false;
function takeSignInNews(): typeof signInResult {
  if (signInSaid) return null;
  signInSaid = true;
  return signInResult;
}

/** What the production line tells the TV, as this render's functions (see `tv` in Episode). */
type TvSide = Pick<Stage, "picture" | "onProgramme" | "onChapters" | "onClipStarted" | "onClipOver" | "onLateReel" | "onPartEnded" | "onEnded">;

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

  const [steps, setSteps] = useState<{ text: string; done: boolean }[]>([{ text: `Reading ${page.title}`, done: false }]);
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
  /** The viewer is signed in with Reactor, for more free episodes (src/worker/signin.ts). */
  const [signedIn, setSignedIn] = useState(false);
  // A sign-in that came back to this page, said once: on the first TV, while it tunes in, or on the card that asks again.
  const [signInNews] = useState(takeSignInNews);
  useEffect(() => {
    if (signInNews === "ok") setNotice(`Signed in with Reactor: ${ACCESS.signedInEpisodes} more free episodes a day are yours.`);
  }, [signInNews]);
  useEffect(() => {
    let live = true;
    void siteStatus().then((s) => {
      if (!live || !s) return;
      setOwnKey(s.ownKey);
      setSignedIn(s.signedIn);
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

  const uploads = useRef(new Map<string, Upload>());
  // The host's face, caught from their first clips and sent with their later ones (see host.ts).
  const hostCatcher = useRef<HostCatcher | null>(null);
  const hostRef = useRef<{ ref: Upload; clarity: number } | null>(null);
  const [hostThumb, setHostThumb] = useState<string | null>(null);
  // A frame from each chapter that has aired, and the viewer's settings.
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
  const started = useRef(false);
  const unmounted = useRef(false);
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

  /**
   * The production line (broadcast.ts), made once for this episode. It reaches the video session and
   * the page through these functions; the ones that change from render to render go through `tv`,
   * which always holds this render's.
   */
  const tv = useRef<TvSide>(null!);
  const [b] = useState(
    () =>
      new Broadcast({
        page,
        vibe,
        feed: (article, part) => episodeFeed({ slug: article.slug, lang: page.lang }, vibe, part),
        related: (from, seen) => relatedArticle(page.lang, from, seen),
        ready: () => latest.current.model.status === "ready" && shaped.current,
        enqueue: (params) => latest.current.model.enqueue(params as Parameters<Model["enqueue"]>[0]),
        host: () => hostRef.current?.ref ?? null,
        disconnect: () => void latest.current.model.disconnect(),
        playedOut: () => untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current),
        paused: () => pausedRef.current,
        say,
        track,
        picture: (src) => tv.current.picture(src),
        onProgramme: (p) => tv.current.onProgramme(p),
        onChapters: (chapters) => tv.current.onChapters(chapters),
        onClipStarted: (id, index, at) => tv.current.onClipStarted(id, index, at),
        onClipOver: () => tv.current.onClipOver(),
        onLateReel: () => tv.current.onLateReel(),
        onPartEnded: (part) => tv.current.onPartEnded(part),
        onEnded: () => tv.current.onEnded(),
      }),
  );
  const snap = useSyncExternalStore(b.subscribe, b.snapshot);
  const { phase, plan, states, sent, onAir, clock, waitingForReel, onBreak, nextUp, lastPart, serious, plain, error } = snap;
  tv.current = {
    picture: upload,
    onProgramme: castHost,
    onChapters: (chapters) => void developStills(chapters),
    onClipStarted(id, index, at) {
      setSteps((st) => st.map((x) => ({ ...x, done: true })));
      record();
      // Paused between chapters, and a clip started all the same: keep it for Play.
      if (pausedRef.current && !shift.current) startShift(id);
      if (at.first) firstPicture.open();
      if (index === undefined) return;
      // A frame for the chapter's print, unless another chapter is on air by then: the frame would be that one's.
      setTimeout(() => b.onAirClip === id && grabFrame(index), 3000);
      const video = pictureEl.current?.querySelector("video");
      if (at.host && video) hostCatcher.current?.watch(video);
      else hostCatcher.current?.stop();
      // The first picture of the broadcast: the screen comes on.
      if (b.snapshot().onAir === null && pictureEl.current) crtOn(pictureEl.current);
    },
    onClipOver: () => hostCatcher.current?.stop(),
    onLateReel: () => recorder.current?.pause(),
    onPartEnded(part) {
      hostCatcher.current?.stop();
      void closeRecording(part);
    },
    onEnded() {
      latest.current.props.onAir(null);
      latest.current.props.onEnded();
    },
  };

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
  watched.current = { on_air: b.pictureAt !== null, chapters_aired: states.filter((s) => s === "aired" || s === "onair").length, chapters: plan?.chapters.length, seconds: secondsSince(b.pictureAt), ended: phase === "ended" };

  // Start at once: the episode's plan and the Reactor session, side by side.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    // A token that is refused (no free episodes left, Reactor turning sessions away) is shown at
    // once, not when the plan is written.
    const connecting = openSession();
    connecting.catch(refuse);
    step("Pitching the episode");
    // Usually asked for already, when the page landed (see feed.ts): this gets that answer.
    b.start()
      .then(async (p) => {
        if (refused.current) return;
        step("Warming up the GPUs");
        await connecting;
        step(`Filming “${p.chapters[0]?.title ?? "chapter 1"}”`);
        b.goLive();
      })
      .catch(refuse);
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
      b.dispose();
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
    b.fail(message);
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
          b.nudge();
        });
    }
  }, [model.status]);

  useEffect(() => {
    if (model.lastError) say(`error: ${model.lastError.message}`);
  }, [model.lastError]);

  useEffect(() => {
    // The line waits for the session to be ready, and looks again when that changes.
    b.nudge();
    if (model.status === "disconnected" && b.snapshot().phase === "live") {
      // A refused command (a full queue, say) is also in lastError, and stays there
      // until the next error: it is not why the signal went.
      const last = latest.current.model.lastError;
      b.fail((last?.operation !== "sendCommand" && last?.message) || "We lost the signal.", "live");
    }
  }, [model.status]);

  usePikaH3FlexMessage((m) => {
    if (m.type === "clip_finished" || m.type === "clip_stopped") {
      // Paused during this clip: its end is in the recording, and the chapter is over when that has played.
      const id = m.clip.clip_id;
      const held = shift.current;
      if (held && shiftClip.current === id) {
        b.offAir(id);
        afterShift.current = () => b.clipOver(id);
        void untilStill(pictureEl.current?.querySelector("video") ?? null, audioRef.current).then(() => {
          void held.finish();
          if (shift.current === held) recorder.current?.pause();
        });
        return;
      }
    }
    b.handle(m as ModelMessage);
  });

  // Tell the bar what's on, and follow along on the page.
  useEffect(() => {
    if (onAir === null || !plan) return;
    const c = plan.chapters[onAir];
    const { part } = b.partOf(onAir);
    latest.current.props.onAir({ show: part.plan.show, chapter: onAir + 1, total: plan.chapters.length, title: c.title });
    // The page under the TV is the first article: a chapter of another one has no section on it.
    lastScroll.current = highlightSection(part.article.slug === page.slug ? c.heading : null, latest.current.props.mode === "pip");
    // Keep the chapter on air in view in the guide, a row's height from the top.
    const list = chaptersRef.current;
    const row = list?.children[onAir] as HTMLElement | undefined;
    if (list && row) list.scrollTo({ top: Math.max(0, row.offsetTop - list.offsetTop - row.offsetHeight), behavior: guideOpen ? "smooth" : "auto" });
  }, [onAir]);

  /** An article picture, given to the video session once (the production line sends it with its chapter's clip). */
  async function upload(src: string): Promise<Upload> {
    const cached = uploads.current.get(src);
    if (cached) return cached;
    const res = await fetch(`/api/image?src=${encodeURIComponent(src)}`);
    if (!res.ok) throw new Error("picture unavailable");
    const blob = await res.blob();
    const name = decodeURIComponent(src.split("/").pop() || "picture.jpg");
    const ref = await latest.current.model.uploadFile(new File([blob], name, { type: blob.type }), { name });
    uploads.current.set(src, ref);
    return ref;
  }

  /** A better crop of the host's face: upload it, and use it for the host's next chapters. */
  async function keepHost(crop: HostCrop, catcher: HostCatcher) {
    try {
      const ref = await latest.current.model.uploadFile(new File([crop.blob], "host.jpg", { type: "image/jpeg" }), { name: "host.jpg" });
      // A new programme has a new host: a face caught for the old one is dropped.
      if (hostCatcher.current !== catcher) return;
      hostRef.current = { ref, clarity: crop.clarity };
      setHostThumb(crop.url);
      say(`host    face caught (clarity ${crop.clarity}/3): later chapters keep it`);
    } catch {
      say("host    face caught but upload failed");
    }
  }

  /** Start looking for the face of this plan's host: the episode's, or that of an article the channel goes on to. */
  function castHost(p: Plan) {
    hostCatcher.current?.stop();
    const catcher: HostCatcher = new HostCatcher(p.bible.slice(0, 1500), (crop) => void keepHost(crop, catcher));
    hostCatcher.current = catcher;
    hostRef.current = null;
    setHostThumb(null);
  }

  const stillsRef = useRef(stills);
  stillsRef.current = stills;
  /**
   * Draw the prints for these chapters: a chapter with no article picture gets one drawn from its beat
   * (/api/still, about 1.5 s each). Nothing waits for them. They start only once the first picture is on
   * air, and STILLS_AT_ONCE at a time in chapter order, so they never hold up a clip's picture upload
   * (over HTTP/1.1 a page has six connections to its own site). Until its picture comes, a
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

  /** Record from a part's first clip on; carry on after a wait for a late reel. Each part gets a recorder of its own. */
  const startingRecorder = useRef(false);
  const credit = useRef(creditLine(page.title));
  function record() {
    if (recorder.current) return recorder.current.resume();
    const video = pictureEl.current?.querySelector("video");
    if (!video || !EpisodeRecorder.supported() || startingRecorder.current) return;
    startingRecorder.current = true;
    EpisodeRecorder.start(video, audioRef.current, credit.current)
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
    if (phase === "error") void closeRecording(snap.parts[snap.approved - 1]);
  }, [phase]);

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
    say(`paused  ch${(b.chapterOfClip(id) ?? -1) + 1}${shift.current.streamed ? "" : " (no playback until the clip ends)"}`);
  }
  /** Let the broadcast go on: the next clip starts, now and after each one. */
  function goLive() {
    const m = latest.current.model;
    if (b.reelWaiting) void m.play({});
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
    b.clock((c) => resumeClock(c, performance.now()));
    if (!soundBlockedRef.current) void audio.current.play().catch(() => {});
  }
  function pause() {
    if (!live || paused || !canPause || onAir === null || b.snapshot().onBreak) return;
    setPaused(true);
    b.clock((c) => holdClock(c, performance.now()));
    b.hideLateReel();
    track("episode_paused", { chapter: onAir + 1 });
    if (shift.current) return shift.current.hold();
    void model.setAutoplay({ enabled: false });
    audio.current.pause();
    const on = b.onAirClip;
    if (on) startShift(on);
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
  const parts = snap.parts;
  const airPart: Part | undefined = onAir !== null && parts.length ? b.partOf(onAir).part : parts[0];
  const airArticle = airPart?.article ?? { slug: page.slug, title: page.title };
  // The credit a recording carries (recorder.ts): read when a part starts recording, and kept up to date while it does.
  credit.current = creditLine(airArticle.title);
  useEffect(() => recorder.current?.setCredit(creditLine(airArticle.title)), [airArticle.title]);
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
  const lastJoined = parts[parts.length - 1];
  const nextPart = Boolean(lastJoined?.plan.next && lastJoined.article.slug === page.slug);
  // At the break, or at the end: the part that has just ended, and the part waiting for Continue.
  const endedPart: Part | undefined = parts[Math.min(snap.approved, parts.length) - 1] ?? airPart;
  const heldPart: Part | undefined = parts[snap.approved];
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
                const { part } = b.partOf(i);
                const number = String(b.chapterNumber(i)).padStart(2, "0");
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
              <video ref={holdEl} playsInline onPlaying={() => b.clock((c) => resumeClock(c, performance.now()))} onWaiting={() => b.clock((c) => holdClock(c, performance.now()))} />
            </div>
            {live && chapter && (
              <>
                <div className="wtv-shade" aria-hidden="true" />
                {/* At the picture's top left, the article's name as Wikipedia heads an article, where it comes from, and the chapter on air. */}
                <div className="wtv-now">
                  <h1 className="wtv-now-title">{airArticle.title}</h1>
                  <div className="wtv-now-from">From the Wikipedia article</div>
                  <div className="wtv-now-kicker" key={`k-${onAir}`}>
                    <b>Chapter {String(b.chapterNumber(onAir!)).padStart(2, "0")}</b>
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
                  <div className="wtv-end-kicker">{endedPart.plan.next ? `End of part ${endedPart.n}` : heldPart || nextUp || snap.joining ? "End of the episode" : "That\u2019s all for now"}</div>
                  <div className="wtv-end-title">{endedPart.plan.show}</div>
                  <p>
                    {endedPart.n > 1 || endedPart.plan.next ? `Part ${endedPart.n} of an episode` : "An episode"} about <b>{endedPart.article.title}</b>, from its Wikipedia article.
                    {heldPart ? ` Up next${heldPart.n === 1 ? `, ${heldPart.article.title}` : ""}: ${(heldPart.n > 1 && endedPart.plan.next) || heldPart.plan.hook}` : ""}
                  </p>
                  <div className="wtv-end-actions">
                    {live && onBreak && heldPart ? (
                      // Scripted and waiting in this session: only its first prompt is left to send.
                      <button type="button" className="wtv-btn wtv-btn-primary wtv-end-next" onClick={() => b.goOn()} autoFocus>
                        <span aria-hidden="true">▶</span>
                        <span className="wtv-end-next-label">{heldPart.n === 1 ? `Watch next: ${heldPart.article.title}` : `Continue: part ${heldPart.n}`}</span>
                      </button>
                    ) : live && onBreak && snap.joining ? (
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
                      <a className="wtv-btn wtv-btn-primary wtv-end-next" href={watchHref(heldPart.article, page.lang, VIBES[vibe])} title={heldPart.article.title}>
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
                        <a className="wtv-btn wtv-btn-primary wtv-end-next" href={watchHref(nextUp, page.lang, VIBES[vibe])} title={nextUp.about ? `${nextUp.title}: ${nextUp.about}` : nextUp.title}>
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
                  <Topics lang={page.lang} style={VIBES[vibe]} except={[page.title, ...parts.map((p) => p.article.title), ...(nextUp ? [nextUp.title] : [])]} heading={heldPart || nextUp || nextPart ? "Or watch something else" : "What to watch next"} />
                  <div className="wtv-end-share">
                    <span className="wtv-end-share-label">Share this episode</span>
                    <ShareLink url={watchUrl({ slug: endedPart.article.slug, lang: page.lang }, vibe === "auto" ? null : VIBES[vibe])} video={shareVideo ? episodeFile : null} />
                  </div>
                  {/* The episode is an adaptation of the article, so it says so as CC BY-SA asks (src/shared/credit.ts). A div, so short screens that drop the card's paragraphs keep it. */}
                  <div className="wtv-end-license">
                    Adapted by AI from the Wikipedia article{" "}
                    <a href={articleUrl(endedPart.article.slug, page.lang)} target="_blank" rel="noopener">{endedPart.article.title}</a>{" "}
                    (<a href={historyUrl(endedPart.article.slug, page.lang)} target="_blank" rel="noopener">its authors</a>), available under{" "}
                    <a href={LICENSE.url} target="_blank" rel="noopener">{LICENSE.name}</a>. This episode changes the original and is shared under the same license. {INDEPENDENT}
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
                ) : trouble?.kind === "signin" ? (
                  <SignInCard
                    message={error ?? ""}
                    part={page.part}
                    problem={signInNews === "denied" ? "You did not allow it at Reactor, so you are not signed in." : signInNews === "failed" ? "Signing in did not finish. Try again." : null}
                    onBack={() => void close()}
                  />
                ) : trouble ? (
                  <KeyCard reason={trouble.kind} message={error ?? ""} signedIn={signedIn} onReady={() => props.onRetry()} onBack={() => void close()} />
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
                  ...(signedIn ? [{ icon: "close" as IconName, label: "Sign out of Reactor", hint: "back to the free episodes", act: () => void signOut().then(() => { track("signed_out"); setSignedIn(false); }) }] : []),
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

/**
 * The TV with its video session. App.tsx loads this file when it is first
 * needed: it carries the Pika H3 Flex SDK, which a visitor who only reads the
 * article never uses.
 */
export default function Television({ jwt, ...props }: Parameters<typeof Episode>[0]) {
  return (
    <PikaH3FlexProvider jwtToken={jwt}>
      <Episode {...props} jwt={jwt} />
    </PikaH3FlexProvider>
  );
}
