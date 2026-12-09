import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { PikaH3FlexMainVideoView, usePikaH3Flex, usePikaH3FlexMessage, usePikaH3FlexTrack } from "@reactor-models/pika-h3-flex";
import { VIBES, applyScript, musicBed, spokenLine, type ScriptEdit, type ClipFormat, type MusicCue, type PageData, type PlanResponse, type PlannedChapter, type Vibe } from "../shared/show";
import { Static } from "./Static";
import { MakeYourOwn, PoweredBy, ReactorBadge } from "./PoweredBy";
import { crtOff, crtOn, flip, highlightSection } from "./transitions";
import { HostCatcher, type HostCrop } from "./host";
import { EpisodeRecorder } from "./recorder";
import { SharePanel, watchUrl } from "./Share";
import { track } from "./analytics";
import { untilStill } from "./signoff";

import { APP, EPISODE } from "../shared/config";

// Pacing lives in src/shared/config.ts (EPISODE).
const CLIPS_AHEAD = EPISODE.clipsAhead;
const CLIP_SECONDS = EPISODE.clipSeconds;
/** How long chapter 2 waits for the script editor before keeping the planner's script. */
const SCRIPT_WAIT_MS = 12000;
const RECENT_PROMPTS = EPISODE.recentPrompts;

type Plan = PlanResponse["plan"];
type Model = ReturnType<typeof usePikaH3Flex>;
type FileRef = Awaited<ReturnType<Model["uploadFile"]>>;
type ChapterState = "waiting" | "writing" | "building" | "ready" | "onair" | "aired" | "failed";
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
  mode: Mode;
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
  const [muted, setMuted] = useState(false);
  const [captions, setCaptions] = useState(true);
  const [joke, setJoke] = useState(0);
  const [waitingForReel, setWaitingForReel] = useState(false);
  const [log, setLog] = useState<string[]>([]);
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
  // The host's face, caught from their first clips and sent with their later ones (see host.ts).
  const hostCatcher = useRef<HostCatcher | null>(null);
  const hostRef = useRef<{ ref: FileRef; clarity: number } | null>(null);
  const [hostThumb, setHostThumb] = useState<string | null>(null);
  const lastClip = useRef<string | null>(null);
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

  const say = (line: string) => setLog((l) => [`${new Date().toLocaleTimeString()}  ${line}`, ...l].slice(0, 120));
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
        body: JSON.stringify({ slug: page.slug, lang: page.lang, vibe }),
      }).then(async (res) => {
        const data = (await res.json()) as Partial<PlanResponse> & { error?: string };
        if (!res.ok || !data.plan) throw new Error(data.error ?? "The showrunner failed.");
        say(`plan (${((data.ms ?? 0) / 1000).toFixed(1)}s): ${data.plan.show}, ${data.plan.chapters.length} chapters${data.serious ? ", played straight" : ""}`);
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
        hostCatcher.current = new HostCatcher(p.bible.slice(0, 1500), (crop) => void keepHost(crop));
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
      const message = latest.current.model.lastError?.message ?? "We lost the signal.";
      track("episode_failed", { message, stage: "live", seconds: secondsSince(pictureAt.current) });
      setError(message);
      setPhase("error");
    }
  }, [model.status]);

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
      const i = chapterOf.current.get(m.clip.clip_id);
      setAhead((a) => a.filter((id) => id !== m.clip.clip_id));
      setWaitingForReel(false);
      setSteps((st) => st.map((x) => ({ ...x, done: true })));
      record();
      if (pictureAt.current === null) {
        pictureAt.current = performance.now();
        track("episode_on_air", { seconds_to_picture: secondsSince(watchedAt.current), chapters: planRef.current?.chapters.length, serious: seriousRef.current });
      }
      if (i !== undefined) {
        const video = pictureEl.current?.querySelector("video");
        if (planRef.current?.chapters[i]?.host && video) hostCatcher.current?.watch(video);
        else hostCatcher.current?.stop();
        setOnAir((prev) => {
          if (prev === null && pictureEl.current) crtOn(pictureEl.current);
          return i;
        });
        setStates((all) => all.map((x, j) => (j === i ? "onair" : j < i && x !== "failed" ? "aired" : x)));
      }
      say(`on air  ch${(i ?? -1) + 1}`);
    } else if (m.type === "clip_finished") {
      const i = chapterOf.current.get(m.clip.clip_id);
      if (i !== undefined) setState(i, "aired");
      hostCatcher.current?.stop();
      if (m.clip.clip_id === lastClip.current) void signOff();
      else if (readyRef.current === 0) {
        setWaitingForReel(true);
        recorder.current?.pause();
      }
    } else if (m.type === "clip_failed") {
      const i = chapterOf.current.get(m.clip.clip_id);
      setAhead((a) => a.filter((id) => id !== m.clip.clip_id));
      if (tip.current === m.clip.clip_id) tip.current = m.clip.continue_from_clip_id ?? null;
      if (prepared.current?.from === m.clip.clip_id) prepared.current = null;
      if (i !== undefined) setState(i, "failed");
      say(`FAILED  ch${(i ?? -1) + 1}: ${m.reason}`);
      if (m.clip.clip_id === lastClip.current) lastClip.current = tip.current;
      setTick((n) => n + 1);
    }
  });

  // Tell the bar what's on, and follow along on the page.
  useEffect(() => {
    const p = planRef.current;
    if (onAir === null || !p) return;
    const c = p.chapters[onAir];
    latest.current.props.onAir({ show: p.show, chapter: onAir + 1, total: p.chapters.length, title: c.title });
    lastScroll.current = highlightSection(c.heading, latest.current.props.mode === "pip");
  }, [onAir]);

  // The production line: script the next chapter while earlier clips build,
  // send it once there's room (and, for a continuation, once its source is built).
  useEffect(() => {
    const p = planRef.current;
    if (phase !== "live" || !p || model.status !== "ready" || enqueuing) return;
    if (nextIndex.current >= p.chapters.length) return;
    const next = prepared.current;
    if (!next || next.index !== nextIndex.current) {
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
  async function editScript(p: Plan): Promise<ScriptEdit | null> {
    const t0 = performance.now();
    const request = fetch("/api/script", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: page.title,
        serious: seriousRef.current,
        vibe,
        show: p.show,
        format: p.format,
        voice: p.voice,
        story: p.story,
        chapters: p.chapters.map((c, i) => ({ title: c.title, beat: c.beat, line: c.line, dark: c.dark, host: c.host, fact: p.facts?.[i] })),
      }),
    })
      .then(async (res) => {
        const data = (await res.json()) as Partial<ScriptEdit> & { error?: string };
        if (!res.ok || !data.order || !data.lines) throw new Error(data.error ?? String(res.status));
        say(`script edited (${((performance.now() - t0) / 1000).toFixed(1)}s): order ${data.order.map((i) => i + 1).join(" ")}`);
        return { order: data.order, lines: data.lines };
      })
      .catch((e: unknown) => {
        say(`script editor: ${e instanceof Error ? e.message : e}; keeping the plan's script`);
        return null;
      });
    const late = new Promise<null>((resolve) => setTimeout(() => resolve(null), SCRIPT_WAIT_MS));
    return Promise.race([request, late]);
  }

  /** Before chapter 2 is scripted, put the editor's running order and lines into the plan, once. */
  async function takeEditedScript() {
    const pending = scripted.current;
    if (!pending) return;
    scripted.current = null;
    const edit = await pending;
    const p = planRef.current;
    if (!edit || !p || edit.order.length !== p.chapters.length) return;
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
    if (!text) text = fallbackPrompt(chapter, p, format);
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
  async function keepHost(crop: HostCrop) {
    try {
      const ref = await latest.current.model.uploadFile(new File([crop.blob], "host.jpg", { type: "image/jpeg" }), { name: "host.jpg" });
      hostRef.current = { ref, clarity: crop.clarity };
      setHostThumb(crop.url);
      say(`host    face caught (clarity ${crop.clarity}/3): later chapters keep it`);
    } catch {
      say("host    face caught but upload failed");
    }
  }

  const unmounted = useRef(false);

  /**
   * The last clip has been sent, but the network may still be playing the end
   * of it. Wait until the picture and sound have really stopped, then sign off.
   */
  async function signOff() {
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
    const m = latest.current.model;
    const p = planRef.current!;
    const t0 = performance.now();
    const params: Record<string, unknown> = { prompt: next.text, seconds: CLIP_SECONDS };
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
      params.prompt = fallbackPrompt(p.chapters[next.index], p, { kind: "t2va" });
    }
    let reply = await m.enqueue(params as Parameters<Model["enqueue"]>[0]).catch(() => undefined);
    let record = describeSent(params);
    if (!reply) {
      say(`enqueue refused for ch${next.index + 1}; retrying as a plain clip`);
      const plain = { prompt: fallbackPrompt(p.chapters[next.index], p, { kind: "t2va" }), seconds: CLIP_SECONDS };
      reply = await m.enqueue(plain).catch(() => undefined);
      record = describeSent(plain);
    }
    setSent((s) => ({ ...s, [next.index]: record }));
    if (reply) {
      const id = reply.clip.clip_id;
      tip.current = id;
      chapterOf.current.set(id, next.index);
      queuedAt.current.set(id, t0);
      recent.current = [...recent.current, next.text].slice(-RECENT_PROMPTS);
      setAhead((a) => [...a, id]);
      setState(next.index, "building");
      if (next.index === p.chapters.length - 1) lastClip.current = id;
      say(`queued  ch${next.index + 1}`);
    } else {
      setState(next.index, "failed");
      if (next.index === p.chapters.length - 1) lastClip.current = tip.current;
    }
    nextIndex.current = next.index + 1;
    setEnqueuing(false);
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
      void el.play().then(() => {
        setSoundBlocked(false);
        setMuted(false);
      });
      return;
    }
    el.muted = !el.muted;
    setMuted(el.muted);
  }

  // Place the TV: in the theater it fills the stage slot; in read-along it sits in the corner.
  const place = useCallback(() => {
    const tv = tvRef.current;
    if (!tv) return;
    const m = latest.current.props.mode;
    if (m === "pip") {
      // Phones: a bit over half the width, clear of the home indicator. Desktop: a corner TV.
      const narrow = window.innerWidth < 700;
      const gap = narrow ? 10 : 20;
      const w = narrow ? Math.round(window.innerWidth * 0.62) : Math.min(420, Math.max(280, window.innerWidth * 0.32));
      Object.assign(tv.style, { left: `${window.innerWidth - w - gap}px`, top: "", bottom: `calc(${gap}px + env(safe-area-inset-bottom, 0px))`, width: `${w}px` });
      return;
    }
    const slot = slotRef.current?.getBoundingClientRect();
    if (!slot) return;
    Object.assign(tv.style, { left: `${slot.left}px`, top: `${slot.top}px`, bottom: "", width: `${slot.width}px` });
    // The guide stands beside the set, top to top and no taller, so the two read as a pair.
    const stage = slotRef.current?.parentElement;
    const theater = stage?.parentElement;
    if (stage && theater) {
      theater.style.setProperty("--wtv-tv-top", `${Math.max(0, slot.top - stage.getBoundingClientRect().top)}px`);
      theater.style.setProperty("--wtv-tv-h", `${tv.offsetHeight}px`);
    }
  }, []);

  useLayoutEffect(() => {
    const tv = tvRef.current;
    const before = tv?.getBoundingClientRect();
    place();
    if (tv && before && (mode === "pip" || mode === "theater")) flip(tv, before);
  }, [mode, place]);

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
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "Escape") void close();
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
    if (mode === "closing" || mode === "reading") return;
    track("episode_closed", { chapters_aired: states.filter((s) => s === "aired" || s === "onair").length, chapters: plan?.chapters.length, seconds: secondsSince(pictureAt.current), ended: phase === "ended" });
    if (pictureEl.current) await crtOff(pictureEl.current);
    props.onClose(lastScroll.current);
  }

  const chapter: PlannedChapter | null = onAir !== null && plan ? plan.chapters[onAir] : null;
  const total = plan?.chapters.length ?? 0;
  const airedCount = states.filter((s) => s === "aired").length;
  const canSave = recording && (phase === "ended" || phase === "error");
  const showTuning = phase === "tuning" || (phase === "live" && onAir === null && !waitingForReel);

  return (
    <>
      <div className={`wtv-backdrop wtv-mode-${mode}`} aria-hidden="true" />
      <div className={`wtv-theater wtv-mode-${mode}`}>
        <div className="wtv-stage">
          <div className="wtv-tv-slot" ref={slotRef} />
        </div>
        <aside className="wtv-guide" aria-label="Episode guide">
          <div className="wtv-guide-head">
            <span className="wtv-kicker">Now showing</span>
            <h2>
              {hostThumb && <img className="wtv-host-thumb" src={hostThumb} alt="" title="The host's face, kept the same in every chapter" />}
              {plan?.show ?? "Planning…"}
            </h2>
            <span className="wtv-guide-meta">
              {plan ? (
                <span className="wtv-meta-list">
                  <span>{plan.format}</span>
                  <span className="wtv-nowrap">{airedCount}/{total} aired</span>
                </span>
              ) : (
                `${VIBES[vibe].emoji} ${VIBES[vibe].label}`
              )}
              {serious && <span className="wtv-straight" title="This topic is serious, so WikiTV ignores the show style and makes a respectful documentary."> · played straight</span>}
            </span>
          </div>
          {plan ? (
            <ol className="wtv-chapters">
              {plan.chapters.map((c, i) => (
                <li key={i} className={`wtv-chapter wtv-${states[i]}`}>
                  {/* Open a chapter to read the prompt its clip was filmed from. */}
                  <details className="wtv-ch-details">
                    <summary className="wtv-ch-row" title="Show the prompt sent to the video model">
                      <span className="wtv-ch-num">{String(i + 1).padStart(2, "0")}</span>
                      <div className="wtv-ch-body">
                        <strong>{c.title}</strong>
                        <span>{c.heading ? `§ ${c.heading}` : "Introduction"}</span>
                      </div>
                      <span className="wtv-ch-state">{STATE_LABEL[states[i] ?? "waiting"]}</span>
                    </summary>
                    <div className="wtv-ch-prompt">
                      <span className="wtv-ch-prompt-label">Prompt sent to Pika H3 Flex</span>
                      <pre>{sent[i] ?? "Not written yet: the director writes it shortly before the clip is filmed."}</pre>
                    </div>
                  </details>
                </li>
              ))}
            </ol>
          ) : (
            <p className="wtv-guide-empty">The showrunner is reading the article…</p>
          )}
          {plan && (
            <details className="wtv-bible">
              <summary>The script</summary>
              <p>{plan.bible}</p>
            </details>
          )}
          <div className="wtv-guide-credit">
            <span>Filmed live with Pika H3 Flex on</span>
            <PoweredBy placement="guide" label={null} />
            <MakeYourOwn placement="guide" />
          </div>
          <details className="wtv-log">
            <summary>Control room log</summary>
            <pre>{log.join("\n") || "Nothing yet."}</pre>
          </details>
        </aside>
      </div>

      <div ref={tvRef} className={`wtv-tv wtv-mode-${mode}`}>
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
            {phase === "live" && chapter && (
              <>
                <div className="wtv-osd-bug">
                  <span className="wtv-rec" /> LIVE · WIKI-TV
                </div>
                <div className="wtv-osd-show">{plan?.show}</div>
                <div className="wtv-bottom">
                  <div className="wtv-lower-third" key={onAir}>
                    <span className="wtv-lt-kicker">
                      Chapter {onAir! + 1}/{total}
                    </span>
                    <span className="wtv-lt-title">{chapter.title}</span>
                  </div>
                  {captions && (
                    <p className="wtv-captions" key={`cc-${onAir}`}>
                      {chapter.line}
                    </p>
                  )}
                </div>
                {waitingForReel && <div className="wtv-osd-wait">⏳ Rolling the next reel…</div>}
              </>
            )}
            {showTuning && (
              <div className="wtv-overlay">
                <Static />
                <div className="wtv-tuning">
                  <div className="wtv-tuning-title">Now tuning to</div>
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
            {phase === "ended" && (
              <div className="wtv-overlay wtv-ended">
                {/* The signal ends the way it began: in snow, which settles to a faint hiss under the card. */}
                <Static />
                <div className="wtv-end-card">
                  <div className="wtv-end-kicker">That&apos;s all, folks</div>
                  <div className="wtv-end-title">{plan?.show}</div>
                  <p>An episode about <b>{page.title}</b>, from its Wikipedia article.</p>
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
            {phase === "live" && soundBlocked && (
              <button type="button" className="wtv-unmute" onClick={toggleSound}>🔊 Tap for sound</button>
            )}
          </div>
          <div className="wtv-scanlines" aria-hidden="true" />
        </div>
        <div className="wtv-tv-controls">
          {/* A power light that's lit while on air and a speaker grille (neither is a control),
              then the maker's nameplate, which links to Reactor. */}
          <div className="wtv-tv-left">
            <span className={`wtv-power${phase === "live" ? " on" : ""}`} aria-hidden="true" />
            <span className="wtv-speaker" aria-hidden="true" />
            <ReactorBadge />
          </div>
          <div className="wtv-tv-buttons">
            <button type="button" className="wtv-chip" onClick={toggleSound} disabled={phase !== "live"} title="Sound">
              {soundBlocked || muted ? "🔇" : "🔊"}
            </button>
            <button type="button" className={`wtv-chip wtv-chip-cc${captions ? " on" : ""}`} onClick={() => setCaptions((c) => !c)} title="Captions">CC</button>
            <button
              type="button"
              className="wtv-chip wtv-chip-save"
              onClick={() => void download()}
              disabled={!canSave || saving}
              title={canSave ? "Download the episode" : "Download the episode (ready when it ends)"}
              aria-label="Download the episode"
            >
              ⬇
            </button>
            <button type="button" className="wtv-chip wtv-chip-skip" disabled={phase !== "live" || readyCount === 0} onClick={() => void model.stop()} title="Skip to the next chapter">⏭</button>
            <button
              type="button"
              className="wtv-chip"
              onClick={() => props.onMode(mode === "pip" ? "theater" : "pip", lastScroll.current)}
              disabled={mode !== "pip" && mode !== "theater"}
              title={mode === "pip" ? "Back to the big screen (P)" : "Read along with the article (P)"}
            >
              {mode === "pip" ? "⤢ Theater" : "📖 Read along"}
            </button>
            <button type="button" className="wtv-chip" onClick={() => void close()} title="Turn off (Esc)">✕</button>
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

const STATE_LABEL: Record<ChapterState, string> = {
  waiting: "up next",
  writing: "✍️ scripting",
  building: "🎬 filming",
  ready: "✅ in the can",
  onair: "🔴 on air",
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
function fallbackPrompt(c: PlannedChapter, p: Plan, format: ClipFormat): string {
  const line = spokenLine({ line: c.line, voice: p.voice ?? "", onScreen: c.host, subject: format.kind === "ref2va" && Boolean(format.host) && c.host });
  if (format.kind === "t2va") {
    return `integrated_multimodal_description:\n[Shot 1] ${c.beat} ${p.bible} ${musicBed(fallbackMusic(c))}${line} Slow push in. No on-screen text.\n\noverall_soundscape:\nAmbient sound of the scene under the narration.\n\nnon_diegetic_music:\n${fallbackMusic(c)}`;
  }
  const article = format.pictures > (format.host ? 1 : 0) ? (format.host ? 2 : 1) : 0;
  const subjects = [
    format.host ? "<Subject 1> is the host from <Picture 1>, retaining their face, hair and clothes exactly." : "",
    article ? `<Subject ${article}> is the subject from <Picture ${article}>, retaining its appearance.` : "",
    format.tail ? `<Video ${format.tail}> is the previous clip; this clip continues directly from its final moments.` : "",
  ]
    .filter(Boolean)
    .join("\n");
  return `subject_definitions:\n${subjects}\n\nsummary:\n${format.tail ? "[video continuation]" : "[reference generation]"} ${c.title}.\n\nretention_analysis:\n${format.host ? "<Subject 1>: fully_preserved - the same host as in every other clip.\n" : ""}${article ? `<Subject ${article}>: fully_preserved - retain the defined appearance.\n` : ""}${format.tail ? `<Video ${format.tail}>: continue its final moment.` : ""}\n\ndetailed_description:\n[Shot 1] ${c.beat} ${p.bible} ${musicBed(fallbackMusic(c))}${line} Slow push in. No on-screen text.\n\noverall_soundscape:\nAmbient sound of the scene under the narration.\n\nnon_diegetic_music:\n${fallbackMusic(c)}`;
}
