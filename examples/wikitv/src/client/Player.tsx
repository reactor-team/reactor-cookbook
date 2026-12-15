// The broadcast's on-screen pieces that follow the clock: the narration line,
// the chapters as a row of thumbnails that fill in as they air, and
// the running time. A live episode can't be paused or
// scrubbed, so "program time" is the time the episode would have played to if
// every chapter ran its full clip: chapter n starts at n × clip length.

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { clipSeconds } from "../shared/show";


/** Where the broadcast is: the chapter on air (in running order), when its clip started, and whether it has played out. */
export type Clock = { chapter: number; startedAt: number; done: boolean; /** This clip's length. */ seconds: number; /** The length of the chapters before it. */ before: number; /** When the viewer paused, while they are paused. */ heldAt?: number };

/** The clock is running: a clip is on air and the viewer has not paused. */
export const running = (clock: Clock | null): boolean => Boolean(clock) && !clock!.done && clock!.heldAt === undefined;
/** Stop the clock at `now`, and start it again where it stopped. */
export const holdClock = (clock: Clock | null, now: number): Clock | null => (clock && running(clock) ? { ...clock, heldAt: now } : clock);
export const resumeClock = (clock: Clock | null, now: number): Clock | null =>
  clock && clock.heldAt !== undefined ? { ...clock, startedAt: clock.startedAt + (now - clock.heldAt), heldAt: undefined } : clock;

/** Re-render a few times a second while `active`, and return the current time. */
function useNow(active: boolean, every = 200): number {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(performance.now()), every);
    return () => clearInterval(id);
  }, [active, every]);
  return now;
}

/** Seconds into the current clip, from 0 to the clip's length. */
function intoClip(clock: Clock, now: number): number {
  if (clock.done) return clock.seconds;
  return Math.min(clock.seconds, Math.max(0, ((clock.heldAt ?? now) - clock.startedAt) / 1000));
}

export function programSeconds(clock: Clock | null, now: number): number {
  if (!clock) return 0;
  return clock.before + intoClip(clock, now);
}

export function timecode(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** The running time, "07:12 / 16:36". */
export function ProgramTime({ clock, total }: { clock: Clock | null; total: number }) {
  const now = useNow(running(clock), 500);
  return (
    <span className="wtv-time" aria-label="Running time">
      <b>{timecode(programSeconds(clock, now))}</b>
      <i>/</i>
      <span>{timecode(total)}</span>
    </span>
  );
}

/** A subtitle holds at most two lines of about 42 characters, as broadcast subtitles do. */
const CUE_MAX = 84;
/** Past this length a cue ends at the next comma or full stop, so cues break where the voice pauses. */
const CUE_PAUSE = 36;

/** The line split into subtitle cues, each a run of words [from, to). */
function cues(words: string[]): { from: number; to: number }[] {
  const out: { from: number; to: number }[] = [];
  let from = 0;
  let length = 0;
  words.forEach((word, i) => {
    length += word.length + 1;
    const pause = /[,.;:!?—–]["”']?$/.test(word);
    if (i === words.length - 1 || length >= CUE_MAX || (pause && length >= CUE_PAUSE)) {
      out.push({ from, to: i + 1 });
      from = i + 1;
      length = 0;
    }
  });
  // A last cue of a word or two would only flash: it joins the one before it when they fit together.
  const last = out[out.length - 1];
  const before = out[out.length - 2];
  if (last && before && last.to - last.from <= 2 && words.slice(before.from, last.to).join(" ").length <= CUE_MAX + 16) out.splice(-2, 2, { from: before.from, to: last.to });
  return out;
}

/**
 * The narration as subtitles: one cue at a time, at most two lines, centred at the
 * foot of the picture. There are no word timings from the model, so the words are
 * spread across the clip, as the planner writes lines to fill it, and the cue on
 * screen is the one holding the word being said.
 */
export function Narration({ line, clock }: { line: string; clock: Clock | null }) {
  const now = useNow(running(clock));
  const words = useMemo(() => line.split(/\s+/).filter(Boolean), [line]);
  const parts = useMemo(() => cues(words), [words]);
  if (!parts.length) return null;
  const progress = clock ? intoClip(clock, now) / (clock.seconds * 0.9) : 0;
  const at = Math.min(words.length - 1, Math.max(0, Math.ceil(progress * words.length) - 1));
  const cue = parts.find((c) => at < c.to) ?? parts[parts.length - 1];
  return (
    <p className="wtv-captions" aria-live="off">
      <span>{words.slice(cue.from, cue.to).join(" ")}</span>
    </p>
  );
}

/** How a chapter is getting on, as the strip shows it. */
export type StripState = "waiting" | "writing" | "building" | "ready" | "onair" | "aired" | "failed";

const STRIP_LABEL: Partial<Record<StripState, string>> = {
  waiting: "up next",
  writing: "scripting",
  building: "filming",
  failed: "lost reel",
};

/** How long the row stays where the viewer scrolled it before it follows the chapter on air again. */
const LEFT_ALONE_MS = 6000;

/**
 * The chapters as a gallery of thumbnails in the player's panel, as Wikipedia
 * frames a picture: each chapter's still with its start time in the corner and
 * its name in the caption, the one on air outlined in blue. A thumbnail's
 * picture fills in with colour from left to right as its chapter airs, so the
 * row shows how far the episode has come. A chapter with no picture yet shows
 * the start of what it will say instead, as a page preview does for an article
 * with no image. (The classes keep the name "print" from an earlier design.)
 * The chapters' frames take no taps: only the last note, the next part, is a button.
 */
export function FilmStrip({
  titles,
  notes,
  states,
  stills,
  clock,
  next,
}: {
  /** The article's next part, when it has one: a last note that skips to it. */
  next?: { part: number; teaser: string; go: () => void } | null;
  titles: string[];
  /** What each chapter will say, shown in its thumbnail until it has a picture. */
  notes: (string | undefined)[];
  states: StripState[];
  stills: (string | null)[];
  clock: Clock | null;
}) {
  const now = useNow(running(clock), 250);
  const list = useRef<HTMLOListElement>(null);
  const onAir = clock?.chapter ?? -1;
  const into = clock ? intoClip(clock, now) / clock.seconds : 0;

  // When the viewer last scrolled the row themselves: the row then stays where they put it a while.
  const touched = useRef(-Infinity);
  // The row is wider than its place: it scrolls, and says so with a grab cursor.
  const [scrolls, setScrolls] = useState(false);

  // Keep the print on air in the middle of the row, unless the viewer is looking along it.
  useEffect(() => {
    const el = list.current?.children[onAir] as HTMLElement | undefined;
    if (!el || !list.current || performance.now() - touched.current < LEFT_ALONE_MS) return;
    const box = list.current;
    const left = el.offsetLeft - (box.clientWidth - el.offsetWidth) / 2;
    box.scrollTo({ left: Math.max(0, left), behavior: "smooth" });
  }, [onAir]);

  useEffect(() => {
    const box = list.current;
    if (!box) return;
    const measure = () => setScrolls(box.scrollWidth > box.clientWidth + 1);
    const sized = new ResizeObserver(measure);
    sized.observe(box);
    measure();
    return () => sized.disconnect();
  }, [titles.length, Boolean(next)]);

  // Scrolling it. A trackpad's sideways swipe and a finger already do; a mouse wheel turns up and down,
  // so its turns move the row along, and a mouse can drag it. The frames take no clicks, so a drag can
  // start anywhere on them; one that ends on the next part's note does not also press it.
  useEffect(() => {
    const box = list.current;
    if (!box) return;
    const wheel = (e: WheelEvent) => {
      if (box.scrollWidth <= box.clientWidth || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      e.preventDefault();
      touched.current = performance.now();
      box.scrollLeft += e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? box.clientWidth : 1);
    };
    let drag: { x: number; left: number; moved: boolean } | null = null;
    const down = (e: PointerEvent) => {
      if (e.pointerType !== "mouse" || e.button !== 0 || box.scrollWidth <= box.clientWidth) return;
      drag = { x: e.clientX, left: box.scrollLeft, moved: false };
    };
    const move = (e: PointerEvent) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      if (!drag.moved && Math.abs(dx) < 4) return;
      drag.moved = true;
      box.classList.add("wtv-dragging");
      touched.current = performance.now();
      box.scrollLeft = drag.left - dx;
    };
    const up = () => {
      if (drag?.moved) {
        // The click that ends a drag is not a press.
        const swallow = (e: MouseEvent) => (e.stopPropagation(), e.preventDefault());
        box.addEventListener("click", swallow, { capture: true, once: true });
        setTimeout(() => box.removeEventListener("click", swallow, { capture: true }), 0);
      }
      drag = null;
      box.classList.remove("wtv-dragging");
    };
    const finger = () => void (touched.current = performance.now());
    box.addEventListener("wheel", wheel, { passive: false });
    box.addEventListener("pointerdown", down);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    box.addEventListener("touchstart", finger, { passive: true });
    return () => {
      box.removeEventListener("wheel", wheel);
      box.removeEventListener("pointerdown", down);
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      box.removeEventListener("touchstart", finger);
    };
  }, []);

  return (
    <ol className={`wtv-prints${scrolls ? " wtv-scrolls" : ""}`} ref={list}>
      {titles.map((title, i) => {
        const state = states[i] ?? "waiting";
        return (
          <Print
            key={i}
            title={title}
            note={notes[i]}
            start={notes.slice(0, i).reduce((t: number, line) => t + clipSeconds(line ?? ""), 0)}
            state={state}
            still={stills[i] ?? null}
            played={i < onAir || state === "aired" ? 1 : i === onAir ? into : 0}
            head={i === onAir && !clock?.done}
          />
        );
      })}
      {next && (
        <li className="wtv-print-slot wtv-reel-next">
          <button type="button" className="wtv-print wtv-note" onClick={next.go} title={`Skip to part ${next.part}: ${next.teaser}`}>
            <span className="wtv-print-exposure" aria-hidden="true">
              <span className="wtv-note-text">{next.teaser}</span>
            </span>
            <span className="wtv-print-title">Part {next.part} →</span>
          </button>
        </li>
      )}
    </ol>
  );
}

/**
 * One thumbnail. The strip ticks four times a second, but only the one on air
 * changes between ticks: memo() leaves the others alone.
 */
const Print = memo(function Print({
  title,
  note,
  start,
  state,
  still,
  played,
  head,
}: {
  title: string;
  note: string | undefined;
  /** When this chapter starts, in seconds of programme. */
  start: number;
  state: StripState;
  still: string | null;
  /** How much of this chapter has aired, from 0 to 1. */
  played: number;
  /** This chapter is on air: the edge of what has developed is drawn as a line. */
  head: boolean;
}) {
  const label = STRIP_LABEL[state];
  return (
    <li className={`wtv-print-slot wtv-reel-${state}`}>
      {/* A frame of the film strip, not a control: chapters air in order, and the strip only shows how far it has got. */}
      <div className={`wtv-print wtv-frame${still ? "" : " wtv-note"}`} title={title}>
        <span className="wtv-print-exposure" aria-hidden="true">
          {still ? (
            // It fills in as it loads: faded in once, never swapped (see printStill in Episode.tsx).
            <img src={still} alt="" onLoad={(e) => e.currentTarget.classList.add("wtv-developed")} />
          ) : (
            // No picture yet: the start of what the chapter will say.
            <span className="wtv-note-text">{note}</span>
          )}
          {/* What has not aired yet lies under a veil, moved off to the right with a transform as the chapter airs: no layout as it travels. */}
          {played < 1 && <i className={`wtv-print-veil${head ? " wtv-print-head" : ""}`} style={{ transform: `translateX(${(played * 100).toFixed(2)}%)` }} />}
          <span className="wtv-print-stamp">{label ?? timecode(start)}</span>
        </span>
        <span className="wtv-print-title">{title}</span>
      </div>
    </li>
  );
});
