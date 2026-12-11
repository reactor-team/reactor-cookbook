// The broadcast's on-screen pieces that follow the clock: the narration line,
// the chapters as a row of instant prints over the narration's waveform, and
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

/**
 * The narration line, followed word by word: what has been said in white, what is
 * being said in gold, what is still to come dimmed. There are no word timings from
 * the model, so the words are spread across the clip, as the planner writes lines
 * to fill it.
 */
export function Narration({ line, clock }: { line: string; clock: Clock | null }) {
  const now = useNow(running(clock));
  const words = line.split(/\s+/).filter(Boolean);
  const progress = clock ? intoClip(clock, now) / (clock.seconds * 0.9) : 0;
  const reached = Math.min(words.length, Math.ceil(progress * words.length));
  const from = Math.max(0, reached - 3);
  return (
    <p className="wtv-captions">
      <span className="wtv-cc-text">
        <span className="wtv-said">{words.slice(0, from).join(" ")} </span>
        <span className="wtv-saying">{words.slice(from, reached).join(" ")} </span>
        <span className="wtv-coming">{words.slice(reached).join(" ")}</span>
      </span>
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

/** A string's hash, as a seed: the same chapter always draws the same wave and lies at the same angle. */
function seed(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

function random(s: number) {
  let x = s || 1;
  return () => ((x = Math.imul(x ^ (x >>> 15), 2246822507) ^ Math.imul(x ^ (x >>> 13), 3266489909)) >>> 0) / 4294967296;
}

const BARS = 34;

/** A chapter's stretch of the narration's waveform: louder phrases, quieter breaths, soft at the edges. */
function bars(key: string): number[] {
  const rand = random(seed(key));
  let level = 0.55;
  return Array.from({ length: BARS }, (_, j) => {
    const f = j / (BARS - 1);
    const envelope = 0.55 + 0.2 * Math.sin(10.5 * f + 0.37) + 0.19 * Math.sin(21.1 * f + 1.2) + 0.12 * Math.sin(37.65 * f - 1.14);
    const u = rand();
    level = 0.52 * level + 0.48 * u;
    const ramp = Math.min(1, 0.27 + Math.min(j, BARS - 1 - j) * 0.22);
    return Math.max(0.08, Math.min(1, ramp * envelope * (u * 0.83 + 0.64 * level + 0.25)));
  });
}

/**
 * The chapters as instant prints, laid along the top of the camera: each
 * chapter's still with its start time printed in the corner and its name
 * written under it by hand, the one on air lifted out of the row. Under each
 * print runs its stretch of the narration, lit as it airs. A chapter with no
 * picture yet is a handwritten sticky note instead of a print.
 */
export function FilmStrip({
  id,
  titles,
  notes,
  states,
  stills,
  clock,
  next,
  onOpen,
}: {
  /** The article's next part, when it has one: a last note that skips to it. */
  next?: { part: number; teaser: string; go: () => void } | null;
  id: string;
  titles: string[];
  /** What each chapter will say, written on its sticky note until it has a picture. */
  notes: (string | undefined)[];
  states: StripState[];
  stills: (string | null)[];
  clock: Clock | null;
  onOpen: (index: number) => void;
}) {
  const now = useNow(running(clock), 250);
  const list = useRef<HTMLOListElement>(null);
  const onAir = clock?.chapter ?? -1;
  const into = clock ? intoClip(clock, now) / clock.seconds : 0;

  // Keep the print on air in the middle of the row.
  useEffect(() => {
    const el = list.current?.children[onAir] as HTMLElement | undefined;
    if (!el || !list.current) return;
    const box = list.current;
    const left = el.offsetLeft - (box.clientWidth - el.offsetWidth) / 2;
    box.scrollTo({ left: Math.max(0, left), behavior: "smooth" });
  }, [onAir]);

  return (
    <ol className="wtv-prints" ref={list}>
      {titles.map((title, i) => {
        const state = states[i] ?? "waiting";
        return (
          <Print
            key={i}
            id={`${id}:${i}`}
            index={i}
            title={title}
            note={notes[i]}
            start={notes.slice(0, i).reduce((t: number, line) => t + clipSeconds(line ?? ""), 0)}
            state={state}
            still={stills[i] ?? null}
            played={i < onAir || state === "aired" ? 1 : i === onAir ? into : 0}
            head={i === onAir && !clock?.done}
            onOpen={onOpen}
          />
        );
      })}
      {next && (
        <li className="wtv-print-slot wtv-reel-next" style={{ "--wtv-tilt": "2.2deg" } as React.CSSProperties}>
          <button type="button" className="wtv-print wtv-note" onClick={next.go} title={`Skip to part ${next.part}: ${next.teaser}`}>
            <span className="wtv-note-tape" aria-hidden="true" />
            <span className="wtv-note-top">
              <span className="wtv-print-n">▶</span>
              <span className="wtv-note-stamp">NEXT</span>
            </span>
            <span className="wtv-print-title">Part {next.part}</span>
            <span className="wtv-note-text">{next.teaser}</span>
          </button>
        </li>
      )}
    </ol>
  );
}

/**
 * One print (or sticky note) and its stretch of the waveform. The strip ticks
 * four times a second, but only the print on air changes between ticks:
 * memo() leaves the others, and their thirty-odd bars each, alone.
 */
const Print = memo(function Print({
  id,
  index,
  title,
  note,
  start,
  state,
  still,
  played,
  head,
  onOpen,
}: {
  id: string;
  index: number;
  title: string;
  note: string | undefined;
  /** When this chapter starts, in seconds of programme. */
  start: number;
  state: StripState;
  still: string | null;
  /** How much of this chapter has aired, from 0 to 1. */
  played: number;
  /** The playhead is over this print. */
  head: boolean;
  onOpen: (index: number) => void;
}) {
  const tilt = useMemo(() => (random(seed(id))() - 0.5) * 5.2, [id]);
  const wave = useMemo(() => bars(id), [id]);
  const label = STRIP_LABEL[state];
  return (
    <li className={`wtv-print-slot wtv-reel-${state}`} style={{ "--wtv-tilt": `${tilt.toFixed(2)}deg` } as React.CSSProperties}>
      {still ? (
        <button type="button" className="wtv-print" onClick={() => onOpen(index)} title={`${title}: show the prompt this clip was filmed from`}>
          <span className="wtv-print-exposure" aria-hidden="true">
            <img src={still} alt="" loading="lazy" />
            <span className="wtv-print-stamp">{label ?? timecode(start)}</span>
          </span>
          <span className="wtv-print-title">{title}</span>
        </button>
      ) : (
        // No picture yet: the chapter is a sticky note, its name and what it will say written by hand.
        <button type="button" className="wtv-print wtv-note" onClick={() => onOpen(index)} title={`${title}: show the prompt this clip was filmed from`}>
          <span className="wtv-note-tape" aria-hidden="true" />
          <span className="wtv-note-top">
            <span className="wtv-note-stamp">{label ?? timecode(start)}</span>
          </span>
          <span className="wtv-print-title">{title}</span>
          {note ? <span className="wtv-note-text">{note}</span> : null}
        </button>
      )}
      <span className="wtv-print-wave" aria-hidden="true">
        {wave.map((v, j) => (
          <i key={j} className={(j + 0.5) / BARS <= played ? "on" : ""} style={{ height: `${Math.round(v * 100)}%` }} />
        ))}
        {/* The playhead rides the right edge of a carrier as wide as the wave, moved with a transform: no layout as it travels. */}
        {head && <b className="wtv-print-head" style={{ transform: `translateX(${((played - 1) * 100).toFixed(2)}%)` }} />}
      </span>
    </li>
  );
});
