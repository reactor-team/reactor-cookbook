/**
 * Checklist: put things on a table or take them off, and the list follows.
 *
 * The table is one of the 32 pictures from the benchmark. In a live session the visitor's changes go
 * to the model. Without one, each change plays a time when the B200 was shown that same change, with
 * the replies it gave then, when they came, right or wrong.
 */
import type { Source } from "./program";
import { catchUp, GPUS, replyAt, sceneAt, type Recording, type Session } from "./recording";

export type Item = "mug" | "notebook";
export const ITEMS: [Item, string][] = [["mug", "Mug"], ["notebook", "Notebook"]];
export type Table = Record<Item, boolean>;
/** What the list said at some moment of a recording. `after` is set once it was right. */
export interface Shown { visible: string[]; unclear: boolean; step: number; right: boolean; after?: number }

const WIDE = 448, HIGH = 336;
/** The rows of frames.png. Each has the same eight arrangements of the table. */
const ROWS = ["both", "mug", "neither", "notebook"];
/** In these arrangements the mug is on the left. */
const MUG_LEFT = [0, 1, 4, 7];
/** The gap between the two objects in each arrangement, in the picture's pixels. */
const GAPS = [207, 204, 243, 240, 203, 241, 239, 206];
const SLIDE_MS = 260;
const CHANGE_MS = 3200;

const name = (table: Table) => table.mug ? table.notebook ? "both" : "mug" : table.notebook ? "notebook" : "neither";
const holds = (choice: string, item: Item) => choice === "both" || choice === item;

export function createTable(sheet: HTMLImageElement, recording: Recording, view: {
  /** The table changed, by hand or by itself. */
  onChange(table: Table): void;
  /** The recorded list at this moment. */
  onShown(shown: Shown | undefined): void;
}) {
  const sessions = recording.sessions.filter(session => session.gpu === GPUS[0].id);
  const table: Table = { mug: true, notebook: true };
  let place = 0;
  let auto = true, live = false;
  let slide: { item: Item; since: number; added: boolean } | undefined;
  let waited = 0, turn = 0;
  /** What is being played: a whole session, or one change from it. */
  let session: Session = sessions[0], time = 0, until = Infinity, playing = false, scene = -1;
  const used = new Map<string, number>();

  const crop = (row: string, x = 0, wide = WIDE) => [place * WIDE + x, ROWS.indexOf(row) * HIGH, wide, HIGH] as const;

  const colors = (() => {
    const ctx = new OffscreenCanvas(WIDE * 8, 1).getContext("2d")!;
    ctx.drawImage(sheet, 0, 2 * HIGH, WIDE * 8, 1, 0, 0, WIDE * 8, 1);
    const { data } = ctx.getImageData(0, 0, WIDE * 8, 1);
    return GAPS.map((_, at) => `rgb(${[...data.slice(at * WIDE * 4 + 40, at * WIDE * 4 + 43)].join(" ")})`);
  })();

  const source: Source = {
    smooth: true,
    size: () => [WIDE, HIGH],
    tick,
    draw(ctx) {
      const part = slide ? Math.min(1, (performance.now() - slide.since) / SLIDE_MS) : 1;
      if (!slide || part === 1) {
        slide = undefined;
        ctx.drawImage(sheet, ...crop(name(table)), 0, 0, WIDE, HIGH);
        return;
      }
      // Each object keeps to its own side, so one side can slide while the other holds still.
      const { item, added } = slide, ease = added ? (1 - part) ** 3 : part ** 3;
      const left = MUG_LEFT.includes(place) === (item === "mug");
      const x = left ? 0 : GAPS[place], wide = left ? GAPS[place] : WIDE - GAPS[place];
      ctx.drawImage(sheet, ...crop(name({ ...table, [item]: false })), 0, 0, WIDE, HIGH);
      ctx.drawImage(sheet, ...crop(item, x, wide), x, -ease * HIGH, wide, HIGH);
    },
  };

  function set(next: Table) {
    Object.assign(table, next);
    view.onChange({ ...table });
  }

  /** Finds a recorded change from what's on the table now to what the visitor wants. It prefers the
   * same arrangement, so only that object moves, and goes through every match in turn. */
  function find(from: string, to: string) {
    const all = sessions.flatMap(run => run.scenes.flatMap((entry, index) => {
      const before = run.scenes[index - 1];
      return before && recording.choices[before[2]] === from && recording.choices[entry[2]] === to
        ? [{ run, index, same: entry[1] % 8 === place }] : [];
    }));
    const same = all.filter(change => change.same), key = `${from} ${to} ${place}`;
    const choices = same.length ? same : all, next = used.get(key) ?? 0;
    used.set(key, next + 1);
    return choices[next % choices.length];
  }

  function toggle(item: Item) {
    auto = false;
    const next = { ...table, [item]: !table[item] };
    if (live) {
      slide = { item, since: performance.now(), added: next[item] };
      return set(next);
    }
    const { run, index } = find(name(table), name(next));
    session = run;
    scene = -1;
    time = run.scenes[index][0];
    until = run.scenes[index + 1]?.[0] ?? run.end;
    playing = true;
    show();
  }

  function show() {
    const at = sceneAt(session, time), [start, frame, expected] = session.scenes[at];
    if (scene !== at) {
      scene = at;
      place = frame % 8;
      const now = recording.choices[expected];
      set({ mug: holds(now, "mug"), notebook: holds(now, "notebook") });
    }
    const reply = replyAt(session, time);
    if (!reply) return view.onShown(undefined);
    const choice = recording.choices[reply[2]], after = catchUp(session, at);
    view.onShown({ visible: ITEMS.filter(([item]) => holds(choice, item)).map(([, label]) => label), unclear: choice === "unclear",
      step: reply[3], right: reply[2] === expected, after: time - start >= after ? after : undefined });
  }

  function tick(ms: number) {
    if (live) {
      waited += ms;
      if (!auto || waited < CHANGE_MS) return;
      waited = 0;
      // Mug off, notebook off, mug on, notebook on.
      const [item] = ITEMS[turn++ % 2];
      slide = { item, since: performance.now(), added: !table[item] };
      return set({ ...table, [item]: !table[item] });
    }
    if (!playing) return;
    time += Math.min(ms, 100);
    if (time >= until) { time = until - .1; playing = false; }
    else if (time >= session.end) time = 0;
    show();
  }

  return {
    source, toggle,
    /** Starts over. `moving` lets it change by itself until the visitor does it. */
    start(isLive: boolean, moving: boolean) {
      live = isLive;
      auto = moving;
      waited = 0;
      slide = undefined;
      if (live) return view.onChange({ ...table });
      session = sessions[0];
      // Standing still, it shows a moment with both things on the table and the list caught up.
      time = moving ? 0 : session.scenes.find(([, , choice]) => recording.choices[choice] === "both")![0] + 1500;
      until = Infinity;
      playing = moving;
      scene = -1;
      show();
    },
    /** Whether it changes by itself. It stops once the visitor changes something. */
    get auto() { return auto; },
    set auto(moving: boolean) {
      auto = moving;
      waited = 0;
      if (live) return;
      if (moving) until = Infinity;
      playing = moving;
    },
    /** The object that a place in the picture belongs to. */
    at: (x: number): Item => (x * WIDE < GAPS[place]) === MUG_LEFT.includes(place) ? "mug" : "notebook",
    get color() { return colors[place]; },
    /** The frame of frames.png on the table, for the tests. */
    get frame() { return ROWS.indexOf(name(table)) * 8 + place; },
  };
}
