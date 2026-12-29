/** The packing benchmark, as scripts/kit-data.mjs wrote it. Times are in
 * milliseconds from the first scored frame, on the client's clock. A scene starts
 * when its first frame is sent. */
export interface Recording {
  choices: string[];
  frames: string[];
  columns: number;
  sessions: Session[];
}

type Scene = [start: number, frame: number, expected: number];
type Reply = [sent: number, received: number, choice: number, step: number];

export interface Session {
  gpu: string;
  start: string;
  seed: number;
  recorded: string;
  end: number;
  scenes: Scene[];
  replies: Reply[];
}

export const GPUS = [
  { id: "NVIDIA_B200", name: "B200" },
  { id: "NVIDIA_RTX6000_PRO", name: "RTX PRO 6000" },
] as const;

let recording: Promise<Recording> | undefined;
/** Fetched once, and again only if that failed. */
export function loadRecording(): Promise<Recording> {
  return recording ??= fetch("/kit/replies.json").then(response => {
    if (!response.ok) throw new Error("The recording could not be loaded.");
    return response.json() as Promise<Recording>;
  }).catch(error => { recording = undefined; throw error; });
}

/** Index of the last entry whose time is at or before `time`, or -1. */
function lastAt<T>(items: readonly T[], time: number, at: (item: T) => number) {
  let low = 0, high = items.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (at(items[middle]) <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

export const sceneAt = (session: Session, time: number) =>
  Math.max(0, lastAt(session.scenes, time, scene => scene[0]));

/** The newest reply that had arrived at `time`. */
export const replyAt = (session: Session, time: number): Reply | undefined =>
  session.replies[lastAt(session.replies, time, reply => reply[1])];

/** The time from sending a scene's first frame until its first correct answer arrived. */
export function catchUp(session: Session, index: number) {
  const [start, , expected] = session.scenes[index];
  const end = session.scenes[index + 1]?.[0] ?? session.end;
  const sent = session.replies.filter(reply => reply[0] >= start && reply[0] < end);
  const first = sent.find(reply => reply[2] === expected && reply[1] <= end);
  return first ? first[1] - start : Infinity;
}

/** The catch-up time of every scene change, fastest first. */
export function catchUps(sessions: readonly Session[]) {
  return sessions.flatMap(session => session.scenes.map((_, index) => catchUp(session, index))).sort((a, b) => a - b);
}

/** The recorded change from one checklist to another whose time is closest to `target`. */
export function typicalChange({ choices, sessions }: Recording, gpu: string, from: string, to: string, target: number) {
  const changes = sessions.filter(session => session.gpu === gpu).flatMap(session => session.scenes.flatMap((scene, index) => {
    const previous = session.scenes[index - 1];
    if (!previous || choices[previous[2]] !== from || choices[scene[2]] !== to) return [];
    return [{ before: previous[1], after: scene[1], time: catchUp(session, index) }];
  }));
  return changes.sort((a, b) => Math.abs(a.time - target) - Math.abs(b.time - target))[0];
}

/** Nearest-rank percentile, the same rule the study uses. */
export function percentile(values: number[], share: number) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(Math.ceil(sorted.length * share) - 1, 0)];
}
