/** The packing benchmark, as scripts/kit-data.mjs wrote it. Times are in
 * milliseconds from the first scored frame, on the client's clock. A scene starts
 * when its first frame is sent. `step` is the model's own time, measured on the server. */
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

/** The model's own time for the first correct answer to a scene, if one came before the next scene. */
function firstRight(session: Session, index: number) {
  const [start, , expected] = session.scenes[index];
  const end = session.scenes[index + 1]?.[0] ?? session.end;
  return session.replies.find(reply => reply[0] >= start && reply[0] < end && reply[2] === expected && reply[1] <= end)?.[3] ?? Infinity;
}

/** The recorded change from one checklist to another whose model time is closest to `target`. */
export function typicalChange({ choices, sessions }: Recording, gpu: string, from: string, to: string, target: number) {
  const changes = sessions.filter(session => session.gpu === gpu).flatMap(session => session.scenes.flatMap((scene, index) => {
    const previous = session.scenes[index - 1];
    if (!previous || choices[previous[2]] !== from || choices[scene[2]] !== to) return [];
    return [{ before: previous[1], after: scene[1], step: firstRight(session, index) }];
  }));
  return changes.sort((a, b) => Math.abs(a.step - target) - Math.abs(b.step - target))[0];
}

/** Nearest-rank percentile, the same rule the study uses. */
export function percentile(values: number[], share: number) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(Math.ceil(sorted.length * share) - 1, 0)];
}
