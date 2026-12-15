// An episode's plan, script and shots, as the Worker writes them. The page asks for them when an
// article lands, not when Watch is pressed: the plan takes a few seconds to half a minute, and the
// first picture can't come before it. One request (POST /api/episode) is answered with a stream of
// events, each sent the moment it is ready (see episode() in src/worker/api.ts), and a feed keeps
// what has come so far. The TV asks for the same feed and finds it there, whole or still coming.
//
// This file is in the small script every Wikipedia page loads: it imports types, and
// src/shared/requests.ts, which imports types only.

import type { EpisodeEvent, PageData, PlanResponse, ScriptEdit, Vibe } from "../shared/show";
import { episodeBody } from "../shared/requests";

export type PlanEvent = Extract<EpisodeEvent, { type: "plan" }>;
export type ShotEvent = Extract<EpisodeEvent, { type: "shot"; error?: undefined }>;
export type ScriptEvent = Extract<EpisodeEvent, { type: "script"; error?: undefined }>;

/** One part of an article's episode, as it arrives. */
export type Feed = {
  /** The plan, and when it came (performance.now()). Rejects, with the reason, if there is none. */
  plan: Promise<{ answer: PlanResponse; at: number }>;
  /** The script editor's order and lines, or null if it failed: the plan's own script is then filmed. */
  script: Promise<(ScriptEdit & Pick<ScriptEvent, "cached" | "ms">) | null>;
  /** The shot of the chapter at `index` of the running order (after the script), or null if its director failed. */
  shot(index: number): Promise<ShotEvent | null>;
};

type Settle<T> = { promise: Promise<T>; resolve: (value: T) => void; reject: (reason: unknown) => void };
function pending<T>(): Settle<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => ((resolve = yes), (reject = no)));
  return { promise, resolve, reject };
}

/** Read a stream of server-sent events, calling `each` with every event's data. */
async function events(res: Response, each: (event: EpisodeEvent) => void): Promise<void> {
  const reader = res.body!.getReader();
  const text = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += text.decode(value, { stream: true });
    for (let end = buffer.indexOf("\n\n"); end >= 0; end = buffer.indexOf("\n\n")) {
      const data = buffer.slice(0, end).split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5)).join("\n");
      buffer = buffer.slice(end + 2);
      if (data) each(JSON.parse(data) as EpisodeEvent);
    }
  }
}

const feeds = new Map<string, Feed>();

/**
 * The feed for part `part` of an article's episode in a show style: asked for once per page, however
 * often it is wanted. A feed that failed, or broke off before its end, is asked for again next time.
 */
export function episodeFeed(page: Pick<PageData, "slug" | "lang">, vibe: Vibe, part: number): Feed {
  const body = JSON.stringify(episodeBody(page, vibe, part));
  const kept = feeds.get(body);
  if (kept) return kept;

  const plan = pending<{ answer: PlanResponse; at: number }>();
  const script = pending<Awaited<Feed["script"]>>();
  const shots = new Map<number, Settle<ShotEvent | null>>();
  const shot = (index: number) => {
    let s = shots.get(index);
    if (!s) shots.set(index, (s = pending()));
    // The stream has ended: a shot that never came is not coming.
    if (over) s.resolve(null);
    return s;
  };
  let over = false;
  let whole = false;
  // A page that only warms the feed never looks at a failed plan.
  plan.promise.catch(() => {});

  const take = (event: EpisodeEvent) => {
    if (event.type === "plan") {
      const { type: _type, ...answer } = event;
      plan.resolve({ answer, at: performance.now() });
    } else if (event.type === "script") script.resolve(event.error === undefined ? { order: event.order, lines: event.lines, cached: event.cached, ms: event.ms } : null);
    else if (event.type === "shot") shot(event.index).resolve(event.error === undefined ? event : null);
    else if (event.type === "error") plan.reject(new Error(event.error));
    else if (event.type === "done") whole = true;
  };

  void fetch("/api/episode", { method: "POST", headers: { "Content-Type": "application/json" }, body })
    .then(async (res) => {
      // Refused before any work began (too many requests, a bad request): the answer says why.
      if (!res.ok || !res.body) throw new Error(((await res.json().catch(() => ({}))) as { error?: string }).error ?? `The showrunner failed (${res.status}).`);
      await events(res, take);
    })
    .catch((error: unknown) => plan.reject(error instanceof Error ? error : new Error("The showrunner could not be reached.")))
    .finally(() => {
      over = true;
      if (!whole) feeds.delete(body);
      // Whatever has not come by now never will: the episode goes on without it.
      plan.reject(new Error("The showrunner stopped before the plan was written."));
      script.resolve(null);
      for (const s of shots.values()) s.resolve(null);
    });

  const feed: Feed = { plan: plan.promise, script: script.promise, shot: (index) => shot(index).promise };
  feeds.set(body, feed);
  return feed;
}
