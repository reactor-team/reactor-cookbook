// The language-model work an episode starts with, begun when an article page lands
// instead of when Watch is pressed. The plan takes 20-30 s to write, and the first
// picture can't come before it and chapter 1's shot are ready. Asked for here, the plan
// comes back with chapter 1's shot, and the Worker has started the script edit, so by
// the time the viewer presses Watch the TV usually goes straight to filming. The episode
// asks in the same words (src/shared/requests.ts), so it gets the answer already on its
// way here rather than asking a second time.
//
// This file is in the small script every Wikipedia page loads: it imports types, and
// src/shared/requests.ts, which imports types only.

import type { PageData, PlanResponse, Vibe } from "../shared/show";
import { openingBody, planBody, titleOf } from "../shared/requests";

export { clipFormat, directorBody, planBody, scriptBody } from "../shared/requests";
export type PlanAnswer = Partial<PlanResponse> & { error?: string };
export type ShotAnswer = { prompt?: string; cached?: boolean; error?: string };
/** `at`: when the answer came (performance.now()). */
type Answer<T> = { ok: boolean; status: number; data: T; at: number };

const asked = new Map<string, Promise<Answer<unknown>>>();

/**
 * POST `body` to `url`, once per page: the same request again gets the answer to the
 * first, even while it is still on its way. Only a good answer is kept, so a failed
 * request is made again the next time it is asked for.
 */
export function ask<T>(url: string, body: unknown): Promise<Answer<T>> {
  const key = `${url} ${JSON.stringify(body)}`;
  let answer = asked.get(key);
  if (!answer) {
    answer = fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(async (res) => ({
      ok: res.ok,
      status: res.status,
      data: (await res.json().catch(() => ({}))) as unknown,
      at: performance.now(),
    }));
    asked.set(key, answer);
    answer.then(
      (a) => void (a.ok || asked.delete(key)),
      () => void asked.delete(key),
    );
  }
  return answer as Promise<Answer<T>>;
}

/** Put down `data` as the answer to POSTing `body` to `url`, unless that was asked already. */
function answered(url: string, body: unknown, data: unknown): void {
  const key = `${url} ${JSON.stringify(body)}`;
  if (!asked.has(key)) asked.set(key, Promise.resolve({ ok: true, status: 200, data, at: performance.now() }));
}

/**
 * The plan for an article's episode. A part-1 plan comes with its first chapter's shot (see plan() in
 * src/worker/api.ts): it is put down here as the answer to that /api/director request, so the
 * episode's chapter 1 asks for nothing.
 */
export function askPlan(page: Pick<PageData, "slug" | "lang">, vibe: Vibe, part: number): Promise<Answer<PlanAnswer>> {
  const planned = ask<PlanAnswer>("/api/plan", planBody(page, vibe, part));
  return planned.then((a) => {
    const p = a.data.plan;
    if (a.ok && p?.chapters[0] && a.data.opening) answered("/api/director", openingBody({ title: titleOf(page.slug), lang: page.lang }, p, Boolean(a.data.serious)), a.data.opening);
    return a;
  });
}

/**
 * Plan the article's episode in this show style, as the episode will ask for it. The Worker writes the
 * plan's first shot and starts its script edit as soon as the plan is ready, and keeps both, so the
 * page asks only for the plan. A later part's first chapter continues the part before it: its shot is
 * the page's to ask for, when the episode is opened on that part.
 */
export async function warm(page: Pick<PageData, "slug" | "lang"> & { title?: string }, vibe: Vibe, part: number): Promise<void> {
  const planned = await askPlan(page, vibe, part).catch(() => null);
  const p = planned?.ok ? planned.data.plan : undefined;
  if (!p?.chapters[0] || page.title === undefined || part === 1) return;
  void ask<ShotAnswer>("/api/director", openingBody({ title: page.title, lang: page.lang }, p, Boolean(planned!.data.serious))).catch(() => {});
}
