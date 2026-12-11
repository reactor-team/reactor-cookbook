// The language-model work an episode starts with, begun when an article page lands
// instead of when Watch is pressed. The plan takes 20-30 s to write, and the first
// picture can't come before it and chapter 1's shot are ready. Asked for here, both
// are usually done by the time the viewer presses Watch, and the TV goes straight
// to filming. The episode asks for them in the same words (planBody, directorBody),
// so it gets the answer already on its way here rather than asking a second time.
//
// This file is in the small script every Wikipedia page loads: it imports types only.

import type { ClipFormat, PageData, PlanResponse, PlannedChapter, Vibe } from "../shared/show";

type Plan = PlanResponse["plan"];
export type PlanAnswer = Partial<PlanResponse> & { error?: string };
export type ShotAnswer = { prompt?: string; cached?: boolean; error?: string };
type Answer<T> = { ok: boolean; status: number; data: T };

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
    }));
    asked.set(key, answer);
    answer.then(
      (a) => void (a.ok || asked.delete(key)),
      () => void asked.delete(key),
    );
  }
  return answer as Promise<Answer<T>>;
}

/** What /api/plan is asked for an article's episode. */
export function planBody(page: Pick<PageData, "slug" | "lang">, vibe: Vibe, part: number) {
  return { slug: page.slug, lang: page.lang, vibe, part };
}

/**
 * How a chapter is filmed (see "The shot type" in docs/EPISODES.md): `from` is the clip it continues,
 * `host` whether the host's caught face goes with it.
 */
export function clipFormat(chapter: PlannedChapter, from: string | null, host: boolean): ClipFormat {
  const pictures = (host ? 1 : 0) + (chapter.pictureSrc ? 1 : 0);
  return from || pictures ? { kind: "ref2va", pictures, tail: from ? 1 : null, host } : { kind: "t2va" };
}

/** What /api/director is asked for chapter `index` of plan `p`. */
export function directorBody(page: Pick<PageData, "title" | "lang">, p: Plan, serious: boolean, index: number, recent: string[], clip: ClipFormat) {
  const chapter = p.chapters[index];
  return {
    serious,
    title: page.title,
    lang: page.lang,
    show: p.show,
    format: p.format,
    bible: p.bible,
    voice: p.voice,
    chapter,
    number: index + 1,
    total: p.chapters.length,
    picture: chapter.pictureCaption ?? undefined,
    recent,
    clip,
    nextBeat: p.chapters[index + 1]?.beat,
  };
}

/**
 * Plan the article's episode in this show style, then have chapter 1's shot written, as the
 * episode will ask for them. Chapter 1 never continues a clip or has the host's face yet, and
 * comes first, with no prompts before it. Without `title`, only the plan (another page's article).
 */
export async function warm(page: Pick<PageData, "slug" | "lang"> & { title?: string }, vibe: Vibe, part: number): Promise<void> {
  const planned = await ask<PlanAnswer>("/api/plan", planBody(page, vibe, part)).catch(() => null);
  const p = planned?.ok ? planned.data.plan : undefined;
  if (!p?.chapters[0] || page.title === undefined) return;
  const clip = clipFormat(p.chapters[0], null, false);
  void ask<ShotAnswer>("/api/director", directorBody({ title: page.title, lang: page.lang }, p, Boolean(planned!.data.serious), 0, [], clip)).catch(() => {});
}
