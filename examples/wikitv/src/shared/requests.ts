// The bodies of the episode's language-model requests: /api/plan, /api/director and /api/script.
// The page builds them to ask, and the Worker builds the same ones to answer before it is asked
// (see "Starting before Watch" in docs/EPISODES.md). A cached answer is found by the text of its
// request, so both sides must build them here, in the same words.
//
// The small script every Wikipedia page loads imports this file: it imports types only.

import type { ClipFormat, PageData, PlanResponse, PlannedChapter, Vibe } from "./show";

type Plan = PlanResponse["plan"];

/** What /api/plan is asked for an article's episode. */
export function planBody(page: Pick<PageData, "slug" | "lang">, vibe: Vibe, part: number) {
  return { slug: page.slug, lang: page.lang, vibe, part };
}

/** An article's title as the page names it: its slug with spaces. The Worker names it the same way. */
export const titleOf = (slug: string) => slug.replace(/_/g, " ");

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
    look: p.look,
    bible: p.bible,
    voice: p.voice,
    chapter,
    number: index + 1,
    total: p.chapters.length,
    picture: chapter.pictureCaption ?? undefined,
    recent,
    clip,
    nextBeat: p.chapters[index + 1]?.beat,
    // The opening often falls outside the recent clips by the time the editor's chosen close is filmed.
    openingBeat: index > 0 && index === p.chapters.length - 1 ? p.chapters[0].beat : undefined,
  };
}

/**
 * What /api/director is asked for the first chapter of an article's programme: it never continues a
 * clip, the host's face isn't caught yet, and no shots come before it. The same for the episode's
 * opening and for an article the channel goes on to.
 */
export function openingBody(page: Pick<PageData, "title" | "lang">, p: Plan, serious: boolean) {
  return directorBody(page, p, serious, 0, [], clipFormat(p.chapters[0], null, false));
}

/** What /api/script is asked for part `n` of an article, in show style `vibe`. */
export function scriptBody(page: Pick<PageData, "title" | "lang">, p: Plan, serious: boolean, vibe: Vibe, n: number) {
  return {
    title: page.title,
    lang: page.lang,
    serious,
    vibe,
    show: p.show,
    format: p.format,
    voice: p.voice,
    story: p.story,
    // A part of a series runs on from the one before it and into the one after: no welcome, no goodbye.
    joins: { before: n > 1, after: Boolean(p.next) },
    chapters: p.chapters.map((c, i) => ({ title: c.title, beat: c.beat, line: c.line, dark: c.dark, host: c.host, fact: p.facts?.[i] })),
  };
}
