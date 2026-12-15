// Scrape one Wikipedia article: its plain text split into sections, and the
// pictures on it with their captions and the section each sits in. Server only.

export type Section = { index: number; level: number; heading: string; text: string };
export type Picture = { index: number; section: number; caption: string; file: string; src: string; lead: boolean };
export type Article = {
  lang: string;
  title: string;
  slug: string;
  description: string;
  url: string;
  lead: string;
  sections: Section[];
  pictures: Picture[];
};

import { APP, EPISODE } from "../shared/config";
import { isCommons } from "../shared/credit";

// Wikimedia asks every client to identify itself: set APP.userAgent in src/shared/config.ts.
export const UA = APP.userAgent;
const SKIP = /^(See also|References|Notes|Further reading|External links|Bibliography|Sources|Citations|Footnotes|Explanatory notes|Works cited|Gallery)$/i;

/**
 * A Wikipedia edition's code, or "en". Most are a language code ("cs", "ceb"), but not all:
 * "simple", "zh-min-nan" and "be-x-old" are editions too. The pattern only has to keep the
 * host on wikipedia.org; an edition that doesn't exist is Wikipedia's to answer.
 */
export function cleanLang(lang: string | undefined | null): string {
  return lang && /^[a-z]{2,12}(-[a-z]{1,12}){0,2}$/.test(lang) ? lang : "en";
}

/** Which part a request asks for: a whole number from 1 to the most parts an article gets. */
export function cleanPart(value: unknown): number {
  const n = Math.floor(Number(value));
  return n >= 1 && n <= EPISODE.maxParts ? n : 1;
}

/** A language an article is also written in: the edition's code, the language's own name, and the article's title there. */
export type ArticleLanguage = { lang: string; name: string; title: string };

/** The other language editions that have this article, from Wikipedia's own list of them (its "languages" menu). */
export async function articleLanguages(slug: string, lang: string): Promise<ArticleLanguage[]> {
  type Links = { query?: { pages?: { langlinks?: { lang: string; title: string; autonym?: string }[] }[] } };
  const url = `https://${lang}.wikipedia.org/w/api.php?action=query&prop=langlinks&lllimit=500&llprop=autonym&redirects=1&format=json&formatversion=2&titles=${encodeURIComponent(slug.replace(/_/g, " "))}`;
  const links = (await get<Links>(url))?.query?.pages?.[0]?.langlinks ?? [];
  return links
    .filter((l) => cleanLang(l.lang) === l.lang && l.title)
    .map((l) => ({ lang: l.lang, name: l.autonym || l.lang, title: l.title }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

async function get<T>(url: string): Promise<T | null> {
  const res = await fetch(url, { headers: { "User-Agent": UA, Accept: "application/json" }, cf: { cacheTtl: 3600, cacheEverything: true } });
  if (!res.ok) return null;
  return (await res.json()) as T;
}

type Summary = { title: string; description?: string; extract?: string; type?: string; titles?: { canonical: string }; content_urls?: { desktop?: { page?: string } } };
type MediaList = { items: { type: string; section_id: number; leadImage?: boolean; title: string; caption?: { text?: string }; srcset?: { src: string }[] }[] };
type Extract = { query?: { pages?: { missing?: boolean; title: string; extract?: string }[] } };

export async function fetchArticle(slug: string, langIn?: string): Promise<Article | null> {
  const lang = cleanLang(langIn);
  const host = `https://${lang}.wikipedia.org`;
  const key = encodeURIComponent(slug.replace(/ /g, "_"));
  const [summary, extract, media] = await Promise.all([
    get<Summary>(`${host}/api/rest_v1/page/summary/${key}?redirect=true`),
    get<Extract>(`${host}/w/api.php?action=query&prop=extracts&explaintext=1&exsectionformat=wiki&redirects=1&format=json&formatversion=2&titles=${key}`),
    get<MediaList>(`${host}/api/rest_v1/page/media-list/${key}?redirect=true`),
  ]);
  const page = extract?.query?.pages?.[0];
  if (!summary || !page || page.missing || !page.extract) return null;

  const sections = splitSections(page.extract);
  const pictures: Picture[] = [];
  for (const item of media?.items ?? []) {
    if (item.type !== "image" || !item.srcset?.length) continue;
    if (/\.(svg|gif|tiff?)$/i.test(item.title) && !item.leadImage) continue; // diagrams, logos, animations
    if (!isCommons(item.srcset[0].src)) continue; // a file kept on one edition is often non-free (isCommons())
    pictures.push({
      index: pictures.length,
      section: item.section_id ?? 0,
      caption: (item.caption?.text ?? "").replace(/\s+/g, " ").trim().slice(0, 240),
      file: item.title.replace(/^File:/, "").replace(/_/g, " "),
      src: biggerThumb(item.srcset[0].src),
      lead: Boolean(item.leadImage),
    });
    if (pictures.length >= 24) break;
  }

  const canonical = summary.titles?.canonical ?? key;
  return {
    lang,
    title: summary.title.replace(/<[^>]+>/g, ""),
    slug: canonical,
    description: summary.description ?? "",
    url: summary.content_urls?.desktop?.page ?? `${host}/wiki/${canonical}`,
    lead: sections[0]?.text || summary.extract || "",
    sections,
    pictures,
  };
}

function splitSections(text: string): Section[] {
  const out: Section[] = [];
  const re = /^(={2,6})\s*(.+?)\s*\1\s*$/gm;
  let last = 0;
  let current: Omit<Section, "text"> = { index: 0, level: 1, heading: "Introduction" };
  let m: RegExpExecArray | null;
  let index = 0;
  while ((m = re.exec(text))) {
    out.push({ ...current, text: tidy(text.slice(last, m.index)) });
    index += 1;
    current = { index, level: m[1].length, heading: m[2] };
    last = m.index + m[0].length;
  }
  out.push({ ...current, text: tidy(text.slice(last)) });
  // Keep the section numbering (media-list's section_id counts every heading),
  // but drop reference lists and empty parents' noise from what we show.
  return out.filter((s) => !SKIP.test(s.heading) && (s.text.length > 0 || s.level <= 2));
}

function tidy(s: string): string {
  return s.replace(/\n{3,}/g, "\n\n").trim();
}

/** Media-list gives 500px thumbs; ask for the 960px bucket for a sharper reference. */
function biggerThumb(src: string): string {
  const abs = src.startsWith("//") ? `https:${src}` : src;
  return abs.replace(/\/(\d+)px-([^/?]+)(\?.*)?$/, (_all, _w, name) => `/960px-${name}`);
}

/** A section with enough text to explain something, not just a heading or a line. */
const REAL_SECTION = 400;

/** How many sections of an article have real text: the planner uses it to judge how many stories the article holds. */
export function fullSections(a: Article): number {
  return a.sections.filter((s) => s.index > 0 && s.text.length >= REAL_SECTION).length;
}

/** How much of the article the planner reads for an episode of `chapters`. A short episode still reads far into it: its one story may start anywhere. */
export function digestBudget(chapters: number): number {
  return Math.min(24000, 9000 + chapters * 1100);
}

/** The words of an article worth sending to the planner: lead plus a slice of each section. */
export function digest(a: Article, budget = 9000): string {
  const parts: string[] = [];
  let used = 0;
  for (const s of a.sections) {
    const cap = s.index === 0 ? 1800 : 700;
    const body = s.text.slice(0, cap);
    const chunk = `${"#".repeat(Math.min(s.level, 3))} [section ${s.index}] ${s.heading}\n${body}`;
    if (used + chunk.length > budget) break;
    parts.push(chunk);
    used += chunk.length;
  }
  return parts.join("\n\n");
}
