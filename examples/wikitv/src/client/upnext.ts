// What plays after an article's last part: a related article, so the channel goes
// on down the rabbit hole until the viewer turns it off. It is picked from
// Wikipedia's own "more like this" search (CirrusSearch's morelike:), asked from
// the browser like the end card's topics (Topics.tsx), in the article's language.

import { TOPICS } from "../shared/topics";
import { vibeParam } from "../shared/vibe-link";

/** An article the channel can go on to. */
export type Article = { slug: string; title: string; picture?: string; about?: string };

type Page = { title: string; missing?: boolean; description?: string; thumbnail?: { source: string }; pageprops?: { disambiguation?: string }; pageviews?: Record<string, number | null> };

/** Lists, outlines and the like have no story of their own to tell. */
const NO_STORY = /^(lists?|index|outline|timeline|glossary|bibliography) of /i;

/** One title inside the other ("Aerogel" and "Silica aerogel"): too close to be the next programme. */
const alike = (a: string, b: string) => {
  const x = a.toLowerCase().replace(/_/g, " ");
  const y = b.toLowerCase().replace(/_/g, " ");
  return x.includes(y) || y.includes(x);
};

/** How many people read an article in the last week. */
const readers = (p: Page) => Object.values(p.pageviews ?? {}).reduce<number>((sum, n) => sum + (n ?? 0), 0);

/**
 * A related article that hasn't been on yet, or null. The search alone runs narrow fast (from Octopus
 * to one deep-sea species after another), so of its matches it takes one of the three most read this
 * week, at random, preferring one with a lead picture: its episode then has something real to film.
 * In English, a topic from the home page's list stands in when the search finds nothing.
 */
export async function relatedArticle(lang: string, from: string, seen: string[]): Promise<Article | null> {
  const query = new URLSearchParams({
    action: "query", format: "json", formatversion: "2", origin: "*",
    generator: "search", gsrsearch: `morelike:${from}`, gsrnamespace: "0", gsrlimit: "10",
    prop: "pageimages|description|pageprops|pageviews", piprop: "thumbnail", pithumbsize: "320", ppprop: "disambiguation", pvipdays: "7",
  });
  let pages: Page[] = [];
  try {
    const res = await fetch(`https://${lang}.wikipedia.org/w/api.php?${query}`);
    if (res.ok) pages = ((await res.json()) as { query?: { pages?: Page[] } }).query?.pages ?? [];
  } catch {
    // no network to Wikipedia's API: fall through to the topics
  }
  const fresh = pages
    .filter((p) => !p.missing && !p.pageprops?.disambiguation && !NO_STORY.test(p.title) && !seen.some((s) => alike(s, p.title)))
    .sort((a, b) => readers(b) - readers(a));
  const pictured = fresh.filter((p) => p.thumbnail);
  const pool = (pictured.length ? pictured : fresh).slice(0, 3);
  const pick = pool[Math.floor(Math.random() * pool.length)];
  if (pick) return { slug: pick.title.replace(/ /g, "_"), title: pick.title, picture: pick.thumbnail?.source, about: pick.description };
  if (lang !== "en") return null;
  const topics = TOPICS.filter((t) => !seen.some((s) => alike(s, t)));
  const topic = topics[Math.floor(Math.random() * topics.length)];
  return topic ? { slug: topic.replace(/ /g, "_"), title: topic } : null;
}

/** The link that opens an article straight on the TV, in this language and show style. */
export function watchHref(article: Pick<Article, "slug">, lang: string, style: { label: string }): string {
  const q = new URLSearchParams({ watch: "tv", vibe: vibeParam(style) });
  if (lang !== "en") q.set("lang", lang);
  return `/wiki/${encodeURIComponent(article.slug)}?${q}`;
}
