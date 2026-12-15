import { useEffect, useState } from "react";
import { TOPICS } from "../shared/topics";
import { vibeParam } from "../shared/vibe-link";

/** How many thumbnails the end card shows, and how many topics are asked about to fill them. */
const SHOWN = 5;
const ASKED = 9;

type Topic = { title: string; href: string; picture: string };
type Page = { title: string; missing?: boolean; thumbnail?: { source: string }; langlinks?: { title: string }[] };

/**
 * A few topics at random, each with its picture: one request to Wikipedia's
 * API, from the browser. In another language the same request asks for each
 * article's title there, and a topic that language has no article on is left out.
 */
async function pickTopics(lang: string, style: { label: string }, except: string[]): Promise<Topic[]> {
  const titles = TOPICS.filter((t) => !except.includes(t))
    .map((t) => ({ t, at: Math.random() }))
    .sort((a, b) => a.at - b.at)
    .slice(0, ASKED)
    .map((x) => x.t);
  const there = lang === "en" ? null : { prop: "pageimages|langlinks", lllang: lang, lllimit: "max" };
  const query = new URLSearchParams({ action: "query", format: "json", formatversion: "2", origin: "*", redirects: "1", titles: titles.join("|"), prop: "pageimages", piprop: "thumbnail", pithumbsize: "320", pilimit: "max", ...there });
  const res = await fetch(`https://en.wikipedia.org/w/api.php?${query}`);
  const pages = ((await res.json()) as { query?: { pages?: Page[] } }).query?.pages ?? [];
  const link = new URLSearchParams({ watch: "tv", vibe: vibeParam(style) });
  if (lang !== "en") link.set("lang", lang);
  return pages
    .flatMap((p) => {
      const title = there ? p.langlinks?.[0]?.title : p.title;
      const picture = p.thumbnail?.source;
      return title && picture && !p.missing ? [{ title, picture, href: `/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}?${link}` }] : [];
    })
    .slice(0, SHOWN);
}

/** The end card's gallery: what to watch next. Nothing is shown until the pictures' addresses arrive, or if they never do. */
export function Topics({ lang, style, except, heading = "What to watch next" }: { lang: string; style: { label: string }; except: string[]; heading?: string }) {
  const [topics, setTopics] = useState<Topic[]>([]);
  // Asked once per card: `except` is a new array on every render.
  const skip = except.join("|");
  useEffect(() => {
    let wanted = true;
    pickTopics(lang, style, skip.split("|")).then((t) => wanted && setTopics(t), () => {});
    return () => {
      wanted = false;
    };
  }, [lang, style, skip]);
  if (!topics.length) return null;
  return (
    <section className="wtv-topics-box" aria-labelledby="wtv-topics-title">
      <h3 id="wtv-topics-title">{heading}</h3>
      <div className="wtv-topics">
        {topics.map((t) => (
          <a key={t.href} className="wtv-print" href={t.href} title={`Watch ${t.title}`}>
            <span className="wtv-print-exposure" aria-hidden="true">
              <img src={t.picture} alt="" />
            </span>
            <span className="wtv-print-title">{t.title}</span>
          </a>
        ))}
      </div>
    </section>
  );
}
