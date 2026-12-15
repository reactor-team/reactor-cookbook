// The home page: the station's front door, in Wikipedia's dress. It says one thing
// first, and shows it: any Wikipedia article can be watched. The hero has the
// promise, the search that is the way in, and a picture of what happens (an
// article with its Watch button, and the TV playing it). Then the three steps,
// tonight's line-up (ten articles drawn afresh from the topic list on every visit,
// each a link that starts its episode, and one to read it), and the show styles,
// each starting a topic in that style. The Worker writes the whole page, links and
// all, and the app's stylesheet dresses it: the page needs no script. One small script
// (src/client/home.ts) counts the visit, and only when analytics are on.

import { busyNotice } from "./capacity";
import { TAG_LINE, styleTags } from "./wiki";
import { UA } from "./article";
import { APP, reactorUrl } from "../shared/config";
import { markSvg } from "../shared/mark";
import { INDEPENDENT, LICENSE } from "../shared/credit";
import { VIBES, type Analytics, type Vibe } from "../shared/show";
import { vibeParam } from "../shared/vibe-link";
import { TOPICS } from "../shared/topics";

/** How many articles the line-up shows. */
const SHOWN = 10;
/** The most titles Wikipedia's API answers about in one request. */
const BATCH = 50;
/** How long the topics' pictures and descriptions are kept before they are asked for again. */
const KEPT_MS = 3_600_000;

type Pick = { title: string; picture: string; about: string };
type Page = { title: string; missing?: boolean; description?: string; thumbnail?: { source: string }; extract?: string };

const esc = (text: string) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const wikiPath = (title: string) => `/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`;

/** Ask Wikipedia's API. The address is the same for the same question, so Cloudflare keeps the answer for an hour. */
async function api<T>(params: Record<string, string>): Promise<T> {
  const query = new URLSearchParams({ action: "query", format: "json", formatversion: "2", redirects: "1", ...params });
  const res = await fetch(`https://en.wikipedia.org/w/api.php?${query}`, { headers: { "User-Agent": UA, Accept: "application/json" }, cf: { cacheTtl: KEPT_MS / 1000, cacheEverything: true } });
  if (!res.ok) throw new Error(`Wikipedia answered ${res.status}`);
  return (await res.json()) as T;
}

/** One batch of topics, each with its picture and Wikipedia's one-line description of it. */
async function batch(titles: string[]): Promise<Pick[]> {
  const data = await api<{ query?: { pages?: Page[] } }>({ titles: titles.join("|"), prop: "pageimages|description", piprop: "thumbnail", pithumbsize: "480", pilimit: "max" });
  return (data.query?.pages ?? []).flatMap((p) => (p.thumbnail && !p.missing ? [{ title: p.title, picture: p.thumbnail.source, about: p.description ?? "" }] : []));
}

/** Every topic that has a picture: asked for once, then kept in this Worker's memory for an hour. A failed answer is not kept. */
let kept: { at: number; all: Promise<Pick[]> } | null = null;
function pool(): Promise<Pick[]> {
  if (!kept || Date.now() - kept.at > KEPT_MS) {
    const batches = Array.from({ length: Math.ceil(TOPICS.length / BATCH) }, (_, i) => batch(TOPICS.slice(i * BATCH, (i + 1) * BATCH)));
    const all = Promise.all(batches).then((b) => b.flat());
    all.catch(() => (kept = null));
    kept = { at: Date.now(), all };
  }
  return kept.all;
}

/** This visit's line-up, at random, so a refresh brings others. */
function shuffled(all: Pick[]): Pick[] {
  return all
    .map((p) => ({ p, at: Math.random() }))
    .sort((a, b) => a.at - b.at)
    .map((x) => x.p);
}

/** How many articles English Wikipedia has, for the search box. Missing if Wikipedia doesn't say. */
async function articleCount(): Promise<number | null> {
  try {
    const data = await api<{ query?: { statistics?: { articles?: number } } }>({ meta: "siteinfo", siprop: "statistics" });
    return data.query?.statistics?.articles ?? null;
  } catch {
    return null;
  }
}

/** `vibe=…` for a link that opens an article in this show style. */
const vibeQuery = (vibe: Vibe) => new URLSearchParams({ vibe: vibeParam(VIBES[vibe]) }).toString();
const watchHref = (title: string, vibe?: Vibe) => `${wikiPath(title)}?watch=tv${vibe ? `&${vibeQuery(vibe)}` : ""}`;

/**
 * One article of the line-up: its picture framed as Wikipedia frames a thumbnail, with the play mark,
 * its name and description, all a link that starts its episode; and under it, a link to read it.
 */
const thumb = (p: Pick, i: number) => `
        <li>
          <a class="wtv-home-thumb" href="${watchHref(p.title)}" title="Watch ${esc(p.title)}">
            <span class="wtv-home-thumb-img"><img src="${esc(p.picture)}" alt="" loading="${i < 5 ? "eager" : "lazy"}"></span>
            <span class="wtv-home-thumb-cap"><b>${esc(p.title)}</b>${p.about ? `<small>${esc(p.about)}</small>` : ""}</span>
          </a>
          <span class="wtv-home-thumb-links"><a class="wtv-home-thumb-watch" href="${watchHref(p.title)}" tabindex="-1" aria-hidden="true">▶ Watch</a><a href="${wikiPath(p.title)}">Read the article</a></span>
        </li>`;

/** The article the hero shows becoming an episode, and the episode frame it shows (public/intro-preview.jpg is from it). */
const DEMO = { title: "Octopus", vibe: "noir" as Vibe, line: "Three hearts. Blue blood. No bones. This suspect slips through any lock in town." };
/** A few articles to try from the hero: each opens the article, with its Watch button. */
const TRY = ["Octopus", "Emu War", "Tetris"];

export async function home(url: URL, dev: boolean, env: Env, analytics: Analytics | null): Promise<Response> {
  const [all, articles, busy] = await Promise.all([pool().catch((): Pick[] => []), articleCount(), busyNotice(env).catch(() => null)]);
  const gallery = shuffled(all).slice(0, SHOWN);
  const demoPicture = all.find((p) => p.title === DEMO.title)?.picture ?? "";
  const counter = dev ? "/src/client/home.ts" : "/assets/wtv-home.js";
  const about = "Any Wikipedia article as a short TV episode, filmed live while you watch.";
  const reactor = esc(reactorUrl("home"));
  const searchHint = articles ? `Search ${articles.toLocaleString("en-US")} articles` : "Search Wikipedia";
  // Each style starts a topic of its own, so the row is also a way in.
  const styles = Object.entries(VIBES).filter(([v]) => v !== "auto");
  const topics = shuffled(all);
  const styleChips = styles
    .map(([v, s], i) => {
      const topic = topics[i % Math.max(1, topics.length)]?.title;
      return topic
        ? `<li><a class="wtv-home-style" href="${watchHref(topic, v as Vibe)}" title="Watch ${esc(topic)} as ${esc(s.label)}"><span aria-hidden="true">${s.emoji}</span>${esc(s.label)}</a></li>`
        : `<li><span class="wtv-home-style"><span aria-hidden="true">${s.emoji}</span>${esc(s.label)}</span></li>`;
    })
    .join("");
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${APP.station}</title>
<meta name="description" content="${about}">
<meta property="og:title" content="${APP.station}">
<meta property="og:description" content="${about}">
<meta property="og:type" content="website">
<meta property="og:image" content="${url.origin}/og.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>body{margin:0;background:#fff}</style>
${styleTags(dev)}
<script type="application/json" id="wtv-home-data">${JSON.stringify({ analytics }).replace(/</g, "\\u003c")}</script>${analytics ? `\n<script type="module" src="${counter}"></script>` : ""}
</head>
<body>
<div class="wtv-home">
  <header class="wtv-home-header">
    <a class="wtv-home-logo" href="/" aria-label="${APP.station} home">${markSvg('class="wtv-mark"')}<span class="wtv-home-logo-text"><span class="wtv-home-word">${APP.station}</span><span class="wtv-home-tag">${TAG_LINE}</span></span></a>
    <form class="wtv-home-search" action="/w/index.php" method="get" role="search">
      <span class="wtv-home-search-field">
        <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path fill="currentColor" d="M12.2 13.6a7 7 0 1 1 1.4-1.4l5.4 5.4-1.4 1.4zM3 8a5 5 0 1 0 10 0A5 5 0 0 0 3 8"/></svg>
        <input type="search" name="search" placeholder="Search Wikipedia" aria-label="Search Wikipedia" autocomplete="off" required>
      </span>
      <button class="wtv-home-btn" type="submit">Search</button>
    </form>
    <a class="wtv-powered wtv-powered-home" href="${reactor}" target="_blank" rel="noopener" title="Real-time video by Reactor"><span class="wtv-powered-label">powered by</span><img class="wtv-r-symbol" src="/brand/reactor-symbol.svg" alt="" width="18" height="13"><span class="wtv-r-word" role="img" aria-label="Reactor"></span></a>
  </header>

  <main class="wtv-home-page">
    <nav class="wtv-home-tabs" aria-label="Views">
      <span class="wtv-home-tabs-group"><a class="wtv-home-tab-on" href="/" aria-current="page">Main Page</a><a href="#wtv-home-how">How it works</a></span>
      <span class="wtv-home-tabs-group"><a href="/wiki/Special:Random?watch=tv">Watch a random article</a><a href="/wiki/Main_Page">Wikipedia&rsquo;s front page</a></span>
    </nav>

    <!-- The promise, the way in, and a picture of what happens. -->
    <section class="wtv-home-hero" aria-labelledby="wtv-home-title">
      <div class="wtv-home-hero-text">
        <h1 id="wtv-home-title">Watch any Wikipedia article as a TV show.</h1>
        <p class="wtv-home-hero-lead">Open an article and press <span class="wtv-home-chip">▶ Watch</span> beside its title. ${APP.station} writes an episode from it and films it live, while you watch. The first picture comes in about 15 seconds.</p>
        <form class="wtv-home-search wtv-home-search-big" action="/w/index.php" method="get" role="search">
          <span class="wtv-home-search-field">
            <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path fill="currentColor" d="M12.2 13.6a7 7 0 1 1 1.4-1.4l5.4 5.4-1.4 1.4zM3 8a5 5 0 1 0 10 0A5 5 0 0 0 3 8"/></svg>
            <input type="search" name="search" placeholder="${esc(searchHint)}" aria-label="Search Wikipedia for an article to watch" autocomplete="off" required>
          </span>
          <button class="wtv-home-btn wtv-home-btn-blue" type="submit">Search</button>
        </form>
        ${busy ? `<p class="wtv-home-busy" role="status"><b>Busy right now.</b> ${esc(busy)}</p>` : ""}
        <p class="wtv-home-try">Or try ${TRY.map((t) => `<a href="${wikiPath(t)}">${esc(t)}</a>`).join(" · ")} · <a href="/wiki/Special:Random">a random article</a></p>
      </div>
      <a class="wtv-home-demo" href="${wikiPath(DEMO.title)}?${vibeQuery(DEMO.vibe)}" title="Open ${esc(DEMO.title)}, and press Watch" aria-label="An example: the ${esc(DEMO.title)} article, and its episode as a film noir">
        <span class="wtv-home-demo-page" aria-hidden="true">
          <span class="wtv-home-demo-head"><span class="wtv-home-demo-title">${esc(DEMO.title)}</span><span class="wtv-home-chip wtv-home-demo-watch">▶ Watch</span></span>
          <span class="wtv-home-demo-from">From the Wikipedia article</span>
          ${demoPicture ? `<span class="wtv-home-demo-img"><img src="${esc(demoPicture)}" alt=""></span>` : ""}
          <span class="wtv-home-demo-lines"><i></i><i></i><i></i><i></i><i></i></span>
        </span>
        <span class="wtv-home-demo-tv" aria-hidden="true">
          <span class="wtv-home-demo-screen">
            <img src="/intro-preview.jpg" alt="" width="800" height="450">
            <span class="wtv-home-demo-name">${esc(DEMO.title)}</span>
            <span class="wtv-home-demo-line">${esc(DEMO.line)}</span>
          </span>
          <span class="wtv-home-demo-caption"><span aria-hidden="true">${VIBES[DEMO.vibe].emoji}</span>&nbsp; The same article, as a ${esc(VIBES[DEMO.vibe].label.toLowerCase())}</span>
        </span>
      </a>
    </section>

    <section class="wtv-home-box wtv-home-box-blue" id="wtv-home-how" aria-labelledby="wtv-home-how-title">
      <h2 id="wtv-home-how-title">How it works</h2>
      <ol class="wtv-home-steps">
        <li><b>Open an article.</b> Search, or follow any link, as on Wikipedia. Every article is here, in every language.</li>
        <li><b>Press <span class="wtv-home-chip">▶ Watch</span></b> beside its title. Pick one of ${styles.length} show styles, or let it surprise you.</li>
        <li><b>It is filmed live.</b> AI writes the episode from the article and films it as you watch. At the end of each part, go on, or download it.</li>
      </ol>
    </section>

    <section class="wtv-home-box wtv-home-box-purple" aria-labelledby="wtv-home-tonight">
      <h2 id="wtv-home-tonight">On tonight</h2>
      <ol class="wtv-home-gallery">${gallery.map(thumb).join("")}
      </ol>
      <p class="wtv-home-more">Can&rsquo;t decide? <a href="/wiki/Special:Random?watch=tv">Watch a random article</a> · <a href="/wiki/Main_Page">Browse Wikipedia&rsquo;s front page</a></p>
    </section>

    <section class="wtv-home-box wtv-home-box-green" aria-labelledby="wtv-home-styles">
      <h2 id="wtv-home-styles">Watch it as&hellip;</h2>
      <p>Every episode is told in one of ${styles.length} show styles. Pick one here to start an article in it, or choose the style from the bar on any article.</p>
      <ul class="wtv-home-styles">${styleChips}</ul>
    </section>
  </main>

  <footer class="wtv-home-footer">
    <p>Articles and pictures are from <a href="https://www.wikipedia.org/" rel="noopener">Wikipedia</a>, available under the <a href="${LICENSE.url}" rel="noopener">Creative Commons Attribution-ShareAlike License</a>. Episodes are adapted from them by AI and shared under the same license. ${INDEPENDENT}</p>
    <p class="wtv-home-footer-links"><a href="${reactor}" target="_blank" rel="noopener">Real-time video by Reactor</a><a href="${esc(APP.sourceUrl)}" target="_blank" rel="noopener">Make your own</a><a href="/wiki/Main_Page">Wikipedia&rsquo;s front page</a></p>
  </footer>
</div>
</body>
</html>`;
  return new Response(html, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
}
