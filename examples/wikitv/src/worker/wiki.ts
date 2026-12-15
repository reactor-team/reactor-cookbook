// Serve a Wikipedia page from this domain. The page's own HTML and styles pass
// through Cloudflare's HTMLRewriter, which changes them as they stream:
// /wiki/ links stay on this site, images and edit links point to Wikipedia,
// Wikipedia's scripts and logos are removed, and the WikiTV script is added.

import { UA, cleanLang, cleanPart } from "./article";
import { VIBES, type Analytics, type PageData } from "../shared/show";
import { vibeFromParam, vibeParam } from "../shared/vibe-link";
import { APP, reactorUrl } from "../shared/config";
import { markSvg } from "../shared/mark";
import { INDEPENDENT, LICENSE } from "../shared/credit";

/** What the page's pickers show of each show style. The rest of a style is instructions for the planner, and stays here. */
const STYLES = Object.fromEntries(Object.entries(VIBES).map(([id, v]) => [id, { label: v.label, emoji: v.emoji }])) as PageData["styles"];

/** Query parameters that belong to us, not to Wikipedia. */
const OUR_PARAMS = ["lang", "watch", "vibe", "view", "part", "signin"];
const PHONE_UA = /Mobi|Android|iPhone|iPod|Windows Phone/i;

/**
 * Phones get Wikipedia's mobile skin (Minerva). `?view=desktop|mobile` overrides
 * and is remembered in a cookie, like Wikipedia's own footer toggle.
 */
function chooseView(req: Request, url: URL): { mobile: boolean; remember: string | null } {
  const asked = url.searchParams.get("view");
  if (asked === "mobile" || asked === "desktop") return { mobile: asked === "mobile", remember: asked };
  const saved = req.headers.get("cookie")?.match(/(?:^|;\s*)wtv_view=(mobile|desktop)/)?.[1];
  if (saved) return { mobile: saved === "mobile", remember: null };
  return { mobile: PHONE_UA.test(req.headers.get("user-agent") ?? ""), remember: null };
}

export async function proxyWiki(req: Request, url: URL, dev: boolean, analytics: Analytics | null): Promise<Response> {
  const lang = cleanLang(url.searchParams.get("lang"));
  const host = `https://${lang}.wikipedia.org`;
  const upstreamUrl = new URL(url.pathname, host);
  for (const [k, v] of url.searchParams) if (!OUR_PARAMS.includes(k)) upstreamUrl.searchParams.append(k, v);
  // The same page on Wikipedia, for the hatnote's link.
  const original = upstreamUrl.toString();
  const view = chooseView(req, url);
  if (view.mobile) upstreamUrl.searchParams.set("useskin", "minerva");

  // Kept an hour at the edge, so a busy article asks Wikipedia for its page once an hour, not on every
  // visit: Wikipedia counts a site that fetches its pages on each view as a burden on its servers.
  // Redirects (Special:Random) and errors are never kept.
  const upstream = await fetch(upstreamUrl, {
    headers: { "User-Agent": UA, "Accept-Language": lang },
    redirect: "manual",
    cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": 3600, "300-399": 0, "404": 300, "500-599": 0 } },
  });

  // Wikipedia redirects (Special:Random, exact search matches, …) come back to us.
  if (upstream.status >= 300 && upstream.status < 400) {
    const location = upstream.headers.get("location");
    if (!location) return new Response("Bad redirect from Wikipedia", { status: 502 });
    return Response.redirect(ourUrl(new URL(location, host), url), 302);
  }

  const type = upstream.headers.get("content-type") ?? "";
  if (!type.includes("text/html")) return new Response(upstream.body, upstream);

  const page = { canonical: "", ns0: false, mainPage: false, mobile: view.mobile, disambig: false };
  // The title's text can arrive in pieces: it is put together first, and renamed whole.
  let title = "";
  const rewritten = new HTMLRewriter()
    .on("script", { element: (el) => void el.remove() })
    .on("link[rel=modulepreload], link[rel=preload][as=script]", { element: (el) => void el.remove() })
    .on("link[rel=icon], link[rel=apple-touch-icon]", { element: (el) => void el.remove() })
    // Disambiguation pages list other articles; there is nothing to film.
    .on("#disambigbox, .dmbox-disambig", { element: () => void (page.disambig = true) })
    .on("link[rel=canonical]", { element: (el) => void (page.canonical = el.getAttribute("href") ?? "") })
    .on("title", {
      text(t) {
        title += t.text;
        if (!t.lastInTextNode) return void t.remove();
        // The text is the page's own HTML ("AT&amp;T"), so it goes back as HTML, not escaped a second time.
        t.replace(titled(title), { html: true });
        title = "";
      },
    })
    .on('meta[property="og:title"]', { element: (el) => void el.setAttribute("content", titled(el.getAttribute("content") ?? "")) })
    // A shared link shows the article's picture inside the station's frame (card() in api.ts), at a link preview's size.
    .on('meta[property="og:image"]', { element: (el) => void el.setAttribute("content", `${url.origin}/api/card?src=${encodeURIComponent((el.getAttribute("content") ?? "").split("?")[0])}`) })
    .on('meta[property="og:image:width"]', { element: (el) => void el.setAttribute("content", "1200") })
    .on('meta[property="og:image:height"]', { element: (el) => void el.setAttribute("content", "630") })
    .on("head", {
      element(el) {
        el.append(headTags(dev), { html: true });
      },
    })
    .on("body", {
      element(el) {
        const cls = el.getAttribute("class") ?? "";
        page.ns0 = /\bns-0\b/.test(cls);
        page.mainPage = /\bpage-Main_Page\b/.test(cls);
        // ?watch=tv (the end card's links) goes straight to the TV: the article stays out of sight until the script takes over.
        el.setAttribute("class", `${cls} wtv-proxied${url.searchParams.get("watch") === "tv" ? " wtv-direct" : ""}`);
        el.prepend(`<div id="wtv-bar-placeholder"></div><div id="wtv-page">`, { html: true });
        el.onEndTag((end) => {
          const data: PageData = pageData(url, lang, page, analytics);
          end.before(
            `</div><div id="wtv-root"></div><script type="application/json" id="wtv-data">${JSON.stringify(data).replace(/</g, "\\u003c")}</script>`,
            { html: true },
          );
        });
      },
    })
    // Wikimedia branding stays Wikipedia's: our logo in the header, no donate/login, no footer logos.
    .on("a.mw-logo", {
      element(el) {
        el.setAttribute("href", "/");
        el.setInnerContent(LOGO, { html: true });
      },
    })
    .on(".branding-box a", {
      element(el) {
        el.setAttribute("href", "/");
        el.setInnerContent(LOGO_MOBILE, { html: true });
      },
    })
    .on(
      ".vector-user-links, #siteNotice, #centralNotice, .mw-editsection, #p-dock-bottom, .minerva-user-menu, .minerva-badge-container, .minerva-footer-logo, .menu__item--donate, .menu__item--login, .menu__item--preferences",
      { element: (el) => void el.remove() },
    )
    // Above the article, in the page's HTML so every reader sees it: whose site this is, and the way to Wikipedia's own page.
    .on("#mw-content-text", { element: (el) => void el.before(hatnote(original), { html: true }) })
    // Where Wikimedia's footer logos were: our credit.
    .on("#footer-icons", { element: (el) => void el.replace(FOOTER_CREDIT, { html: true }) })
    // The footer's view toggle switches between our desktop and mobile renderings.
    .on("#footer-places-mobileview a", {
      element(el) {
        const target = new URL(url);
        target.searchParams.set("view", view.mobile ? "desktop" : "mobile");
        el.setAttribute("href", target.pathname + target.search);
        el.removeAttribute("class");
        el.setInnerContent(view.mobile ? "Desktop view" : "Mobile view");
      },
    })
    // Links and assets.
    .on("[href]", { element: (el) => rewriteAttr(el, "href", host, lang, url) })
    .on("[src]", { element: (el) => rewriteAttr(el, "src", host, lang, url) })
    .on("[srcset]", {
      element(el) {
        const v = el.getAttribute("srcset");
        if (v) el.setAttribute("srcset", v.replace(/(^|,\s*)\/(?!\/)/g, `$1${host}/`));
      },
    })
    .on("form[action]", {
      element(el) {
        const action = el.getAttribute("action") ?? "";
        // The header search stays on our domain; Wikipedia's results come back through the proxy.
        if (action.startsWith("/w/index.php") && lang !== "en") el.append(`<input type="hidden" name="lang" value="${lang}">`, { html: true });
        else if (action.startsWith("/") && !action.startsWith("/w/index.php")) el.setAttribute("action", host + action);
      },
    })
    .transform(new Response(upstream.body, { status: upstream.status, headers: upstream.headers }));

  const headers = new Headers(rewritten.headers);
  for (const h of ["content-security-policy", "content-security-policy-report-only", "report-to", "nel", "set-cookie", "x-frame-options", "content-length"]) headers.delete(h);
  headers.set("cache-control", "private, max-age=60");
  headers.set("vary", "user-agent, cookie");
  if (view.remember) headers.append("set-cookie", `wtv_view=${view.remember}; Path=/; Max-Age=31536000; SameSite=Lax`);
  headers.set("content-type", "text/html; charset=utf-8");
  return new Response(rewritten.body, { status: upstream.status, headers });
}

function pageData(
  url: URL,
  lang: string,
  page: { canonical: string; ns0: boolean; mainPage: boolean; mobile: boolean; disambig: boolean },
  analytics: Analytics | null,
): PageData {
  // Use the canonical title so redirects (Emu_war → Great_Emu_War) plan the real article.
  const fromCanonical = page.canonical.match(/\/wiki\/(.+)$/)?.[1];
  const raw = fromCanonical ?? url.pathname.replace(/^\/wiki\//, "");
  let slug = raw;
  try {
    slug = decodeURIComponent(raw);
  } catch {
    // keep as is
  }
  return {
    styles: STYLES,
    slug,
    title: slug.replace(/_/g, " "),
    lang,
    watchable: page.ns0 && !page.mainPage && !page.disambig && url.pathname.startsWith("/wiki/"),
    autoWatch: url.searchParams.has("watch"),
    part: cleanPart(url.searchParams.get("part")),
    mobile: page.mobile,
    mainPage: page.mainPage,
    vibe: vibeFromParam(url.searchParams.get("vibe"), VIBES) ?? "auto",
    analytics,
  };
}

function rewriteAttr(el: Element, attr: string, host: string, lang: string, here: URL) {
  const v = el.getAttribute(attr);
  if (!v || v === "/") return;
  if (v.startsWith("/wiki/")) {
    if (lang !== "en") el.setAttribute(attr, withLang(v, lang));
    return;
  }
  if (v.startsWith("/") && !v.startsWith("//")) {
    el.setAttribute(attr, host + v);
    return;
  }
  // Links to other language editions of Wikipedia stay on WikiTV too.
  const other = v.match(/^(?:https?:)?\/\/([a-z-]+)\.wikipedia\.org(\/wiki\/[^]*)$/);
  if (other && el.tagName === "a") el.setAttribute(attr, ourUrl(new URL(`https://${other[1]}.wikipedia.org${other[2]}`), here));
}

/**
 * Map a wikipedia.org URL to the same page on WikiTV, carrying the viewer's choices over: the show style
 * and the desktop or mobile view. Never `watch` or `part`: a link opens the article to read, with its
 * Watch button, not its episode (a page opened by a watch link would otherwise start the TV on every
 * article it links to).
 */
function ourUrl(target: URL, here: URL): string {
  const m = target.hostname.match(/^([a-z-]+)\.(?:m\.)?wikipedia\.org$/);
  if (!m || !target.pathname.startsWith("/wiki/")) return target.toString();
  const out = new URL(target.pathname + target.search + target.hash, here.origin);
  if (m[1] !== "en") out.searchParams.set("lang", m[1]);
  const vibe = vibeFromParam(here.searchParams.get("vibe"), VIBES);
  if (vibe) out.searchParams.set("vibe", vibeParam(VIBES[vibe]));
  const view = here.searchParams.get("view");
  if (view !== null) out.searchParams.set("view", view);
  return out.toString();
}

function withLang(href: string, lang: string): string {
  const [path, hash] = href.split("#");
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}lang=${lang}${hash ? `#${hash}` : ""}`;
}

/**
 * The app's stylesheet (src/client/client.css), as a link for a page's head. It is a file of its own,
 * not part of the script: the page waits for it before it is first drawn, so the bar's place, the
 * header logo and the home page are right from the first paint, with or without scripts.
 * In `npm run dev` Vite serves the source file, and its client swaps a style edit in place, so an
 * episode on screen keeps playing.
 */
export function styleTags(dev: boolean): string {
  return dev
    ? `<link rel="stylesheet" href="/src/client/client.css">\n<script type="module" src="/@vite/client"></script>`
    : `<link rel="stylesheet" href="/assets/wtv-client.css">`;
}

/** What goes in a Wikipedia page's head: the app's styles and its script. */
function headTags(dev: boolean): string {
  const client = dev ? "/src/client/main.tsx" : "/assets/wtv-client.js";
  return `<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<meta name="twitter:card" content="summary_large_image">
${styleTags(dev)}
<script type="module" src="${client}"></script>`;
}

const FOOTER_CREDIT = `<div class="wtv-footer-credit">
  <a class="wtv-powered wtv-powered-footer" href="${reactorUrl("footer").replace(/&/g, "&amp;")}" target="_blank" rel="noopener">
    <span class="wtv-powered-label">${APP.name} is powered by</span><img class="wtv-r-symbol" src="/brand/reactor-symbol.svg" alt="" width="18" height="13"><span class="wtv-r-word" role="img" aria-label="Reactor"></span>
  </a>
  <span class="wtv-footer-note">Pages from Wikipedia, under <a href="${LICENSE.url}" rel="noopener">${LICENSE.name}</a>. ${INDEPENDENT}</span>
</div>`;

/**
 * The line under the station's name in the header. Not "Wikipedia": the Foundation's trademark policy
 * keeps its names out of another site's name and header.
 */
export const TAG_LINE = "Any article, on TV";

/** A hatnote, Wikipedia's own way of pointing elsewhere, saying this copy is not Wikipedia's. */
function hatnote(original: string): string {
  const href = original.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
  return `<div class="wtv-hatnote noprint" role="note">You are reading this page on ${APP.station}, an independent site that is not run by Wikipedia or the Wikimedia Foundation. <a href="${href}" rel="noopener">Read it on Wikipedia</a>.</div>`;
}

const LOGO_MOBILE = `<span class="wtv-wiki-logo wtv-wiki-logo-mobile" aria-label="${APP.station}">${markSvg('class="wtv-mark"')}<span class="wtv-wiki-logo-word">${APP.station}</span></span>`;

/**
 * A page's title with the station's name where Wikipedia's was. Every edition ends its titles with
 * its own name ("Octopus - Wikipedia", "Осьминоги — Википедия"); a title with no such ending is a
 * main page, named for Wikipedia alone, and takes the station's name.
 */
function titled(title: string): string {
  const own = title.replace(/ [-–—] [^-–—]+$/, "");
  return own === title ? APP.station : `${own} · ${APP.station}`;
}

// The header logo slot, sized like Wikipedia's wordmark: the station mark, the name, and the tag line.
const LOGO = `<span class="wtv-wiki-logo" aria-label="${APP.station}">${markSvg('class="wtv-mark"')}<span class="wtv-wiki-logo-text"><span class="wtv-wiki-logo-word">${APP.station}</span><span class="wtv-wiki-logo-tag">${TAG_LINE}</span></span></span>`;
