// Serve a Wikipedia page from this domain. The page's own HTML and styles pass
// through Cloudflare's HTMLRewriter, which changes them as they stream:
// /wiki/ links stay on this site, images and edit links point to Wikipedia,
// Wikipedia's scripts and logos are removed, and the WikiTV script is added.

import { UA, cleanLang } from "./article";
import { isVibe, type Analytics, type PageData } from "../shared/show";
import { reactorUrl } from "../shared/config";

/** Query parameters that belong to us, not to Wikipedia. */
const OUR_PARAMS = ["lang", "watch", "vibe", "view"];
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
  const view = chooseView(req, url);
  if (view.mobile) upstreamUrl.searchParams.set("useskin", "minerva");

  const upstream = await fetch(upstreamUrl, {
    headers: { "User-Agent": UA, "Accept-Language": lang },
    redirect: "manual",
    cf: { cacheTtl: 300, cacheEverything: true },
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
  const rewritten = new HTMLRewriter()
    .on("script", { element: (el) => void el.remove() })
    .on("link[rel=modulepreload], link[rel=preload][as=script]", { element: (el) => void el.remove() })
    .on("link[rel=icon], link[rel=apple-touch-icon]", { element: (el) => void el.remove() })
    // Disambiguation pages list other articles; there is nothing to film.
    .on("#disambigbox, .dmbox-disambig", { element: () => void (page.disambig = true) })
    .on("link[rel=canonical]", { element: (el) => void (page.canonical = el.getAttribute("href") ?? "") })
    .on("title", {
      text(t) {
        if (t.text) t.replace(t.text.replace(/ [-–—] Wiki[a-zà-ÿ]*$/i, " · WikiTV"));
      },
    })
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
        el.setAttribute("class", `${cls} wtv-proxied`);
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
  const vibe = url.searchParams.get("vibe");
  return {
    slug,
    title: slug.replace(/_/g, " "),
    lang,
    watchable: page.ns0 && !page.mainPage && !page.disambig && url.pathname.startsWith("/wiki/"),
    autoWatch: url.searchParams.has("watch"),
    mobile: page.mobile,
    mainPage: page.mainPage,
    vibe: isVibe(vibe) ? vibe : "auto",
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

/** Map a wikipedia.org URL to the same page on WikiTV, carrying our own params over. */
function ourUrl(target: URL, here: URL): string {
  const m = target.hostname.match(/^([a-z-]+)\.(?:m\.)?wikipedia\.org$/);
  if (!m || !target.pathname.startsWith("/wiki/")) return target.toString();
  const out = new URL(target.pathname + target.search + target.hash, here.origin);
  if (m[1] !== "en") out.searchParams.set("lang", m[1]);
  for (const k of ["vibe", "watch", "view"]) {
    const v = here.searchParams.get(k);
    if (v !== null) out.searchParams.set(k, v);
  }
  return out.toString();
}

function withLang(href: string, lang: string): string {
  const [path, hash] = href.split("#");
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}lang=${lang}${hash ? `#${hash}` : ""}`;
}

function headTags(dev: boolean): string {
  const client = dev ? "/src/client/main.tsx" : "/assets/wtv-client.js";
  return `<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>
  #wtv-page{padding-top:var(--wtv-bar-h,48px)}
  #wtv-bar-placeholder{position:fixed;top:0;left:0;right:0;height:var(--wtv-bar-h,48px);background:#171412;z-index:60}
</style>
<script type="module" src="${client}"></script>`;
}

const FOOTER_CREDIT = `<div class="wtv-footer-credit">
  <a class="wtv-powered wtv-powered-footer" href="${reactorUrl("footer").replace(/&/g, "&amp;")}" target="_blank" rel="noopener">
    <span class="wtv-powered-label">WikiTV is powered by</span><img class="wtv-r-symbol" src="/brand/reactor-symbol.svg" alt="" width="18" height="13"><span class="wtv-r-word" role="img" aria-label="Reactor"></span>
  </a>
  <span class="wtv-footer-note">Pages from Wikipedia (CC BY-SA). Not affiliated with the Wikimedia Foundation.</span>
</div>`;

const LOGO_MOBILE = `<span class="wtv-wiki-logo wtv-wiki-logo-mobile" aria-label="WikiTV"><span class="wtv-wiki-logo-word">Wiki<i>TV</i></span></span>`;

// The header logo slot, sized like Wikipedia's wordmark.
const LOGO = `<span class="wtv-wiki-logo" aria-label="WikiTV">
  <svg viewBox="0 0 48 44" width="40" height="37" aria-hidden="true"><path class="wtv-logo-antenna" d="M14 3 24 11 34 3" stroke="#202122" stroke-width="2.5" fill="none" stroke-linecap="round"/><rect x="2" y="10" width="44" height="31" rx="7" fill="#202122"/><rect x="6" y="14" width="30" height="23" rx="4" fill="#0c0e0d"/><text x="21" y="31.5" text-anchor="middle" font-family="Georgia, serif" font-size="17" font-weight="700" fill="#f7f2e8">W</text><circle class="wtv-logo-led" cx="41" cy="19" r="2.2" fill="#e8472c"/><circle cx="41" cy="27" r="2.2" fill="#f7f2e8"/></svg>
  <span class="wtv-wiki-logo-text"><span class="wtv-wiki-logo-word">Wiki<i>TV</i></span><span class="wtv-wiki-logo-tag">The free encyclopedia, now on TV</span></span>
</span>`;
