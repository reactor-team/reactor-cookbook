// Check that a running WikiTV works end to end, without opening a browser.
//   npm run smoke                          # http://localhost:5173 (npm run dev)
//   npm run smoke -- https://your.workers.dev
//   npm run smoke -- --no-models           # only the checks that call no model and mint no token
// Exit code 0 means every check passed. It opens no video session (no GPU time),
// but it does mint one session token and run the planner, the script editor and
// the director once each (a plan from the cache costs nothing).

import { readFileSync } from "node:fs";

const args = process.argv.slice(2);
const models = !args.includes("--no-models");
const base = (args.find((a) => !a.startsWith("--")) ?? "http://localhost:5173").replace(/\/$/, "");
let failed = 0;
let skipped = 0;

async function check(name, fn) {
  const started = Date.now();
  try {
    const note = await fn();
    console.log(`ok    ${name} (${((Date.now() - started) / 1000).toFixed(1)}s)${note ? ` - ${note}` : ""}`);
    return true;
  } catch (error) {
    failed += 1;
    console.log(`FAIL  ${name}: ${error instanceof Error ? error.message : error}`);
    return false;
  }
}

function expect(condition, message) {
  if (!condition) throw new Error(message);
}

/** The page data the Worker writes into every Wikipedia page for the client. */
async function pageData(path, init) {
  const res = await fetch(`${base}${path}`, init);
  const html = await res.text();
  const json = html.match(/<script type="application\/json" id="wtv-data">([^<]*)<\/script>/)?.[1];
  expect(json, `no #wtv-data block on ${path} (status ${res.status})`);
  return { res, html, data: JSON.parse(json) };
}

const post = (path, body) =>
  fetch(`${base}${path}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

// The episode length the planner is held to, from the same config the app reads.
const config = readFileSync(new URL("../src/shared/config.ts", import.meta.url), "utf8");
const MIN_CHAPTERS = Number(config.match(/minChapters:\s*(\d+)/)?.[1] ?? 1);
const MAX_CHAPTERS = Number(config.match(/maxChapters:\s*(\d+)/)?.[1] ?? 99);

let plan = null;

await check("root is the home page, with its line-up", async () => {
  const res = await fetch(`${base}/`, { redirect: "manual" });
  expect(res.status === 200, `expected 200, got ${res.status}`);
  const html = await res.text();
  expect(html.includes('class="wtv-home-demo"') && html.includes('class="wtv-home-search wtv-home-search-big"'), "no hero (the search and the article becoming an episode)");
  const thumbs = (html.match(/class="wtv-home-thumb"/g) ?? []).length;
  expect(thumbs === 10, `expected 10 articles in the gallery, got ${thumbs}`);
});

let clientSrc = null;
let articleHtml = "";

await check("article page is proxied with the client injected", async () => {
  const { html, data } = await pageData("/wiki/Octopus?vibe=scifi");
  articleHtml = html;
  expect(data.watchable === true, "the page is not marked watchable");
  expect(data.slug === "Octopus" && data.lang === "en", `page data names ${data.slug} (${data.lang})`);
  const styles = Object.keys(data.styles);
  expect(styles[0] === "auto" && styles[1] === "kids", "the pickers should start with Surprise me and Animated");
  expect(data.vibe === "scifi" && data.styles.scifi, "the sci-fi watch link did not select its style");
  expect(data.styles.romcom?.label === "Romantic Comedy", "the romcom picker label should be Romantic Comedy");
  clientSrc = html.match(/<script type="module" src="([^"]*(?:wtv-client\.js|main\.tsx))">/)?.[1] ?? null;
  expect(clientSrc, "the client script is not injected");
});

await check("Wikipedia's own scripts are removed", async () => {
  const scripts = articleHtml.match(/<script\b[^>]*>/g) ?? [];
  const foreign = scripts.filter((tag) => !tag.includes('id="wtv-data"') && !/(wtv-client\.js|main\.tsx|@vite\/client)/.test(tag));
  expect(foreign.length === 0, `${foreign.length} other script(s), first: ${foreign[0]}`);
});

await check("article links stay in the app", async () => {
  const local = (articleHtml.match(/<a\b[^>]*href="\/wiki\/[^"]+"/g) ?? []).length;
  const away = articleHtml.match(/<a\b[^>]*href="(?:https?:)?\/\/[a-z-]+\.wikipedia\.org\/wiki\/[^"]*"/g) ?? [];
  expect(local >= 20, `only ${local} links to /wiki/ pages`);
  expect(away.length === 0, `${away.length} link(s) still go to Wikipedia, first: ${away[0]}`);
  return `${local} links`;
});

await check("the client script loads", async () => {
  expect(clientSrc, "no client script to load (see the check above)");
  // In dev this is Vite compiling src/client/main.tsx: a missing package (run npm install) fails here.
  const res = await fetch(new URL(clientSrc, base));
  const type = res.headers.get("content-type") ?? "";
  expect(res.ok, `status ${res.status} for ${clientSrc}`);
  expect(/javascript/.test(type), `served as ${type}`);
});

await check("the stylesheet is linked from the head, and loads", async () => {
  // The same file dresses an article and the home page, which has no app script at all.
  const home = await (await fetch(`${base}/`)).text();
  for (const [name, html] of [["an article", articleHtml], ["the home page", home]]) {
    const href = html.match(/<link rel="stylesheet" href="([^"]*(?:wtv-client\.css|client\.css))">/)?.[1];
    expect(href, `${name} links no stylesheet`);
    const res = await fetch(new URL(href, base), { headers: { Accept: "text/css,*/*;q=0.1" } });
    expect(res.ok && /css/.test(res.headers.get("content-type") ?? ""), `${href}: ${res.status} ${res.headers.get("content-type")}`);
  }
  expect(!/<script type="module" src="[^"]*(?:wtv-client\.js|main\.tsx)"/.test(home), "the home page loads the app's script");
});

await check("page titles keep their own escaping", async () => {
  const html = await (await fetch(`${base}/wiki/AT%26T`)).text();
  const title = html.match(/<title>([^<]*)<\/title>/)?.[1] ?? "";
  expect(title.startsWith("AT&amp;T "), `the title is ${title}`);
});

await check("the Main Page, talk pages and disambiguation pages have no Watch", async () => {
  for (const path of ["/wiki/Main_Page", "/wiki/Talk:Octopus", "/wiki/Mercury"]) {
    const { data } = await pageData(path);
    expect(data.watchable === false, `${path} is marked watchable`);
  }
  expect((await pageData("/wiki/Main_Page")).data.mainPage === true, "the Main Page is not marked as such");
});

await check("other languages", async () => {
  const { data } = await pageData("/wiki/Pieuvre?lang=fr");
  expect(data.lang === "fr" && data.watchable === true, `page data says ${data.lang}, watchable ${data.watchable}`);
});

await check("phones get the mobile layout, and the view toggle is remembered", async () => {
  const iphone = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
  expect((await pageData("/wiki/Octopus", { headers: { "user-agent": iphone } })).data.mobile === true, "an iPhone gets the desktop layout");
  expect((await pageData("/wiki/Octopus")).data.mobile === false, "a desktop browser gets the mobile layout");
  const { res, data } = await pageData("/wiki/Octopus?view=mobile");
  expect(data.mobile === true, "?view=mobile is ignored");
  expect(/wtv_view=mobile/.test(res.headers.get("set-cookie") ?? ""), "?view=mobile is not remembered in a cookie");
});

await check("?watch and ?vibe links", async () => {
  const { data } = await pageData("/wiki/Octopus?watch&vibe=noir");
  expect(data.autoWatch === true && data.vibe === "noir", `autoWatch ${data.autoWatch}, vibe ${data.vibe}`);
  expect((await pageData("/wiki/Octopus?vibe=nonsense")).data.vibe === "auto", "an unknown show style is not ignored");
});

await check("search and missing articles", async () => {
  const res = await fetch(`${base}/w/index.php?search=octopus`, { redirect: "manual" });
  expect(res.status >= 300 && res.status < 400 && new URL(res.headers.get("location") ?? "", base).pathname === "/wiki/Octopus", `search answers ${res.status} ${res.headers.get("location")}`);
  const missing = await fetch(`${base}/wiki/Zzqx_no_such_article_qzx`);
  expect(missing.status === 404, `a missing article answers ${missing.status}`);
  const posted = await fetch(`${base}/wiki/Octopus`, { method: "POST" });
  expect(posted.status === 405, `POST to a page answers ${posted.status}`);
});

await check("other MediaWiki paths go to Wikipedia, and only Wikipedia", async () => {
  // `lang` is the visitor's text: it must never move the redirect off wikipedia.org.
  for (const lang of ["fr", "evil.example/", "evil.example#"]) {
    const res = await fetch(`${base}/w/load.php?lang=${encodeURIComponent(lang)}`, { redirect: "manual" });
    const host = new URL(res.headers.get("location") ?? "about:blank").hostname;
    expect(res.status === 302 && host.endsWith(".wikipedia.org"), `lang=${lang} redirects to ${res.headers.get("location")}`);
  }
});

await check("static files", async () => {
  for (const [path, type] of [["/llms.txt", "text/plain"], ["/favicon.svg", "image/svg+xml"], ["/robots.txt", "text/plain"]]) {
    const res = await fetch(`${base}${path}`);
    expect(res.ok && (res.headers.get("content-type") ?? "").startsWith(type), `${path}: ${res.status} ${res.headers.get("content-type")}`);
  }
});

await check("the site's status, and the routes behind it", async () => {
  const res = await fetch(`${base}/api/status`);
  const data = await res.json();
  expect(res.ok && typeof data.busy === "boolean" && data.ownKey === false, `/api/status answers ${res.status} ${JSON.stringify(data)}`);
  expect(data.tries === null || (Number.isInteger(data.tries.left) && data.tries.of > 0), `free episodes: ${JSON.stringify(data.tries)}`);
  // Neither of these reaches Reactor or changes a count.
  const key = await post("/api/key", { key: "not a key" });
  expect(key.status === 400 && !key.headers.get("set-cookie"), `a bad key answers ${key.status}`);
  const report = await post("/api/report", { event: "nothing" });
  expect(report.status === 400, `an unknown report answers ${report.status}`);
  return `${data.busy ? "busy" : "not busy"}, ${data.tries ? `${data.tries.left} of ${data.tries.of} free episodes left` : "no limit on episodes"}`;
});

await check("the image proxy serves Wikimedia pictures and nothing else", async () => {
  // A photo from the article, as Wikipedia gives it: a protocol-relative thumbnail URL.
  const src = articleHtml.match(/<img\b[^>]*src="((?:https:)?\/\/(?:upload|thumb)\.wikimedia\.org\/[^"]+?\.jpe?g)(?:\?[^"]*)?"/i)?.[1];
  expect(src, "no Wikimedia photo on the article page to try");
  const ok = await fetch(`${base}/api/image?src=${encodeURIComponent(src.startsWith("//") ? `https:${src}` : src)}`);
  expect(ok.ok && /^image\//.test(ok.headers.get("content-type") ?? ""), `a Wikimedia picture answers ${ok.status} ${ok.headers.get("content-type")}`);
  await ok.arrayBuffer();
  for (const bad of ["https://example.com/a.jpg", "https://upload.wikimedia.org.evil.example/a.jpg", "http://upload.wikimedia.org/a.jpg"]) {
    const res = await fetch(`${base}/api/image?src=${encodeURIComponent(bad)}`);
    expect(res.status === 400, `${bad} answers ${res.status}`);
  }
});

await check("the API refuses bad requests", async () => {
  for (const path of ["/api/plan", "/api/director", "/api/script", "/api/face"]) {
    const res = await post(path, {});
    expect(res.status === 400, `${path} answers ${res.status} to an empty request`);
    expect(typeof (await res.json()).error === "string", `${path} gives no error message`);
  }
  const missing = await post("/api/plan", { slug: "Zzqx_no_such_article_qzx" });
  expect(missing.status === 404, `a plan for a missing article answers ${missing.status}`);
});

await check("analytics: the page and the /ingest proxy agree", async () => {
  const { data } = await pageData("/wiki/Octopus");
  const res = await fetch(`${base}/ingest/decide`, { redirect: "manual" });
  // The home page is counted too: it says the same as an article about where PostHog is.
  const homeHtml = await (await fetch(`${base}/`)).text();
  const homeData = JSON.parse(homeHtml.match(/<script type="application\/json" id="wtv-home-data">([^<]*)<\/script>/)?.[1] ?? "null");
  expect(homeData && JSON.stringify(homeData.analytics) === JSON.stringify(data.analytics), "the home page and an article disagree about analytics");
  if (!data.analytics) {
    expect(res.status === 404, `analytics are off but /ingest answers ${res.status}`);
    return "off (no POSTHOG_KEY)";
  }
  expect(res.status !== 404, "the page loads analytics but /ingest is closed");
  return "on";
});

if (!models) {
  skipped = 4;
  console.log("skip  session token, planner, script editor, director (--no-models)");
}

if (models) await check("session token (REACTOR_API_KEY)", async () => {
  const res = await fetch(`${base}/api/token`);
  const data = await res.json();
  // Each run starts one of this address's free episodes for the day (ACCESS.freeEpisodes).
  if (res.status === 403 && data.code === "limit") return "not minted: this address has used today's free episodes";
  if (res.status === 503 && data.code === "busy") return "not minted: Reactor is turning sessions away (429)";
  expect(res.ok && typeof data.jwt === "string", data.error ?? `status ${res.status}`);
  // The browser gets this token: it must open one Pika H3 Flex session, briefly, and nothing else.
  const claims = JSON.parse(Buffer.from(data.jwt.split(".")[1] ?? "", "base64url").toString());
  const minutes = (claims.exp - Date.now() / 1000) / 60;
  expect(minutes > 0 && minutes <= 31, `the token lasts ${minutes.toFixed(0)} minutes`);
  const grants = claims.authorization_details ?? [];
  expect(grants.length > 0, "the token carries no authorization_details");
  for (const g of grants) {
    expect(JSON.stringify(g.resources?.models?.match) === JSON.stringify(["reactor/pika-h3-flex"]), `the token opens ${JSON.stringify(g.resources?.models?.match)}`);
    expect(g.constraints?.max_sessions === 1, `the token allows ${g.constraints?.max_sessions} sessions`);
  }
  return `expires in ${minutes.toFixed(0)} min`;
});

if (models) await check("planner (/api/plan)", async () => {
  const res = await post("/api/plan", { slug: "Octopus", vibe: "documentary" });
  const data = await res.json();
  expect(res.ok && data.plan?.chapters?.length >= 3, data.error ?? `status ${res.status}`);
  plan = data.plan;
  expect(plan.look?.trim(), "the plan has no visual style");
  expect(plan.chapters.every((chapter) => chapter.camera?.trim()), "a chapter has no camera direction");
  const n = plan.chapters.length;
  expect(n >= MIN_CHAPTERS && n <= MAX_CHAPTERS, `${n} chapters, outside ${MIN_CHAPTERS} to ${MAX_CHAPTERS}`);
  for (const [i, c] of plan.chapters.entries()) {
    expect(typeof c.title === "string" && c.title.trim(), `chapter ${i + 1} has no title`);
    expect(typeof c.line === "string" && c.line.trim(), `chapter ${i + 1} has no line`);
    if (c.pictureSrc) expect(/^https:\/\/(upload|thumb)\.wikimedia\.org\//.test(c.pictureSrc), `chapter ${i + 1}'s picture is not on Wikimedia: ${c.pictureSrc}`);
  }
  const fallback = data.model === "@cf/openai/gpt-oss-20b" ? " (the Workers AI fallback: see README, Change the LLM)" : "";
  const kept = data.cached ? " (from the cache: the planner was not called)" : "";
  return `"${plan.show}", ${n} chapters, written by ${data.model}${fallback}${kept}`;
});

if (plan) {
  await check("a planned episode is kept (EPISODES store)", async () => {
    const res = await post("/api/plan", { slug: "Octopus", vibe: "documentary" });
    const data = await res.json();
    expect(res.ok && data.cached === true, data.error ?? "the same plan was written again: the cache is not working");
    expect(data.plan.show === plan.show && data.plan.chapters.length === plan.chapters.length, "the cache returned a different plan");
    return `${data.ms} ms`;
  });

  const picture = plan.chapters.find((c) => c.pictureSrc)?.pictureSrc;
  if (picture) {
    await check("the plan's pictures load through the image proxy", async () => {
      const res = await fetch(`${base}/api/image?src=${encodeURIComponent(picture)}`);
      expect(res.ok && /^image\//.test(res.headers.get("content-type") ?? ""), `${res.status} ${res.headers.get("content-type")} for ${picture}`);
      await res.arrayBuffer();
    });
  }
}

if (plan) {
  await check("director (/api/director)", async () => {
    const chapter = plan.chapters[0];
    const res = await fetch(`${base}/api/director`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        title: "Octopus",
        show: plan.show,
        format: plan.format,
        look: plan.look,
        bible: plan.bible,
        voice: plan.voice,
        chapter,
        number: 1,
        total: plan.chapters.length,
        recent: [],
        clip: { kind: "t2va" },
      }),
    });
    const data = await res.json();
    expect(res.ok && typeof data.prompt === "string", data.error ?? `status ${res.status}`);
    expect(data.prompt.includes("<d>[English]"), "the prompt has no spoken line");
    expect(data.prompt.includes(plan.look.trim()), "the prompt lost the plan's visual style");
    expect(typeof plan.voice === "string", "the plan has no voice");
    expect(data.prompt.includes(plan.voice.trim().replace(/[.,;:\s]+$/, "")), "the prompt does not repeat the plan's voice");
    if (!chapter.host) expect(data.prompt.includes("says in an off-screen voiceover"), "an off-screen line is not marked as a voiceover");
  });
}

if (plan) {
  await check("script editor (/api/script)", async () => {
    const res = await fetch(`${base}/api/script`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        title: "Octopus",
        serious: false,
        vibe: "documentary",
        show: plan.show,
        format: plan.format,
        voice: plan.voice,
        story: plan.story,
        chapters: plan.chapters.map((c, i) => ({ title: c.title, beat: c.beat, line: c.line, dark: c.dark, host: c.host, fact: plan.facts?.[i] })),
      }),
    });
    const data = await res.json();
    expect(res.ok && Array.isArray(data.order) && data.order.length === plan.chapters.length, data.error ?? `status ${res.status}`);
    expect(data.order[0] === 0 && data.lines[0] === plan.chapters[0].line, "chapter 1 moved or changed");
    return `${(data.ms / 1000).toFixed(1)}s on ${data.model}`;
  });
}

const left = skipped ? ` (${skipped} skipped)` : "";
console.log(failed ? `\n${failed} check(s) failed against ${base}${left}` : `\nAll checks passed against ${base}${left}`);
process.exit(failed ? 1 : 0);
