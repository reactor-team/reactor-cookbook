// Check that a running WikiTV works end to end, without opening a browser.
//   npm run smoke                          # http://localhost:5173 (npm run dev)
//   npm run smoke -- https://your.workers.dev
//   npm run smoke -- --no-models           # only the checks that call no model and mint no token
// Exit code 0 means every check passed. It opens no video session (no GPU time),
// but it does mint one session token (which counts as one of this address's free
// episodes for the day) and asks for one episode: the planner, the script editor
// and the director's shots (an episode from the cache costs nothing).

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
let first = null;

/** Ask for an episode and read its whole stream of events (see episode() in src/worker/api.ts). */
async function episode(body) {
  const res = await post("/api/episode", body);
  expect(res.ok && /event-stream/.test(res.headers.get("content-type") ?? ""), `/api/episode answers ${res.status} ${res.headers.get("content-type")}`);
  const events = (await res.text())
    .split("\n\n")
    .map((frame) => frame.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5)).join("\n"))
    .filter(Boolean)
    .map((data) => JSON.parse(data));
  return { events, plan: events.find((e) => e.type === "plan"), script: events.find((e) => e.type === "script"), shots: events.filter((e) => e.type === "shot"), error: events.find((e) => e.type === "error") };
}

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
  const { html, data } = await pageData("/wiki/Octopus?vibe=sci-fi");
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
  // The hatnote's "Read it on Wikipedia" is the one link meant to leave (checked below).
  const away = articleHtml.replace(/<div class="wtv-hatnote[^]*?<\/div>/, "").match(/<a\b[^>]*href="(?:https?:)?\/\/[a-z-]+\.wikipedia\.org\/wiki\/[^"]*"/g) ?? [];
  expect(local >= 20, `only ${local} links to /wiki/ pages`);
  expect(away.length === 0, `${away.length} link(s) still go to Wikipedia, first: ${away[0]}`);
  return `${local} links`;
});

await check("the page says it is not Wikipedia, and links to Wikipedia's own", async () => {
  const note = articleHtml.match(/<div class="wtv-hatnote[^]*?<\/div>/)?.[0];
  expect(note, "no hatnote above the article (hatnote() in src/worker/wiki.ts)");
  expect(/not run by Wikipedia/.test(note), "the hatnote doesn't say the site is not Wikipedia's");
  expect(/href="https:\/\/en\.wikipedia\.org\/wiki\/Octopus"/.test(note), "the hatnote doesn't link to the article on Wikipedia");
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
  const { data } = await pageData("/wiki/Octopus?watch&vibe=film+noir");
  expect(data.autoWatch === true && data.vibe === "noir", `autoWatch ${data.autoWatch}, vibe ${data.vibe}`);
  expect((await pageData("/wiki/Octopus?vibe=kids")).data.vibe === "kids", "a link with a show style's old name does not select it");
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
  expect(res.ok && typeof data.busy === "boolean" && data.ownKey === false && data.signedIn === false && typeof data.signIn === "boolean", `/api/status answers ${res.status} ${JSON.stringify(data)}`);
  expect(data.tries === null || (Number.isInteger(data.tries.left) && data.tries.of > 0), `free episodes: ${JSON.stringify(data.tries)}`);
  // Neither of these reaches Reactor or changes a count.
  const key = await post("/api/key", { key: "not a key" });
  expect(key.status === 400 && !key.headers.get("set-cookie"), `a bad key answers ${key.status}`);
  const report = await post("/api/report", { event: "nothing" });
  expect(report.status === 400, `an unknown report answers ${report.status}`);
  return `${data.busy ? "busy" : "not busy"}, ${data.tries ? `${data.tries.left} of ${data.tries.of} free episodes left` : "no limit on episodes"}`;
});

await check("signing in with Reactor: the way there, and back to this site only", async () => {
  // A made-up signed-in cookie is no sign-in, and a way back this browser did not start signs nobody in.
  const fake = await (await fetch(`${base}/api/status`, { headers: { cookie: "wtv_member=AAAAAAAAAAAAAAAAAAAAAA.9999999999.AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" } })).json();
  expect(fake.signedIn === false, "a made-up cookie counts as signed in");
  const stray = await fetch(`${base}/api/signin/back?code=made-up&state=made-up`, { redirect: "manual" });
  expect(stray.status === 302 && stray.headers.get("location") === "/?signin=failed" && !/wtv_member=[^;]/.test(stray.headers.get("set-cookie") ?? ""), `a stray way back answers ${stray.status} ${stray.headers.get("location")}`);
  // The way there: to Reactor's sign-in, with PKCE, keeping the sign-in in a cookie. The page to come back
  // to is another site's here, so it must come back to this site's home page instead.
  const start = await fetch(`${base}/api/signin?to=${encodeURIComponent("https://evil.example/wiki/X")}`, { redirect: "manual" });
  if (start.status === 404) return "not set up (no SIGN_IN_CLIENT_ID and SIGN_IN_CLIENT_SECRET)";
  const to = URL.parse(start.headers.get("location") ?? "");
  expect(start.status === 302 && to?.origin === "https://clerk.reactor.inc" && to.pathname === "/oauth/authorize", `/api/signin answers ${start.status} to ${to}`);
  expect(to.searchParams.get("redirect_uri") === `${base}/api/signin/back` && to.searchParams.get("code_challenge_method") === "S256" && to.searchParams.get("state") && to.searchParams.get("client_id"), `it asks Reactor for ${to.search}`);
  const pending = start.headers.get("set-cookie")?.match(/wtv_signin=[^;]+/)?.[0];
  expect(pending, "no sign-in cookie");
  const state = to.searchParams.get("state");
  // The way back, as when the visitor says no at Reactor: to this site, not signed in.
  const denied = await fetch(`${base}/api/signin/back?error=access_denied&state=${state}`, { redirect: "manual", headers: { cookie: pending } });
  expect(denied.status === 302 && denied.headers.get("location") === "/?signin=denied", `saying no comes back to ${denied.status} ${denied.headers.get("location")}`);
  expect(!/wtv_member=[^;]/.test(denied.headers.get("set-cookie") ?? ""), "saying no signs the visitor in");
  // A made-up code (Reactor turns it down), or an answer from another server, signs nobody in.
  for (const query of [`code=made-up&state=${state}`, `code=made-up&state=${state}&iss=https://evil.example`]) {
    const res = await fetch(`${base}/api/signin/back?${query}`, { redirect: "manual", headers: { cookie: pending } });
    expect(res.status === 302 && res.headers.get("location") === "/?signin=failed" && !/wtv_member=[^;]/.test(res.headers.get("set-cookie") ?? ""), `${query} answers ${res.status} ${res.headers.get("location")}`);
  }
  return /^http:\/\/localhost/.test(base) ? "Reactor sends a visitor back only to the address registered for the app, so a real sign-in needs the deployed site" : "on";
});

await check("the image proxy serves Wikimedia Commons pictures and nothing else", async () => {
  // A photo from the article, as Wikipedia gives it: a protocol-relative thumbnail URL.
  const src = articleHtml.match(/<img\b[^>]*src="((?:https:)?\/\/(?:upload|thumb)\.wikimedia\.org\/wikipedia\/commons\/[^"]+?\.jpe?g)(?:\?[^"]*)?"/i)?.[1];
  expect(src, "no Wikimedia Commons photo on the article page to try");
  const ok = await fetch(`${base}/api/image?src=${encodeURIComponent(src.startsWith("//") ? `https:${src}` : src)}`);
  expect(ok.ok && /^image\//.test(ok.headers.get("content-type") ?? ""), `a Wikimedia picture answers ${ok.status} ${ok.headers.get("content-type")}`);
  await ok.arrayBuffer();
  // The last is a file kept on English Wikipedia alone, often a non-free poster or logo (isCommons() in src/shared/credit.ts).
  for (const bad of ["https://example.com/a.jpg", "https://upload.wikimedia.org.evil.example/a.jpg", "http://upload.wikimedia.org/a.jpg", "https://upload.wikimedia.org/wikipedia/en/a/a1/Poster.jpg"]) {
    const res = await fetch(`${base}/api/image?src=${encodeURIComponent(bad)}`);
    expect(res.status === 400, `${bad} answers ${res.status}`);
  }
});

await check("the API refuses bad requests", async () => {
  for (const path of ["/api/episode", "/api/face"]) {
    const res = await post(path, {});
    expect(res.status === 400, `${path} answers ${res.status} to an empty request`);
    expect(typeof (await res.json()).error === "string", `${path} gives no error message`);
  }
  // A missing article is refused in the stream: its first and only event says why.
  const missing = await episode({ slug: "Zzqx_no_such_article_qzx" });
  expect(missing.error?.status === 404 && missing.events.length === 1, `an episode for a missing article answers ${JSON.stringify(missing.events).slice(0, 200)}`);
  // The routes an episode's steps had before /api/episode are gone.
  for (const path of ["/api/plan", "/api/director", "/api/script"]) expect((await post(path, {})).status === 404, `${path} still answers`);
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
  skipped = 5;
  console.log("skip  session token, planner, script editor, director, the cache (--no-models)");
}

if (models) await check("session token (REACTOR_API_KEY)", async () => {
  const res = await fetch(`${base}/api/token`);
  const data = await res.json();
  // Each run starts one of this address's free episodes for the day (ACCESS.freeEpisodesPerAddress).
  if (res.status === 403 && (data.code === "limit" || data.code === "signin")) return "not minted: this address has used today's free episodes";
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
    const cap = g.constraints?.max_session_duration_seconds;
    expect(cap > 0 && cap <= 3600, `the session's time limit is ${cap ?? "missing"}`);
  }
  return `expires in ${minutes.toFixed(0)} min`;
});

if (models) await check("the episode: its plan (/api/episode)", async () => {
  first = await episode({ slug: "Octopus", vibe: "documentary" });
  expect(!first.error, first.error?.error ?? "");
  const data = first.plan;
  expect(first.events[0] === data && data?.plan?.chapters?.length >= 3, "the stream does not start with a plan");
  expect(first.events.at(-1)?.type === "done", "the stream broke off before its end");
  plan = data.plan;
  expect(plan.look?.trim(), "the plan has no visual style");
  expect(typeof plan.voice === "string", "the plan has no voice");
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
  await check("the episode: the script editor's pass", async () => {
    const script = first.script;
    expect(script && !script.error, script?.error ?? "no script event");
    expect(Array.isArray(script.order) && script.order.length === plan.chapters.length, `the order names ${script.order?.length} chapters`);
    expect(script.order[0] === 0 && script.lines[0] === plan.chapters[0].line, "chapter 1 moved or changed");
    return script.cached ? "from the cache" : `${(script.ms / 1000).toFixed(1)}s on ${script.model}`;
  });

  await check("the episode: a shot for every chapter, in order", async () => {
    const { shots, events } = first;
    expect(shots.length === plan.chapters.length, `${shots.length} shots for ${plan.chapters.length} chapters`);
    expect(shots.every((s, i) => s.index === i), `the shots come as ${shots.map((s) => s.index).join(" ")}`);
    const failed = shots.find((s) => s.error);
    expect(!failed, `chapter ${failed?.index + 1}: ${failed?.error}`);
    for (const s of shots) expect(s.shot.shot?.trim() && s.shot.summary?.trim() && typeof s.shot.music === "string", `chapter ${s.index + 1}'s shot is missing a field`);
    // Every shot after the first is written for the edited script, so the script comes before them.
    expect(events.indexOf(first.script) < events.indexOf(shots[1]), "chapter 2's shot came before the script");
    return `${shots.filter((s) => s.cached).length} of ${shots.length} from the cache`;
  });

  await check("an episode that was made is kept (EPISODES store)", async () => {
    const started = Date.now();
    const again = await episode({ slug: "Octopus", vibe: "documentary" });
    expect(again.plan?.cached === true, again.error?.error ?? "the same plan was written again: the cache is not working");
    expect(again.plan.plan.show === plan.show && again.plan.plan.chapters.length === plan.chapters.length, "the cache returned a different plan");
    expect(again.script?.cached === true, "the script was edited again");
    const fresh = again.shots.filter((s) => !s.cached);
    expect(fresh.length === 0, `${fresh.length} shot(s) were written again`);
    return `${Date.now() - started} ms for the whole episode`;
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

const left = skipped ? ` (${skipped} skipped)` : "";
console.log(failed ? `\n${failed} check(s) failed against ${base}${left}` : `\nAll checks passed against ${base}${left}`);
process.exit(failed ? 1 : 0);
