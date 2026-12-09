// Sharing an episode as a link that plays the video.
//
// Social sites build a link's preview from the page the link opens: its
// og:video and og:image tags. So a link can only show the video if the video
// lives at a public address. Episodes are recorded in the browser (see
// src/client/recorder.ts), so when someone chooses to share one, the browser
// uploads it here, to R2, and gets back a link to /s/<id>.
//
// What this keeps in check, because anyone can call it:
//  - uploads are rate-limited per IP (SHARE_LIMIT), capped in size, and only
//    accepted if the file starts like an MP4 or a WebM;
//  - the id is random and unlisted: only who has the link can watch;
//  - everything is deleted after KEEP_DAYS, by the daily cron in index.ts;
//  - the share page escapes everything it prints and serves media with
//    `nosniff` and a sandboxing CSP, so a file can never run as a page.
//
// Without an EPISODES bucket (a fork that removed it), every call answers 501
// and the client falls back to plain article links.

import { APP, reactorUrl } from "../shared/config";

/** Largest episode kept. 20 chapters of 10 s at 6 Mbit/s is about 150 MB. */
const MAX_BYTES = 200 * 1024 * 1024;
/** The browser sends this much at a time. R2 wants equal parts of at least 5 MiB, and a Worker takes a body of up to 100 MB. */
export const PART_BYTES = 8 * 1024 * 1024;
const MAX_PARTS = Math.ceil(MAX_BYTES / PART_BYTES);
const MAX_POSTER_BYTES = 700 * 1024;
const KEEP_DAYS = 30;

const TYPES = { "video/mp4": "mp4", "video/webm": "webm" } as const;
type VideoType = keyof typeof TYPES;

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

const ID = "[a-z2-9]{12}";
const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => "abcdefghijkmnpqrstuvwxyz23456789"[b & 31]).join("");
const key = (id: string, file: "video" | "poster") => `s/${id}/${file}`;

/** Whether the bytes begin like the kind of video they say they are. */
function looksLike(type: VideoType, b: Uint8Array): boolean {
  if (type === "video/mp4") return b.length > 8 && String.fromCharCode(b[4], b[5], b[6], b[7]) === "ftyp";
  return b.length > 4 && b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3;
}

const text = (v: unknown, max: number) => (typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, max) : "");
const num = (v: unknown, max: number) => (Number.isFinite(v) && (v as number) > 0 ? Math.min(Math.round(v as number), max) : 0);

/** The upload API: /api/share, /api/share/<id>/part/<n> and /api/share/<id>/complete. */
export async function shareApi(req: Request, env: Env, url: URL): Promise<Response> {
  if (!env.EPISODES) return json({ error: "Sharing a link with the video isn't set up on this site." }, 501);
  const { pathname } = url;

  if (pathname === "/api/share") {
    if (req.method !== "POST") return json({ error: "Method not allowed" }, 405);
    return create(req, env);
  }
  const part = pathname.match(new RegExp(`^/api/share/(${ID})/part/(\\d{1,3})$`));
  if (part && req.method === "PUT") return uploadPart(req, env, url, part[1], Number(part[2]));
  const done = pathname.match(new RegExp(`^/api/share/(${ID})/complete$`));
  if (done && req.method === "POST") return complete(req, env, url, done[1]);
  return json({ error: "Not found" }, 404);
}

/** Start an upload: check what is coming, keep the poster, and open a multipart upload for the video. */
async function create(req: Request, env: Env): Promise<Response> {
  const ip = req.headers.get("cf-connecting-ip") ?? "local";
  const { success } = await env.SHARE_LIMIT.limit({ key: ip });
  if (!success) return json({ error: "That's a lot of sharing. Try again in a minute." }, 429);

  const body = (await req.json().catch(() => null)) as Record<string, unknown> | null;
  const type = body?.type as VideoType;
  if (!body || !(type in TYPES)) return json({ error: "That isn't a video we can keep." }, 400);
  const size = num(body.size, Number.MAX_SAFE_INTEGER);
  if (!size) return json({ error: "The recording is empty." }, 400);
  if (size > MAX_BYTES) return json({ error: `That episode is too long to share as a link (the limit is ${MAX_BYTES / 1024 / 1024} MB).` }, 413);

  const id = newId();
  const poster = typeof body.poster === "string" ? decodePoster(body.poster) : null;
  if (poster) await env.EPISODES.put(key(id, "poster"), poster, { httpMetadata: { contentType: "image/jpeg" } });

  const upload = await env.EPISODES.createMultipartUpload(key(id, "video"), {
    httpMetadata: { contentType: type },
    customMetadata: {
      show: text(body.show, 120),
      title: text(body.title, 200),
      slug: text(body.slug, 300),
      lang: /^[a-z-]{2,12}$/.test(String(body.lang)) ? String(body.lang) : "en",
      vibe: text(body.vibe, 24),
      width: String(num(body.width, 4096)),
      height: String(num(body.height, 4096)),
      poster: poster ? "1" : "",
    },
  });
  return json({ id, uploadId: upload.uploadId, partBytes: PART_BYTES });
}

/** Decode the poster picture sent as a data: URL; null if it isn't a small JPEG. */
function decodePoster(dataUrl: string): Uint8Array | null {
  const m = dataUrl.match(/^data:image\/jpeg;base64,([A-Za-z0-9+/=]+)$/);
  if (!m || m[1].length > MAX_POSTER_BYTES * 1.4) return null;
  try {
    const bytes = Uint8Array.from(atob(m[1]), (c) => c.charCodeAt(0));
    return bytes.length <= MAX_POSTER_BYTES && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff ? bytes : null;
  } catch {
    return null;
  }
}

async function uploadPart(req: Request, env: Env, url: URL, id: string, n: number): Promise<Response> {
  const uploadId = url.searchParams.get("u");
  if (!uploadId || n < 1 || n > MAX_PARTS) return json({ error: "Bad part." }, 400);
  if (Number(req.headers.get("content-length") ?? 0) > PART_BYTES) return json({ error: "Part too large." }, 413);
  const bytes = new Uint8Array(await req.arrayBuffer());
  if (!bytes.length || bytes.length > PART_BYTES) return json({ error: "Bad part." }, 400);
  try {
    const upload = env.EPISODES.resumeMultipartUpload(key(id, "video"), uploadId);
    if (n === 1) {
      // Only a video may be stored here: check the first bytes against what create() was told.
      const type = req.headers.get("x-video-type") as VideoType;
      if (!(type in TYPES) || !looksLike(type, bytes)) {
        await upload.abort().catch(() => {});
        return json({ error: "That file isn't a video." }, 415);
      }
    }
    const { etag } = await upload.uploadPart(n, bytes);
    return json({ etag });
  } catch (error) {
    console.error("share part failed", error);
    return json({ error: "The upload was interrupted." }, 502);
  }
}

async function complete(req: Request, env: Env, url: URL, id: string): Promise<Response> {
  const uploadId = url.searchParams.get("u");
  const body = (await req.json().catch(() => null)) as { parts?: { partNumber: number; etag: string }[] } | null;
  const parts = body?.parts;
  if (!uploadId || !Array.isArray(parts) || !parts.length || parts.length > MAX_PARTS) return json({ error: "Bad request." }, 400);
  try {
    const upload = env.EPISODES.resumeMultipartUpload(key(id, "video"), uploadId);
    const object = await upload.complete(parts.map((p) => ({ partNumber: Number(p.partNumber), etag: String(p.etag) })));
    if (object.size > MAX_BYTES) {
      await env.EPISODES.delete([key(id, "video"), key(id, "poster")]);
      return json({ error: "That episode is too long to share as a link." }, 413);
    }
    return json({ url: new URL(`/s/${id}`, url).toString() });
  } catch (error) {
    console.error("share complete failed", error);
    return json({ error: "The upload didn't finish." }, 502);
  }
}

/** /s/<id> (the page), /s/<id>/video.mp4 | video.webm, and /s/<id>/poster.jpg. */
export async function serveShare(req: Request, env: Env, url: URL): Promise<Response> {
  if (!env.EPISODES || (req.method !== "GET" && req.method !== "HEAD")) return new Response("Not found", { status: 404 });
  const m = url.pathname.match(new RegExp(`^/s/(${ID})(?:/(video\\.mp4|video\\.webm|poster\\.jpg))?$`));
  if (!m) return new Response("Not found", { status: 404 });
  const [, id, file] = m;
  if (file === "poster.jpg") return media(req, env, key(id, "poster"), "image/jpeg");
  if (file) return media(req, env, key(id, "video"), file.endsWith("webm") ? "video/webm" : "video/mp4");
  return page(req, env, url, id);
}

/** An object, with byte ranges: video can't play (or seek, in Safari) without them. */
async function media(req: Request, env: Env, objectKey: string, type: string): Promise<Response> {
  const headers = new Headers({
    "content-type": type,
    "accept-ranges": "bytes",
    "cache-control": "public, max-age=86400",
    "x-content-type-options": "nosniff",
    "content-security-policy": "sandbox; default-src 'none'",
    "access-control-allow-origin": "*",
  });
  if (req.method === "HEAD") {
    const head = await env.EPISODES.head(objectKey);
    if (!head || head.httpMetadata?.contentType !== type) return new Response(null, { status: 404 });
    headers.set("content-length", String(head.size));
    headers.set("etag", head.httpEtag);
    return new Response(null, { headers });
  }
  const object = await env.EPISODES.get(objectKey, { range: req.headers });
  if (!object || object.httpMetadata?.contentType !== type) return new Response("Not found", { status: 404 });
  headers.set("etag", object.httpEtag);
  const r = object.range as { offset?: number; length?: number; suffix?: number } | undefined;
  if (req.headers.has("range") && r) {
    const start = r.suffix !== undefined ? Math.max(0, object.size - r.suffix) : (r.offset ?? 0);
    const end = r.suffix !== undefined ? object.size - 1 : r.length !== undefined ? start + r.length - 1 : object.size - 1;
    headers.set("content-range", `bytes ${start}-${end}/${object.size}`);
    headers.set("content-length", String(end - start + 1));
    return new Response(object.body, { status: 206, headers });
  }
  headers.set("content-length", String(object.size));
  return new Response(object.body, { headers });
}

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

/** The page a shared link opens: the video, and the tags social sites read to preview it. */
async function page(req: Request, env: Env, url: URL, id: string): Promise<Response> {
  const head = await env.EPISODES.head(key(id, "video"));
  const kind = head?.httpMetadata?.contentType as VideoType | undefined;
  if (!head || !kind || !(kind in TYPES)) return new Response("This episode is gone. Shared episodes are kept for 30 days.", { status: 404, headers: { "content-type": "text/plain; charset=utf-8" } });
  const meta = head.customMetadata ?? {};
  const show = meta.show || "A WikiTV episode";
  const title = meta.title || "Wikipedia";
  const lang = /^[a-z-]{2,12}$/.test(meta.lang ?? "") ? meta.lang : "en";
  const width = Number(meta.width) || 1280;
  const height = Number(meta.height) || 720;
  const base = url.origin;
  const self = `${base}/s/${id}`;
  const video = `${self}/video.${TYPES[kind]}`;
  const poster = meta.poster ? `${self}/poster.jpg` : "";
  const description = `Wikipedia's ${title} article, filmed live as a TV episode by AI on ${APP.name}.`;
  const make = new URL(`/wiki/${encodeURI(meta.slug || "Main_Page").replace(/[?#]/g, encodeURIComponent)}`, base);
  make.searchParams.set("watch", "1");
  if (meta.vibe && meta.vibe !== "auto") make.searchParams.set("vibe", meta.vibe);
  if (lang !== "en") make.searchParams.set("lang", lang);
  const source = `https://${lang}.wikipedia.org/wiki/${encodeURI(meta.slug || "Main_Page").replace(/[?#]/g, encodeURIComponent)}`;

  const tags = [
    ["og:type", "video.other"],
    ["og:site_name", APP.name],
    ["og:title", show],
    ["og:description", description],
    ["og:url", self],
    ["og:video", video],
    ["og:video:url", video],
    ["og:video:secure_url", video],
    ["og:video:type", kind],
    ["og:video:width", String(width)],
    ["og:video:height", String(height)],
    ...(poster ? [["og:image", poster], ["og:image:width", String(width)], ["og:image:height", String(height)]] : []),
  ]
    .map(([p, v]) => `<meta property="${p}" content="${esc(v)}">`)
    .join("\n");
  // X only plays a video inside a card for sites it has approved, so it gets the picture.
  const twitter = [
    ["twitter:card", poster ? "summary_large_image" : "summary"],
    ["twitter:title", show],
    ["twitter:description", description],
    ...(poster ? [["twitter:image", poster]] : []),
  ]
    .map(([n, v]) => `<meta name="${n}" content="${esc(v)}">`)
    .join("\n");

  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(show)} · ${esc(APP.name)}</title>
<meta name="robots" content="noindex">
<meta name="description" content="${esc(description)}">
${tags}
${twitter}
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px 16px;background:#12100e radial-gradient(ellipse at 50% 0,#2b2621,#12100e 70%);color:#f7f2e8;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
  main{width:min(960px,100%)}
  .tv{padding:10px 10px 8px;border-radius:20px;background:linear-gradient(#3b3631,#1c1916);box-shadow:inset 0 1px 0 rgba(255,255,255,.14),0 30px 70px -20px #000}
  video{display:block;width:100%;aspect-ratio:${width} / ${height};max-height:72vh;border-radius:12px;background:#0c0e0d;object-fit:contain}
  .kicker{margin:22px 0 0;font:600 13px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;text-transform:uppercase;color:#e8472c}
  h1{margin:6px 0 4px;font:600 clamp(26px,4vw,40px)/1.1 Georgia,"Times New Roman",serif;color:#fff}
  p{margin:0 0 18px;color:#cfc6b6}
  .row{display:flex;flex-wrap:wrap;gap:10px}
  a.key{display:inline-flex;align-items:center;height:42px;padding:0 20px;border-radius:999px;border:1px solid #110f0d;background:linear-gradient(#3b3631,#26221e);color:#f7f2e8;font-weight:600;text-decoration:none;box-shadow:inset 0 1px 0 rgba(255,255,255,.14),0 2px 3px rgba(0,0,0,.5)}
  a.key.red{background:linear-gradient(#f2603f,#d63c21);border-color:#9a2914;color:#fff;box-shadow:inset 0 1px 0 rgba(255,255,255,.35),0 2px 4px rgba(0,0,0,.3)}
  a.key:hover{filter:brightness(1.1)}
  footer{margin-top:28px;font-size:12px;color:#8f877b}
  footer a{color:#e9e2d4}
</style>
</head>
<body>
<main>
  <div class="tv">
    <video controls playsinline preload="metadata" ${poster ? `poster="${esc(poster)}"` : ""} src="${esc(video)}"></video>
  </div>
  <div class="kicker">${esc(APP.name)} · Episode</div>
  <h1>${esc(show)}</h1>
  <p>Wikipedia's ${esc(title)} article, filmed live as a TV episode by AI.</p>
  <div class="row">
    <a class="key red" href="${esc(make.toString())}">▶ Make your own episode of ${esc(title)}</a>
    <a class="key" href="/">Browse Wikipedia on ${esc(APP.name)}</a>
  </div>
  <footer>
    Text from <a href="${esc(source)}" rel="noopener">Wikipedia</a> (CC BY-SA). Not affiliated with the Wikimedia Foundation. Shared episodes are kept for ${KEEP_DAYS} days.
    Real-time video by <a href="${esc(reactorUrl("share"))}" rel="noopener">Reactor</a>.
  </footer>
</main>
</body>
</html>`;
  return new Response(req.method === "HEAD" ? null : html, {
    headers: { "content-type": "text/html; charset=utf-8", "cache-control": "public, max-age=300", "x-content-type-options": "nosniff" },
  });
}

/** Daily: delete shared episodes (and posters left behind by uploads that never finished) older than KEEP_DAYS. */
export async function sweepShares(env: Env): Promise<void> {
  if (!env.EPISODES) return;
  const cutoff = Date.now() - KEEP_DAYS * 24 * 60 * 60 * 1000;
  let cursor: string | undefined;
  do {
    const page = await env.EPISODES.list({ prefix: "s/", cursor, limit: 1000 });
    const old = page.objects.filter((o) => o.uploaded.getTime() < cutoff).map((o) => o.key);
    if (old.length) await env.EPISODES.delete(old);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
}
