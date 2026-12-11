import { generateText, Output } from "ai";
import { z } from "zod";
import { MODEL_NAME } from "@reactor-models/pika-h3-flex/core";
import { UA, articleLanguages, cleanLang, cleanPart, digest, digestBudget, fetchArticle, fullSections, type Article } from "./article";
import { llmCall, visionCall } from "./llm";
import { EPISODE } from "../shared/config";
import {
  assemblePrompt,
  checkScript,
  DIRECTOR_SYSTEM,
  directorMessage,
  facePrompt,
  FILMABLE_KINDS,
  fitLine,
  isVibe,
  looksSerious,
  PICTURE_CHECK_PROMPT,
  PICTURE_KINDS,
  planMessage,
  planSystem,
  SCRIPT_SYSTEM,
  scriptMessage,
  SENSITIVITY_SYSTEM,
  type EpisodePart,
  type PlanResponse,
  type Vibe,
} from "../shared/show";
import { FaceSchema, KeptChapterSchema, PictureCheckSchema, PlanSchema, ScriptSchema, SensitivitySchema, ShotSchema, type Shot } from "../shared/schemas";

const json = (data: unknown, status = 200, extra: HeadersInit = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store", ...extra } });

/**
 * Asked before every route that runs a language model. Those routes spend the
 * account's AI credits, so they answer this site's own pages only (a browser
 * says which site a request comes from), and no faster than an episode ever
 * asks. Returns the refusal, or null when the request may go on.
 */
export async function guard(req: Request, url: URL, env: Env): Promise<Response | null> {
  const origin = req.headers.get("origin");
  if (origin && URL.parse(origin)?.host !== url.host) return json({ error: "Not from this site." }, 403);
  const { success } = await env.API_LIMIT.limit({ key: req.headers.get("cf-connecting-ip") ?? "local" });
  return success ? null : json({ error: "Too many requests. Try again in a minute." }, 429);
}

/** Swap the Reactor API key for a short-lived token that can open one Pika H3 Flex session. */
export async function token(req: Request, env: Env): Promise<Response> {
  if (!env.REACTOR_API_KEY) return json({ error: "REACTOR_API_KEY is not set on the server." }, 500);
  const ip = req.headers.get("cf-connecting-ip") ?? "local";
  const { success } = await env.TOKEN_LIMIT.limit({ key: ip });
  if (!success) return json({ error: "Easy there, binge-watcher. Try again in a minute." }, 429);
  const res = await fetch("https://api.reactor.inc/tokens", {
    method: "POST",
    headers: { "Reactor-API-Key": env.REACTOR_API_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({
      expires_after: 30 * 60,
      authorization_details: [{ type: "session", resources: { models: { match: [MODEL_NAME] } }, constraints: { max_sessions: 1 } }],
    }),
  });
  if (!res.ok) return json({ error: `Reactor returned ${res.status}` }, 502);
  const { jwt } = (await res.json()) as { jwt: string };
  return json({ jwt });
}

/** How long a planned episode is reused: one day. */
const CACHE_SECONDS = 86400;

/** A short fingerprint of some text, for a cache key. */
async function fingerprint(...parts: string[]): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(parts.join("\u0000")));
  return [...new Uint8Array(hash)].slice(0, 12).map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** What the EPISODES store holds under `key`, or null: also without the store, or if it fails. (A key is at most 512 bytes.) */
async function recall<T>(env: Env, key: string): Promise<T | null> {
  const store = env.EPISODES as KVNamespace | undefined;
  if (!store || key.length > 480) return null;
  const hit = await store.get(key).catch(() => null);
  return hit ? (JSON.parse(hit) as T) : null;
}

/** Write `value` to the EPISODES store under `key`, for a day unless `seconds` says otherwise. */
async function store(env: Env, key: string, value: unknown, seconds = CACHE_SECONDS): Promise<void> {
  const kv = env.EPISODES as KVNamespace | undefined;
  if (!kv || key.length > 480) return;
  await kv.put(key, JSON.stringify(value), { expirationTtl: seconds }).catch((e) => console.warn("cache: not stored", e));
}

/** Keep `value` under `key`. The write runs after the answer has gone out, so nobody waits for it. */
function keep(env: Env, ctx: ExecutionContext, key: string, value: unknown): void {
  ctx.waitUntil(store(env, key, value));
}

/**
 * Answer from the EPISODES store when `key` is in it. Otherwise run `make`, and keep a good
 * answer for a day. Without a key or the store, or if the store fails, `make` runs as before.
 *
 * The page asks for its plan as soon as it lands (src/client/prefetch.ts), and the viewer may
 * leave before it is written. `make` runs on under waitUntil, so the work done is kept, and the
 * next visit gets it at once. (A Worker keeps going for up to 30 s after its caller has gone.)
 */
async function cached(env: Env, ctx: ExecutionContext, key: string | null, make: () => Promise<Response>): Promise<Response> {
  if (!key) return make();
  const started = Date.now();
  const hit = await recall<object>(env, key);
  if (hit) return json({ ...hit, cached: true, ms: Date.now() - started });
  const made = make();
  ctx.waitUntil(made.then(async (res) => void (res.ok && (await store(env, key, await res.clone().json())))).catch((e) => console.warn("cache: not stored", e)));
  return made;
}

/** At most `max` chapters. Over that, drop the ones just before the sign-off, keeping the cold open and the sign-off. */
function fitLength<T>(chapters: T[], max: number): T[] {
  return chapters.length <= max ? chapters : [...chapters.slice(0, max - 1), chapters[chapters.length - 1]];
}

/**
 * The planner. An article that was planned in the last day, in the same language and show
 * style, gets that plan again: it costs no language-model call and comes back at once.
 */
export async function plan(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { slug?: unknown; lang?: unknown; vibe?: unknown; part?: unknown; model?: unknown; fresh?: unknown } | null;
  // Local dev only: try another model per request ({"model": "@cf/…"}), or plan again ({"fresh": true}).
  const trying = import.meta.env.DEV && (typeof body?.model === "string" || body?.fresh === true);
  if (import.meta.env.DEV && typeof body?.model === "string") env = { ...env, PLAN_MODEL: body.model as Env["PLAN_MODEL"] };
  if (typeof body?.slug !== "string" || !body.slug.trim()) return json({ error: "Missing article." }, 400);
  const slug = body.slug.trim().replace(/ /g, "_");
  const vibe = isVibe(body.vibe) ? body.vibe : "auto";
  const lang = cleanLang(typeof body.lang === "string" ? body.lang : null);
  // The key changes with the planner's instructions and its model, so a plan written by older ones is never reused.
  const blank = { title: "", description: "", digest: "", pictures: "", vibe, length: { min: 0, max: 0 }, lang };
  const version = await fingerprint(env.PLAN_MODEL, planSystem(false), planSystem(true), planMessage({ ...blank, serious: false }), planMessage({ ...blank, serious: true }), planMessage({ ...blank, serious: false, sections: 9 }), planMessage({ ...blank, serious: false, part: { n: 2, told: [""], hook: "", last: false } }), JSON.stringify(z.toJSONSchema(PlanSchema)));
  const key = (n: number, earlier = "") => `plan/${version}/${lang}/${vibe}/${n > 1 ? `part${n}-${earlier}/` : ""}${slug}`;
  const n = cleanPart(body.part);
  /**
   * Part k's plan. Part 1's planner listed the article's stories; a later part tells its own, and is
   * shown every chapter of the parts before it, with what it said, so it repeats none of them.
   */
  const make = async (k: number): Promise<Response> => {
    const fresh = k === n && trying;
    if (k === 1) return cached(env, ctx, fresh ? null : key(1), () => planFresh(env, ctx, slug, vibe, lang));
    const told: string[] = [];
    let series: string[] = [];
    for (let j = 1; j < k; j++) {
      const res = await make(j);
      const earlier = (await res.json()) as Partial<PlanResponse> & { error?: string };
      if (!earlier.plan) return json({ error: earlier.error ?? "The showrunner failed." }, res.status === 200 ? 502 : res.status);
      if (j === 1) series = earlier.plan.parts;
      if (!series[k - 1]) return json({ error: `This article is told in ${series.length} part${series.length > 1 ? "s" : ""}.` }, 404);
      // What the part said, chapter by chapter: the lines are always there, and they are what the viewer heard.
      told.push(`${series[j - 1]}\n${earlier.plan.chapters.map((c) => `  - "${c.title}": ${c.line}`).join("\n")}`.slice(0, 3000));
    }
    // A later part is kept under what the parts before it told. Each plan is kept for a day and they
    // run out at different times: when an earlier part is planned again, this one is too, and not
    // paired with a story it was never written to follow.
    const at = fresh ? null : key(k, await fingerprint(...told, series[k - 1]));
    return cached(env, ctx, at, () => planFresh(env, ctx, slug, vibe, lang, { n: k, told, hook: series[k - 1], last: k >= series.length }, series));
  };
  return make(n);
}

/** One quick language-model call that turns the article into an episode plan. */
async function planFresh(env: Env, ctx: ExecutionContext, slug: string, vibe: Vibe, lang: string, part?: EpisodePart, series?: string[]): Promise<Response> {
  const article = await fetchArticle(slug, lang);
  if (!article) return json({ error: "That article wandered off." }, 404);

  const length = { min: EPISODE.minChapters, max: EPISODE.maxChapters };
  const pictures = article.pictures
    .map((p) => `[picture ${p.index}] section ${p.section}${p.lead ? " (lead image)" : ""}: ${p.caption || p.file}`)
    .join("\n");
  const started = Date.now();
  try {
    // Check the article's pictures while the planner works, so it costs no extra time.
    const checks = checkPictures(env, ctx, article);
    const serious = await isSerious(env, ctx, article.title, article.description, article.lead);
    const trace: { model?: string } = {};
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: planSystem(serious),
      prompt: planMessage({ title: article.title, description: article.description, digest: digest(article, digestBudget(length.max)), pictures, vibe, serious, length, lang, part, sections: fullSections(article) }),
      output: Output.object({ schema: PlanSchema }),
      // About 250 tokens a chapter, plus the bible, the hook, the facts and the story: with room to spare, so a rich plan is never cut off.
      maxOutputTokens: 2400 + length.max * 400,
    }), trace);
    if (!output?.chapters?.length) return json({ error: "The showrunner came back empty-handed." }, 502);
    // Never send the video model a picture of a person (it would copy their face), or one it can't film from.
    const rejected = await unusablePictures(await checks, output.chapters.map((c) => (c.picture !== null ? article.pictures[c.picture]?.src : undefined)));
    const headings = new Map(article.sections.map((s) => [s.index, s.heading]));
    const chapters = fitLength(output.chapters, length.max).map((c) => {
      const found = c.picture !== null ? article.pictures[c.picture] : undefined;
      const pic = found && !rejected.has(found.src) ? found : undefined;
      return {
        ...c,
        line: fitLine(c.line),
        picture: pic ? c.picture : null,
        heading: c.section > 0 ? (headings.get(c.section) ?? null) : null,
        pictureSrc: pic?.src ?? null,
        pictureCaption: pic ? (pic.caption || pic.file).slice(0, 400) : null,
      };
    });
    // The script editor checks chapter i's line against fact i, so the facts are cut exactly as the
    // chapters were. A list of another length would pair every line with a neighbour's fact: drop it,
    // and the editor works from the drafts alone.
    const facts = output.facts?.length === output.chapters.length ? fitLength(output.facts, length.max) : [];
    // A voice under five words ("host") says nothing about it: leave it out rather than repeat it in every clip.
    const voice = (output.voice ?? "").trim().split(/\s+/).length >= 5 ? output.voice.trim() : "";
    // The article's stories, one per part: part 1's planner lists them, and the later parts keep that list.
    // A real teaser is a sentence: "None." is the planner saying there is no other story.
    const parts = series ?? [output.hook, ...(output.parts ?? []).slice(1).map((p) => p.trim().slice(0, 300)).filter((p) => p.split(/\s+/).length >= 6)].slice(0, EPISODE.maxParts);
    const response: PlanResponse = { plan: { ...output, voice, facts, chapters, parts, next: parts[part?.n ?? 1] ?? "" }, serious, model: trace.model ?? env.PLAN_MODEL, ms: Date.now() - started };
    return json(response);
  } catch (error) {
    console.error("plan failed", error);
    return json({ error: "The showrunner had a creative crisis. Try again." }, 502);
  }
}

/** Decide, before planning, whether this topic may be funny. When unsure, it is serious. */
async function isSerious(env: Env, ctx: ExecutionContext, title: string, description: string, lead: string): Promise<boolean> {
  const summary = `${title}. ${description}. ${lead.slice(0, 2500)}`;
  if (looksSerious(summary)) return true;
  // The answer is about the article, not the show style or the part: it is asked once a day, not before every plan.
  const key = `serious/${await fingerprint(env.PLAN_MODEL, SENSITIVITY_SYSTEM, summary)}`;
  const known = await recall<{ serious: boolean }>(env, key);
  if (known) return known.serious;
  try {
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: SENSITIVITY_SYSTEM,
      prompt: `Article: ${title}${description ? ` (${description})` : ""}\n\n${lead.slice(0, 2500)}`,
      output: Output.object({ schema: SensitivitySchema }),
      // Room for the fallback model, which reasons before it answers.
      maxOutputTokens: 1500,
    }));
    if (!output) return true;
    keep(env, ctx, key, { serious: output.serious });
    return output.serious;
  } catch {
    return true;
  }
}

/**
 * Text of at most `max` characters, cut if it is longer. The director's and the
 * script editor's requests carry the planner's own words back (the bible, the
 * story, the titles), and a small model overruns what it was asked for: a title
 * of 300 characters, a story of 3000. Refusing the request for that would lose
 * the whole edit, or every shot of the episode; the cut only bounds the prompt.
 */
const upTo = (max: number) => z.string().transform((s) => s.slice(0, max));

const DirectorBody = z.object({
  serious: z.boolean().optional(),
  title: upTo(300),
  show: upTo(300),
  format: upTo(300),
  bible: upTo(4000),
  /** The plan's voice. Optional, so an open page from before it existed still works. */
  voice: upTo(400).optional(),
  chapter: KeptChapterSchema.extend({ title: upTo(300), beat: upTo(2000), line: upTo(800) }),
  number: z.number().int().positive(),
  total: z.number().int().positive(),
  picture: upTo(400).optional(),
  recent: z.array(upTo(3000)).max(4),
  clip: z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("t2va") }),
    z.object({ kind: z.literal("ref2va"), pictures: z.number().int().min(0).max(9), tail: z.number().int().min(1).max(4).nullable(), host: z.boolean().optional() }),
  ]),
  nextBeat: upTo(2000).optional(),
  /** The article's Wikipedia language code. Optional, so an open page from before it existed still works. */
  lang: z.string().max(20).optional().transform(cleanLang),
});

/** The director: describes one chapter as shot fields, which become a Pika H3 Flex prompt. */
export async function director(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const raw = (await req.json().catch(() => null)) as { model?: unknown } | null;
  // Local dev only: try another model per request ({"model": "@cf/…"}).
  if (import.meta.env.DEV && typeof raw?.model === "string") env = { ...env, DIRECTOR_MODEL: raw.model as Env["DIRECTOR_MODEL"] };
  const parsed = DirectorBody.safeParse(raw);
  if (!parsed.success) return json({ error: "Bad director request." }, 400);
  const message = directorMessage(parsed.data);
  // The same request gets the same shot. Everyone who watches a kept plan asks for chapter 1 in the
  // same words (and for the later chapters too, while their clips come out the same), so an episode
  // that was planned before starts without a language-model call. The shot is kept, not the prompt:
  // assemblePrompt() runs on every request, so a change to it shows at once.
  const key = import.meta.env.DEV && typeof raw?.model === "string" ? null : `shot/${await fingerprint(env.DIRECTOR_MODEL, DIRECTOR_SYSTEM, message, JSON.stringify(z.toJSONSchema(ShotSchema)))}`;
  try {
    const kept = key ? await recall<Shot>(env, key) : null;
    let shot = kept;
    if (!shot) {
      const { output } = await llmCall(env, env.DIRECTOR_MODEL, (model) => generateText({
        model,
        system: DIRECTOR_SYSTEM,
        prompt: message,
        output: Output.object({ schema: ShotSchema }),
        // Generous, for the fallback model, which reasons before it answers.
        maxOutputTokens: 4000,
      }));
      if (!output?.shot) return json({ error: "The director returned no shot." }, 502);
      shot = output;
      if (key) keep(env, ctx, key, shot);
    }
    const prompt = assemblePrompt(shot, { line: parsed.data.chapter.line, voice: parsed.data.voice ?? "", onScreen: parsed.data.chapter.host, lang: parsed.data.lang }, parsed.data.clip);
    return json(kept ? { prompt, cached: true } : { prompt });
  } catch (error) {
    console.error("director failed", error);
    return json({ error: "Director failed." }, 502);
  }
}

const ScriptBody = z.object({
  title: upTo(300),
  serious: z.boolean(),
  vibe: z.string().max(40).optional().transform((v) => (isVibe(v) ? v : undefined)),
  show: upTo(300),
  format: upTo(300),
  voice: upTo(400).optional(),
  story: upTo(2000).optional(),
  lang: z.string().max(20).optional().transform(cleanLang),
  joins: z.object({ before: z.boolean(), after: z.boolean() }).optional(),
  chapters: z
    .array(z.object({ title: upTo(200), beat: upTo(1500), line: upTo(600), dark: z.boolean(), host: z.boolean(), fact: upTo(600).optional() }))
    .min(3)
    .max(40),
});

/**
 * The script editor: reads the plan's whole voiceover against its shots, sets
 * the running order and rewrites every line after the first so the episode
 * plays as one script. Answers { order, lines }, or an error, and the client
 * then keeps the plan as it was.
 */
export async function script(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const raw = (await req.json().catch(() => null)) as { model?: unknown } | null;
  // Local dev only: try another model per request ({"model": "google/…"}).
  if (import.meta.env.DEV && typeof raw?.model === "string") env = { ...env, SCRIPT_MODEL: raw.model as Env["SCRIPT_MODEL"] };
  const parsed = ScriptBody.safeParse(raw);
  if (!parsed.success) return json({ error: "Bad script request." }, 400);
  const model = env.SCRIPT_MODEL || env.PLAN_MODEL;
  // The same plan gets the same edit: a plan from the cache finds its script there too.
  const key = import.meta.env.DEV && typeof raw?.model === "string" ? null : `script/${await fingerprint(model, SCRIPT_SYSTEM, scriptMessage(parsed.data), JSON.stringify(z.toJSONSchema(ScriptSchema)))}`;
  return cached(env, ctx, key, () => scriptFresh(env, model, parsed.data));
}

async function scriptFresh(env: Env, model: string, request: z.infer<typeof ScriptBody>): Promise<Response> {
  const started = Date.now();
  try {
    const trace: { model?: string } = {};
    const { output } = await llmCall(env, model, (m) => generateText({
      model: m,
      system: SCRIPT_SYSTEM,
      prompt: scriptMessage(request),
      output: Output.object({ schema: ScriptSchema }),
      // About 100 tokens a chapter, plus room for the fallback model, which reasons before it answers.
      maxOutputTokens: 2000 + request.chapters.length * 150,
    }), trace);
    const edit = checkScript(output, request.chapters.map((c) => c.line));
    if (!edit) return json({ error: "The script came back out of order." }, 502);
    return json({ ...edit, model: trace.model, ms: Date.now() - started });
  } catch (error) {
    console.error("script failed", error);
    return json({ error: "Script editor failed." }, 502);
  }
}

/** The languages this article can be read, and so watched, in. */
export async function languages(url: URL): Promise<Response> {
  const slug = url.searchParams.get("slug")?.trim();
  if (!slug) return json({ error: "Missing article." }, 400);
  const list = await articleLanguages(slug, cleanLang(url.searchParams.get("lang")));
  return json({ languages: list }, 200, { "cache-control": "public, max-age=3600" });
}

/** Fetch a Wikimedia picture for the browser to use as a reference. Only Wikimedia hosts are allowed. */
export async function image(url: URL): Promise<Response> {
  const src = url.searchParams.get("src") ?? "";
  if (!/^https:\/\/(upload|thumb)\.wikimedia\.org\//.test(src)) return new Response("Not a Wikimedia image.", { status: 400 });
  const res = await fetch(src, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } });
  const type = res.headers.get("content-type") ?? "";
  if (!res.ok || !/^image\/(jpeg|png|webp)/.test(type)) return new Response("Image unavailable.", { status: 502 });
  return new Response(res.body, { headers: { "content-type": type, "cache-control": "public, max-age=86400" } });
}

/** Model for the picture check: a quick yes/no, so the fast model is enough. */
const PICTURE_CHECK_MODEL = "google/gemini-3.5-flash-lite";
/** How long the plan waits, after the planner, for picture checks still running. */
const PICTURE_CHECK_GRACE_MS = 1000;

/** How long a picture's kind is remembered: a month. The picture at an address doesn't change. */
const PICTURE_SECONDS = 30 * 86400;

/** Ask a vision model what kind of picture this is (one of PICTURE_KINDS), or null if the check failed. */
async function pictureKind(env: Env, src: string): Promise<string | null> {
  try {
    const small = src.replace(/\/960px-/, "/500px-");
    const res = await fetch(small, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } });
    if (!res.ok) throw new Error(`picture ${res.status}`);
    const image = new Uint8Array(await res.arrayBuffer());
    const mediaType = res.headers.get("content-type") ?? "image/jpeg";
    const { output } = await visionCall(env, (m) =>
      generateText({
        model: m,
        messages: [{ role: "user", content: [{ type: "image", image, mediaType }, { type: "text", text: PICTURE_CHECK_PROMPT }] }],
        output: Output.object({ schema: PictureCheckSchema }),
        maxOutputTokens: 3000,
      }), PICTURE_CHECK_MODEL);
    return output?.kind ?? null;
  } catch (error) {
    console.warn("picture check failed, not using it:", src, error instanceof Error ? error.message : error);
    return null;
  }
}

/**
 * Starts checking each article picture with a vision model: true if it can go
 * to the video model. Pictures of people never do (it would copy the face), nor
 * pictures it can't film from (maps, flags, charts, logos). Runs on a fast
 * model, in parallel with the planner.
 *
 * A picture is the same picture in every show style, part and plan, so the
 * kinds found for an article are kept together under one key, and only a
 * picture with no kind yet is looked at.
 */
async function checkPictures(env: Env, ctx: ExecutionContext, article: Article): Promise<Map<string, Promise<boolean>>> {
  const key = `pictures/${await fingerprint(PICTURE_CHECK_MODEL, PICTURE_CHECK_PROMPT, ...PICTURE_KINDS)}/${article.lang}/${article.slug}`;
  const known = (await recall<Record<string, string>>(env, key)) ?? {};
  const kinds = new Map<string, Promise<string | null>>();
  for (const src of new Set(article.pictures.map((p) => p.src))) kinds.set(src, known[src] ? Promise.resolve(known[src]) : pictureKind(env, src));
  if ([...kinds.keys()].some((src) => !known[src])) {
    // Once every check is in, after the plan has gone out. A check that failed is asked again next time.
    const found = Promise.all([...kinds].map(async ([src, kind]) => [src, await kind] as const));
    ctx.waitUntil(found.then((all) => store(env, key, Object.fromEntries(all.filter(([, kind]) => kind)), PICTURE_SECONDS)));
  }
  return new Map([...kinds].map(([src, kind]) => [src, kind.then((k) => k !== null && FILMABLE_KINDS.includes(k))]));
}

/**
 * Which of the planner's pictures must not be used. Waits at most
 * PICTURE_CHECK_GRACE_MS for checks still running: a picture that isn't
 * cleared in time is skipped, so a slow check never delays the episode.
 */
async function unusablePictures(checks: Map<string, Promise<boolean>>, srcs: (string | undefined)[]): Promise<Set<string>> {
  const wanted = [...new Set(srcs.filter((s): s is string => Boolean(s)))];
  const late = new Promise<false>((resolve) => setTimeout(() => resolve(false), PICTURE_CHECK_GRACE_MS));
  const rejected = new Set<string>();
  await Promise.all(wanted.map(async (src) => {
    const ok = await Promise.race([checks.get(src) ?? Promise.resolve(false), late]);
    if (!ok) rejected.add(src);
  }));
  if (rejected.size) console.log(`plan: dropped ${rejected.size} of ${wanted.length} pictures (people, maps, flags, charts, or not checked in time)`);
  return rejected;
}

const FaceBody = z.object({
  /** A JPEG frame from the playing video, base64. */
  image: z.string().max(600_000),
  /** The host's description, from the plan's bible. */
  host: z.string().max(1500),
});

/** Find the host's head in a video frame: a box (fractions of the frame) and a clarity score from 0 to 3. */
export async function face(req: Request, env: Env): Promise<Response> {
  const raw = (await req.json().catch(() => null)) as { model?: unknown } | null;
  // Local dev only: try another model per request ({"model": "google/…"}).
  if (import.meta.env.DEV && typeof raw?.model === "string") env = { ...env, VISION_MODEL: raw.model } as Env;
  const parsed = FaceBody.safeParse(raw);
  if (!parsed.success) return json({ error: "Bad face request." }, 400);
  try {
    const image = Uint8Array.from(atob(parsed.data.image), (c) => c.charCodeAt(0));
    const { output } = await visionCall(env, (model) =>
      generateText({
        model,
        messages: [{ role: "user", content: [{ type: "image", image, mediaType: "image/jpeg" }, { type: "text", text: facePrompt(parsed.data.host) }] }],
        output: Output.object({ schema: FaceSchema }),
        // Newer Gemini models think before they answer; leave room for that.
        maxOutputTokens: 3000,
      }),
    );
    if (!output?.found || output.box_2d.length !== 4) return json({ found: false });
    const [ymin, xmin, ymax, xmax] = output.box_2d;
    // Gemini answers in thousandths; some other models answer in fractions.
    const scale = Math.max(ymin, xmin, ymax, xmax) > 1.5 ? 1000 : 1;
    const clamp = (v: number) => Math.min(1, Math.max(0, v / scale));
    const box = { top: clamp(ymin), left: clamp(xmin), bottom: clamp(ymax), right: clamp(xmax) };
    if (box.bottom <= box.top || box.right <= box.left) return json({ found: false });
    return json({ found: true, box, clarity: output.clarity });
  } catch (error) {
    console.error("face failed", error);
    return json({ error: "Face check failed." }, 502);
  }
}
