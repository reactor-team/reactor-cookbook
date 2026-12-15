import { generateText, Output } from "ai";
import { z } from "zod";
import { UA, articleLanguages, cleanLang, cleanPart, digest, digestBudget, fetchArticle, fullSections, type Article } from "./article";
import { STILL_MODEL, llmCall, stillCall, visionCall } from "./llm";
import { EPISODE } from "../shared/config";
import { isCommons } from "../shared/credit";
import {
  applyScript,
  assemblePrompt,
  checkScript,
  DIRECTOR_SYSTEM,
  directorMessage,
  facePrompt,
  FILMABLE_KINDS,
  fitLine,
  forChildren,
  isVibe,
  looksSerious,
  PICTURE_CHECK_PROMPT,
  PICTURE_KINDS,
  planMessage,
  planSystem,
  SCRIPT_SYSTEM,
  scriptMessage,
  SENSITIVITY_SYSTEM,
  stillPrompt,
  type ClipFormat,
  type EpisodeEvent,
  type EpisodePart,
  type PlanResponse,
  type PlannedChapter,
  type ScriptEdit,
  type Vibe,
} from "../shared/show";
import { clipFormat, directorBody, scriptBody, titleOf } from "../shared/requests";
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

/**
 * How long a planned episode is reused: a week. Everyone who opens an article in a show style in that
 * time starts from the first viewer's plan, script edit and shots, with no language-model call; an
 * edit to the article shows up when the week is out.
 */
const CACHE_SECONDS = 7 * 86400;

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

/** Write `value` to the EPISODES store under `key`, for CACHE_SECONDS unless `seconds` says otherwise. */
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
 * answer for CACHE_SECONDS. Without a key or the store, or if the store fails, `make` runs as before.
 *
 * The page asks for its episode as soon as it lands (src/client/feed.ts), and the viewer may
 * leave before it is written. `make` runs on under waitUntil, so the work done is kept, and the
 * next visit gets it at once. (A Worker keeps going for up to 30 s after its caller has gone.)
 */
async function cached(env: Env, ctx: ExecutionContext, key: string | null, make: () => Promise<Response>): Promise<Response> {
  if (!key) return make();
  const started = Date.now();
  const hit = await recall<object>(env, key);
  if (hit) return json({ ...hit, cached: true, ms: Date.now() - started });
  const made = make();
  // An answer marked unsure (a plan written when the topic check failed) is not kept.
  ctx.waitUntil(made.then(async (res) => {
    if (!res.ok) return;
    const body = (await res.clone().json()) as { unsure?: boolean };
    if (!body.unsure) await store(env, key, body);
  }).catch((e) => console.warn("cache: not stored", e)));
  return made;
}

/** At most `max` chapters. Over that, drop the ones just before the sign-off, keeping the cold open and the sign-off. */
function fitLength<T>(chapters: T[], max: number): T[] {
  return chapters.length <= max ? chapters : [...chapters.slice(0, max - 1), chapters[chapters.length - 1]];
}

/** The planner's instructions, its answer format and its model, as one fingerprint: a plan kept under older ones is never reused. */
const planVersions = new Map<string, Promise<string>>();
function planVersion(model: string): Promise<string> {
  let version = planVersions.get(model);
  if (!version) {
    const blank = { title: "", description: "", digest: "", pictures: "", vibe: "auto" as Vibe, length: { min: 0, max: 0 }, lang: "en" };
    // The topic check is in it too: a plan is written for what it decided.
    version = fingerprint(model, SENSITIVITY_SYSTEM, planSystem("funny"), planSystem("serious"), planSystem("plain"), planMessage({ ...blank, serious: false }), planMessage({ ...blank, serious: true }), planMessage({ ...blank, serious: true, plain: true }), planMessage({ ...blank, serious: false, children: false }), planMessage({ ...blank, serious: false, sections: 9 }), planMessage({ ...blank, serious: false, part: { n: 2, told: [""], hook: "", last: false } }), JSON.stringify(z.toJSONSchema(PlanSchema)));
    planVersions.set(model, version);
  }
  return version;
}

type Planned = { ok: true; answer: PlanResponse } | { ok: false; status: number; error: string };

/**
 * The plan for part `n` of an article. One that was planned in the last week, in the same language and
 * show style, is used again: it costs no language-model call and comes back at once.
 *
 * Part 1's planner lists the article's stories. A later part tells its own, and is shown every chapter
 * of the parts before it, with what it said, so it repeats none of them: the parts are read in order,
 * each once. A later part is the same programme as part 1, so it keeps part 1's show, look and voice.
 */
async function planPart(env: Env, ctx: ExecutionContext, slug: string, vibe: Vibe, lang: string, n: number, fresh = false): Promise<Planned> {
  const version = await planVersion(env.PLAN_MODEL);
  const told: string[] = [];
  let series: string[] = [];
  let first: PlanResponse["plan"] | null = null;
  for (let k = 1; ; k++) {
    if (k > 1 && !series[k - 1]) return { ok: false, status: 404, error: `This article is told in ${series.length} part${series.length > 1 ? "s" : ""}.` };
    // A later part is kept under what the parts before it told. Each plan is kept for a week and they
    // run out at different times: when an earlier part is planned again, this one is too, and not
    // paired with a story it was never written to follow.
    const key = `plan/${version}/${lang}/${vibe}/${k > 1 ? `part${k}-${await fingerprint(...told, series[k - 1])}/` : ""}${slug}`;
    const part: EpisodePart | undefined = k > 1 ? { n: k, told: [...told], hook: series[k - 1], last: k >= series.length } : undefined;
    const res = await cached(env, ctx, fresh && k === n ? null : key, () => planFresh(env, ctx, slug, vibe, lang, part, part ? series : undefined));
    const answer = (await res.json()) as Partial<PlanResponse> & { error?: string };
    if (!res.ok || !answer.plan) return { ok: false, status: res.ok ? 502 : res.status, error: answer.error ?? "The showrunner failed." };
    const plan = answer.plan;
    if (k === 1) {
      first = plan;
      series = plan.parts;
    }
    if (k === n) return { ok: true, answer: { ...(answer as PlanResponse), plan: first && k > 1 ? { ...plan, show: first.show, look: first.look, voice: first.voice } : plan } };
    // What the part said, chapter by chapter: the lines are always there, and they are what the viewer heard.
    told.push(`${series[k - 1]}\n${plan.chapters.map((c) => `  - "${c.title}": ${c.line}`).join("\n")}`.slice(0, 3000));
  }
}

/** How long the episode waits for the script editor before it films the plan's own script. */
const SCRIPT_WAIT_MS = 12000;

/** How a chapter is planned to be filmed: it continues the clip before it unless it starts on a cut. The host's caught face is the browser's to add. */
const plannedClip = (chapter: PlannedChapter, index: number): ClipFormat => clipFormat(chapter, index > 0 && !chapter.cut ? "the clip before it" : null, false);

/**
 * POST /api/episode: everything the language models write for one part of an article's episode, as
 * one stream of events (EpisodeEvent in src/shared/show.ts), each sent the moment it is ready:
 *
 *   plan     the episode plan
 *   shot 0   chapter 1's shot, written while the script editor works: the first clip waits for nothing else
 *   script   the script editor's running order and lines
 *   shot k   the shot of each later chapter, in the order they air
 *   done
 *
 * The page asks as soon as it lands, long before Watch is pressed, and the Worker writes the lot
 * whoever is listening: the work runs under waitUntil, so a viewer who leaves still leaves the plan,
 * the edit and the shots in the EPISODES store for the next one. Each step is kept under what it was
 * written from, so an episode that was made before comes back as a handful of reads.
 */
export async function episode(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { slug?: unknown; lang?: unknown; vibe?: unknown; part?: unknown; fresh?: unknown; models?: unknown } | null;
  if (typeof body?.slug !== "string" || !body.slug.trim()) return json({ error: "Missing article." }, 400);
  // Local dev only: try other models per request ({"models": {"plan": "@cf/…", "script": …, "director": …}}), or plan again ({"fresh": true}).
  const models = import.meta.env.DEV && body.models && typeof body.models === "object" ? (body.models as { plan?: unknown; script?: unknown; director?: unknown }) : {};
  if (typeof models.plan === "string") env = { ...env, PLAN_MODEL: models.plan as Env["PLAN_MODEL"] };
  if (typeof models.script === "string") env = { ...env, SCRIPT_MODEL: models.script as Env["SCRIPT_MODEL"] };
  if (typeof models.director === "string") env = { ...env, DIRECTOR_MODEL: models.director as Env["DIRECTOR_MODEL"] };
  const trying = Object.values(models).some((m) => typeof m === "string") || (import.meta.env.DEV && body.fresh === true);
  const ask = { slug: body.slug.trim().replace(/ /g, "_"), vibe: isVibe(body.vibe) ? body.vibe : ("auto" as Vibe), lang: cleanLang(typeof body.lang === "string" ? body.lang : null), n: cleanPart(body.part) };

  const { readable, writable } = new TransformStream<Uint8Array, Uint8Array>();
  const writer = writable.getWriter();
  const text = new TextEncoder();
  let listening = true;
  // Server-sent events: Cloudflare passes each one on as it is written, where another kind of answer may be held back to be compressed.
  const send = (event: EpisodeEvent) => {
    if (listening) writer.write(text.encode(`data: ${JSON.stringify(event)}\n\n`)).catch(() => void (listening = false));
  };
  const writing = produce(env, ctx, send, ask, trying)
    .catch((error) => {
      console.error("episode failed", error);
      send({ type: "error", status: 502, error: "The showrunner had a creative crisis. Try again." });
    })
    .finally(() => writer.close().catch(() => {}));
  ctx.waitUntil(writing);
  return new Response(readable, { headers: { "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-store" } });
}

/** Write one part of an episode, sending each piece as it is ready (see episode()). */
async function produce(env: Env, ctx: ExecutionContext, send: (event: EpisodeEvent) => void, ask: { slug: string; vibe: Vibe; lang: string; n: number }, trying: boolean): Promise<void> {
  const planned = await planPart(env, ctx, ask.slug, ask.vibe, ask.lang, ask.n, trying);
  if (!planned.ok) return send({ type: "error", status: planned.status, error: planned.error });
  const { answer } = planned;
  send({ type: "plan", ...answer });
  const p = answer.plan;
  const page = { title: titleOf(ask.slug), lang: ask.lang };

  /** Chapter `index` of `chapters`, after the shots in `recent`: its shot is sent, and its prompt is what the next chapter's director reads. */
  const direct = async (chapters: PlannedChapter[], index: number, recent: string[]): Promise<string | null> => {
    const started = Date.now();
    const made = await shot(env, ctx, directorBody(page, { ...p, chapters }, answer.serious, index, recent, plannedClip(chapters[index], index)), trying);
    send("error" in made ? { type: "shot", index, error: made.error } : { type: "shot", index, shot: made.shot, cached: made.cached, ms: Date.now() - started });
    return "error" in made ? null : made.prompt;
  };

  // Chapter 1 keeps its place and its line whatever the editor does, so its shot is written at once.
  const opening = direct(p.chapters, 0, []);
  const late = new Promise<null>((resolve) => setTimeout(() => resolve(null), SCRIPT_WAIT_MS));
  const editing = Promise.race([edit(env, ctx, scriptBody(page, p, answer.serious, ask.vibe, ask.n), trying), late]).then((edited) => {
    // No edit in time, or none at all: the plan's own script is filmed. (A slow edit is still kept, for the next viewer.)
    send(edited && "order" in edited ? { type: "script", ...edited } : { type: "script", error: edited?.error ?? `no edit after ${SCRIPT_WAIT_MS / 1000} s` });
    return edited && "order" in edited ? edited : null;
  });
  const [first, edited] = await Promise.all([opening, editing]);
  const chapters = edited ? applyScript(p.chapters, edited) : p.chapters;
  let recent = first ? [first] : [];
  for (let index = 1; index < chapters.length; index++) {
    const prompt = await direct(chapters, index, recent);
    if (prompt) recent = [...recent, prompt].slice(-EPISODE.recentPrompts);
  }
  send({ type: "done" });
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
    const judged = await judge(env, ctx, article.title, article.description, article.lead);
    // A children's style tells only a topic fit for children; any other is a plain documentary instead.
    const plain = !judged.serious && forChildren(vibe) && !judged.children;
    const serious = judged.serious || plain;
    const trace: { model?: string } = {};
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: planSystem(judged.serious ? "serious" : plain ? "plain" : "funny"),
      prompt: planMessage({ title: article.title, description: article.description, digest: digest(article, digestBudget(length.max)), pictures, vibe, serious, plain, children: judged.children, length, lang, part, sections: fullSections(article) }),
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
    const response: PlanResponse = { plan: { ...output, voice, facts, chapters, parts, next: parts[part?.n ?? 1] ?? "" }, serious, ...(plain ? { plain } : {}), ...(judged.unsure ? { unsure: true } : {}), model: trace.model ?? env.PLAN_MODEL, ms: Date.now() - started };
    return json(response);
  } catch (error) {
    console.error("plan failed", error);
    return json({ error: "The showrunner had a creative crisis. Try again." }, 502);
  }
}

type Judgement = { serious: boolean; children: boolean };

/**
 * The answers to the checks, as soon as a majority of them agree, or when all have settled: one
 * that fell back to a slow model doesn't hold up a plan the other two have decided. Failed ones are left out.
 */
function agreed(asks: Promise<Judgement>[]): Promise<Judgement[]> {
  return new Promise((resolve) => {
    const got: Judgement[] = [];
    let left = asks.length;
    const done = () => {
      left -= 1;
      const last = got[got.length - 1];
      const same = last ? got.filter((a) => a.serious === last.serious && a.children === last.children).length : 0;
      if (left === 0 || same * 2 > asks.length) resolve([...got]);
    };
    for (const a of asks) a.then((j) => { got.push(j); done(); }, done);
  });
}
/**
 * What to say when the topic can't be judged: serious, and not for children. It is never kept, and
 * nor is a plan written from it (`unsure` in the plan's answer): the next viewer gets a new check.
 * Kept, a failed check locked the article's style picker for a week.
 */
const CAREFUL = { serious: true, children: false, unsure: true } as const;
/** How many checks are asked at once. The majority decides, so one odd answer can't lock a topic. */
const JUDGES = 3;

/**
 * Decide, before planning, whether this topic may be funny, and whether it may be told to children.
 * When unsure, it is serious and not for children.
 */
async function judge(env: Env, ctx: ExecutionContext, title: string, description: string, lead: string): Promise<Judgement & { unsure?: true }> {
  const summary = `${title}. ${description}. ${lead.slice(0, 2500)}`;
  if (looksSerious(summary)) return { serious: true, children: false };
  // The answer is about the article, not the show style or the part: it is asked once a week, not before every plan.
  const key = `serious/${await fingerprint(env.PLAN_MODEL, SENSITIVITY_SYSTEM, summary)}`;
  const known = await recall<Partial<Judgement>>(env, key);
  if (typeof known?.serious === "boolean" && typeof known.children === "boolean") return known as Judgement;
  // The same check, asked JUDGES times at once (each is about 0.5 s and a tenth of a cent). An empty
  // answer throws, so llmCall() tries its next model rather than taking it as "serious".
  const ask = () =>
    llmCall(env, env.PLAN_MODEL, async (model) => {
      const { output } = await generateText({
        model,
        system: SENSITIVITY_SYSTEM,
        prompt: `Article: ${title}${description ? ` (${description})` : ""}\n\n${lead.slice(0, 2500)}`,
        output: Output.object({ schema: SensitivitySchema }),
        // Room for the fallback model, which reasons before it answers.
        maxOutputTokens: 1500,
      });
      if (typeof output?.serious !== "boolean" || typeof output.children !== "boolean") throw new Error("the topic check gave no answer");
      return output;
    });
  const answers = await agreed(Array.from({ length: JUDGES }, ask));
  if (!answers.length) {
    console.warn(`judge: no answer for ${title}`);
    return CAREFUL;
  }
  // The majority of the answers that came; a tie is serious, and not for children.
  const most = (yes: number) => yes * 2 > answers.length;
  const serious = !most(answers.filter((a) => !a.serious).length);
  // A serious topic is never for children, whatever the model said about it.
  const judged = { serious, children: !serious && most(answers.filter((a) => a.children).length) };
  keep(env, ctx, key, judged);
  return judged;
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
  look: upTo(400).optional(),
  bible: upTo(4000),
  /** The plan's voice. Optional, so an open page from before it existed still works. */
  voice: upTo(400).optional(),
  chapter: KeptChapterSchema.extend({ title: upTo(300), beat: upTo(2000), camera: upTo(600).optional(), line: upTo(800) }),
  number: z.number().int().positive(),
  total: z.number().int().positive(),
  picture: upTo(400).optional(),
  recent: z.array(upTo(3000)).max(4),
  clip: z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("t2va") }),
    z.object({ kind: z.literal("ref2va"), pictures: z.number().int().min(0).max(9), tail: z.number().int().min(1).max(4).nullable(), host: z.boolean().optional() }),
  ]),
  nextBeat: upTo(2000).optional(),
  openingBeat: upTo(2000).optional(),
  /** The article's Wikipedia language code. Optional, so an open page from before it existed still works. */
  lang: z.string().max(20).optional().transform(cleanLang),
});

/**
 * The director: describes one chapter as shot fields. The browser puts them together with the line,
 * the voice and what the clip is sent with (assemblePrompt() in src/shared/show.ts); the prompt made
 * here, for the clip as it was planned, is what the next chapter's director reads.
 */
async function shot(env: Env, ctx: ExecutionContext, raw: unknown, trying = false): Promise<{ shot: Shot; prompt: string; cached: boolean } | { error: string }> {
  const parsed = DirectorBody.safeParse(raw);
  if (!parsed.success) return { error: "Bad director request." };
  const message = directorMessage(parsed.data);
  // The same request gets the same shot. A kept plan asks for every chapter in the same words (each
  // request holds the shots before it), so an episode that was made before needs no language-model call.
  const key = trying ? null : `shot/${await fingerprint(env.DIRECTOR_MODEL, DIRECTOR_SYSTEM, message, SHOT_FORMAT)}`;
  try {
    const kept = key ? await recall<Shot>(env, key) : null;
    let written = kept;
    if (!written) {
      const { output } = await llmCall(env, env.DIRECTOR_MODEL, (model) => generateText({
        model,
        system: DIRECTOR_SYSTEM,
        prompt: message,
        output: Output.object({ schema: ShotSchema }),
        // Generous, for the fallback model, which reasons before it answers.
        maxOutputTokens: 4000,
      }));
      if (!output?.shot) return { error: "The director returned no shot." };
      written = output;
      if (key) keep(env, ctx, key, written);
    }
    const prompt = assemblePrompt(written, { line: parsed.data.chapter.line, voice: parsed.data.voice ?? "", onScreen: parsed.data.chapter.host, lang: parsed.data.lang }, parsed.data.clip, parsed.data.look);
    return { shot: written, prompt, cached: Boolean(kept) };
  } catch (error) {
    console.error("director failed", error);
    return { error: "Director failed." };
  }
}

/** The answer formats the director and the script editor are held to, as text for their cache keys. */
const SHOT_FORMAT = JSON.stringify(z.toJSONSchema(ShotSchema));
const SCRIPT_FORMAT = JSON.stringify(z.toJSONSchema(ScriptSchema));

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
 * plays as one script. Answers the order and the lines, or an error, and the
 * plan is then filmed as it was.
 */
async function edit(env: Env, ctx: ExecutionContext, raw: unknown, trying = false): Promise<(ScriptEdit & { model?: string; ms: number; cached?: boolean }) | { error: string }> {
  const parsed = ScriptBody.safeParse(raw);
  if (!parsed.success) return { error: "Bad script request." };
  const model = env.SCRIPT_MODEL || env.PLAN_MODEL;
  // The same plan gets the same edit: a plan from the cache finds its script there too.
  const key = trying ? null : `script/${await fingerprint(model, SCRIPT_SYSTEM, scriptMessage(parsed.data), SCRIPT_FORMAT)}`;
  const res = await cached(env, ctx, key, () => scriptFresh(env, model, parsed.data));
  const answer = (await res.json()) as Partial<ScriptEdit> & { error?: string; model?: string; ms?: number; cached?: boolean };
  if (!res.ok || !answer.order || !answer.lines) return { error: answer.error ?? `script editor: ${res.status}` };
  return { order: answer.order, lines: answer.lines, model: answer.model, ms: answer.ms ?? 0, cached: answer.cached };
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

/** Fetch a picture for the browser to give the video model as a reference. Only free pictures, from Wikimedia Commons (isCommons()). */
export async function image(url: URL): Promise<Response> {
  const src = url.searchParams.get("src") ?? "";
  if (!isCommons(src)) return new Response("Not a Wikimedia Commons image.", { status: 400 });
  const res = await fetch(src, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } });
  const type = res.headers.get("content-type") ?? "";
  if (!res.ok || !/^image\/(jpeg|png|webp)/.test(type)) return new Response("Image unavailable.", { status: 502 });
  return new Response(res.body, { headers: { "content-type": type, "cache-control": "public, max-age=86400" } });
}

/** The size link previews ask for. */
const CARD = { width: 1200, height: 630 };

/**
 * The picture a shared article shows: the article's own picture, cut to a link preview's shape, with
 * the station's frame (public/og-frame.png: the name and a play key over a dark foot) laid over it.
 * Made once per picture and kept in Cloudflare's cache for a week. If it can't be made (no Images on
 * the account, a picture Images can't read), the answer is the article's picture as it is.
 */
export async function card(req: Request, url: URL, env: Env, ctx: ExecutionContext): Promise<Response> {
  const src = url.searchParams.get("src") ?? "";
  if (!/^https:\/\/(upload|thumb)\.wikimedia\.org\//.test(src)) return new Response("Not a Wikimedia image.", { status: 400 });
  const key = new Request(url.toString());
  const kept = await caches.default.match(key);
  if (kept) return kept;
  try {
    const [picture, frame] = await Promise.all([
      fetch(src, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } }),
      env.ASSETS.fetch(new URL("/og-frame.png", url)),
    ]);
    if (!picture.ok || !picture.body || !frame.ok || !frame.body) throw new Error(`picture ${picture.status}, frame ${frame.status}`);
    const made = await env.IMAGES.input(picture.body)
      .transform({ ...CARD, fit: "cover" })
      .draw(frame.body)
      .output({ format: "image/jpeg", quality: 85 });
    const res = new Response(made.image(), { headers: { "content-type": made.contentType(), "cache-control": "public, max-age=604800" } });
    ctx.waitUntil(caches.default.put(key, res.clone()));
    return res;
  } catch (error) {
    console.warn("share card not made, sending the picture itself:", src, error instanceof Error ? error.message : error);
    return Response.redirect(src, 302);
  }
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
/**
 * The picture on a chapter's print, drawn from its beat once the episode's first picture is on air
 * (the client waits, so the prints never hold up chapter 1), and kept: a print never changes later. Kept for a week, like the plan
 * the beat comes from: everyone who watches that plan gets the same prints, at no cost.
 */
export async function still(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { beat?: unknown } | null;
  const beat = typeof body?.beat === "string" ? body.beat.trim().slice(0, 900) : "";
  if (!beat) return json({ error: "Missing beat." }, 400);
  const prompt = stillPrompt(beat);
  const key = `still/${await fingerprint(STILL_MODEL, prompt)}`;
  let picture = await recall<string>(env, key);
  if (!picture) {
    try {
      picture = await stillCall(env, prompt);
    } catch (error) {
      console.warn("still:", error instanceof Error ? error.message.slice(0, 200) : error);
      return json({ error: "The picture could not be drawn." }, 502);
    }
    keep(env, ctx, key, picture);
  }
  const bytes = Uint8Array.from(atob(picture), (c) => c.charCodeAt(0));
  return new Response(bytes, { headers: { "Content-Type": "image/jpeg", "Cache-Control": "private, max-age=86400" } });
}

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
