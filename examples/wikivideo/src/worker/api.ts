import { generateText, Output } from "ai";
import { z } from "zod";
import { MODEL_NAME } from "@reactor-models/pika-h3-flex/core";
import { UA, digest, fetchArticle } from "./article";
import { llmCall, visionCall } from "./llm";
import {
  ChapterSchema,
  DIRECTOR_SYSTEM,
  FaceSchema,
  PICTURE_CHECK_PROMPT,
  PictureCheckSchema,
  PlanSchema,
  SENSITIVITY_SYSTEM,
  SensitivitySchema,
  ShotSchema,
  assemblePrompt,
  directorMessage,
  facePrompt,
  isVibe,
  looksSerious,
  planMessage,
  planSystem,
  type PlanResponse,
} from "../shared/show";

const json = (data: unknown, status = 200, extra: HeadersInit = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store", ...extra } });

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

/** The planner: one quick language-model call that turns the article into an episode plan. */
export async function plan(req: Request, env: Env): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { slug?: unknown; lang?: unknown; vibe?: unknown; model?: unknown } | null;
  // Local dev only: try another model per request ({"model": "@cf/…"}).
  if (import.meta.env.DEV && typeof body?.model === "string") env = { ...env, PLAN_MODEL: body.model as Env["PLAN_MODEL"] };
  if (typeof body?.slug !== "string" || !body.slug.trim()) return json({ error: "Missing article." }, 400);
  const vibe = isVibe(body.vibe) ? body.vibe : "auto";
  const article = await fetchArticle(body.slug, typeof body.lang === "string" ? body.lang : "en");
  if (!article) return json({ error: "That article wandered off." }, 404);

  const pictures = article.pictures
    .map((p) => `[picture ${p.index}] section ${p.section}${p.lead ? " (lead image)" : ""}: ${p.caption || p.file}`)
    .join("\n");
  const started = Date.now();
  try {
    const serious = await isSerious(env, article.title, article.description, article.lead);
    const trace: { model?: string } = {};
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: planSystem(serious),
      prompt: planMessage({ title: article.title, description: article.description, digest: digest(article), pictures, vibe, serious }),
      output: Output.object({ schema: PlanSchema }),
      maxOutputTokens: 4000,
    }), trace);
    if (!output?.chapters?.length) return json({ error: "The showrunner came back empty-handed." }, 502);
    // Never send the video model a picture of a person (it would copy their face), or one it can't film from.
    const rejected = await unusablePictures(env, output.chapters.map((c) => (c.picture !== null ? article.pictures[c.picture]?.src : undefined)));
    const headings = new Map(article.sections.map((s) => [s.index, s.heading]));
    const chapters = output.chapters.slice(0, 10).map((c) => {
      const found = c.picture !== null ? article.pictures[c.picture] : undefined;
      const pic = found && !rejected.has(found.src) ? found : undefined;
      return {
        ...c,
        picture: pic ? c.picture : null,
        heading: c.section > 0 ? (headings.get(c.section) ?? null) : null,
        pictureSrc: pic?.src ?? null,
        pictureCaption: pic ? (pic.caption || pic.file).slice(0, 400) : null,
      };
    });
    const response: PlanResponse = { plan: { ...output, chapters }, serious, model: trace.model ?? env.PLAN_MODEL, ms: Date.now() - started };
    return json(response);
  } catch (error) {
    console.error("plan failed", error);
    return json({ error: "The showrunner had a creative crisis. Try again." }, 502);
  }
}

/** Decide, before planning, whether this topic may be funny. When unsure, it is serious. */
async function isSerious(env: Env, title: string, description: string, lead: string): Promise<boolean> {
  const summary = `${title}. ${description}. ${lead.slice(0, 2500)}`;
  if (looksSerious(summary)) return true;
  try {
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: SENSITIVITY_SYSTEM,
      prompt: `Article: ${title}${description ? ` (${description})` : ""}\n\n${lead.slice(0, 2500)}`,
      output: Output.object({ schema: SensitivitySchema }),
      // Room for the fallback model, which reasons before it answers.
      maxOutputTokens: 1500,
    }));
    return output?.serious ?? true;
  } catch {
    return true;
  }
}

const DirectorBody = z.object({
  serious: z.boolean().optional(),
  title: z.string().max(300),
  show: z.string().max(300),
  format: z.string().max(300),
  bible: z.string().max(4000),
  chapter: ChapterSchema,
  number: z.number().int().positive(),
  total: z.number().int().positive(),
  picture: z.string().max(400).optional(),
  recent: z.array(z.string().max(3000)).max(4),
  clip: z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("t2va") }),
    z.object({ kind: z.literal("ref2va"), pictures: z.number().int().min(0).max(9), tail: z.number().int().min(1).max(4).nullable(), host: z.boolean().optional() }),
  ]),
  nextBeat: z.string().max(2000).optional(),
});

/** The director: describes one chapter as shot fields, which become a Pika H3 Flex prompt. */
export async function director(req: Request, env: Env): Promise<Response> {
  const raw = (await req.json().catch(() => null)) as { model?: unknown } | null;
  // Local dev only: try another model per request ({"model": "@cf/…"}).
  if (import.meta.env.DEV && typeof raw?.model === "string") env = { ...env, DIRECTOR_MODEL: raw.model as Env["DIRECTOR_MODEL"] };
  const parsed = DirectorBody.safeParse(raw);
  if (!parsed.success) return json({ error: "Bad director request." }, 400);
  try {
    const { output } = await llmCall(env, env.DIRECTOR_MODEL, (model) => generateText({
      model,
      system: DIRECTOR_SYSTEM,
      prompt: directorMessage(parsed.data),
      output: Output.object({ schema: ShotSchema }),
      // Generous, for the fallback model, which reasons before it answers.
      maxOutputTokens: 4000,
    }));
    if (!output?.shot) return json({ error: "The director returned no shot." }, 502);
    return json({ prompt: assemblePrompt(output, parsed.data.chapter.line, parsed.data.clip) });
  } catch (error) {
    console.error("director failed", error);
    return json({ error: "Director failed." }, 502);
  }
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

/**
 * Which of these article pictures must not go to the video model: pictures of
 * people, and pictures it can't film from. Checked with a vision model; a
 * picture that can't be checked is rejected, to be safe.
 */
async function unusablePictures(env: Env, srcs: (string | undefined)[]): Promise<Set<string>> {
  const unique = [...new Set(srcs.filter((s): s is string => Boolean(s)))];
  const rejected = new Set<string>();
  await Promise.all(
    unique.map(async (src) => {
      try {
        const small = src.replace(/\/960px-/, "/500px-");
        const res = await fetch(small, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } });
        if (!res.ok) throw new Error(`picture ${res.status}`);
        const image = new Uint8Array(await res.arrayBuffer());
        const mediaType = res.headers.get("content-type") ?? "image/jpeg";
        const { output } = await visionCall(env, (model) =>
          generateText({
            model,
            messages: [{ role: "user", content: [{ type: "image", image, mediaType }, { type: "text", text: PICTURE_CHECK_PROMPT }] }],
            output: Output.object({ schema: PictureCheckSchema }),
            maxOutputTokens: 3000,
          }),
        );
        if (output?.person !== false || output?.filmable !== true) rejected.add(src);
      } catch (error) {
        console.warn("picture check failed, not using it:", src, error instanceof Error ? error.message : error);
        rejected.add(src);
      }
    }),
  );
  if (rejected.size) console.log(`plan: dropped ${rejected.size} of ${unique.length} pictures (people, maps, flags, charts…)`);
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
