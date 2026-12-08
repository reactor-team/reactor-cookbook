import { generateText, Output } from "ai";
import { z } from "zod";
import { MODEL_NAME } from "@reactor-models/pika-h3-flex/core";
import { UA, digest, fetchArticle } from "./article";
import { llmCall } from "./llm";
import {
  ChapterSchema,
  DIRECTOR_SYSTEM,
  PlanSchema,
  SENSITIVITY_SYSTEM,
  SensitivitySchema,
  ShotSchema,
  assemblePrompt,
  directorMessage,
  isVibe,
  looksSerious,
  planMessage,
  planSystem,
  type PlanResponse,
} from "../shared/show";

const json = (data: unknown, status = 200, extra: HeadersInit = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store", ...extra } });

/** Trade the Reactor API key for a short-lived JWT scoped to Pika H3 Flex and one session. */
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

/** The showrunner: one cheap LLM call that turns the article into an episode plan. */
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
    const headings = new Map(article.sections.map((s) => [s.index, s.heading]));
    const chapters = output.chapters.slice(0, 10).map((c) => {
      const pic = c.picture !== null ? article.pictures[c.picture] : undefined;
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

/** Decide, before planning, whether this topic may get the comedy treatment. Errs on the side of serious. */
async function isSerious(env: Env, title: string, description: string, lead: string): Promise<boolean> {
  const summary = `${title}. ${description}. ${lead.slice(0, 2500)}`;
  if (looksSerious(summary)) return true;
  try {
    const { output } = await llmCall(env, env.PLAN_MODEL, (model) => generateText({
      model,
      system: SENSITIVITY_SYSTEM,
      prompt: `Article: ${title}${description ? ` (${description})` : ""}\n\n${lead.slice(0, 2500)}`,
      output: Output.object({ schema: SensitivitySchema }),
      // Room for a reasoning model's thinking on the fallback route.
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
    z.object({ kind: z.literal("ref2va"), pictures: z.number().int().min(0).max(9), tail: z.number().int().min(1).max(4).nullable() }),
  ]),
  nextBeat: z.string().max(2000).optional(),
});

/** The director: one chapter as structured shot fields, assembled into Pika's prompt format. */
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
      // Generous: reasoning models (the Workers AI fallback) think before they answer.
      maxOutputTokens: 4000,
    }));
    if (!output?.shot) return json({ error: "The director returned no shot." }, 502);
    return json({ prompt: assemblePrompt(output, parsed.data.chapter.line, parsed.data.clip) });
  } catch (error) {
    console.error("director failed", error);
    return json({ error: "Director failed." }, 502);
  }
}

/** A Wikimedia picture for the browser to hand to Pika as a reference. Not an open proxy. */
export async function image(url: URL): Promise<Response> {
  const src = url.searchParams.get("src") ?? "";
  if (!/^https:\/\/(upload|thumb)\.wikimedia\.org\//.test(src)) return new Response("Not a Wikimedia image.", { status: 400 });
  const res = await fetch(src, { headers: { "User-Agent": UA }, cf: { cacheTtl: 86400, cacheEverything: true } });
  const type = res.headers.get("content-type") ?? "";
  if (!res.ok || !/^image\/(jpeg|png|webp)/.test(type)) return new Response("Image unavailable.", { status: 502 });
  return new Response(res.body, { headers: { "content-type": type, "cache-control": "public, max-age=86400" } });
}
