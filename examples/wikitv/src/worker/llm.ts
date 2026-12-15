import { createOpenAI } from "@ai-sdk/openai";
import { defaultSettingsMiddleware, wrapLanguageModel, type LanguageModel } from "ai";
import { createWorkersAI } from "workers-ai-provider";
import { anthropic } from "workers-ai-provider/anthropic";
import { google } from "workers-ai-provider/google";
import { openai } from "workers-ai-provider/openai";
import { APP } from "../shared/config";

// The planner and the director are quick language-model calls. The model id
// decides where each call goes:
//
// - "@cf/…" runs on Workers AI: no key and no credits.
// - "openrouter/<model>" goes to OpenRouter, straight from the Worker with the OPENROUTER_API_KEY
//   secret, to the host the id names or the fastest one (see openRouter() below).
// - "google/gemini-3.5-flash-lite" and other "<provider>/<model>" ids ("openai/…",
//   "anthropic/…", "meta/…") go through Cloudflare AI Gateway, over the same AI binding: no API key in the app. The
//   gateway pays with the account's AI Gateway credits, or with a provider key
//   stored in the gateway. It uses the account's "default" gateway, or
//   AI_GATEWAY_ID if set.
//
// If a call fails, llmCall() moves on: a Workers AI model to GATEWAY_FALLBACK, and
// anything to WORKERS_AI_FALLBACK in the end, so the app keeps working, more slowly.
//
// This file is the only place that picks the model.
export const WORKERS_AI_FALLBACK = "@cf/openai/gpt-oss-20b";
/** Tried before it when a Workers AI model fails: as quick as DeepSeek, and it writes a far better episode than gpt-oss. Needs gateway credits. */
export const GATEWAY_FALLBACK = "anthropic/claude-haiku-5.5";

type Vars = Env & { AI_GATEWAY_ID?: string; OPENROUTER_API_KEY?: string };

/** Tried first when an OpenRouter call fails: the same DeepSeek, on Workers AI, at its own pace. */
export const OPENROUTER_FALLBACK = "@cf/deepseek-ai/deepseek-v4.1-flash-1017";

/**
 * A model on OpenRouter. The same open model is served there by dozens of hosts, at very different
 * speeds and prices, so the model id says which to ask for:
 *
 * - "…+modal/fast" asks for those hosts first, in order (OpenRouter's provider or endpoint names,
 *   comma-separated), and lets OpenRouter go on to the fastest other host if none of them answers;
 * - "…:nitro" tries the hosts fastest first, their priority ("fast") tiers included;
 * - "…@ultrafast" asks for that service tier.
 *
 * Every request asks only for hosts that take all of its parameters, so a host that can't answer to the
 * plan's JSON schema never gets it, and turns reasoning off, as for DeepSeek on Workers AI. A model that
 * must reason (Gemini, gpt-oss, GLM) refuses that, and is asked again with the least reasoning it takes.
 * Logs which host answered, how fast, and what it cost.
 */
function openRouter(env: Vars, model: string): LanguageModel {
  if (!env.OPENROUTER_API_KEY) throw new Error("OPENROUTER_API_KEY is not set");
  const [named, hosts] = model.slice("openrouter/".length).split("+");
  const [slug, tier] = named.split("@");
  return createOpenAI({
    baseURL: "https://openrouter.ai/api/v1",
    apiKey: env.OPENROUTER_API_KEY,
    headers: { "X-Title": APP.name },
    fetch: (async (url: RequestInfo | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body));
      delete body.reasoning_effort;
      const provider = { require_parameters: true, ...(hosts ? { order: hosts.split(","), sort: "throughput" } : {}) };
      Object.assign(body, { provider, ...(tier ? { service_tier: tier } : {}) });
      const ask = (effort: string) => fetch(url, { ...init, body: JSON.stringify({ ...body, reasoning: { effort } }) });
      const started = Date.now();
      let res = await ask("none");
      if (res.status === 400 && /reasoning is mandatory/i.test(await res.clone().text())) res = await ask("minimal");
      const answer = (await res.clone().json().catch(() => null)) as { provider?: string; service_tier?: string; usage?: { prompt_tokens?: number; completion_tokens?: number; cost?: number } } | null;
      if (res.ok && answer) {
        const s = (Date.now() - started) / 1000;
        const tokens = answer.usage?.completion_tokens ?? 0;
        const cost = answer.usage?.cost !== undefined ? `, $${answer.usage.cost.toFixed(4)}` : "";
        console.log(`llm: ${model} served by ${answer.provider ?? "?"}${answer.service_tier ? ` (${answer.service_tier})` : ""}: ${answer.usage?.prompt_tokens ?? "?"} in, ${tokens} out in ${s.toFixed(1)} s (${Math.round(tokens / s)} a second${cost})`);
      }
      return res;
    }) as typeof fetch,
  }).chat(slug);
}

/**
 * Give every call the kind of answer it asked for. For a "<provider>/<model>" id,
 * workers-ai-provider calls env.AI.run() with returnRawResponse and reads the
 * HTTP response; for a "@cf/…" id it reads the parsed answer. The binding decides
 * which to return from the options of the latest call, so two calls in flight at
 * once can get each other's kind: the picture checks (Gemini) start while the
 * planner (Workers AI) is working, and the planner's answer came back as an HTTP
 * response the provider read as empty. Turn the answer into the kind asked for.
 */
function ownAnswers(ai: Ai): Ai {
  return new Proxy(ai, {
    get(target, prop, receiver) {
      if (prop !== "run") return Reflect.get(target, prop, receiver);
      return async (...args: unknown[]) => {
        const out: unknown = await (target.run as (...a: unknown[]) => Promise<unknown>)(...args);
        const wantsRaw = (args[2] as { returnRawResponse?: boolean } | undefined)?.returnRawResponse;
        if (wantsRaw) return out instanceof Response ? out : Response.json(out);
        if (!(out instanceof Response)) return out;
        if (!out.ok) throw new Error(`Workers AI ${out.status}: ${(await out.text()).slice(0, 300)}`);
        return out.json();
      };
    },
  });
}

export function llm(env: Env, model: string): LanguageModel {
  const vars = env as Vars;
  // Some models reason before they answer. gpt-oss is told to keep that short, so
  // answers come quickly. DeepSeek is told not to: given any room, it reasons until
  // the output limit is used up and returns nothing.
  // ("none" is not in the provider's types yet; Workers AI accepts it, and null does not turn reasoning off.)
  const thinking = { reasoning_effort: (model.includes("deepseek") ? "none" : "low") as "low" };
  if (model.startsWith("@cf/")) return createWorkersAI({ binding: ownAnswers(env.AI) })(model as `@cf/${string}`, thinking);
  if (model.startsWith("openrouter/")) return openRouter(vars, model);
  const options = { returnRawResponse: true, ...(vars.AI_GATEWAY_ID ? { gateway: { id: vars.AI_GATEWAY_ID } } : {}) };
  const gateway = model.startsWith("meta/")
    ? // The plugin has no entry for Meta yet. The gateway serves it in OpenAI's format over the same binding.
      createOpenAI({
        apiKey: "unused",
        fetch: (async (_url: unknown, init?: RequestInit) => {
          const { model: _model, ...body } = JSON.parse(String(init?.body));
          return ownAnswers(env.AI).run(model as never, body as never, options as never);
        }) as unknown as typeof fetch,
      }).chat(model)
    : createWorkersAI({
        binding: ownAnswers(env.AI),
        // Cloudflare returns Gemini's answers in OpenAI's format, so both plugins are needed.
        providers: [google, openai, anthropic],
        ...(vars.AI_GATEWAY_ID ? { gateway: { id: vars.AI_GATEWAY_ID } } : {}),
      })(model);
  if (model.startsWith("google/")) return gateway;
  // These reason too, and a plan's whole output limit goes on it unless they are told
  // not to: OpenAI's and Claude's take "off", the others (Muse Ember) only "low".
  return wrapLanguageModel({
    model: gateway as Parameters<typeof wrapLanguageModel>[0]["model"],
    middleware: defaultSettingsMiddleware({
      settings: { providerOptions: { openai: { reasoningEffort: model.startsWith("openai/") ? "none" : "low" }, anthropic: { thinking: { type: "disabled" } } } },
    }),
  });
}

/**
 * Run one language-model call on `model`, and keep the app working if it fails.
 * A Workers AI model gets two tries (it sometimes has no capacity for a moment),
 * then GATEWAY_FALLBACK, then WORKERS_AI_FALLBACK. An OpenRouter model that fails (no key, no
 * credits, no host) goes to OPENROUTER_FALLBACK, then on as a Workers AI model would. A gateway model
 * that fails (no credits, no gateway, provider error) goes straight to WORKERS_AI_FALLBACK.
 * `trace.model` is set to the model that answered.
 */
export async function llmCall<T>(env: Env, model: string, run: (m: LanguageModel) => Promise<T>, trace: { model?: string } = {}): Promise<T> {
  const attempts = model.startsWith("@cf/")
    ? [model, model, GATEWAY_FALLBACK, WORKERS_AI_FALLBACK]
    : model.startsWith("openrouter/")
      ? [model, OPENROUTER_FALLBACK, GATEWAY_FALLBACK, WORKERS_AI_FALLBACK]
      : [model, WORKERS_AI_FALLBACK, WORKERS_AI_FALLBACK];
  for (const [i, attempt] of attempts.entries()) {
    try {
      const result = await run(llm(env, attempt));
      trace.model = attempt;
      return result;
    } catch (error) {
      if (i === attempts.length - 1) throw error;
      // A provider's refusal says why in its body (an unknown model, a field it does not take).
      const body = (error as { responseBody?: string }).responseBody;
      console.warn(`llm: ${attempt} failed, trying ${attempts[i + 1]}:`, error instanceof Error ? error.message.slice(0, 200) : error, body ? body.slice(0, 300) : "");
    }
  }
  throw new Error("unreachable");
}

/**
 * The image model that develops each chapter's print on the film strip, from the chapter's beat:
 * quick (about a second) and cheap, on Workers AI with no key. The prints are only on the strip;
 * nothing it draws goes to the video model.
 */
export const STILL_MODEL = "@cf/black-forest-labs/flux-1-schnell";

/**
 * Draw one picture for a print, as base64 JPEG. FLUX.1 schnell answers in about 1.5 s, so a part's
 * prints, drawn two at a time once the first picture is on air, are done well before chapter 2. (FLUX.2 klein can draw at the print's size,
 * a third of the bytes, but takes 6 to 8 s.)
 */
export async function stillCall(env: Env, prompt: string): Promise<string> {
  const out = await env.AI.run(STILL_MODEL, { prompt, steps: 4 });
  if (!out?.image) throw new Error("no picture");
  return out.image;
}

/** Workers AI model that can look at pictures, used if the gateway's vision model fails. */
export const WORKERS_AI_VISION_FALLBACK = "@cf/meta/llama-4-scout-17b-16e-instruct";

/** Run one call that looks at a picture, on VISION_MODEL or, if that fails, on Workers AI. */
export async function visionCall<T>(env: Env, run: (m: LanguageModel) => Promise<T>, model: string = env.VISION_MODEL || "google/gemini-3.5-flash"): Promise<T> {
  try {
    return await run(llm(env, model));
  } catch (error) {
    console.warn(`llm: vision ${model} failed, falling back to ${WORKERS_AI_VISION_FALLBACK}:`, error instanceof Error ? error.message : error);
    return run(llm(env, WORKERS_AI_VISION_FALLBACK));
  }
}
