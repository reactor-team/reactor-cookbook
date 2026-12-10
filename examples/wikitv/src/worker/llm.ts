import type { LanguageModel } from "ai";
import { createWorkersAI } from "workers-ai-provider";
import { google } from "workers-ai-provider/google";
import { openai } from "workers-ai-provider/openai";

// The planner and the director are quick language-model calls. The model id
// decides where each call goes:
//
// - "@cf/…" runs on Workers AI: no key and no credits.
// - "google/gemini-2.5-flash-lite" and other "<provider>/<model>" ids go through
//   Cloudflare AI Gateway, over the same AI binding: no API key in the app. The
//   gateway pays with the account's AI Gateway credits, or with a provider key
//   stored in the gateway. It uses the account's "default" gateway, or
//   AI_GATEWAY_ID if set.
//
// If a gateway call fails (no credits, no gateway, provider error), llmCall()
// switches to WORKERS_AI_FALLBACK, so the app keeps working, more slowly.
//
// This file is the only place that picks the model.
export const WORKERS_AI_FALLBACK = "@cf/openai/gpt-oss-20b";

type Vars = Env & { AI_GATEWAY_ID?: string };

/**
 * For a "<provider>/<model>" id, workers-ai-provider calls env.AI.run() with
 * returnRawResponse and reads the HTTP response it gets back. Sometimes the
 * binding returns the parsed answer instead (a plain chat.completion object),
 * and the provider fails on it ("Cannot read properties of undefined (reading
 * 'get')"), throwing away a good answer. Give it back as a response.
 */
function rawResponses(ai: Ai): Ai {
  return new Proxy(ai, {
    get(target, prop, receiver) {
      if (prop !== "run") return Reflect.get(target, prop, receiver);
      return async (...args: unknown[]) => {
        const out: unknown = await (target.run as (...a: unknown[]) => Promise<unknown>)(...args);
        const wantsRaw = (args[2] as { returnRawResponse?: boolean } | undefined)?.returnRawResponse;
        return wantsRaw && !(out instanceof Response) ? Response.json(out) : out;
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
  if (model.startsWith("@cf/")) return createWorkersAI({ binding: env.AI })(model as `@cf/${string}`, thinking);
  return createWorkersAI({
    binding: rawResponses(env.AI),
    // Cloudflare returns Gemini's answers in OpenAI's format, so both plugins are needed.
    providers: [google, openai],
    ...(vars.AI_GATEWAY_ID ? { gateway: { id: vars.AI_GATEWAY_ID } } : {}),
  })(model);
}

/**
 * Run one language-model call on `model`. If the gateway fails, use Workers AI
 * instead; if Workers AI returns an answer that can't be read, try once more.
 * `trace.model` is set to the model that answered.
 */
export async function llmCall<T>(env: Env, model: string, run: (m: LanguageModel) => Promise<T>, trace: { model?: string } = {}): Promise<T> {
  if (!model.startsWith("@cf/")) {
    try {
      const result = await run(llm(env, model));
      trace.model = model;
      return result;
    } catch (error) {
      console.warn(`llm: ${model} failed, falling back to ${WORKERS_AI_FALLBACK}:`, error instanceof Error ? error.message : error);
      model = WORKERS_AI_FALLBACK;
    }
  }
  trace.model = model;
  // Workers AI models sometimes return answers in the wrong format: try once more.
  try {
    return await run(llm(env, model));
  } catch (error) {
    console.warn(`llm: ${model} failed, retrying once:`, error instanceof Error ? error.message : error);
    return run(llm(env, model));
  }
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
