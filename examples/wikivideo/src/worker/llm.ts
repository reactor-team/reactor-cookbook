import { createGateway, type LanguageModel } from "ai";
import { createWorkersAI } from "workers-ai-provider";
import { google } from "workers-ai-provider/google";
import { openai } from "workers-ai-provider/openai";

// The planner and director are cheap LLM calls. The model id picks the route:
//
// - "@cf/…" runs on Workers AI.
// - "google/gemini-2.5-flash-lite" and other "<provider>/<model>" ids go through
//   Cloudflare AI Gateway, over the same AI binding: no API key in the app. The
//   gateway pays with the account's unified-billing credits, or with a provider
//   key stored in the gateway (BYOK). It uses the account's "default" gateway,
//   or AI_GATEWAY_ID if set.
// - With AI_GATEWAY_API_KEY set, those ids go through Vercel AI Gateway instead.
//
// If a gateway call fails (no credits, no gateway, provider error), llmCall()
// retries once on WORKERS_AI_FALLBACK, so the app keeps working, more slowly.
//
// This file is the only place that picks the model.
export const WORKERS_AI_FALLBACK = "@cf/openai/gpt-oss-20b";

type Vars = Env & { AI_GATEWAY_API_KEY?: string; VERCEL_OIDC_TOKEN?: string; AI_GATEWAY_ID?: string };

export function llm(env: Env, model: string): LanguageModel {
  const vars = env as Vars;
  // Workers AI reasoning models (gpt-oss) think before they answer; keep that short so
  // the planner and director stay quick and don't spend their output budget thinking.
  if (model.startsWith("@cf/")) return createWorkersAI({ binding: env.AI })(model as `@cf/${string}`, { reasoning_effort: "low" });
  if (vars.AI_GATEWAY_API_KEY) return createGateway({ apiKey: vars.AI_GATEWAY_API_KEY })(model);
  if (vars.VERCEL_OIDC_TOKEN) return createGateway({ apiKey: vars.VERCEL_OIDC_TOKEN, headers: { "ai-gateway-auth-method": "oidc" } })(model);
  return createWorkersAI({
    binding: env.AI,
    // Cloudflare's unified catalog answers Gemini in OpenAI's wire format, so both plugins are needed.
    providers: [google, openai],
    ...(vars.AI_GATEWAY_ID ? { gateway: { id: vars.AI_GATEWAY_ID } } : {}),
  })(model);
}

/**
 * Run one LLM call on `model`, retrying once on Workers AI if the gateway route
 * fails. `trace.model` is set to the model that answered.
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
  // Workers AI models sometimes return malformed structured output: try once more.
  try {
    return await run(llm(env, model));
  } catch (error) {
    console.warn(`llm: ${model} failed, retrying once:`, error instanceof Error ? error.message : error);
    return run(llm(env, model));
  }
}
