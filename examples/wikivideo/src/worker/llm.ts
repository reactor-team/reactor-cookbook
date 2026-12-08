import { createGateway } from "ai";
import { createWorkersAI } from "workers-ai-provider";

// The planner and director are cheap LLM calls. The model id picks the provider:
//
// - "@cf/…" runs on Workers AI through the Worker's AI binding. No API key: it
//   bills to the Cloudflare account the Worker is deployed to.
// - anything else ("google/gemini-2.5-flash-lite", "anthropic/claude-haiku-5.5", …)
//   goes through Vercel AI Gateway with AI_GATEWAY_API_KEY (a Vercel OIDC token
//   from `vercel env pull` also works).
//
// Without AI Gateway credentials, gateway models fall back to Workers AI
// (WORKERS_AI_FALLBACK), so a fresh deploy works with only a Reactor key. It is
// slower: planning takes 20-30 s on Workers AI against 3-5 s on Gemini Flash Lite.
//
// To use another provider, change this function: it is the only place that
// picks the model.
export const WORKERS_AI_FALLBACK = "@cf/openai/gpt-oss-20b";

export function llm(env: Env, requested: string) {
  const vars = env as Env & { AI_GATEWAY_API_KEY?: string; VERCEL_OIDC_TOKEN?: string };
  const model = requested.startsWith("@cf/") || vars.AI_GATEWAY_API_KEY || vars.VERCEL_OIDC_TOKEN ? requested : WORKERS_AI_FALLBACK;
  if (model.startsWith("@cf/")) return createWorkersAI({ binding: env.AI })(model as Parameters<ReturnType<typeof createWorkersAI>>[0]);
  if (vars.AI_GATEWAY_API_KEY) return createGateway({ apiKey: vars.AI_GATEWAY_API_KEY })(model);
  if (vars.VERCEL_OIDC_TOKEN) return createGateway({ apiKey: vars.VERCEL_OIDC_TOKEN, headers: { "ai-gateway-auth-method": "oidc" } })(model);
  throw new Error(`No credentials for ${model}: use a Workers AI model (@cf/…) or set AI_GATEWAY_API_KEY.`);
}
