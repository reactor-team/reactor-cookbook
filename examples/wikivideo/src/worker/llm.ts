import { createGateway } from "ai";

// The planner and director are cheap LLM calls through Vercel AI Gateway, which
// reaches many providers with one AI_GATEWAY_API_KEY. A Vercel OIDC token (from
// `vercel env pull`) also works. To use another provider, change this function:
// it is the only place that picks the model.
export function llm(env: Env, model: string) {
  const vars = env as Env & { AI_GATEWAY_API_KEY?: string; VERCEL_OIDC_TOKEN?: string };
  if (vars.AI_GATEWAY_API_KEY) return createGateway({ apiKey: vars.AI_GATEWAY_API_KEY })(model);
  if (vars.VERCEL_OIDC_TOKEN) return createGateway({ apiKey: vars.VERCEL_OIDC_TOKEN, headers: { "ai-gateway-auth-method": "oidc" } })(model);
  throw new Error("No LLM credentials: set AI_GATEWAY_API_KEY (or VERCEL_OIDC_TOKEN for local dev).");
}
