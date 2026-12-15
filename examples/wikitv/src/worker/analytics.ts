// Optional usage analytics with PostHog. Off unless the Worker has a
// POSTHOG_KEY (your project's public `phc_…` key): a fork sends nothing until
// its owner adds their own. The browser sends events to /ingest on this site,
// and the Worker passes them on to PostHog, so ad blockers that block PostHog's
// own domain don't drop them.

import type { Analytics } from "../shared/show";

type AnalyticsEnv = Env & { POSTHOG_KEY?: string; POSTHOG_HOST?: string };

/** Where the browser finds PostHog, or null when analytics are off. */
export function analyticsConfig(env: Env): Analytics | null {
  const { POSTHOG_KEY: key, POSTHOG_HOST: host } = env as AnalyticsEnv;
  if (!key) return null;
  // PostHog's links (the toolbar) go to the app's own domain: us.posthog.com, eu.posthog.com.
  return { key, apiHost: "/ingest", uiHost: ingestHost(host).replace(".i.posthog.com", ".posthog.com") };
}

/** PostHog Cloud US unless POSTHOG_HOST names another region (https://eu.i.posthog.com) or a self-hosted instance. */
function ingestHost(host: string | undefined): string {
  return (host || "https://us.i.posthog.com").replace(/\/+$/, "");
}

/** Pass /ingest/… on to PostHog: scripts from its asset host, events to its ingestion host. */
export async function ingest(req: Request, url: URL, env: Env): Promise<Response> {
  if (!(env as AnalyticsEnv).POSTHOG_KEY) return new Response("Not found", { status: 404 });
  const api = ingestHost((env as AnalyticsEnv).POSTHOG_HOST);
  const path = url.pathname.slice("/ingest".length) || "/";
  const asset = path.startsWith("/static/") || path.startsWith("/array/");
  const origin = asset ? api.replace(".i.posthog.com", "-assets.i.posthog.com") : api;
  const headers = new Headers(req.headers);
  // Our own cookies stay here; PostHog locates the visitor by their IP, not ours.
  headers.delete("cookie");
  headers.set("X-Forwarded-For", req.headers.get("CF-Connecting-IP") ?? "");
  return fetch(new URL(path + url.search, origin), {
    method: req.method,
    headers,
    body: req.method === "GET" || req.method === "HEAD" ? null : req.body,
  });
}
