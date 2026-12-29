import type { Admission } from "./queue.ts";

export { Admission } from "./queue.ts";

export interface Env {
  ASSETS: Fetcher;
  ADMISSION: DurableObjectNamespace<Admission>;
  LIVE_ENABLED: string;
  REACTOR_MODEL: string;
  REACTOR_API_KEY?: string;
  /** How many visitors can have a turn at once: one for each GPU that's running. */
  LIVE_SEATS?: string;
  /** Turns a day, over all visitors. It starts again at midnight UTC. */
  DAILY_TURNS?: string;
  /** Longer sessions for `pnpm smoke`. It works only on localhost. */
  PRIVATE_SESSION_SECONDS?: string;
}

const SESSION_SECONDS = 60;
const PRIVATE_SECONDS = { least: 60, most: 600 };

export function json(body: object, status = 200, retryAfter?: number) {
  const headers = new Headers({ "Cache-Control": "no-store" });
  if (retryAfter !== undefined) headers.set("Retry-After", String(retryAfter));
  return Response.json(body, { status, headers });
}

export function enabled(env: Env) {
  return env.LIVE_ENABLED === "true" && !!env.REACTOR_API_KEY &&
    /^[a-z0-9][a-z0-9_-]*\/[a-z0-9][a-z0-9_-]*$/.test(env.REACTOR_MODEL) &&
    !env.REACTOR_MODEL.startsWith("your-org/");
}

/** How long a local test's sessions last, or undefined for a public visitor. A deployed Worker is
 * never on localhost, so setting the variable there changes nothing. */
function privateSeconds(url: URL, env: Env) {
  const seconds = Number(env.PRIVATE_SESSION_SECONDS);
  return url.hostname === "localhost" && Number.isInteger(seconds) &&
    seconds >= PRIVATE_SECONDS.least && seconds <= PRIVATE_SECONDS.most ? seconds : undefined;
}

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    const seconds = privateSeconds(url, env);
    if (url.pathname === "/api/config" && request.method === "GET") {
      const live = enabled(env);
      const line = live ? await env.ADMISSION.getByName("public-demo").status() : { ahead: 0, retryAfter: 0 };
      return json({ live, sessionSeconds: seconds ?? SESSION_SECONDS, ...line });
    }
    if (url.pathname === "/api/line") {
      // Browsers let any page open a connection here, so only this site's own may.
      if (request.headers.get("Origin") !== url.origin) return json({ error: "Start the demo from this page." }, 403);
      if (request.headers.get("Upgrade") !== "websocket") return json({ error: "Connect with a WebSocket." }, 426);
      if (!enabled(env)) return json({ error: "Live sessions are offline." }, 503);
      return env.ADMISSION.getByName("public-demo").fetch(request);
    }
    if (url.pathname !== "/api/join") {
      if (url.pathname.startsWith("/api/")) return json({ error: "Endpoint unavailable." }, 404);
      return env.ASSETS.fetch(request);
    }
    if (request.method !== "POST") return json({ error: "Use POST." }, 405);
    if (request.headers.get("Origin") !== url.origin ||
        request.headers.get("Sec-Fetch-Site") !== "same-origin") {
      return json({ error: "Start the demo from this page." }, 403);
    }
    if (!enabled(env)) return json({ error: "Live sessions are offline. Try the recorded demos." }, 503);
    return env.ADMISSION.getByName("public-demo").join(seconds ?? SESSION_SECONDS, request.headers.get("CF-Connecting-IP") ?? undefined);
  },
} satisfies ExportedHandler<Env>;
