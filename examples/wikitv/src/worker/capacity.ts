// Whether Reactor has a GPU free, as far as this site knows.
//
// This has nothing to do with who is allowed to watch (src/worker/access.ts). A visitor who
// is allowed in asks Reactor for a session, and there either is a GPU or there is not: Reactor
// answers 429 when the model has no capacity, or when the account is at its limit of sessions.
// The browser sees that answer, not the Worker, so the TV reports it here (report), the Worker
// notes it for a few minutes (markBusy), and pages say so before Watch is pressed.
//
// The note lives in the EPISODES store. Without the store no page says the site is busy.

import { ACCESS } from "../shared/config";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

const BUSY_KEY = "busy";

/** Reactor had no GPU free a moment ago. */
export async function isBusy(env: Env): Promise<boolean> {
  const store = env.EPISODES as KVNamespace | undefined;
  if (!store) return false;
  // The store drops the note by itself; the time in it covers a copy that is read late.
  const until = Number(await store.get(BUSY_KEY).catch(() => null));
  return until > Date.now();
}

/** Note that Reactor has no GPU free: pages say so for the next ACCESS.busySeconds. */
export function markBusy(env: Env, ctx: ExecutionContext): void {
  const store = env.EPISODES as KVNamespace | undefined;
  if (!store) return;
  ctx.waitUntil(store.put(BUSY_KEY, String(Date.now() + ACCESS.busySeconds * 1000), { expirationTtl: Math.max(60, ACCESS.busySeconds) }).catch((e) => console.warn("busy: not stored", e)));
}

/** The notice the home page shows while the GPUs are busy, or nothing. */
export async function busyNotice(env: Env): Promise<string | null> {
  return (await isBusy(env)) ? "Lots of people are watching right now. An episode may take longer to start, or ask you to try again." : null;
}

/**
 * POST /api/report: the TV asked Reactor for a session and no GPU was free. The site is marked busy.
 *
 * The Worker cannot check this, so a report moves a notice and nothing else, and the route is
 * behind guard() like the model routes.
 */
export async function report(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { event?: unknown } | null;
  if (body?.event !== "busy") return json({ error: "Unknown event." }, 400);
  markBusy(env, ctx);
  return json({ ok: true });
}
