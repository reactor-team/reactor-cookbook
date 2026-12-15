// Who gets a video session, and what the site knows about how busy the GPUs are.
//
// Every episode is filmed on a GPU, on the owner's Reactor account, so two things are decided here:
//
//   1. token()   The one way to a video session: the Reactor API key is swapped for a short-lived
//                token that opens one session.
//   2. Free episodes. A visitor gets ACCESS.freeEpisodes a day on the owner's account. After that
//                the TV asks for their own Reactor API key (saveKey), and their episodes run on
//                their account.
//
// The day's episodes are counted twice. A visitor's own count is a cookie in their browser, like
// their key: it is what the TV shows them. An address's count is kept in the EPISODES store: a
// script that sends no cookies is still counted, and stops at ACCESS.freeEpisodesPerAddress.
// Whether a GPU is free is a separate question, asked only once a visitor is allowed in: see
// src/worker/capacity.ts.

import { MODEL_NAME } from "@reactor-models/pika-h3-flex/core";
import { ACCESS } from "../shared/config";
import { isBusy, markBusy } from "./capacity";

const json = (data: unknown, status = 200, extra: HeadersInit = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", "cache-control": "no-store", ...extra } });

/** Why a token was not given, for the TV to act on (src/client/access.ts has the same list). */
type Refusal = "limit" | "busy" | "key" | "funds";

// ---- The visitor's own Reactor key ----

/**
 * The visitor's key is kept in a cookie the page's scripts cannot read (HttpOnly), sent only to
 * this site's /api/ routes and never on a request from another site (SameSite=Strict).
 */
const KEY_COOKIE = "wtv_key";
const KEY_SHAPE = /^rk_\S{8,300}$/;

function keyCookie(value: string, seconds: number): string {
  return `${KEY_COOKIE}=${encodeURIComponent(value)}; Path=/api/; Max-Age=${seconds}; HttpOnly; SameSite=Strict${import.meta.env.DEV ? "" : "; Secure"}`;
}

/** The visitor's own Reactor API key, if they have added one. */
function ownKey(req: Request): string | null {
  const value = cookie(req, KEY_COOKIE);
  return value && KEY_SHAPE.test(value) ? value : null;
}

/** Ask Reactor for a token that opens one Pika H3 Flex session and lasts `seconds`. */
function mint(key: string, seconds: number): Promise<Response> {
  return fetch("https://api.reactor.inc/tokens", {
    method: "POST",
    headers: { "Reactor-API-Key": key, "Content-Type": "application/json" },
    body: JSON.stringify({
      expires_after: seconds,
      authorization_details: [{ type: "session", resources: { models: { match: [MODEL_NAME] } }, constraints: { max_sessions: 1 } }],
    }),
  });
}

/** POST /api/key: keep the visitor's Reactor API key, once Reactor has accepted it. */
export async function saveKey(req: Request): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { key?: unknown } | null;
  const key = typeof body?.key === "string" ? body.key.trim() : "";
  if (!KEY_SHAPE.test(key)) return json({ error: "That does not look like a Reactor API key. It starts with rk_." }, 400);
  const res = await mint(key, 60).catch(() => null);
  if (!res) return json({ error: "Reactor could not be reached. Try again in a moment." }, 502);
  if (res.status === 401 || res.status === 403) return json({ error: "Reactor did not accept that key. Check that you copied all of it." }, 400);
  if (res.status === 402) return json({ error: "That key's account has no funds or has reached its spending limit. Check billing in your Reactor dashboard." }, 400);
  if (!res.ok && res.status !== 429) return json({ error: `Reactor returned ${res.status}. Try again in a moment.` }, 502);
  return json({ ok: true }, 200, { "set-cookie": keyCookie(key, ACCESS.keyDays * 86400) });
}

/** DELETE /api/key: forget the visitor's key. */
export function forgetKey(): Response {
  return json({ ok: true }, 200, { "set-cookie": keyCookie("", 0) });
}

// ---- Free episodes ----

/** Free episodes a visitor gets a day; 0 for no limit. Local dev has none unless .dev.vars sets FREE_EPISODES. */
function freeEpisodes(env: Env): number {
  const set = (env as Env & { FREE_EPISODES?: string }).FREE_EPISODES;
  const n = set === undefined || set === "" ? (import.meta.env.DEV ? 0 : ACCESS.freeEpisodes) : Number(set);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
}

/** A visitor's day, and the episodes they started in it. */
type Count = { day: string; used: number };
/** `address`: where the address's count is kept and what it stands at, or null without the EPISODES store. */
type Tally = { count: Count; of: number; left: number; address: { key: string; used: number } | null };

/**
 * A visitor's own count is kept in a cookie in their browser, beside their key's. Alone it is not a
 * lock: clearing cookies, a private window or a script that sends none starts it again. The address's
 * count (addressCount) is what holds then.
 */
const TRIES_COOKIE = "wtv_tries";

/** The most episodes an address gets a day: never fewer than one visitor does. */
const perAddress = (of: number) => Math.max(of, ACCESS.freeEpisodesPerAddress);

/**
 * Where an address's count for `day` is kept in the EPISODES store, and what it stands at. Several
 * people can share an address (a home, an office, a phone network), so it gets more episodes than
 * one visitor does. An IPv6 address is counted by its network (the first 64 bits): one home or phone
 * has the whole of it, and a script could take a new address from it for every request. The key is a
 * hash of the address, so the store holds no address, and it expires after two days.
 *
 * The store is read a moment after it is written, and two requests at once can read the same count,
 * so this can run a few over: TOKEN_LIMIT bounds how fast.
 */
async function addressCount(req: Request, env: Env, day: string): Promise<Tally["address"]> {
  const store = env.EPISODES as KVNamespace | undefined;
  if (!store) return null;
  const ip = req.headers.get("cf-connecting-ip") ?? "local";
  const network = ip.includes(":") ? ip.split(":").slice(0, 4).join(":") : ip;
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${day} ${network}`));
  const key = `tries/${day}/${[...new Uint8Array(hash)].slice(0, 12).map((b) => b.toString(16).padStart(2, "0")).join("")}`;
  const used = Number(await store.get(key).catch(() => null));
  return { key, used: Number.isInteger(used) && used > 0 ? used : 0 };
}

/** Count one more episode for the address. The write runs after the answer has gone out. */
function countAddress(env: Env, ctx: ExecutionContext, address: Tally["address"]): void {
  const store = env.EPISODES as KVNamespace | undefined;
  if (!store || !address) return;
  ctx.waitUntil(store.put(address.key, String(address.used + 1), { expirationTtl: 2 * 86400 }).catch((e) => console.warn("tries: not stored", e)));
}

function cookie(req: Request, name: string): string | null {
  for (const part of (req.headers.get("cookie") ?? "").split(";")) {
    const [n, ...rest] = part.trim().split("=");
    if (n !== name) continue;
    try {
      return decodeURIComponent(rest.join("="));
    } catch {
      return null;
    }
  }
  return null;
}

/**
 * Today's count for this visitor, or null when episodes are not limited. What is left is the fewer of
 * what the visitor has left and what their address has left.
 */
async function tally(req: Request, env: Env): Promise<Tally | null> {
  const of = freeEpisodes(env);
  if (!of) return null;
  const day = new Date().toISOString().slice(0, 10);
  // "2026-12-14.2": the day, and the episodes started in it.
  const [at, used] = (cookie(req, TRIES_COOKIE) ?? "").split(".");
  const count: Count = { day, used: at === day && /^\d{1,4}$/.test(used ?? "") ? Number(used) : 0 };
  const address = await addressCount(req, env, day);
  const left = Math.min(of - count.used, address ? perAddress(of) - address.used : Infinity);
  return { count, of, left: Math.max(0, left), address };
}

/** The header that keeps `count` in the visitor's browser, for two days: yesterday's is never read again. */
function triesCookie(count: Count): string {
  return `${TRIES_COOKIE}=${count.day}.${count.used}; Path=/api/; Max-Age=${2 * 86400}; HttpOnly; SameSite=Strict${import.meta.env.DEV ? "" : "; Secure"}`;
}

// ---- The routes ----

/** GET /api/status: what a page shows before Watch is pressed. Two separate facts, in one answer. */
export async function status(req: Request, env: Env): Promise<Response> {
  const mine = Boolean(ownKey(req));
  const [busy, t] = await Promise.all([isBusy(env), mine ? null : tally(req, env)]);
  return json({ busy, tries: t ? { left: t.left, of: t.of } : null, ownKey: mine });
}

/**
 * Swap a Reactor API key for a short-lived token that can open one Pika H3 Flex session:
 * the visitor's own key if they have added one, or else the site's, while they have free
 * episodes left today.
 */
export async function token(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const mine = ownKey(req);
  const key = mine ?? env.REACTOR_API_KEY;
  if (!key) return json({ error: "REACTOR_API_KEY is not set on the server." }, 500);
  const ip = req.headers.get("cf-connecting-ip") ?? "local";
  const { success } = await env.TOKEN_LIMIT.limit({ key: ip });
  if (!success) return json({ error: "Easy there, binge-watcher. Try again in a minute." }, 429);
  const t = mine ? null : await tally(req, env);
  const refuse = (code: Refusal, error: string, status: number, extra: object = {}) => json({ error, code, ...extra }, status);
  if (t && t.left <= 0) {
    // The visitor's own count, or (their cookie says there are some left) their address's.
    const why = t.count.used >= t.of ? `You have watched today's ${t.of} free episodes.` : "Today's free episodes for your network are used up.";
    return refuse("limit", why, 403, { tries: { left: 0, of: t.of } });
  }
  const res = await mint(key, 30 * 60);
  if (res.status === 429) {
    // Reactor is turning tokens away. No token, so no episode is counted.
    markBusy(env, ctx);
    const wait = Number(res.headers.get("retry-after"));
    return refuse("busy", "Every camera is busy.", 503, wait > 0 ? { retryAfter: wait } : {});
  }
  if (mine && (res.status === 401 || res.status === 403)) {
    return json({ error: "Reactor no longer accepts your API key.", code: "key" satisfies Refusal }, 401, { "set-cookie": keyCookie("", 0) });
  }
  if (mine && res.status === 402) return refuse("funds", "Your Reactor account has no funds, or the key has reached its spending limit.", 402);
  if (!res.ok) return json({ error: `Reactor returned ${res.status}` }, 502);
  const { jwt } = (await res.json()) as { jwt: string };
  if (!t) return json({ jwt, tries: null });
  countAddress(env, ctx, t.address);
  return json({ jwt, tries: { left: t.left - 1, of: t.of } }, 200, { "set-cookie": triesCookie({ ...t.count, used: t.count.used + 1 }) });
}
