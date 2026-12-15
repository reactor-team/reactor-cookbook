// Signing in with Reactor, for more free episodes. A visitor who signs in at Reactor, or makes an
// account there, gets ACCESS.signedInEpisodes more free episodes a day. Signing in only says who the
// visitor is: their episodes still run on this site's key, and their count is kept in this app's
// EPISODES store (see src/worker/access.ts), not at Reactor.
//
// It is Reactor's own sign-in (Clerk, at https://clerk.reactor.inc) acting for this site: Reactor
// registers the site as an OAuth application, which gives it a client ID and secret, the Worker's
// SIGN_IN_CLIENT_ID and SIGN_IN_CLIENT_SECRET. Without both, signing in is off and the TV asks for a
// key straight after the free episodes. Reactor only sends a visitor back to the address registered
// with the application (https://<your site>/api/signin/back), so it doesn't work on another address.
// Every step runs in the Worker:
//
//   1. GET /api/signin?to=<page>  keeps a one-time state and PKCE verifier in a cookie, and sends the
//                                 browser to Reactor's sign-in.
//   2. At Reactor the visitor signs in or makes an account (Google, GitHub or email), and the first
//      time, allows Reactor to tell this site their email address.
//   3. GET /api/signin/back       swaps the code for a token, asks Reactor who the visitor is, drops the
//                                 token, and sets a signed cookie that holds a keyed hash of their
//                                 Reactor user ID. Then back to <page>, with ?signin=ok.
//
// The Worker keeps no token and nothing about the visitor but that hash: no email, no name, and not
// even the Reactor user ID itself.

import { ACCESS } from "../shared/config";
import { cookie } from "./cookies";

/** Reactor's sign-in. */
const REACTOR = "https://clerk.reactor.inc";
/** What the site asks Reactor for: the visitor's email address (Reactor's consent page names it). Only their user ID is kept, hashed. */
const SCOPE = "email";

/** The sign-in on its way: state, verifier and page, for ten minutes, sent only back to /api/signin/. */
const PENDING_COOKIE = "wtv_signin";
/** Who the visitor is, signed: sent only to /api/. */
const SIGNED_IN_COOKIE = "wtv_member";

/** How a sign-in ended, as the page it returns to reads it (?signin=). */
export type SignInResult = "ok" | "denied" | "failed";

const enc = new TextEncoder();
const b64url = (bytes: ArrayBuffer | Uint8Array) =>
  btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const fromB64url = (text: string) => Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
const random = (n: number) => b64url(crypto.getRandomValues(new Uint8Array(n)));
const secure = () => (import.meta.env.DEV ? "" : "; Secure");

// ---- Who the visitor is ----

/** The key that hashes a visitor's Reactor user ID and signs the cookie. It is made from the site's Reactor key, so a copy needs no other secret. */
async function hmacKey(secret: string): Promise<CryptoKey> {
  const raw = await crypto.subtle.digest("SHA-256", enc.encode(`wtv-signin\u0000${secret}`));
  return crypto.subtle.importKey("raw", raw, { name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]);
}

/**
 * Who a visitor is to this site: a keyed hash of their Reactor user ID. It is the same on every device,
 * so the extra episodes are counted once per person, and without the key it does not give the ID back.
 */
export async function accountId(user: string, secret: string): Promise<string> {
  const mac = await crypto.subtle.sign("HMAC", await hmacKey(secret), enc.encode(`account\u0000${user}`));
  return b64url(mac).slice(0, 22);
}

/** The signed cookie value for `id`, good until `expires` (seconds since 1970). */
export async function seal(id: string, expires: number, secret: string): Promise<string> {
  const body = `${id}.${expires}`;
  const mac = await crypto.subtle.sign("HMAC", await hmacKey(secret), enc.encode(`signed-in\u0000${body}`));
  return `${body}.${b64url(mac)}`;
}

/** The account a signed cookie value names, or null if it was changed, signed with another key, or has expired. */
export async function unseal(value: string | null, secret: string, now = Date.now() / 1000): Promise<string | null> {
  const m = value?.match(/^([\w-]{22})\.(\d{1,12})\.([\w-]{43})$/);
  if (!m || Number(m[2]) < now) return null;
  const ok = await crypto.subtle.verify("HMAC", await hmacKey(secret), fromB64url(m[3]), enc.encode(`signed-in\u0000${m[1]}.${m[2]}`));
  return ok ? m[1] : null;
}

type SignInEnv = Env & { SIGN_IN_CLIENT_ID?: string; SIGN_IN_CLIENT_SECRET?: string };

/** The OAuth application Reactor registered for this site, or null when signing in is not set up. */
function application(env: Env): { id: string; secret: string } | null {
  const { SIGN_IN_CLIENT_ID: id, SIGN_IN_CLIENT_SECRET: secret } = env as SignInEnv;
  return id && secret && env.REACTOR_API_KEY ? { id, secret } : null;
}

/** Signing in is set up on this site. */
export function signInReady(env: Env): boolean {
  return application(env) !== null;
}

/** The account the visitor is signed in as, or null. */
export function signedIn(req: Request, env: Env): Promise<string | null> {
  return env.REACTOR_API_KEY ? unseal(cookie(req, SIGNED_IN_COOKIE), env.REACTOR_API_KEY) : Promise.resolve(null);
}

function signedInCookie(value: string, seconds: number): string {
  return `${SIGNED_IN_COOKIE}=${value}; Path=/api/; Max-Age=${seconds}; HttpOnly; SameSite=Strict${secure()}`;
}

/** DELETE /api/signin: sign out. The account's count stays in the store, and holds if they sign in again today. */
export function signOut(): Response {
  return new Response(JSON.stringify({ ok: true }), {
    headers: { "content-type": "application/json", "cache-control": "no-store", "set-cookie": signedInCookie("", 0) },
  });
}

// ---- The way to Reactor and back ----

/** A page on this site to go back to: `to` when it is one, or else the home page. Never another site. */
export function safeReturn(to: string | null, origin: string): string {
  try {
    const url = new URL(to ?? "/", origin);
    return url.origin === origin ? `${url.pathname}${url.search}` : "/";
  } catch {
    return "/";
  }
}

const redirectUri = (url: URL) => `${url.origin}/api/signin/back`;

type Pending = { state: string; verifier: string; to: string };

function pendingCookie(value: string, seconds: number): string {
  // Lax, not Strict: it must come back on Reactor's redirect to /api/signin/back, a visit from another site.
  return `${PENDING_COOKIE}=${value}; Path=/api/signin/; Max-Age=${seconds}; HttpOnly; SameSite=Lax${secure()}`;
}

function readPending(req: Request): Pending | null {
  try {
    const value = cookie(req, PENDING_COOKIE);
    const p = value ? (JSON.parse(new TextDecoder().decode(fromB64url(value))) as Partial<Pending>) : null;
    return p && typeof p.state === "string" && typeof p.verifier === "string" && typeof p.to === "string" ? (p as Pending) : null;
  } catch {
    return null;
  }
}

/** Back to the page on this site, saying how the sign-in went. */
function back(url: URL, to: string, result: SignInResult, cookies: string[]): Response {
  const page = new URL(to, url.origin);
  page.searchParams.set("signin", result);
  const headers = new Headers({ location: `${page.pathname}${page.search}`, "cache-control": "no-store" });
  for (const c of cookies) headers.append("set-cookie", c);
  return new Response(null, { status: 302, headers });
}

/** GET /api/signin?to=<page>: send the visitor to Reactor to sign in. */
export async function startSignIn(url: URL, env: Env): Promise<Response> {
  const app = application(env);
  if (!app) return new Response("Signing in is not set up on this site.", { status: 404, headers: { "cache-control": "no-store" } });
  const to = safeReturn(url.searchParams.get("to"), url.origin);
  const state = random(16);
  const verifier = random(32);
  const challenge = b64url(await crypto.subtle.digest("SHA-256", enc.encode(verifier)));
  const authorize = new URL(`${REACTOR}/oauth/authorize`);
  authorize.search = new URLSearchParams({
    response_type: "code",
    client_id: app.id,
    redirect_uri: redirectUri(url),
    scope: SCOPE,
    state,
    code_challenge: challenge,
    code_challenge_method: "S256",
  }).toString();
  const pending = b64url(enc.encode(JSON.stringify({ state, verifier, to } satisfies Pending)));
  return new Response(null, { status: 302, headers: { location: authorize.toString(), "set-cookie": pendingCookie(pending, 600), "cache-control": "no-store" } });
}

/** GET /api/signin/back: Reactor sends the visitor back here. Learn who they are, and keep only a hash of it. */
export async function finishSignIn(req: Request, url: URL, env: Env, ctx: ExecutionContext): Promise<Response> {
  const pending = readPending(req);
  const done = [pendingCookie("", 0)];
  const q = url.searchParams;
  const app = application(env);
  // No sign-in started in this browser, or another one's answer: nothing is learnt from it.
  if (!pending || q.get("state") !== pending.state) return back(url, pending?.to ?? "/", "failed", done);
  if (q.get("error")) return back(url, pending.to, q.get("error") === "access_denied" ? "denied" : "failed", done);
  const code = q.get("code");
  const iss = q.get("iss");
  if (!app || !code || (iss !== null && iss !== REACTOR)) return back(url, pending.to, "failed", done);
  const user = await userFor(code, pending, url, app, ctx).catch((e) => {
    console.warn("signin: not finished", e instanceof Error ? e.message : e);
    return null;
  });
  if (!user) return back(url, pending.to, "failed", done);
  const seconds = ACCESS.signInDays * 86400;
  const value = await seal(await accountId(user, env.REACTOR_API_KEY), Math.floor(Date.now() / 1000) + seconds, env.REACTOR_API_KEY);
  return back(url, pending.to, "ok", [...done, signedInCookie(value, seconds)]);
}

/** Swap the code for a token, ask Reactor who the visitor is (their user ID), and drop the token. */
async function userFor(code: string, pending: Pending, url: URL, app: { id: string; secret: string }, ctx: ExecutionContext): Promise<string> {
  const auth = `Basic ${btoa(`${encodeURIComponent(app.id)}:${encodeURIComponent(app.secret)}`)}`;
  const res = await fetch(`${REACTOR}/oauth/token`, {
    method: "POST",
    headers: { authorization: auth, "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "authorization_code", code, redirect_uri: redirectUri(url), code_verifier: pending.verifier }),
  });
  const tokens = (await res.json().catch(() => ({}))) as { access_token?: string; error?: string };
  if (!res.ok || !tokens.access_token) throw new Error(`token ${res.status} ${tokens.error ?? ""}`);
  try {
    const answer = await fetch(`${REACTOR}/oauth/userinfo`, { headers: { authorization: `Bearer ${tokens.access_token}` } });
    const info = (await answer.json().catch(() => ({}))) as { sub?: unknown; email?: unknown; email_verified?: unknown };
    // The user ID is the person. (Their email is the same person, should Reactor ever leave the ID out.)
    const email = typeof info.email === "string" && info.email.includes("@") && info.email_verified !== false ? `email:${info.email.trim().toLowerCase()}` : null;
    const user = typeof info.sub === "string" && info.sub ? info.sub : email;
    if (!answer.ok || !user) throw new Error(`userinfo ${answer.status}`);
    return user;
  } finally {
    // Done with Reactor: the token is revoked rather than left to expire.
    ctx.waitUntil(
      fetch(`${REACTOR}/oauth/token/revoke`, {
        method: "POST",
        headers: { authorization: auth, "content-type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ token: tokens.access_token, token_type_hint: "access_token" }),
      })
        .then((r) => (r.ok ? undefined : console.warn("signin: token not revoked", r.status)))
        .catch((e) => console.warn("signin: token not revoked", e)),
    );
  }
}
