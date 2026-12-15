// The browser's side of src/worker/access.ts (the session token, the free episodes a visitor
// has left today, their own Reactor key), of src/worker/signin.ts (signing in with Reactor for more)
// and of src/worker/capacity.ts (whether the GPUs are busy).
//
// This file is in the small script every Wikipedia page loads: keep it to fetch calls.

/**
 * What a page knows before Watch is pressed. `tries` is null when episodes are not limited.
 * `signIn`: signing in with Reactor would give more free episodes. `signedIn`: the visitor is signed in.
 */
export type Status = { busy: boolean; tries: { left: number; of: number } | null; ownKey: boolean; signedIn: boolean; signIn: boolean };

/**
 * Why the Worker gave no token:
 *   signin  today's free episodes are used up: the TV asks the visitor to sign in with Reactor for more
 *   limit   those and the ones for signing in are used up: the TV asks for the visitor's own Reactor key
 *   busy    Reactor is turning sessions away
 *   key     the visitor's own key is no longer accepted
 *   funds   the visitor's own account has no funds
 */
export type Refusal = "signin" | "limit" | "busy" | "key" | "funds";

/** How a sign-in that came back to this page went (?signin=, see src/worker/signin.ts), or null. Read as the page loads. */
export const signInResult: "ok" | "denied" | "failed" | null = (() => {
  const result = new URLSearchParams(location.search).get("signin");
  return result === "ok" || result === "denied" || result === "failed" ? result : null;
})();

/** Where signing in with Reactor starts: the Worker sends the browser to Reactor, and back to `to` on this site. */
export function signInHref(to: string): string {
  return `/api/signin?${new URLSearchParams({ to })}`;
}

/** Sign out: the visitor has the free episodes only again. */
export async function signOut(): Promise<void> {
  await fetch("/api/signin", { method: "DELETE" }).catch(() => {});
  known = null;
}

/** No token: `code` says why, when the Worker gave a reason the TV has a screen for. */
export class Refused extends Error {
  constructor(
    message: string,
    readonly code?: Refusal,
    /** Seconds Reactor asked for before another try. */
    readonly retryAfter?: number,
  ) {
    super(message);
  }
}

let known: Promise<Status | null> | null = null;

/** The site's status, asked once per page; `fresh` asks again (after a key is added or removed, or an episode starts). */
export function status(fresh = false): Promise<Status | null> {
  if (fresh || !known) {
    known = fetch("/api/status", { cache: "no-store" })
      .then((res) => (res.ok ? (res.json() as Promise<Status>) : null))
      .catch(() => null);
  }
  return known;
}

/**
 * A fresh JWT per episode: a session can only be driven by the token that opened it. The Worker counts
 * one of today's free episodes for each token it gives, so an episode that is tried again because no
 * GPU was free keeps its token source (see restart() in App.tsx): a token that opened no session is
 * still good, and a refused one is asked for again here.
 */
export function tokenSource(): () => Promise<string> {
  let token: Promise<string> | null = null;
  return () =>
    (token ??= fetch("/api/token", { cache: "no-store" }).then(async (res) => {
      const data = (await res.json().catch(() => ({}))) as { jwt?: string; error?: string; code?: Refusal; retryAfter?: number };
      if (!res.ok || !data.jwt) {
        token = null;
        throw new Refused(data.error ?? "Could not get a session token.", data.code, data.retryAfter);
      }
      // This episode used one of today's free ones: the next look at the status should say so.
      known = null;
      return data.jwt;
    }));
}

/** Tell the Worker that Reactor had no GPU free, so other pages say the site is busy. It changes nothing else. */
export function reportBusy(): void {
  known = null;
  void fetch("/api/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ event: "busy" }), keepalive: true }).catch(() => {});
}

/** Keep the visitor's own Reactor API key. Returns what went wrong, or null when it is kept. */
export async function saveKey(key: string): Promise<string | null> {
  try {
    const res = await fetch("/api/key", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key }) });
    const data = (await res.json().catch(() => ({}))) as { error?: string };
    if (!res.ok) return data.error ?? "The key could not be saved. Try again in a moment.";
    known = null;
    return null;
  } catch {
    return "The key could not be sent. Check your connection and try again.";
  }
}

/** Forget the visitor's own key: episodes are the site's free ones again. */
export async function forgetKey(): Promise<void> {
  await fetch("/api/key", { method: "DELETE" }).catch(() => {});
  known = null;
}
