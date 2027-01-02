// The token a page gets (src/worker/access.ts): what it lets the browser open, and for how long.

import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

// The bundler sets import.meta.env; Node doesn't, so give this one module a deployed site's.
registerHooks({
  load(url, context, next) {
    const loaded = next(url, context);
    if (!url.endsWith("/src/worker/access.ts")) return loaded;
    return { ...loaded, source: `import.meta.env = { DEV: false };\n${loaded.source}` };
  },
});
const { token } = await import("../src/worker/access.ts");
const { seal } = await import("../src/worker/signin.ts");

const SITE_KEY = "rk_site_key_0123";
const later = Math.floor(Date.now() / 1000) + 3600;
const ID = "a".repeat(22);

/** Ask for a token with `cookie`, and return what the Worker sent to Reactor. */
async function asked(t, cookie) {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, init) => {
    calls.push({ url, key: init.headers["Reactor-API-Key"], body: JSON.parse(init.body) });
    return Response.json({ jwt: "a.b.c" });
  });
  const env = { REACTOR_API_KEY: SITE_KEY, TOKEN_LIMIT: { limit: async () => ({ success: true }) } };
  const res = await token(new Request("https://example.com/api/token", { method: "POST", headers: cookie ? { cookie } : {} }), env, { waitUntil() {} });
  assert.equal(res.status, 200);
  assert.equal(calls.length, 1);
  return calls[0];
}

for (const [who, cookie, key, minutes] of [
  ["a visitor who is not signed in", "", SITE_KEY, 10],
  ["a signed-in visitor", `wtv_member=${await seal(ID, later, SITE_KEY)}`, SITE_KEY, 60],
  ["a visitor with a made-up sign-in", `wtv_member=${await seal(ID, later, "rk_another_site_key")}`, SITE_KEY, 10],
  ["a visitor with their own key", "wtv_key=rk_visitor_key_0123", "rk_visitor_key_0123", null],
]) {
  test(`${who} gets one session, ${minutes ? `which Reactor closes after ${minutes} minutes` : "with no time limit"}`, async (t) => {
    const call = await asked(t, cookie);
    assert.equal(call.url, "https://api.reactor.inc/tokens");
    assert.equal(call.key, key);
    const [grant] = call.body.authorization_details;
    assert.deepEqual(grant.resources.models.match, ["reactor/pika-h3-flex"]);
    assert.deepEqual(grant.constraints, minutes ? { max_sessions: 1, max_session_duration_seconds: minutes * 60 } : { max_sessions: 1 });
  });
}
