// Signing in with Reactor (src/worker/signin.ts): what keeps a visitor from making up a sign-in, or
// from using the way back from Reactor to reach another site. The exchange with Reactor itself needs a
// person to sign in: `npm run smoke` checks the way there and back against a running site.

import assert from "node:assert/strict";
import { test } from "node:test";
import { accountId, safeReturn, seal, unseal } from "../src/worker/signin.ts";

const SECRET = "rk_test_0123456789abcdef";
const later = Math.floor(Date.now() / 1000) + 3600;

test("one person is one account, and the id does not show who they are", async () => {
  const id = await accountId("user_2NNEqL2nrIRdJ194ndJqAHwEfxC", SECRET);
  assert.equal(id, await accountId("user_2NNEqL2nrIRdJ194ndJqAHwEfxC", SECRET));
  // Reactor's user IDs are case-sensitive: two that differ only in case are two people.
  assert.notEqual(id, await accountId("user_2nneql2nrirdj194ndjqahwefxc", SECRET));
  assert.notEqual(id, await accountId("user_2NNEqL2nrIRdJ194ndJqAHwEfxD", SECRET));
  // Another site's key makes another id for the same person.
  assert.notEqual(id, await accountId("user_2NNEqL2nrIRdJ194ndJqAHwEfxC", "rk_another_site_key"));
  assert.match(id, /^[\w-]{22}$/);
  assert.ok(!id.includes("user_"));
});

test("a signed-in cookie names its account until it expires", async () => {
  const id = await accountId("user_ada", SECRET);
  assert.equal(await unseal(await seal(id, later, SECRET), SECRET), id);
  assert.equal(await unseal(await seal(id, later, SECRET), SECRET, later + 1), null);
});

test("a changed or made-up cookie names nobody", async () => {
  const id = await accountId("user_ada", SECRET);
  const other = await accountId("user_bob", SECRET);
  const value = await seal(id, later, SECRET);
  const [, expires, mac] = value.split(".");
  assert.equal(await unseal(`${other}.${expires}.${mac}`, SECRET), null, "another account with this signature");
  assert.equal(await unseal(`${id}.${Number(expires) + 86400}.${mac}`, SECRET), null, "a later expiry");
  assert.equal(await unseal(await seal(id, later, "rk_another_site_key"), SECRET), null, "signed with another key");
  for (const junk of [null, "", "x", `${id}.${expires}`, `${id}.${expires}.${mac}x`]) assert.equal(await unseal(junk, SECRET), null, String(junk));
});

test("the way back from Reactor stays on this site", () => {
  const origin = "https://television.wiki";
  assert.equal(safeReturn("/wiki/Octopus?watch=tv&part=2", origin), "/wiki/Octopus?watch=tv&part=2");
  assert.equal(safeReturn("https://television.wiki/wiki/Octopus", origin), "/wiki/Octopus");
  for (const away of ["https://evil.example/", "//evil.example/wiki/X", "/\\evil.example", "javascript:alert(1)", "http://television.wiki/wiki/X", null]) {
    assert.equal(safeReturn(away, origin), "/", String(away));
  }
});
