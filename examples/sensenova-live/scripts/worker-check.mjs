// Runs the Worker's own code in Node with stand-ins for Cloudflare's storage, alarms and connections,
// and for Reactor. Its clock is a stand-in too, so a whole day of turns takes no time. It needs
// no local port. `pnpm smoke` covers the same Worker in Cloudflare's runtime.
import assert from "node:assert/strict";
import { registerHooks } from "node:module";

registerHooks({
  resolve: (name, context, next) => name === "cloudflare:workers"
    ? { url: "data:text/javascript,export class DurableObject{constructor(ctx,env){this.ctx=ctx;this.env=env}}", shortCircuit: true }
    : next(name, context),
});
globalThis.WebSocketRequestResponsePair = class {};
const { default: worker, Admission } = await import("../worker.ts");

const origin = "https://sensenova.test";
const noon = Date.UTC(2026, 11, 27, 12);
let now = noon, calls = 0;
Date.now = () => now;
globalThis.scheduler = { wait: async ms => { now += ms; } };
const settle = async () => { for (let i = 0; i < 40; i++) await new Promise(done => setImmediate(done)); };

/** Reactor's side: one GPU, unless a test says otherwise. */
const reactor = {
  reset() { Object.assign(this, { open: new Set(), asked: [], made: 0, ended: [], gpus: 1, tokens: 200, create: undefined, remove: 200, hold: undefined, most: 0 }); },
};
reactor.reset();
globalThis.fetch = async (url, init) => {
  calls++;
  const { pathname, origin: host } = new URL(url);
  assert.equal(host, "https://api.reactor.inc");
  if (pathname === "/tokens") {
    assert.equal(init.headers["Reactor-API-Key"], "secret-key");
    reactor.asked.push(JSON.parse(init.body));
    return Response.json({ jwt: "jwt" }, { status: reactor.tokens });
  }
  if (pathname === "/sessions") {
    assert.equal(init.headers.Authorization, "Bearer jwt", "The session must be opened with the limited token");
    assert.deepEqual(JSON.parse(init.body), { model: { name: "test/model" } });
    if (reactor.hold) await reactor.hold;
    if (reactor.create === "lost") throw new TypeError("Network connection lost.");
    if (reactor.create) return new Response(null, { status: reactor.create });
    if (reactor.open.size >= reactor.gpus) return new Response(null, { status: 429 });
    const session_id = "session-" + ++reactor.made;
    reactor.open.add(session_id);
    reactor.most = Math.max(reactor.most, reactor.open.size);
    return Response.json({ session_id }, { status: 201 });
  }
  assert.deepEqual([init.method, init.headers.Authorization], ["DELETE", "Bearer secret-key"]);
  if (reactor.remove !== 200) return new Response(null, { status: reactor.remove });
  const id = pathname.split("/").at(-1);
  reactor.open.delete(id);
  reactor.ended.push(id);
  return new Response(null, { status: 200 });
};

function deploy(live = "true", extra = {}) {
  reactor.reset();
  const store = new Map(), sockets = new Set();
  const env = { LIVE_ENABLED: live, REACTOR_MODEL: "test/model", REACTOR_API_KEY: "secret-key", ...extra };
  let alarm;
  const ctx = {
    storage: {
      // Cloudflare stores a copy, so a change made after a write must not show up in it.
      kv: { get: key => structuredClone(store.get(key)), put: (key, value) => store.set(key, structuredClone(value)) },
      setAlarm: async at => { alarm = at; }, deleteAlarm: async () => { alarm = undefined; },
    },
    getWebSockets: () => [...sockets], setWebSocketAutoResponse() {}, waitUntil() {},
  };
  const build = () => new Admission(ctx, env);
  let admission = build();
  env.ADMISSION = { getByName: () => admission };
  const call = (path, init) => worker.fetch(new Request(origin + path, init), env);
  const post = ({ from = origin, address } = {}) => call("/api/join", { method: "POST",
    headers: { Origin: from, "Sec-Fetch-Site": "same-origin", ...(address && { "CF-Connecting-IP": address }) } });
  const site = {
    call, post,
    /** The object is evicted, or restarted by a new deployment. Only its storage is left. */
    restart() { admission = build(); },
    set(name, value) { env[name] = value; },
    line: () => structuredClone(store.get("line") ?? []),
    async config() {
      const text = await (await call("/api/config")).text();
      assert.ok(!text.includes("secret"), "A secret reached the browser");
      return JSON.parse(text);
    },
    /** Lets time pass, and rings each alarm when it's due. */
    async pass(ms) {
      const end = now + ms;
      await settle();
      while (alarm !== undefined && alarm <= end) {
        now = Math.max(now, alarm);
        alarm = undefined;
        await admission.alarm();
        await settle();
      }
      now = Math.max(now, end);
    },
    /** A visitor's page, connected to the line with its ticket. */
    async connect(ticket) {
      const heard = [];
      let mark;
      const socket = { readyState: 1, send: text => { assert.equal(socket.readyState, 1); heard.push(JSON.parse(text)); },
        close() { this.readyState = 3; sockets.delete(this); },
        serializeAttachment(value) { mark = value; }, deserializeAttachment: () => mark };
      sockets.add(socket);
      const say = async type => { await admission.webSocketMessage(socket, JSON.stringify({ type, ticket })); await settle(); };
      await say("hello");
      return { ticket, heard, socket, say, last: () => heard.at(-1),
        async drop() { socket.readyState = 3; sockets.delete(socket); admission.webSocketClose(socket); await settle(); } };
    },
    async visit(address) {
      const reply = await post({ address });
      assert.equal(reply.status, 200);
      const body = await reply.json();
      assert.deepEqual(Object.keys(body), ["ticket"], "The page gets a ticket and nothing else");
      return site.connect(body.ticket);
    },
  };
  return site;
}
globalThis.WebSocket = { OPEN: 1 };
const quiet = async work => { const { error } = console; console.error = () => {}; try { await work(); } finally { console.error = error; } };

// ── Who may join ──
{
  const site = deploy();
  assert.deepEqual(await site.config(), { live: true, sessionSeconds: 60, ahead: 0, retryAfter: 0 });
  assert.equal((await site.post({ from: "https://other.test" })).status, 403);
  assert.deepEqual([(await site.call("/api/line")).status, (await site.call("/api/line", { headers: { Origin: "https://other.test", Upgrade: "websocket" } })).status], [403, 403]);
  assert.equal((await site.call("/api/line", { headers: { Origin: origin } })).status, 426);
  assert.deepEqual(site.line(), []);
  const stranger = await site.connect("made-up");
  assert.deepEqual([stranger.heard, stranger.socket.readyState], [[{ type: "ended", reason: "unknown" }], 3]);

  for (let i = 0; i < 5; i++) assert.equal((await site.post({ address: "1.1.1.1" })).status, 200);
  assert.equal((await site.post({ address: "1.1.1.1" })).status, 429, "One address filled the line");
  for (let i = 5; i < 50; i++) assert.equal((await site.post({ address: "1.1.2." + i })).status, 200);
  const full = await site.post({ address: "1.1.3.1" });
  assert.deepEqual([full.status, full.headers.get("Retry-After")], [429, "120"]);
  await site.pass(61_000);
  assert.deepEqual(site.line(), [], "Tickets that nobody used stayed in line");
}

// ── Taking turns ──
{
  const site = deploy();
  const [ann, ben, cat] = [await site.visit(), await site.visit(), await site.visit()];
  assert.deepEqual(ann.heard, [{ type: "called", seconds: 30 }], "With nobody ahead, it's their turn at once");
  assert.deepEqual([ben.last().place, cat.last().place], [1, 2]);
  assert.ok(ben.last().seconds < cat.last().seconds);
  assert.equal((await site.config()).ahead, 3);
  await ben.say("start");
  assert.equal(reactor.made, 0, "Someone started before their turn");
  await Promise.all([ann.say("start"), ann.say("start")]);
  assert.deepEqual(ann.last(), { type: "started", jwt: "jwt", sessionId: "session-1", model: "test/model", sessionSeconds: 60 });
  assert.equal(reactor.made, 1, "Two presses opened two sessions");
  assert.deepEqual(reactor.asked[0], { expires_after: 180, authorization_details: [{ type: "session",
    resources: { models: { match: ["test/model"] } }, constraints: { max_sessions: 1, max_session_duration_seconds: 75 } }] });
  await site.pass(59_000);
  assert.deepEqual(reactor.ended, []);
  await site.pass(1_000);
  assert.deepEqual([ann.last(), reactor.ended], [{ type: "ended", reason: "time" }, ["session-1"]]);
  assert.deepEqual([ben.last(), cat.last().place], [{ type: "called", seconds: 30 }, 1], "The next visitor wasn't called when the turn ended");
  // Ben stops early, so Cat doesn't have to wait for the rest of that turn.
  await ben.say("start");
  await site.pass(5_000);
  await ben.say("leave");
  assert.deepEqual([reactor.ended, cat.last().type], [["session-1", "session-2"], "called"]);
  // Cat isn't there. The turn passes, and the line is empty again.
  await site.pass(30_000);
  assert.deepEqual([cat.last(), site.line(), reactor.made], [{ type: "ended", reason: "missed" }, [], 2]);
  assert.equal(reactor.most, 1);
}

// ── Connections that drop ──
{
  const site = deploy();
  const [ann, ben, cat] = [await site.visit(), await site.visit(), await site.visit()];
  await ben.drop();
  await ann.say("leave");
  assert.equal(cat.last().type, "called", "A visitor who was away for a moment held up the line");
  const back = await site.connect(ben.ticket);
  assert.deepEqual([back.last().type, back.last().place], ["waiting", 1], "A short drop lost their place");
  await cat.say("start");
  await cat.drop();
  await site.pass(5_000);
  const again = await site.connect(cat.ticket);
  assert.deepEqual([again.heard.length, again.last().sessionId, again.last().sessionSeconds], [1, "session-1", 55]);
  // The same ticket in a second window takes over from the first.
  const second = await site.connect(cat.ticket);
  assert.deepEqual([again.socket.readyState, second.last().type], [3, "started"]);
  await second.drop();
  await site.pass(9_000);
  assert.deepEqual(reactor.ended, []);
  await site.pass(2_000);
  assert.deepEqual([reactor.ended, back.last().type], [["session-1"], "called"], "A visitor who left kept the GPU");
  // A new deployment restarts the object in the middle of a turn.
  await back.say("start");
  site.restart();
  await site.pass(60_000);
  assert.deepEqual([reactor.ended.length, back.last().reason, site.line()], [2, "time", []]);
}

// ── Leaving while the session is still opening ──
{
  const site = deploy();
  const [ann, ben] = [await site.visit(), await site.visit()];
  let open;
  reactor.hold = new Promise(done => { open = done; });
  await Promise.race([ann.say("start"), settle()]);
  const left = ann.say("leave");
  await settle();
  assert.equal(ben.last().type, "waiting", "The GPU was offered while a session could still be opening on it");
  open();
  await left;
  await settle();
  assert.deepEqual([reactor.ended, ben.last().type], [["session-1"], "called"], "A session with no visitor was left running");
  assert.ok(!ann.heard.some(({ type }) => type === "started"));
}

// ── When Reactor says no, or says nothing ──
await quiet(async () => {
  let site = deploy();
  let [ann, ben] = [await site.visit(), await site.visit()];
  reactor.tokens = 500;
  await ann.say("start");
  assert.deepEqual([ann.last(), ben.last().type], [{ type: "ended", reason: "failed" }, "called"]);
  reactor.tokens = 200;
  // The GPU is still busy with something else, and frees up a moment later.
  reactor.open.add("other");
  const wait = scheduler.wait;
  let waits = 0;
  scheduler.wait = async ms => { now += ms; if (++waits === 2) reactor.open.clear(); };
  await ben.say("start");
  scheduler.wait = wait;
  assert.deepEqual([ben.last().type, ben.last().sessionSeconds, waits], ["started", 60, 2]);

  // It never frees up.
  site = deploy();
  [ann, ben] = [await site.visit(), await site.visit()];
  reactor.create = 429;
  await ann.say("start");
  assert.deepEqual([ann.last().reason, ben.last().type], ["failed", "called"]);

  // The reply was lost, so a session may be running. Nobody is called until it must have ended.
  for (const answer of ["lost", 503]) {
    site = deploy();
    [ann, ben] = [await site.visit(), await site.visit()];
    reactor.create = answer;
    await ann.say("start");
    assert.deepEqual([ann.last().reason, ben.last().type], ["failed", "waiting"], "After " + answer);
    await site.pass(74_000);
    assert.equal(ben.last().type, "waiting");
    await site.pass(32_000);
    assert.equal(ben.last().type, "called");
  }

  // Reactor won't end the session. It ends by itself 15 seconds after the turn, and the line goes on.
  site = deploy();
  [ann, ben] = [await site.visit(), await site.visit()];
  await ann.say("start");
  reactor.remove = 500;
  await site.pass(60_000);
  assert.deepEqual([ann.last().reason, ben.last().type], ["time", "waiting"]);
  reactor.remove = 200;
  await site.pass(5_000);
  assert.deepEqual([reactor.ended, ben.last().type], [["session-1"], "called"], "Ending a session wasn't tried again");
  reactor.remove = 500;
  await ben.say("start");
  const cat = await site.visit();
  await site.pass(60_000);
  await site.pass(14_000);
  assert.equal(cat.last().type, "waiting");
  await site.pass(1_500);
  assert.equal(cat.last().type, "called");
});

// ── Two GPUs, the daily limit and the switch ──
{
  let site = deploy("true", { LIVE_SEATS: "2" });
  reactor.gpus = 2;
  const four = [await site.visit(), await site.visit(), await site.visit(), await site.visit()];
  assert.deepEqual(four.map(({ last }) => last().type), ["called", "called", "waiting", "waiting"]);
  await four[0].say("start");
  await four[1].say("start");
  assert.equal(reactor.most, 2);
  assert.ok(Math.abs(four[2].last().seconds - four[3].last().seconds) <= 1, "Two GPUs take two visitors at a time");

  now = noon;
  site = deploy("true", { DAILY_TURNS: "3" });
  const [ann, ben, cat] = [await site.visit(), await site.visit(), await site.visit()];
  const untilMidnight = 12 * 3600;
  const late = await site.post();
  assert.deepEqual([late.status, late.headers.get("Retry-After")], [429, String(untilMidnight)], "Someone joined with no turn left for them");
  assert.equal((await site.config()).retryAfter, untilMidnight);
  // A missed turn isn't used up, so someone else can have it.
  await ann.say("leave");
  assert.equal((await site.config()).retryAfter, 0);
  for (const visitor of [ben, cat, await site.visit()]) { await visitor.say("start"); assert.equal(visitor.last().type, "started"); await visitor.say("leave"); }
  assert.equal((await site.post()).status, 429);
  now = Date.UTC(2026, 11, 28);
  assert.equal((await site.config()).retryAfter, 0);

  // Turning live sessions off ends the line and the turn that's on.
  const [dan, eve] = [await site.visit(), await site.visit()];
  await dan.say("start");
  site.set("LIVE_ENABLED", "false");
  site.restart();
  await site.pass(60_000);
  assert.deepEqual([dan.last().reason, eve.last().reason, reactor.open.size, site.line()], ["offline", "offline", 0, []]);
}

// ── A crowd that comes and goes as it likes ──
{
  const site = deploy("true", { DAILY_TURNS: "1000" });
  let seed = 7;
  const random = most => { seed = seed * 48271 % 2147483647; return seed % most; };
  const people = [];
  for (let step = 0; step < 1500; step++) {
    const someone = people[random(people.length || 1)], act = random(6);
    if (act === 0 && site.line().length < 45) people.push(await site.visit("10.0.0." + step));
    else if (someone?.socket.readyState === 1 && act === 1) await someone.drop();
    else if (someone?.socket.readyState === 1 && act === 2 && !random(3)) await someone.say("leave");
    else if (someone && someone.socket.readyState !== 1 && act === 3) people[people.indexOf(someone)] = await site.connect(someone.ticket);
    else for (const person of people) if (person.socket.readyState === 1 && person.last()?.type === "called") await person.say("start");
    await site.pass(random(9_000));
    assert.ok(reactor.open.size <= 1);
    assert.ok(site.line().filter(({ state }) => state !== "waiting").length <= 1, "Two visitors had the GPU");
  }
  assert.ok(reactor.made > 50, "Hardly anyone got a turn: " + reactor.made);
  for (const person of people) if (person.socket.readyState === 1) await person.drop();
  await site.pass(200_000);
  assert.deepEqual([site.line(), reactor.open.size], [[], 0], "Something was left behind");
}

// The local test's setting does nothing for a public visitor.
assert.equal((await deploy("true", { PRIVATE_SESSION_SECONDS: "600" }).config()).sessionSeconds, 60);

const off = deploy("false"), before = calls;
assert.deepEqual(await off.config(), { live: false, sessionSeconds: 60, ahead: 0, retryAfter: 0 });
assert.deepEqual([(await off.post()).status, (await off.call("/api/line", { headers: { Origin: origin, Upgrade: "websocket" } })).status], [503, 503]);
assert.equal(calls, before);
console.log("Passed origin, line, turns, dropped connections, failed and unknown starts, two GPUs, daily limit, a random crowd and offline checks on the Worker's code.");
